#!/usr/bin/env python3
"""Differential test: proofinfer (Rust) against the llama2.c reference (PyTorch).

The claim being tested is narrow and checkable: for the same weights and the
same token sequence, both implementations produce the same logits at every
position.

What makes it worth running is that the two implementations share nothing but
the file format:

* The reference does a **batched** forward pass over the whole sequence with a
  causal mask (`scaled_dot_product_attention(..., is_causal=True)`).
* proofinfer decodes **one token at a time** with a KV cache, computing its own
  RoPE from `theta` and `pos` rather than reading the `freq_cis` table the file
  also contains, and mapping grouped-query heads by index division rather than by
  `torch.repeat_interleave`.

So agreement is evidence about the mathematics, not about a shared constant or
a shared code path. If either side has a bug in RoPE, in the GQA mapping, in
the attention window, in SwiGLU, or in the residual stream, the two will
disagree.

Why tolerance-based rather than bitwise: the two implementations sum the same
products in different orders (torch batches them, the Rust dot product is a
serial or 8-lane reduction), and floating-point addition is not associative. A
bitwise comparison would be testing the summation order, not the model.

Usage:
    python3 reference/diff_test.py
    python3 reference/diff_test.py --binary ./target/release/proofinfer
    python3 reference/diff_test.py --config tiny --config mqa
    python3 reference/diff_test.py --checkpoint stories15M.pt -n 200
    python3 reference/diff_test.py --checkpoint stories15M.pt --q80 -n 16
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import io
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from q80_trace import REAL_MAX_TOKENS, compare_checkpoint, dump_engine_logits, sha256

REPO = Path(__file__).resolve().parent.parent
LLAMA2C = REPO / "reference" / "llama2c"
sys.path.insert(0, str(LLAMA2C))

# The vendored reference is imported by path. Its `tokenizer.py` needs
# sentencepiece, which this harness never uses, so it is never imported.
from export import legacy_export, load_checkpoint, quantize_q80, version2_export  # noqa: E402
from model import ModelArgs, Transformer  # noqa: E402

# Absolute + relative tolerance on every logit.
#
# The absolute term dominates for logits near zero, where a relative bound
# would be meaningless: the reference itself computes in f32, so a logit of
# magnitude 1e-6 has no significant digits left to compare. The relative term
# then takes over for the large logits, where accumulated rounding error grows
# with magnitude. Together they bound both "the answer is near zero and both
# sides agree it is" and "the answer is large and the relative error is small".
ABS_TOL = 1e-4
REL_TOL = 1e-4
Q80_MIN_COSINE = 0.999
Q80_MIN_TOP1 = 0.95

# Llama 2's BOS id, fixed by the SentencePiece convention. The real-weights mode
# starts from it so the harness needs no tokenizer.
BOS_ID = 1


@dataclasses.dataclass(frozen=True)
class Config:
    """One differential-test configuration.

    `hidden` is not part of the published table; it is fixed at 2x dim, which
    keeps the FFN matrices small enough that the whole suite runs in seconds
    while still being big enough that a transposed weight would be obvious.
    """

    name: str
    dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    vocab_size: int
    seq_len: int
    tied: bool

    @property
    def hidden_dim(self) -> int:
        return 2 * self.dim

    def describe(self) -> str:
        head_size = self.dim // self.n_heads
        kind = (
            "MHA"
            if self.n_kv_heads == self.n_heads
            else ("MQA" if self.n_kv_heads == 1 else f"GQA {self.n_heads // self.n_kv_heads}x")
        )
        return (
            f"dim={self.dim} layers={self.n_layers} heads={self.n_heads} "
            f"kv_heads={self.n_kv_heads} ({kind}, head_size={head_size}) "
            f"vocab={self.vocab_size} seq={self.seq_len} "
            f"classifier={'tied' if self.tied else 'untied'}"
        )


# Six configurations chosen to cover every structural axis the engine has:
# plain multi-head attention, two levels of GQA, multiquery, a separate
# classifier, and a long context that exercises the cache at depth.
CONFIGS: tuple[Config, ...] = (
    Config("tiny", 64, 2, 4, 4, 97, 32, True),
    Config("gqa-2x", 64, 3, 8, 4, 128, 48, True),
    Config("gqa-4x", 96, 2, 8, 2, 200, 64, True),
    Config("mqa", 64, 2, 4, 1, 64, 40, True),
    Config("untied-cls", 128, 4, 4, 4, 512, 64, False),
    Config("full-context", 48, 1, 2, 2, 50, 128, True),
)


@dataclasses.dataclass
class Result:
    name: str
    max_abs_err: float
    max_rel_to_tol: float  # max(err / allowed); <= 1 means passing
    max_abs_ref: float
    max_abs_got: float
    top1_agreed: int
    n_positions: int
    failures: tuple[str, ...]
    q80_mode: bool = False
    pos0_max_err: float = 0.0
    min_cosine: float = 1.0

    @property
    def ok(self) -> bool:
        return not self.failures


def reinitialise(model: Transformer, seed: int) -> None:
    """Re-randomise the weights so the logits are not flat.

    This is not cosmetic. `Transformer.__init__` initialises every matrix with
    `std=0.02`, which makes the logits almost identical across the vocabulary.
    With near-constant logits, a whole family of genuinely wrong
    implementations still lands inside the tolerance: a wrong RoPE exponent, a
    missing attention scale, or a swapped SwiGLU gate all perturb a nearly flat
    output by a negligible amount. Re-randomising removes that slack, so the
    tolerance is testing the maths rather than the tolerance.

    Matrices get `randn / sqrt(fan_in)`, which is the standard fan-in scaling
    and keeps activations at roughly unit variance through the stack. Norm
    weights get `1 + 0.5 * randn` so they are near 1 but not exactly 1, because
    an all-ones norm weight would hide a bug that swapped the norm weight for a
    constant.
    """
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() >= 2:
                # fan_in is the contracted dimension. For nn.Linear(dim, out)
                # the weight is (out, dim), so shape[1] is fan_in. For the
                # embedding it is (vocab, dim) and shape[1] is also the
                # contraction length.
                fan_in = p.shape[1]
                p.copy_(torch.randn(p.shape, generator=generator) / (fan_in**0.5))
            else:
                p.copy_(1.0 + 0.5 * torch.randn(p.shape, generator=generator))


def build_reference(cfg: Config, seed: int) -> Transformer:
    """Construct a reference model for `cfg` with fresh, non-flat weights."""
    torch.manual_seed(seed)
    args = ModelArgs(
        dim=cfg.dim,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        n_kv_heads=cfg.n_kv_heads,
        vocab_size=cfg.vocab_size,
        hidden_dim=cfg.hidden_dim,
        max_seq_len=cfg.seq_len,
        multiple_of=32,
    )
    model = Transformer(args)

    if not cfg.tied:
        # `Transformer.__init__` ties `tok_embeddings.weight` to
        # `output.weight` by assignment, so they are literally the same tensor.
        # `legacy_export` decides tied-vs-untied with `torch.equal`, which would
        # see them as equal and write a tied file. Replacing the output weight
        # with a fresh Parameter breaks the aliasing first.
        model.output.weight = torch.nn.Parameter(
            torch.empty(cfg.vocab_size, cfg.dim)
        )

    reinitialise(model, seed + 1)
    model.eval()
    return model


def reference_logits(model: Transformer, tokens: torch.Tensor) -> np.ndarray:
    """Logits for every position, as a `(seq_len, vocab)` array.

    The `targets=` argument is essential. `Transformer.forward` only projects
    the *last* position to logits when `targets is None`; that is a deliberate
    training-time optimisation and it means a plain `model(x)` call returns one
    row. Passing `targets=x` takes the branch that computes the full
    `(1, seq_len, vocab)` projection we need. Getting this wrong looks like a
    shape mismatch rather than a numerical one, which is a nasty way to lose an
    afternoon.
    """
    with torch.no_grad():
        logits = model(tokens, targets=tokens)
    assert logits.shape == (1, tokens.shape[1], model.vocab_size), logits.shape
    return logits[0].to(torch.float32).numpy()


def run_engine(
    binary: Path, checkpoint: Path, tokens: list[int], dump: Path, vocab: int,
) -> np.ndarray:
    """Run the Rust engine over `tokens` and return its `(n, vocab)` logits."""
    dump_engine_logits(binary, checkpoint, tokens, dump, vocab)
    return np.fromfile(dump, dtype="<f4").reshape(len(tokens), vocab)


def compare(name: str, ref: np.ndarray, got: np.ndarray, *, q80_mode: bool = False) -> Result:
    """Compare FP32 logits or the batched Q8_0 distribution across the trace."""
    if ref.shape != got.shape:
        raise RuntimeError(f"{name}: shape mismatch {ref.shape} vs {got.shape}")
    nonfinite = ~np.isfinite(ref) | ~np.isfinite(got)
    if nonfinite.any():
        row, col = divmod(nonfinite.argmax(), ref.shape[1])
        raise RuntimeError(f"{name}: position {row}, logit {col}: non-finite reference or engine value")

    # Widen the diagnostics so operations on finite FP32 values stay finite.
    ref = ref.astype(np.float64)
    got = got.astype(np.float64)
    err = np.abs(got - ref)
    allowed = ABS_TOL + REL_TOL * np.abs(ref)
    ratio = err / allowed
    ref_top1 = ref.argmax(axis=-1)
    got_top1 = got.argmax(axis=-1)
    disagreed = np.flatnonzero(ref_top1 != got_top1)
    agreed = ref.shape[0] - disagreed.size
    pos0_max_err = float(err[0].max())
    min_cosine = 1.0
    failures = []

    def logit(row: int, col: int) -> str:
        return (
            f"position {row}, logit {col}: ref={ref[row, col]:.6g} "
            f"got={got[row, col]:.6g} err={err[row, col]:.3g}"
        )

    if q80_mode:
        # A batched float reduction can cross a dynamic quantization tie,
        # so these cases retain the original distribution thresholds. The
        # independent integer oracle supplies the strict later-row check.
        bad_initial = np.flatnonzero(err[0] > ABS_TOL)
        if bad_initial.size:
            failures.append(f"position-zero bound {ABS_TOL:g} exceeded at {logit(0, bad_initial[0])}")
        denom = np.maximum(np.linalg.norm(ref, axis=-1) * np.linalg.norm(got, axis=-1), 1e-12)
        cosines = (ref * got).sum(axis=-1) / denom
        min_cosine = float(cosines.min())
        bad_cosine = np.flatnonzero(cosines < Q80_MIN_COSINE)
        if bad_cosine.size:
            row = bad_cosine[0]
            col = err[row].argmax()
            failures.append(
                f"cosine {cosines[row]:.6f} below {Q80_MIN_COSINE:g} at "
                f"{logit(row, col)} (largest error in row)"
            )
    else:
        outside = ratio > 1
        if outside.any():
            row, col = divmod(outside.argmax(), ref.shape[1])
            failures.append(f"elementwise bound exceeded at {logit(row, col)} allowed={allowed[row, col]:.3g}")

    required_agreement = Q80_MIN_TOP1 if q80_mode else 1.0
    if agreed / ref.shape[0] < required_agreement:
        row = disagreed[0]
        failures.append(
            f"top-1 first differs at position {row}, ref logit {ref_top1[row]}, got logit {got_top1[row]}"
        )

    return Result(
        name=name,
        max_abs_err=float(err.max()),
        max_rel_to_tol=float(ratio.max()),
        max_abs_ref=float(np.abs(ref).max()),
        max_abs_got=float(np.abs(got).max()),
        top1_agreed=int(agreed),
        n_positions=ref.shape[0],
        failures=tuple(failures),
        q80_mode=q80_mode,
        pos0_max_err=pos0_max_err,
        min_cosine=min_cosine,
    )


def q80_sim_linear(x: torch.Tensor, w: torch.Tensor, group_size: int) -> torch.Tensor:
    """Independent PyTorch reference matching Q8_0 weight + dynamic activation quantization."""
    # Quantize-dequantize weights using vendored `quantize_q80`.
    wq, ws, _ = quantize_q80(w, group_size)
    w_deq = (wq.float() * ws[:, None]).reshape(w.shape)

    # Dynamic per-group symmetric Q8_0 activation quantization on each row of x,
    # using round-half-away-from-zero to match Rust `f32::round` and C `roundf`.
    orig_shape = x.shape
    x_2d = x.reshape(-1, group_size).float()
    wmax = torch.abs(x_2d).max(dim=1).values
    xs = wmax / 127.0
    safe_s = torch.where(xs == 0, torch.ones_like(xs), xs)
    scaled = x_2d / safe_s[:, None]
    xq = (torch.sign(scaled) * torch.floor(torch.abs(scaled) + 0.5)).clamp(-127.0, 127.0).to(torch.int8)
    x_deq = torch.where(
        xs[:, None] == 0,
        torch.zeros_like(xq.float()),
        xq.float() * xs[:, None],
    ).reshape(orig_shape)
    return torch.nn.functional.linear(x_deq, w_deq)


def q80_reference_logits(model: Transformer, tokens: torch.Tensor, group_size: int) -> np.ndarray:
    """Independent PyTorch forward pass over a Q8_0-quantized Transformer."""
    with torch.no_grad():
        tok_q, tok_s, _ = quantize_q80(model.tok_embeddings.weight, group_size)
        tok_emb = (tok_q.float() * tok_s[:, None]).reshape(model.tok_embeddings.weight.shape)
        h = torch.nn.functional.embedding(tokens, tok_emb)
        bsz, seqlen, dim = h.shape
        freqs_cos = model.freqs_cos[:seqlen]
        freqs_sin = model.freqs_sin[:seqlen]

        def apply_rope(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            q_r, q_i = q.float().reshape(q.shape[:-1] + (-1, 2)).unbind(-1)
            k_r, k_i = k.float().reshape(k.shape[:-1] + (-1, 2)).unbind(-1)
            fc = freqs_cos.view(1, seqlen, 1, -1)
            fs = freqs_sin.view(1, seqlen, 1, -1)
            qo_r = q_r * fc - q_i * fs
            qo_i = q_r * fs + q_i * fc
            ko_r = k_r * fc - k_i * fs
            ko_i = k_r * fs + k_i * fc
            return (
                torch.stack([qo_r, qo_i], dim=-1).flatten(3),
                torch.stack([ko_r, ko_i], dim=-1).flatten(3),
            )

        for layer in model.layers:
            xn = layer.attention_norm(h)
            att = layer.attention
            xq = q80_sim_linear(xn, att.wq.weight, group_size).view(
                bsz, seqlen, att.n_local_heads, att.head_dim
            )
            xk = q80_sim_linear(xn, att.wk.weight, group_size).view(
                bsz, seqlen, att.n_local_kv_heads, att.head_dim
            )
            xv = q80_sim_linear(xn, att.wv.weight, group_size).view(
                bsz, seqlen, att.n_local_kv_heads, att.head_dim
            )
            xq, xk = apply_rope(xq, xk)
            if att.n_rep > 1:
                xk = torch.repeat_interleave(xk, dim=2, repeats=att.n_rep)
                xv = torch.repeat_interleave(xv, dim=2, repeats=att.n_rep)
            out = torch.nn.functional.scaled_dot_product_attention(
                xq.transpose(1, 2),
                xk.transpose(1, 2),
                xv.transpose(1, 2),
                is_causal=True,
            ).transpose(1, 2).contiguous().view(bsz, seqlen, -1)
            h = h + q80_sim_linear(out, att.wo.weight, group_size)

            fn = layer.ffn_norm(h)
            ff = layer.feed_forward
            gate = torch.nn.functional.silu(q80_sim_linear(fn, ff.w1.weight, group_size))
            up = q80_sim_linear(fn, ff.w3.weight, group_size)
            h = h + q80_sim_linear(gate * up, ff.w2.weight, group_size)

        h = model.norm(h)
        logits = q80_sim_linear(h, model.output.weight, group_size)
        return logits[0].to(torch.float32).numpy()


def export_group_size(model: Transformer) -> int:
    dim = model.params.dim
    hidden = model.layers[0].feed_forward.w1.weight.shape[0]
    group_size = 64
    while dim % group_size or hidden % group_size:
        group_size //= 2
    return group_size


def run_random_q80_config(cfg: Config, binary: Path, seed: int) -> Result:
    """Differential test for a `version2_export` Q8_0 quantized checkpoint."""
    model = build_reference(cfg, seed)
    group_size = export_group_size(model)

    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = Path(tmp) / f"{cfg.name}_q80.bin"
        logits_path = Path(tmp) / f"{cfg.name}_q80.f32"

        with contextlib.redirect_stdout(io.StringIO()):
            version2_export(model, str(checkpoint), group_size=group_size)

        gen = torch.Generator().manual_seed(seed + 2)
        tokens = torch.randint(
            0, cfg.vocab_size, (1, cfg.seq_len), generator=gen, dtype=torch.long
        )

        ref = q80_reference_logits(model, tokens, group_size)
        ids = [int(t) for t in tokens[0].tolist()]
        got = run_engine(binary, checkpoint, ids, logits_path, cfg.vocab_size)

    return compare(f"{cfg.name}:q80", ref, got, q80_mode=True)


def run_random_config(cfg: Config, binary: Path, seed: int) -> Result:
    """The full round trip for one random-weight configuration."""
    model = build_reference(cfg, seed)

    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = Path(tmp) / f"{cfg.name}.bin"
        logits_path = Path(tmp) / f"{cfg.name}.f32"

        # legacy_export prints "wrote <path>" to stdout. Capture it so the
        # report stays readable and so a stray print cannot be mistaken for
        # harness output in CI logs.
        with contextlib.redirect_stdout(io.StringIO()):
            legacy_export(model, str(checkpoint))

        # A fresh generator so the token sequence depends only on the config and
        # the seed, never on how many random numbers the weight initialisation
        # happened to draw.
        gen = torch.Generator().manual_seed(seed + 2)
        tokens = torch.randint(
            0, cfg.vocab_size, (1, cfg.seq_len), generator=gen, dtype=torch.long
        )

        ref = reference_logits(model, tokens)
        ids = [int(t) for t in tokens[0].tolist()]
        got = run_engine(binary, checkpoint, ids, logits_path, cfg.vocab_size)

    return compare(cfg.name, ref, got)


def run_real_checkpoint(
    binary: Path,
    checkpoint: Path,
    n: int,
    workdir: Path,
    export_bin: Optional[Path] = None,
    *,
    q80: bool = False,
) -> Result | bool:
    """Run a trained checkpoint on a token trace produced by FP32 PyTorch."""
    mode = "Q8_0 v2 integer trace" if q80 else "legacy FP32"
    print(f"trained-checkpoint CPU comparison ({mode}): {checkpoint}")
    if q80:
        print(f"  source checkpoint sha256={sha256(checkpoint)}")
    model = load_checkpoint(str(checkpoint))
    model.eval()
    seq_len = model.params.max_seq_len
    vocab = model.params.vocab_size
    print(
        f"  checkpoint: dim={model.params.dim} layers={model.params.n_layers} "
        f"heads={model.params.n_heads} kv_heads={model.params.n_kv_heads} "
        f"vocab={vocab} max_seq_len={seq_len}",
        flush=True,
    )
    if n > seq_len:
        raise RuntimeError(
            f"-n {n} exceeds the checkpoint context ({seq_len}); the generated "
            f"sequence has to fit in the KV cache"
        )

    # Greedy-decode with the reference until the sequence is `n` long. This is
    # O(n^2) token-forwards because the reference has no KV cache, so it is the
    # slow part of this mode: on stories15M with n=200 it is tens of seconds,
    # and it is worth waiting for because every one of those positions is a
    # comparison the engine has to agree on.
    print(
        f"  reference greedy decode to {n} tokens (no KV cache, this is slow)...",
        flush=True,
    )
    started = time.time()
    tokens = [BOS_ID]
    while len(tokens) < n:
        idx = torch.tensor([tokens], dtype=torch.long)
        with torch.no_grad():
            # No `targets=` here: the reference's inference-time path projects
            # only the final position, which is exactly the one row needed to
            # pick the next token.
            logits = model(idx)
        tokens.append(int(logits[0, -1].argmax().item()))
    print(f"  decoded {len(tokens)} tokens in {time.time() - started:.1f}s", flush=True)

    if export_bin is not None:
        ckpt_resolved = checkpoint.resolve()
        exp_resolved = export_bin.resolve()
        same_target = exp_resolved == ckpt_resolved
        if not same_target and exp_resolved.exists() and ckpt_resolved.exists():
            same_target = os.path.samefile(exp_resolved, ckpt_resolved)
        if same_target:
            raise RuntimeError(
                f"--export-bin ({export_bin}) resolves to the same file as "
                f"--checkpoint ({checkpoint}); refusing to overwrite the input checkpoint"
            )
    suffix = ".q80.bin" if q80 else ".bin"
    exported = export_bin.resolve() if export_bin else workdir / f"{checkpoint.stem}{suffix}"
    exported.parent.mkdir(parents=True, exist_ok=True)
    dump = workdir / f"{checkpoint.stem}.f32"
    if q80:
        with contextlib.redirect_stdout(io.StringIO()):
            version2_export(model, str(exported), group_size=export_group_size(model))
        return compare_checkpoint(binary, exported, tokens, dump, synthetic=False)

    ref = reference_logits(model, torch.tensor([tokens], dtype=torch.long))
    with contextlib.redirect_stdout(io.StringIO()):
        legacy_export(model, str(exported))
    got = run_engine(binary, exported, tokens, dump, vocab)
    return compare(f"real:{checkpoint.name}", ref, got)


def report(results: list[Result]) -> None:
    print()
    if results and all(r.q80_mode for r in results):
        print(
            f"{'config':<18}{'pos0|err|':>12}{'max|err|':>12}{'min_cos':>11}"
            f"{'top-1':>12}{'result':>9}"
        )
        print("-" * 74)
        for r in results:
            top1 = f"{r.top1_agreed}/{r.n_positions}"
            status = "PASS" if r.ok else "FAIL"
            print(
                f"{r.name:<18}{r.pos0_max_err:>12.3e}{r.max_abs_err:>12.3e}"
                f"{r.min_cosine:>11.6f}{top1:>12}{status:>9}"
            )
            for failure in r.failures:
                print(f"  {failure}")
        print()
        return

    print(
        f"{'config':<16}{'max|err|':>12}{'max|ref|':>12}{'err/tol':>10}"
        f"{'top-1':>12}{'result':>9}"
    )
    print("-" * 71)
    for r in results:
        top1 = f"{r.top1_agreed}/{r.n_positions}"
        status = "PASS" if r.ok else "FAIL"
        print(
            f"{r.name:<16}{r.max_abs_err:>12.3e}{r.max_abs_ref:>12.3e}"
            f"{r.max_rel_to_tol:>10.3f}{top1:>12}{status:>9}"
        )
        for failure in r.failures:
            print(f"  {failure}")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--binary",
        type=Path,
        default=REPO / "target" / "release" / "proofinfer",
        help="path to the built proofinfer binary",
    )
    parser.add_argument("--seed", type=int, default=1234, help="base RNG seed")
    parser.add_argument(
        "--config",
        action="append",
        help="run only this configuration (repeatable); default is all six",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="test against a real trained checkpoint instead of random weights",
    )
    parser.add_argument(
        "-n",
        type=int,
        help="with --checkpoint, number of tokens to greedy-decode (FP32: 200, Q8_0: 16)",
    )
    parser.add_argument(
        "--export-bin",
        type=Path,
        help="with --checkpoint, save the exported .bin at this path",
    )
    parser.add_argument(
        "--q80",
        action="store_true",
        help="run the Q8_0 PyTorch distribution cases or a trained v2 integer trace with --checkpoint",
    )
    args = parser.parse_args()

    binary = args.binary.resolve()
    if not binary.exists():
        print(
            f"error: {binary} does not exist. Build it first:\n"
            f"  cargo build --release",
            file=sys.stderr,
        )
        return 2

    if args.export_bin and not args.checkpoint:
        print("error: --export-bin requires --checkpoint", file=sys.stderr)
        return 2

    n = args.n if args.n is not None else (16 if args.q80 else 200)
    if args.checkpoint and (n < 1 or (args.q80 and n > REAL_MAX_TOKENS)):
        limit = f" in 1..{REAL_MAX_TOKENS} for a trained Q8_0 trace" if args.q80 else " positive"
        parser.error(f"-n must be{limit}")

    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)

        if args.checkpoint:
            if not args.checkpoint.exists():
                print(f"error: no such checkpoint: {args.checkpoint}", file=sys.stderr)
                return 2
            result = run_real_checkpoint(
                binary, args.checkpoint, n, workdir, args.export_bin, q80=args.q80,
            )
            if isinstance(result, bool):
                print(f"trained-checkpoint Q8_0 v2: {'PASS' if result else 'FAIL'}")
                return 0 if result else 1
            results = [result]
        else:
            selected = CONFIGS
            if args.config:
                wanted = set(args.config)
                unknown = wanted - {c.name for c in CONFIGS}
                if unknown:
                    print(
                        f"error: unknown config(s) {sorted(unknown)}; "
                        f"known: {[c.name for c in CONFIGS]}",
                        file=sys.stderr,
                    )
                    return 2
                selected = tuple(c for c in CONFIGS if c.name in wanted)

            print("random-weight mode (Q8_0 v2)" if args.q80 else "random-weight mode")
            results = []
            for cfg in selected:
                print(f"  {cfg.name:<14} {cfg.describe()}", flush=True)
                if args.q80:
                    r = run_random_q80_config(cfg, binary, args.seed)
                else:
                    r = run_random_config(cfg, binary, args.seed)
                print(
                    f"  {'':<14} max|err|={r.max_abs_err:.3e} "
                    f"max|ref|={r.max_abs_ref:.3f} err/tol={r.max_rel_to_tol:.3f} "
                    f"top-1={r.top1_agreed}/{r.n_positions}",
                    flush=True,
                )
                results.append(r)

        report(results)

    failed = [r for r in results if not r.ok]
    if failed:
        print(
            f"FAILED: {len(failed)}/{len(results)} configurations outside tolerance",
            file=sys.stderr,
        )
        return 1
    print(f"PASSED: {len(results)}/{len(results)} configurations")
    return 0


if __name__ == "__main__":
    sys.exit(main())
