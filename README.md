# proofinfer

A Llama inference engine in Rust with **zero external crates**, built around a
claim that is usually made and rarely justified: that it computes the right
thing.

The engine is the easy half. The rest is the evidence:

- **Differential testing** against the PyTorch reference from
  [karpathy/llama2.c](https://github.com/karpathy/llama2.c) across six
  configurations, with a separate integer oracle that checks every Q8_0 logit
  across two synthetic causal traces.
- **Byte-identical output** against `run.c`, a third independent implementation
  in C.
- **Mutation testing** on both halves of the suite, so neither the harness nor
  the tests can be quietly incapable of failing.
- A **machine-checked Verus proof** of KV-cache index safety.

## Results

Full detail, including how each check was shown to be able to fail, is in
[docs/testing.md](docs/testing.md).

| | |
|---|---|
| PyTorch differential and Q8_0 distribution | 6/6 FP32 (max err 1.0e-5, 100% top-1) + 6/6 Q8_0 v2 |
| Q8_0 synthetic full-trace conformance | 2/2 fixtures, 35/35 top-1, max error 3.58e-7 (software-only) |
| Real `stories15M` FP32 weights | 200/200 top-1, max error 3.3e-5 |
| `stories15M` export size | 17 MB Q8_0 v2, 58 MB FP32 |
| Greedy output vs `run.c` | byte-identical at `-O3` and `-Ofast` (and `-t 1 == -t 4`) |
| Mutation of the FP32 differential path | 10/10 caught |
| Mutation: Rust test suite | 21/21 caught |
| Verus `--no-cheating` | 46 verified, 0 errors (KV-cache, `Weights::layer`, Q8_0 bounds) |
| Rust tests | 96, green in debug **and** release (MSRV 1.70.0) |
| Throughput | 835 tok/s single-threaded on M3 (5.4x over naive dot; optional persistent pool `-t/--threads` and Q8_0) |

## Quick start

```sh
cargo build --release --locked
cargo test --locked                     # 96 tests (debug + release)
```

Generate from text, with a real checkpoint:

```sh
curl -fSL -o stories15M.pt \
  https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.pt

# Export it to the legacy format this engine reads.
python - <<'PY'
import sys, contextlib, io
sys.path.insert(0, "reference/llama2c")
from export import load_checkpoint, legacy_export
with contextlib.redirect_stdout(io.StringIO()):
    legacy_export(load_checkpoint("stories15M.pt"), "stories15M.bin")
PY

./target/release/proofinfer stories15M.bin \
    -z reference/llama2c/tokenizer.bin -i "Once upon a time" -n 248

# Optional multi-threaded matmul and deterministic seeded sampling:
./target/release/proofinfer stories15M.bin \
    -z reference/llama2c/tokenizer.bin -i "Once upon a time" -n 248 \
    -t 4 --temp 0.8 --top-p 0.9 --seed 42
```

## Local verification checklist

Checks are grouped in three tiers matching `.github/workflows/ci.yml`:

**Tier 1 — Rust, synthetic Q8_0, provenance, citations, and static site (no extra downloads)**

```sh
cargo build --release --locked
cargo fmt --all --check
cargo clippy --all-targets --release -- -D warnings
cargo test --release --locked
cargo test --locked
python3 reference/q80_trace_tests.py              # oracle and comparator self-tests
python3 reference/q80_trace.py                    # 2/2 full-context Q8_0 traces
python3 reference/mutation_check_tests.py          # 21/21 caught
python3 reference/check_provenance.py              # 7/7 vendored sha256s
python3 verus/check_citations.py --self-test && python3 verus/check_citations.py
python3 site/sync.py --check && python3 site/check_docs.py && python3 site/check_light.py
node site/motion_test.js
```

**Tier 2 — PyTorch differential, mutation, and `run.c` byte-identity (needs CPU-only PyTorch):**

```sh
python3 -m venv .venv
.venv/bin/pip install -r reference/requirements.txt \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple

.venv/bin/python reference/diff_test.py            # 6/6 FP32 vs PyTorch
.venv/bin/python reference/diff_test.py --q80      # 6/6 Q8_0 distribution cases vs PyTorch
.venv/bin/python reference/mutation_check.py       # 10/10 caught
.venv/bin/python reference/diff_test.py --checkpoint stories15M.pt -n 200 --export-bin stories15M.bin
.venv/bin/python reference/diff_test.py --checkpoint stories15M.pt --q80 -n 16
cc -O3 -o run_O3 reference/llama2c/run.c -lm
python3 reference/bench.py --model stories15M.bin --runs 1 --run-c ./run_O3
```

**Tier 3 — Verus formal proof (`--no-cheating`):**

See [verus/README.md](verus/README.md) section 4 for pinned Verus downloads
(Linux x86_64 and macOS arm64) and isolated `RUSTUP_HOME` setup.

## Documentation

| | |
|---|---|
| [docs/testing.md](docs/testing.md) | the differential and mutation harnesses, and how every check was invalidated to prove it works |
| [docs/performance.md](docs/performance.md) | the 8-lane dot product, the measurement method, and the gap left by `-Ofast` |
| [docs/design.md](docs/design.md) | architecture, the decisions worth defending, trusted computing base, and what is *not* verified |
| [CONTEXT.md](CONTEXT.md) | working design notes kept during the build |
| [verus/README.md](verus/README.md) | the formal proof (46 VCs, KV-cache + `State::new` + `Weights::layer` + Q8_0 bounds), its scope, and its explicit limits (also rendered at [site/proof.html](site/proof.html)) |
| [site/](site/) | the landing page — static, generated from `verus/README.md` and `docs/`, no build step |

## Honest limits

- The Verus proof is a proof **about a transcription**, not about the crate.
  `src/` contains no `verus!` macro. `verus/check_citations.py` narrows how far
  that can silently drift; it does not close the gap. See
  [docs/design.md](docs/design.md).
- `run.c -Ofast` is still about 1.2x faster. Reported with its cause rather
  than buried.
- Throughput figures are from an idle machine and are not reproducible under
  load; use them for ratios, not absolutes.
- **Not attempted:** vLLM differential testing and Triton kernels. Both need a
  GPU, and a half-finished GPU comparison is worth less than none.

## Credits

The PyTorch reference, the legacy export format, the tokenizer format, the C
engine, and the expected token id vectors all come from
[karpathy/llama2.c](https://github.com/karpathy/llama2.c) (MIT). The files under
`reference/llama2c/` are vendored **byte-for-byte unmodified**; full 64-hex
sha256 digests are recorded in `reference/llama2c/PROVENANCE.md` and checked in
CI by `reference/check_provenance.py`.

MIT licensed. See [LICENSE](LICENSE).
