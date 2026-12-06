#!/usr/bin/env python3
"""Full-trace Q8_0 comparison against a stdlib-only integer group oracle.

The oracle reads llama2.c v2 bytes directly. Its transformer evaluates a whole
sequence layer by layer, with explicit causal prefixes and no mutable KV cache.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import math
import random
import struct
import subprocess
import tempfile
from operator import mul
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HEADER = struct.Struct("<Ii7iBi")
HEADER_BYTES = 256
V2_MAGIC = 0x616B3432
F32 = struct.Struct("=f")
STRICT_ABS_TOL = 1e-5
STRICT_REL_TOL = 1e-5
MIN_ROUNDING_DISTANCE = 5e-5
MIN_TOP1_MARGIN = 0.05
REAL_ABS_TOL = 0.25
REAL_REL_TOL = 0.025
REAL_MAX_TOKENS = 32


def f32(value: float) -> float:
    return F32.unpack(F32.pack(value))[0]


@dataclasses.dataclass(frozen=True)
class Shape:
    dim: int
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    vocab: int
    context: int
    tied: bool
    group: int

    @property
    def head_size(self) -> int:
        return self.dim // self.heads


@dataclasses.dataclass
class ActivationQuantizer:
    group: int
    rounding_distance: float = 0.5

    def __call__(self, row: list[float]) -> list[tuple[list[int], float]]:
        groups = []
        for start in range(0, len(row), self.group):
            block = row[start:start + self.group]
            scale = f32(max(map(abs, block)) / 127)
            if scale == 0:
                groups.append(([0] * len(block), 0.0))
                continue
            values = []
            for value in block:
                scaled = f32(value / scale)
                magnitude = abs(scaled)
                self.rounding_distance = min(self.rounding_distance, abs(magnitude % 1 - 0.5))
                rounded = min(127, math.floor(magnitude + 0.5))
                values.append(-rounded if scaled < 0 else rounded)
            groups.append((values, scale))
        return groups


@dataclasses.dataclass(frozen=True)
class Matrix:
    quants: memoryview
    scales: tuple[float, ...]
    width: int
    group: int

    def embedding(self, token: int) -> list[float]:
        first = token * self.width
        return [
            f32(self.quants[i] * self.scales[i // self.group])
            for i in range(first, first + self.width)
        ]

    def project(self, activation: list[tuple[list[int], float]]) -> list[float]:
        output = []
        for first in range(0, len(self.quants), self.width):
            first_scale = first // self.group
            total = 0.0
            for g, (values, x_scale) in enumerate(activation):
                start = first + g * self.group
                weights = self.quants[start:start + self.group]
                # Python integers have no fixed-width overflow. Scale the wide
                # sum in FP32: first weight scale, then activation scale.
                integer_dot = sum(map(mul, weights, values))
                w_scale = self.scales[first_scale + g]
                term = f32(f32(f32(integer_dot) * w_scale) * x_scale)
                total = f32(total + term)
            output.append(total)
        return output


@dataclasses.dataclass(frozen=True)
class Layer:
    att_norm: tuple[float, ...]
    ffn_norm: tuple[float, ...]
    query: Matrix
    key: Matrix
    value: Matrix
    att_out: Matrix
    gate: Matrix
    down: Matrix
    up: Matrix


@dataclasses.dataclass(frozen=True)
class Weights:
    shape: Shape
    embedding: Matrix
    layers: tuple[Layer, ...]
    final_norm: tuple[float, ...]
    classifier: Matrix


def read_v2(path: Path) -> Weights:
    """Read a v2 export, including its serialized group scales and classifier."""
    with path.open("rb") as src:
        size = src.seek(0, 2)
        src.seek(0)

        def read(count: int) -> bytes:
            if count > size - src.tell():
                raise ValueError(f"{path}: truncated v2 checkpoint at byte {src.tell()}")
            return src.read(count)

        magic, version, *dimensions, tied, group = HEADER.unpack_from(read(HEADER_BYTES))
        if magic != V2_MAGIC or version != 2 or tied not in (0, 1):
            raise ValueError(f"{path}: invalid Q8_0 v2 header")
        shape = Shape(*dimensions, bool(tied), group)
        d = shape.dim
        h = shape.hidden
        if (
            min(dimensions) <= 0 or not 1 <= group <= 65536
            or d % group or h % group or d % shape.heads
            or shape.heads % shape.kv_heads or shape.head_size % 2
        ):
            raise ValueError(f"{path}: invalid Q8_0 v2 dimensions or group size")

        def floats(count: int) -> tuple[float, ...]:
            return struct.unpack(f"<{count}f", read(4 * count))

        def matrix(rows: int, columns: int) -> Matrix:
            count = rows * columns
            quants = memoryview(read(count)).cast("b")
            return Matrix(quants, floats(count // group), columns, group)

        att_norm = [floats(d) for _ in range(shape.layers)]
        ffn_norm = [floats(d) for _ in range(shape.layers)]
        final_norm = floats(d)
        embedding = matrix(shape.vocab, d)

        # v2 is tensor-family-major, then layer-major. Each individual
        # matrix stores all signed bytes before its float scales.
        kv = shape.kv_heads * shape.head_size
        projections = [
            [matrix(rows, columns) for _ in range(shape.layers)]
            for rows, columns in ((d, d), (kv, d), (kv, d), (d, d), (h, d), (d, h), (h, d))
        ]
        layers = tuple(Layer(*params) for params in zip(att_norm, ffn_norm, *projections))
        classifier = embedding if shape.tied else matrix(shape.vocab, d)
        if src.tell() != size:
            raise ValueError(f"{path}: trailing bytes in v2 checkpoint")
        return Weights(shape, embedding, layers, final_norm, classifier)


def rmsnorm(row: list[float], weight: tuple[float, ...]) -> list[float]:
    rms = math.sqrt(math.fsum(x * x for x in row) / len(row) + 1e-5)
    return [f32(x * w / rms) for x, w in zip(row, weight)]


def split_heads(row: list[float], size: int) -> list[list[float]]:
    return [row[i:i + size] for i in range(0, len(row), size)]


def rotate(heads: list[list[float]], angles: list[tuple[float, float]]) -> list[list[float]]:
    rotated = []
    for head in heads:
        pairs = zip(head[::2], head[1::2], angles)
        rotated.append([
            component
            for a, b, (cos, sin) in pairs
            for component in (f32(a * cos - b * sin), f32(a * sin + b * cos))
        ])
    return rotated


def attention(
    query: list[float], keys: tuple[list[float], ...], values: tuple[list[float], ...], end: int,
) -> list[float]:
    scale = math.sqrt(len(query))
    scores = [
        math.fsum(map(mul, query, key)) / scale
        for key in keys[:end]
    ]
    peak = max(scores)
    masses = [math.exp(score - peak) for score in scores]
    total = math.fsum(masses)
    return [
        f32(math.fsum(map(mul, masses, channel)) / total)
        for channel in zip(*values[:end])
    ]


def causal_logits(weights: Weights, tokens: list[int]) -> tuple[list[list[float]], float]:
    """Compute all positions, returning logits and the closest activation tie."""
    shape = weights.shape
    if not 0 < len(tokens) <= shape.context or any(not 0 <= t < shape.vocab for t in tokens):
        raise ValueError("token trace must be nonempty and fit the v2 context and vocabulary")
    size = shape.head_size
    radians = [10000 ** (-2 * i / size) for i in range(size // 2)]
    angles = [[(math.cos(p * w), math.sin(p * w)) for w in radians] for p in range(len(tokens))]
    repeats = shape.heads // shape.kv_heads
    quantize = ActivationQuantizer(shape.group)
    stream = [weights.embedding.embedding(t) for t in tokens]

    for layer in weights.layers:
        normalized = [quantize(rmsnorm(row, layer.att_norm)) for row in stream]
        queries = [
            rotate(split_heads(layer.query.project(x), size), angle)
            for x, angle in zip(normalized, angles)
        ]
        keys = [
            rotate(split_heads(layer.key.project(x), size), angle)
            for x, angle in zip(normalized, angles)
        ]
        values = [split_heads(layer.value.project(x), size) for x in normalized]
        # Transpose time and head, then expand each KV head for its query heads.
        shared_keys = [head for head in zip(*keys) for _ in range(repeats)]
        shared_values = [head for head in zip(*values) for _ in range(repeats)]
        for pos, query in enumerate(queries):
            attended = [
                x
                for q, k, v in zip(query, shared_keys, shared_values)
                for x in attention(q, k, v, pos + 1)
            ]
            stream[pos] = [
                f32(x + y) for x, y in zip(stream[pos], layer.att_out.project(quantize(attended)))
            ]

        for pos, row in enumerate(stream):
            x = quantize(rmsnorm(row, layer.ffn_norm))
            gate = layer.gate.project(x)
            up = layer.up.project(x)
            hidden = [f32(_silu(a) * b) for a, b in zip(gate, up)]
            update = layer.down.project(quantize(hidden))
            stream[pos] = [f32(residual + delta) for residual, delta in zip(row, update)]

    logits = [weights.classifier.project(quantize(rmsnorm(row, weights.final_norm))) for row in stream]
    return logits, quantize.rounding_distance

def _silu(a):
    if a >= 0.0:
        return a / (1.0 + math.exp(-a))
    e = math.exp(a)
    return a * e / (1.0 + e)   # same value, no overflow for very negative

def dump_engine_logits(binary: Path, checkpoint: Path, tokens: list[int], dump: Path, vocab: int) -> None:
    args = [
        str(binary), str(checkpoint), "--tokens", ",".join(map(str, tokens)),
        "--dump-logits", str(dump),
    ]
    proc = subprocess.run(args, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(
            f"engine exited {proc.returncode}\n"
            f"  command: {' '.join(args)}\n"
            f"  stderr: {proc.stderr.strip()}"
        )
    expected = len(tokens) * vocab * 4
    size = dump.stat().st_size
    if size != expected:
        raise RuntimeError(f"engine logit dump has {size} bytes, expected {expected}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclasses.dataclass(frozen=True)
class LogitError:
    index: int
    ref: float
    got: float
    error: float
    allowed: float

    @property
    def ratio(self) -> float:
        return self.error / self.allowed

    def describe(self) -> str:
        return (
            f"logit {self.index} ref={self.ref:.7g} got={self.got:.7g} "
            f"err={self.error:.3e} allowed={self.allowed:.3e}"
        )


@dataclasses.dataclass(frozen=True)
class RowResult:
    pos: int
    max_error: LogitError
    worst: LogitError
    first_failure: LogitError | None
    ref_top1: int
    got_top1: int
    ref_margin: float
    got_margin: float


def top1(row: list[float] | tuple[float, ...]) -> tuple[int, float]:
    # Stable order for ties, matching argmax's lowest-index choice.
    best, runner_up = sorted(range(len(row)), key=row.__getitem__, reverse=True)[:2]
    return best, row[best] - row[runner_up]


def compare_trace(
    ref: list[list[float]], got: list[tuple[float, ...]], abs_tol: float, rel_tol: float,
) -> list[RowResult]:
    if not ref or len(ref) != len(got) or len(ref[0]) < 2:
        raise ValueError("logit traces must have matching nonempty shapes and at least two logits")
    rows = []
    for pos, (expected, actual) in enumerate(zip(ref, got)):
        if len(expected) != len(ref[0]) or len(expected) != len(actual):
            raise ValueError(f"position {pos}: logit row shape mismatch")
        max_error = worst = first_failure = None
        for i, (a, b) in enumerate(zip(expected, actual)):
            if not math.isfinite(a) or not math.isfinite(b):
                raise ValueError(f"position {pos}, logit {i}: non-finite value ref={a} got={b}")
            error = LogitError(i, a, b, abs(b - a), abs_tol + rel_tol * abs(a))
            if max_error is None or error.error > max_error.error:
                max_error = error
            if worst is None or error.ratio > worst.ratio:
                worst = error
            if first_failure is None and error.ratio > 1:
                first_failure = error
        assert max_error is not None and worst is not None
        ref_id, ref_margin = top1(expected)
        got_id, got_margin = top1(actual)
        rows.append(RowResult(pos, max_error, worst, first_failure, ref_id, got_id, ref_margin, got_margin))
    return rows


def report_trace(rows: list[RowResult], tokens: list[int], *, require_top1: bool) -> bool:
    print("  pos  token     max|err|   logit    err/tol   ref id   got id   ref margin   got margin")
    for row, token in zip(rows, tokens):
        print(
            f"  {row.pos:>3} {token:>6}  {row.max_error.error:>11.3e} {row.max_error.index:>7}"
            f"  {row.worst.ratio:>9.3f}  {row.ref_top1:>7}  {row.got_top1:>7}"
            f"  {row.ref_margin:>11.3e}  {row.got_margin:>11.3e}"
        )

    worst_error = max(rows, key=lambda row: row.max_error.error)
    worst_ratio = max(rows, key=lambda row: row.worst.ratio)
    print(f"  worst absolute error at position {worst_error.pos}, {worst_error.max_error.describe()}")
    print(f"  worst tolerance ratio at position {worst_ratio.pos}, {worst_ratio.worst.describe()}")
    first_failure = None
    for row in rows:
        if row.first_failure is not None:
            first_failure = row.first_failure
            print(f"  first elementwise failure at position {row.pos}, {first_failure.describe()}")
            break

    mismatches = [row for row in rows if row.ref_top1 != row.got_top1]
    print(f"  top-1 agreement {len(rows) - len(mismatches)}/{len(rows)}")
    if mismatches:
        first = mismatches[0]
        print(
            f"  first top-1 mismatch at position {first.pos}, "
            f"ref logit {first.ref_top1}, got logit {first.got_top1}"
        )
    return first_failure is None and (not require_top1 or not mismatches)


def compare_checkpoint(binary: Path, v2: Path, tokens: list[int], dump: Path, *, synthetic: bool) -> bool:
    weights = read_v2(v2)
    abs_tol, rel_tol = (STRICT_ABS_TOL, STRICT_REL_TOL) if synthetic else (REAL_ABS_TOL, REAL_REL_TOL)
    print(
        f"  serialized Q8_0 v2 sha256={sha256(v2)} group_size={weights.shape.group} "
        f"tied={weights.shape.tied} tokens={','.join(map(str, tokens))}"
    )
    print(f"  elementwise tolerance = {abs_tol:g} + {rel_tol:g} * |ref|", flush=True)
    expected, rounding_distance = causal_logits(weights, tokens)
    dump_engine_logits(binary, v2, tokens, dump, weights.shape.vocab)
    row = struct.Struct(f"<{weights.shape.vocab}f")
    actual = list(row.iter_unpack(dump.read_bytes()))
    results = compare_trace(expected, actual, abs_tol, rel_tol)
    ok = report_trace(results, tokens, require_top1=synthetic)
    if synthetic:
        lowest = min(results, key=lambda r: r.ref_margin)
        print(
            f"  minimum activation distance from a rounding tie {rounding_distance:.3e} "
            f"(required {MIN_ROUNDING_DISTANCE:g})"
        )
        print(
            f"  minimum reference top-1 margin {lowest.ref_margin:.3e} "
            f"at position {lowest.pos}, logit {lowest.ref_top1} (required {MIN_TOP1_MARGIN:g})"
        )
        ok &= rounding_distance >= MIN_ROUNDING_DISTANCE and lowest.ref_margin >= MIN_TOP1_MARGIN
    return ok


@dataclasses.dataclass(frozen=True)
class Fixture:
    name: str
    shape: Shape
    seed: int


FIXTURES = (
    Fixture("tied-gqa", Shape(32, 64, 2, 4, 2, 17, 16, True, 8), 1235),
    Fixture("untied-gqa", Shape(48, 96, 3, 4, 2, 19, 19, False, 12), 1293),
)


def write_fixture(path: Path, fixture: Fixture) -> list[int]:
    """Write controlled, non-flat signed weights with per-layer scale bands."""
    s = fixture.shape
    rng = random.Random(fixture.seed)
    d, h = s.dim, s.hidden
    kv = s.kv_heads * s.head_size
    header = HEADER.pack(V2_MAGIC, 2, d, h, s.layers, s.heads, s.kv_heads,
                         s.vocab, s.context, s.tied, s.group)
    with path.open("wb") as out:
        out.write(header.ljust(HEADER_BYTES, b"\0"))
        for _ in range(2 * s.layers + 1):
            out.write(struct.pack(f"<{d}f", *(0.7 + 0.6 * rng.random() for _ in range(d))))

        def tensor(rows: int, columns: int, layer: int = 0) -> None:
            count = rows * columns
            out.write(bytes(rng.randint(-127, 127) & 0xff for _ in range(count)))
            base = (0.8 + 0.4 * layer) / (96 * math.sqrt(columns))
            scales = [base * (0.85 + 0.3 * rng.random()) for _ in range(count // s.group)]
            out.write(struct.pack(f"<{len(scales)}f", *scales))

        tensor(s.vocab, d)
        for n, width in ((d, d), (kv, d), (kv, d), (d, d), (h, d), (d, h), (h, d)):
            for layer in range(s.layers):
                tensor(n, width, layer)
        if not s.tied:
            tensor(s.vocab, d)
    return [1] + [rng.randrange(s.vocab) for _ in range(s.context - 1)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--binary", type=Path, default=REPO / "target/release/proofinfer")
    args = parser.parse_args()
    binary = args.binary.resolve()
    if not binary.is_file():
        parser.error(f"{binary} is missing. Run cargo build --release --locked first.")
    passed = 0
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for fixture in FIXTURES:
            print(f"synthetic CPU conformance {fixture.name} seed={fixture.seed}", flush=True)
            checkpoint = work / f"{fixture.name}.bin"
            tokens = write_fixture(checkpoint, fixture)
            ok = compare_checkpoint(binary, checkpoint, tokens, work / "logits.f32", synthetic=True)
            print(f"  {fixture.name} {'PASS' if ok else 'FAIL'}\n")
            passed += ok
    print(f"Q8_0 full-trace synthetic conformance: {passed}/{len(FIXTURES)} passed")
    return 0 if passed == len(FIXTURES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
