# Proposed features for proofinfer

Ranked by what a systems or infrastructure reviewer could reproduce on
vivobook. The review covered 33 local commits through `4c2df09`. The seeded
streaming CLI landed in `b5f1d6d`. The latest commit added Q8_0 v2 and a persistent
matmul pool, building on the checked loaders, differential tests, and Verus
indexing model. Each proposal builds on those interfaces within the std-only
crate and its Rust 1.70 minimum. [Design](docs/design.md) · [Testing](docs/testing.md)

All three can use generated checkpoints. Common verification runs are
`cargo test --offline --locked -j 2` and
`cargo test --offline --locked --release -j 2`, run sequentially. Keep generated
fixtures, benchmark output, and sockets under the repo's ignored `target/`
directory. Size estimates include handwritten code, tests, scripts, and docs.

## 1. Bounded local inference service

Add a foreground `--serve <socket>` mode that loads one FP32 or Q8_0 checkpoint
and streams token IDs to concurrent clients over a Unix domain socket. Today a
CLI invocation loads its own checkpoint and runs a single sequence, even when
multiple workers share the matmul. This ranks first because it turns the
engine into a service whose scheduling, request isolation, and overload
behavior a reviewer can exercise with two clients. [CLI](src/main.rs) · [Worker pool](src/pool.rs)

### Design sketch

- Use a versioned, length-prefixed protocol in an owner-only socket directory.
  Accept token IDs or a capped UTF-8 prompt using the existing tokenizer and a
  matching vocabulary. Validate token IDs, sampling options, and the combined
  prompt and generation length before assigning a state. Return token frames
  and a terminal status. Cap frame bytes, connections, queue depth, and active
  requests.
- Let one scheduler own a `with_fp32_pool` or `with_q80_pool` scope for the life
  of the service. Round-robin runnable requests one forward step at a time
  during both prompt processing and decoding. Each request owns a state slot,
  monotonically increasing position, and RNG. Extract the generation loop into
  a resumable driver shared with the CLI streaming wrappers. Reuse the sampler
  and BOS stopping rule so interleaving preserves each request's token sequence.
- Charge `8 * n_layers * seq_len * kv_dim` bytes per state for the two FP32 KV
  caches, plus scratch, logits, sampling buffers, and Q8_0 activation scratch.
  Use checked sizing to set the slot cap before allocating. Pre-size the
  sampler buffers and use an in-place sort with its existing probability and
  token-ID ordering. Use nonblocking sends to bounded output queues. If one
  fills, retain one pending frame and pause its request until space returns
  or its write deadline expires. Reclaim slots after completion, cancellation,
  or expiry at a forward-step boundary. Report queue and active counts,
  rejections, cancellations, and time to first token.

### Files touched

- `src/main.rs`, `src/lib.rs`, new `src/serve.rs` and `src/session.rs` for mode
  dispatch, framing, scheduling, and resumable per-request generation.
- `src/model.rs`, `src/quant.rs`, `src/pool.rs` for checked state sizing,
  sampler reuse, and a single pool lifetime across requests.
- `reference/mutation_check_tests.py`, `verus/check_citations.py`, and
  `verus/README.md` for any affected source anchors. Regenerate `site/proof.html`
  if the proof docs change.
- New `tests/serve.rs` and `reference/bench_serve.py` for socket tests and a load
  driver. `README.md`, `docs/design.md`, and generated `site/design.html` for the
  protocol, limits, and demo.

### How to test

1. Reuse the FP32 and Q8_0 fixture patterns in `tests/engine.rs` and
   `tests/quant.rs`. Interleave short and long prompts, and compare every
   generated ID and terminal outcome with isolated runs using the same seeds.
   Include a BOS-ending fixture and one that emits enough tokens to exercise
   round-robin scheduling. Verify progress in scheduler steps.
2. Start the test binary on a private socket and exercise split frames,
   oversize requests, a full admission queue, a stalled reader, a disconnect,
   and a deadline. Assert that another client completes and the released slot
   accepts new work. Use a test clock for deadline logic and a timeout for the
   subprocess test.
3. Drive 1, 2, and 4 clients with fixed prompts and a two-thread engine cap.
   Report p50/p95 time to first token, aggregate emitted tokens/s, and the
   rejection count under overload. A useful demo is a short request completing
   while a long one is still running and a stalled client is reclaimed.

### Size and risks

**1,000–1,500 lines, roughly 8–12 focused days.** Cost per step grows with the
context, so round-robin guarantees turns and a long step can still delay every
client. The main correctness risks are reusing stale state and losing an
admission slot on cancellation. Drive all terminal paths through one cleanup
path and test reuse against a fresh state. Keep socket writes outside the
inference scheduler.

## 2. Memory-budgeted checkpoint loading

Add a header-first, bounded-buffer loader for both existing formats, plus
`--inspect` to report model shape and memory requirements and `--max-load-bytes`
to refuse a load before allocating tensor storage. `Checkpoint::load` and both
format-specific `load` methods currently read the entire file into memory before
materializing weights. With a 32,000-token vocabulary and dimension 288, the
eager FP32 embedding in a Q8_0 model alone costs 35.2 MiB. This ranks second
because peak load RSS and admission decisions give a concrete infrastructure
demo on a 5.7 GiB host. [FP32 loader](src/model.rs) · [Q8_0 loader](src/quant.rs) · [Model dimensions](docs/performance.md)

### Design sketch

- Build a checked tensor layout from the header using `Config::validate` and
  `checked_tensor_len`. Account for every file span, including the two discarded
  legacy RoPE tables and v2's per-layer quantized bytes followed by scales.
  Include the optional classifier and the eager Q8_0 embedding in the owned-weight
  byte count. Use the same layout for the slice and file entry points and
  preserve the tensor-specific truncation and overflow diagnostics.
- Preflight the expected length against metadata on the open regular file.
  `--inspect` reports the structural checks, expected file length, owned
  tensor payload, and staging-buffer size. Enforce the load budget against
  the latter two before reserving tensors. Preserve tied-classifier sharing
  in the byte accounting.
- Stream little-endian data through one reusable buffer of about 64 KiB into
  fallibly reserved typed vectors. Consume skipped file spans through that
  buffer. Exact reads and a final EOF probe catch truncation and trailing
  data if the file length changes after preflight. Pass the resulting
  `Weights` or `QuantizedWeights` to the normal forward path.

### Files touched

- New `src/checkpoint.rs`, plus `src/lib.rs`, `src/model.rs`, `src/quant.rs`,
  and `src/main.rs` for layout preflight, I/O, and CLI reporting.
- `tests/loader.rs`, `tests/quant.rs`, and `reference/mutation_check_tests.py`
  for the loader checks, including retargeting any changed parser anchors.
- New `reference/bench_load.py`, plus `README.md`, `docs/design.md`,
  `docs/performance.md`, `site/design.html`, and `site/performance.html`.

### How to test

1. Load tied and untied fixtures for both formats through the slice parser and
   all applicable file entry points. Compare tensor bits and a fixed
   `--tokens --dump-logits` trace. Cover distinct v2 scale blocks across layers
   and a legacy fixture with RoPE bytes preceding an untied classifier.
2. Check the exact budget boundary, aggregate-size overflow, partial reads,
   unexpected EOF after preflight, and appended bytes. Use a counting reader
   to assert that a budget rejection reads only the header. Use a sparse
   fixture that fits the format and exceeds the budget in a subprocess with
   a low address-space limit. Assert the budget error and a normal nonzero exit.
3. Run the current and streaming loaders in fresh subprocesses on the same
   generated 64–128 MiB fixture and short token trace. Report startup time and
   peak RSS from Linux `wait4`, alongside the predicted tensor and staging
   bytes. Compare outputs and confirm that a budget below the computed
   payload fails before loading.

### Size and risks

**650–950 lines, roughly 5–8 focused days.** Checkpoint ordering and aggregate
arithmetic are the main regression risks. Use both layouts in the same boundary
tests and preserve the existing negative cases. The budget covers requested
payload bytes. RSS also includes allocator overhead and runtime memory. Load
from a stable checkpoint file. A concurrent in-place edit can preserve the
byte length and escape the structural checks.

## 3. Bit-exact AVX2 backend for Q8_0

Add a runtime-selected AVX2 backend for the signed integer dot in `dot_q80`,
selectable with `--q80-kernel` in the CLI. The current Q8_0 path
already uses eight accumulators and calls the same dot from both direct and
pooled execution. The published performance table measures FP32 on an Apple M3.
This ranks third because a measured speedup would show CPU performance work
and numeric discipline, while the size of the gain depends on the workload.
[Q8_0 kernels](src/ops.rs#L382) · [Pooled rows](src/pool.rs#L341) · [Performance](docs/performance.md)

### Design sketch

- Select `auto`, `portable`, or `avx2` once per execution context and pass the
  choice to the Q8_0 worker pool as well as the direct path. Gate AVX2 on
  x86-64 and runtime feature detection. An explicit unsupported backend
  request gets a diagnostic. The default binary can run on baseline CPUs.
- Put intrinsics behind a small private `std::arch` boundary. Load complete
  16-byte chunks from the two slices, sign-extend to i16, and use pairwise
  multiply-add into i32 lanes. Use the portable tail for the remaining bytes.
  The maximal group sum magnitude is `65,536 * 16,384`, so i32 can hold every
  partial sum, including input byte `-128`.
- Share row/group slicing and the original ordered FP32 scale multiplications
  and group reduction. Document the CPU and slice preconditions at the unsafe
  boundary. The existing Verus model covers row and group indexing, and
  exactness tests cover the backend arithmetic. [Proof scope](verus/README.md)

### Files touched

- `src/ops.rs`, new `src/ops/avx2.rs`, `src/quant.rs`, `src/pool.rs`, and
  `src/main.rs` for the kernel, dispatch, and selection flag.
- `tests/quant.rs`, new `benches/q80.rs`, and a dependency-free `[[bench]]`
  entry in `Cargo.toml` for parity and measurement. Update the source citations
  in `verus/check_citations.py` and the proof docs if a cited slice moves.
- `docs/performance.md` and generated `site/performance.html` for reproducible
  Linux results. Refresh `site/proof.html` if the proof docs change.

### How to test

1. Check the integer dot against an independent i64 sum across misaligned
   slices, `-128`/`127`, all tail lengths around the vector width, and the
   maximum group size. Test unsupported selection through an injected CPU
   capability and force both real backends on vivobook.
2. Compare dumped logit bytes on tied and untied Q8_0 fixtures, and sampled
   token IDs for fixed seeds. Exercise one thread and a two-thread pool with
   a projection above the dispatch threshold. Run the proof citation check
   and its self-test with `python3 verus/check_citations.py` and
   `python3 verus/check_citations.py --self-test`.
3. Run `cargo bench --offline --locked -j 2 --bench q80` for paired, alternating
   portable/AVX2 trials in the same release build. Measure the dot and
   in-memory decoding of a fixed token trace on synthetic Q8_0 fixtures.
   Record warmup, CPU, compiler, group size, thread count, median, and spread.
   Inspect the AVX2 symbol using `objdump` to verify the intended instructions.

### Size and risks

**450–750 lines, roughly 4–7 focused days.** Signed arithmetic, short loads,
and CPU feature dispatch are the critical correctness risks. The current
portable code may already vectorize, and memory bandwidth or activation
quantization can dominate full-model throughput. Use the end-to-end benchmark
to decide where `auto` should pick AVX2.

## Tools on vivobook

| Feature | Tool or platform capability | Local status |
|---|---|---|
| All three | Rust compiler and Cargo, C linker driver and linker | Installed. `rustc` and `cargo` 1.100.1, `cc` (GCC 16.2.1), and GNU `ld` are available. |
| All three | Python 3 stdlib for test drivers, fixtures, and doc and proof-citation checks | Installed. Python 3.14.10. |
| All three | Existing formatting, lint, and static site checks | `rustfmt` 1.11.0, Clippy 0.1.100, and Node 26.13.1 are installed. |
| 1 | Unix domain sockets through Rust `std::os::unix::net` and Python `socket.AF_UNIX` | Available on this x86-64 Linux host. |
| 2 | Linux process peak-RSS reporting through Python `os.wait4` | Available. `resource.RLIMIT_AS` is also available for a child-only memory-limit test. |
| 3 | `std::arch` on x86-64, AVX2 CPU support, and `objdump` | Available. The Ryzen 5 3500U advertises AVX2 and GNU `objdump` 2.47 is installed. Optional `taskset` is installed. `perf` is absent from `PATH`. |

The proposed local gates use the installed stable toolchain. Rust 1.70 and the
Verus-pinned toolchain are absent from the installed rustup toolchains. Verus
is absent from `PATH`, and Python could not locate PyTorch or NumPy. The repo's
existing MSRV, formal proof, and PyTorch differential CI jobs provide those
checks. [CI configuration](.github/workflows/ci.yml)
