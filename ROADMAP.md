# proofinfer long-term roadmap

| No. | Title | Size | Value |
| --- | --- | --- | --- |
| 1 | Bind worker dispatch to one model and one submitter | L | Very high · prevent mixed-model logits and hangs |
| 2 | Enforce contiguous KV-cache positions | M | Very high · prevent silent causal errors |
| 3 | Verify Q8_0 logits across the full causal trace | L | Very high · catch errors after the first token |
| 4 | Report numerical faults at the model boundary and during forward | L | High · prevent corrupted values from becoming tokens or dumps |
| 5 | Require targeted failures in FP32, Q8_0, and pooled mutation checks | M | High · make CI demonstrate what each check detects |
| 6 | Verify the cache index helpers used by the runtime | L | High · bring the proof closer to the running code |
| 7 | Exercise parser boundaries with a reproducible corpus | M | High · reach late records and tensor spans reliably |
| 8 | Allocate KV state for the requested token span | M | High · run short jobs on long-context models with less RAM |
| 9 | Pin the inputs to CPU reference and proof CI | M | Medium-high · make cache hits and clean runs comparable |
| 10 | Scale exact BPE merges to long prompts | M | Medium-high · reduce tokenization work as input grows |
| 11 | Document and test the CLI with offline fixtures | M | Medium · make format and output contracts reproducible |
| 12 | Measure inference stages on Linux x86-64 | M | Medium · make CPU scaling and regressions measurable |

The ranking favors silent correctness failures, then the evidence behind the
project's claims, then capacity, usability, and measurement. It reflects the
33 local commits through `4c2df09`. Source links point to that revision. M is
roughly 4–6 focused days and L is 7–10, including tests and documentation.

The drafts build on the existing CPU engine, Rust 1.70.0, and a std-only crate.
Use small generated fixtures for local work and run builds one at a time with
`-j 2`. Run PyTorch and Verus acceptance checks in the existing free
Linux x86-64 GitHub Actions jobs.

## 1. Bind worker dispatch to one model and one submitter

### Problem

FP32 and Q8_0 both expose a `WorkerPool<MatrixTarget>`. Workers capture the
weights supplied at pool creation, while each pooled forward call takes
another weights reference for its own work. A mismatched pair can therefore
use one model for the local rows and another for the worker rows. Submission
takes `&self` and uses a single job slot, generation counter, and completion
counter, so two callers can overwrite each other's job. The dispatch owner
spins until all workers report completion, and the shutdown guard is created
after the spawn loop. [src/pool.rs:31](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/pool.rs#L31) · [src/pool.rs:72](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/pool.rs#L72) · [src/pool.rs:153](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/pool.rs#L153) ·
[src/pool.rs:238](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/pool.rs#L238) · [src/pool.rs:363](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/pool.rs#L363) · [src/pool.rs:673](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/pool.rs#L673)

### Why it matters

Small projections run inline, so a caller can see correct results on tiny
models and get mixed logits or a hang when a larger model crosses the
dispatch threshold. Failure to start a later worker can also leave previously
started workers waiting during scope teardown in an unwind build.

### Proposed approach

Give each scoped executor a format-specific handle that borrows the one
weights object used for all rows. Require exclusive dispatch through that
handle and keep the generic job slot internal. Retain scoped std threads and
row partitioning. Make thread creation fallible and ensure every worker
completion or failure wakes the owner. Install teardown before the first
worker starts.

### Milestones

1. Replace the independent model and pool arguments with a bound executor in
   the pooled library entry points and both CLI modes.
2. Add partial-start cleanup and a completion path that can return a worker
   error. Exercise worker wakeup, idle shutdown, and caller unwind.
3. Document ownership, dispatch boundaries, and which failures are reported in
   both build profiles.

**Rough size** · L, 7–10 days.

**Dependencies** · None.

### Done when

Compile-fail tests enforce exclusive submission and format-specific handles.
An API test with differently valued models of the same shape confirms that
every row comes from the bound model. One timeout-bounded test starts a
background worker and injects failure on the next spawn. Another injects a
worker failure in an unwind build. Each returns the expected error and
confirms that the started workers joined. FP32 and Q8_0 fixtures above the
dispatch threshold give bit-identical logits with one and two participating
threads.

## 2. Enforce contiguous KV-cache positions

### Problem

The four forward paths check position bounds and configuration compatibility.
They leave prefix completeness to the caller, while attention reads every
row through the supplied position. The FP32 boundary test even accepts
forwarding at the last position on a fresh state. A missing prefix is read as
zeros on a fresh state or can be read from an earlier sequence on a reused
one. [src/model.rs:668](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/model.rs#L668) · [src/model.rs:701](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/model.rs#L701) · [src/quant.rs:514](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/quant.rs#L514) ·
[src/pool.rs:369](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/pool.rs#L369) · [src/pool.rs:489](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/pool.rs#L489) · [src/ops.rs:618](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/ops.rs#L618) · [tests/engine.rs:121](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/tests/engine.rs#L121)

### Why it matters

Every accessed address can be in bounds while the model attends to the wrong
tokens. Library callers can skip, repeat, or rewind a position and receive
plausible logits, with the bad prefix affecting later decoding.

### Proposed approach

Track the next valid position in shared state and have every forward path
check it before writing KV rows. Advance it once a step succeeds. Make
`reset` start a fresh sequence, and define when an incomplete step can be
retried at the same position. Document how the streaming wrappers start a new
sequence on a reused state and which token positions are committed when a
callback stops.

### Milestones

1. Specify transitions for new, advancing, full, reset, and failed states.
   Give skipped and repeated positions a structured error.
2. Wire the same transition into FP32, Q8_0, and the pooled paths. Validate
   sequence input before restarting state in the generation wrappers.
3. Replace the last-position test with a real prefix and update the proof
   caveat and citation self-tests for the checked order contract.

**Rough size** · M, 4–6 days.

**Dependencies** · The direct paths can start independently. Integrate pooled
coverage with the executor interface from roadmap item 1.

### Done when

All four paths reject a gap and a repeated or rewound position before changing
the committed prefix. Tests cover the last legal position, a rejected token
followed by a successful retry, and a reset followed by a different prompt.
The new sequence reproduces fresh-state logits bit-for-bit. Generation tests
also pin the position after BOS, callback stop, and a token-budget stop.

## 3. Verify Q8_0 logits across the full causal trace

### Problem

The Q8_0 reference dequantizes both operands and runs floating-point linear
layers. The Rust engine sums signed integer products within each group and
then applies the two scales. The current acceptance check uses elementwise
error at position zero, cosine similarity at every position, and aggregate
top-1 agreement. A positive rescaling of later logit rows with ordinary
nonzero norms can preserve cosine and top-1 while changing probabilities.
The real-checkpoint branch also always exports legacy FP32. [reference/diff_test.py:143](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/reference/diff_test.py#L143) ·
[reference/diff_test.py:288](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/reference/diff_test.py#L288) · [reference/diff_test.py:321](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/reference/diff_test.py#L321) · [src/ops.rs:382](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/ops.rs#L382) ·
[reference/diff_test.py:535](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/reference/diff_test.py#L535) · [reference/diff_test.py:639](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/reference/diff_test.py#L639)

### Why it matters

A scale or group-indexing error can distort seeded sampling and still satisfy
a later-row direction check. Small rounding changes upstream of activation
quantization can also produce legitimate differences. The harness needs
evidence that distinguishes the two cases.

### Proposed approach

Add a small independent reference for integer group accumulation using the
actual serialized v2 weights and scales, wide integer sums, and an explicit
FP32 scale/reduction order. Drive it from an independent causal forward
reference. Use controlled fixtures with activation values separated from
quantization rounding boundaries for the tight elementwise gate. Keep the
existing batched PyTorch cases as a distribution check, and report the first
divergent position and logit for each gate.

### Milestones

1. Add tiny, multilayer tied and untied fixtures with distinct scales per
   layer and multiple groups per row. Include GQA and at least one supported
   group size outside the current power-of-two export cases.
2. Compare every position under a documented mixed tolerance and use a fixture
   with clear top-1 margins. Add a comparator self-test that perturbs only
   later rows.
3. Add a bounded real-checkpoint Q8_0 comparison to the existing CPU job and
   report the position-wise error and top-1 margins separately from the
   synthetic conformance results.

**Rough size** · L, 7–10 days.

**Dependencies** · None. Roadmap item 5 can use the strict fixture for its
Q8_0 arithmetic mutations.

### Done when

The generated fixtures pass a full-context elementwise check, including the
last position. A deliberate post-position-zero scale change fails that check
even when rank and cosine still agree. The real-weights CI command identifies
the Q8_0 path it exercised and emits a reproducible report with a checkpoint
identity, group size, seed or token trace, and worst positions.

## 4. Report numerical faults at the model boundary and during forward

### Problem

The checkpoint readers turn FP32 payloads and v2 scales into floats without
numeric validation. Q8_0 activation quantization can turn a NaN into an integer
zero after its max search ignores the NaN. Final-logit checks live in token
selection, so exact-token mode can write non-finite logits and prompt
positions that skip sampling can miss that check. RMSNorm also narrows its
mean square to FP32 before taking the root, which can overflow on finite
inputs. [src/model.rs:235](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/model.rs#L235) · [src/quant.rs:180](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/quant.rs#L180) · [src/quant.rs:225](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/quant.rs#L225) ·
[src/ops.rs:157](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/ops.rs#L157) · [src/ops.rs:326](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/ops.rs#L326) · [src/model.rs:929](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/model.rs#L929) · [src/main.rs:367](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/main.rs#L367)

### Why it matters

A structurally valid checkpoint can produce plausible output from invalid
intermediate values, especially when an integer cast loses the evidence.
A numerical error that enters KV can then influence multiple positions.

### Proposed approach

Define a numeric contract for consumed checkpoint floats, Q8_0 scales, and
forward results. Validate learned floats while decoding them and require
finite, nonnegative Q8_0 scales, including valid zero scales. Check activations
before lossy conversion and give failures a position and stage. Apply a shared
final-logit check at the forward boundary. For large finite inputs, use a
wider RMSNorm calculation when the usual mean-square representation overflows.
Fold checks into existing tensor passes where possible and measure the
overhead on healthy checkpoints.

### Milestones

1. Add load diagnostics naming the tensor and element or scale index. Specify
   how skipped legacy RoPE spans, signed zero, and zero groups are handled.
2. Add checked numerical boundaries to direct and pooled execution, including
   attention scores before normalization and Q8_0 activations before casting.
   Define recovery when a step has written some cache rows.
3. Add finite and non-finite fixtures and measure the added work on a short
   ordinary trace.

**Rough size** · L, 7–10 days.

**Dependencies** · Coordinate failed-step behavior with roadmap item 2.

### Done when

Both formats reject on-disk NaN and infinity in consumed floats with the
specified diagnostic, and v2 tests cover zero, negative, and non-finite scales.
Fixtures with finite weights that overflow during inference and fixtures with
large representable RMSNorm results exercise the runtime checks in direct and
pooled execution. Streaming and exact-token mode identify the failing
position. Healthy fixture logits match the pre-change bits across both thread
counts in debug and release.

## 5. Require targeted failures in FP32, Q8_0, and pooled mutation checks

### Problem

The testing inventory lists both differential modes beside the same 10-mutant
result, but the differential mutation driver invokes `diff_test.py` without
selecting Q8_0 or pooled execution. The Rust mutation driver targets
`ops.rs`, `model.rs`, and `tokenizer.rs` and counts any named failed test
after the mutant builds. The existing pooled model parity fixtures cross the
dispatch threshold at the classifier, while the smaller layer projections
stay inline. [docs/testing.md:148](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/docs/testing.md#L148) · [reference/mutation_check.py:218](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/reference/mutation_check.py#L218) ·
[reference/mutation_check.py:265](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/reference/mutation_check.py#L265) · [reference/mutation_check_tests.py:32](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/reference/mutation_check_tests.py#L32) ·
[reference/mutation_check_tests.py:297](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/reference/mutation_check_tests.py#L297) · [tests/quant.rs:251](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/tests/quant.rs#L251)

### Why it matters

The mutation score can stay green when a newer execution path lacks a test that
detects its own defects. A test failing for an incidental reason also gives
weak evidence about which invariant was exercised. The original Rust mutation
sweep caught both RoPE and BOS coverage gaps by checking that a specific defect
could make the suite fail. [Commit 7fc6d42](https://github.com/blackdragoon26/proofinfer/commit/7fc6d42ea74aa676776b34cb4247c3190191bd55)

### Proposed approach

Give each mutation an explicit test or differential case, execution mode, and
expected failure. Reuse the existing clean baseline and compile gates.
Have the differential harness emit a structured result with the failed cases
and require a completed comparison. For Rust, match the declared named tests.
Add targeted mutants for v2 scale layout, Q8_0 classifier or scale selection,
and pooled row partitioning. Use a fixture that demonstrably dispatches a
layer projection as well as a classifier.

### Milestones

1. Add mode and target selection to the mutation runners and make the
   differential subprocess and report contract testable with lightweight
   simulated failures.
2. Add a small targeted suite for the new paths. Reuse a build directory and
   bound the build and test times in the existing CI jobs.
3. Update the published mutation matrix with the named tests or configurations
   that catch each defect.

**Rough size** · M, 4–6 days.

**Dependencies** · A first pass can use current fixtures. The strict full-trace
Q8_0 mutation cases use roadmap item 3. Retarget pool mutations to item 1's API.

### Done when

Clean baselines pass in each selected mode. Every new mutant compiles and
fails its declared check. A crash, timeout, malformed report, and failure in
an unrelated test each cause the sweep to fail with their own classification.
Logs establish that the pooled test sent work to a background thread for both
a layer projection and the classifier.

## 6. Verify the cache index helpers used by the runtime

### Problem

The Verus development verifies the cache-slicing arithmetic in executable
functions with copied expressions. The citation check searches for token
sequences in named bodies. It cannot establish that the engine calls the
verified computation or passes the same inputs. Its cache-write registry
covers `State::forward`, while Q8_0 and both pooled forward paths have their
own offsets. [verus/README.md:158](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/verus/README.md#L158) · [verus/check_citations.py:213](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/verus/check_citations.py#L213) ·
[verus/check_citations.py:630](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/verus/check_citations.py#L630) · [verus/kv_cache_bounds.rs:830](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/verus/kv_cache_bounds.rs#L830) ·
[src/quant.rs:574](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/quant.rs#L574) · [src/pool.rs:416](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/pool.rs#L416) · [src/pool.rs:574](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/pool.rs#L574)

### Why it matters

The proof grew from KV indexing to include the checked allocation, layer
slicing, and Q8_0 group bounds. More runtime copies make it harder to tell
whether a green proof corresponds to today's cache layout.

### Proposed approach

Extract small, pure Rust helpers for layer and row ranges and use them across
the four forward paths. Feed the exact helper bodies from `src/` to Verus
through a small Python step that adds contracts and proof scaffolding. State
the exact ranges in the postconditions as well as their bounds. Use the
existing composition proof to connect those ranges to attention and keep the
citation check for assumptions and call sites outside the shared helpers.

### Milestones

1. Pilot the workflow on a pure layer range helper. Generate the annotated
   proof input from the current checkout and check that the executable body
   matches the one compiled by Cargo.
2. Move cache row and layer range calculations to the shared code and use the
   proved contracts in the cache-to-attention proof.
3. Update the citation self-tests, proof scope document, and generated proof
   page to identify the checked helpers and the remaining assumptions.

**Rough size** · L, 7–10 days.

**Dependencies** · The proof pilot is independent. Integrate cache call sites
after roadmap items 1 and 2 settle the executor and position contracts.

### Done when

The existing Linux proof job generates its proof input and Verus verifies it
under `--no-cheating`. Changing a shared helper to return a wrong but
in-bounds row fails its exact-range contract. Bypassing the helper in a
covered runtime path fails a wiring check. FP32 and Q8_0 direct and pooled
traces match the pre-change bits, and Cargo still builds the std-only crate
on Rust 1.70.0.

## 7. Exercise parser boundaries with a reproducible corpus

### Problem

The FP32 random-buffer test adds a plausible header to payloads of at most
4,095 bytes, while that header's first tensor needs 8,192 bytes. The Q8_0
random loop fixes magic and version and randomizes dimensions, leaving late
tensor coverage to chance. The vocabulary random loop measures entry into
record parsing, but gives no guarantee of reaching the last records or the
dummy-prefix check. Existing positive and truncation tests cover individual
examples. [tests/loader.rs:36](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/tests/loader.rs#L36) · [tests/loader.rs:454](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/tests/loader.rs#L454) · [tests/quant.rs:180](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/tests/quant.rs#L180) ·
[tests/quant.rs:235](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/tests/quant.rs#L235) · [tests/tokenizer.rs:338](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/tests/tokenizer.rs#L338)

### Why it matters

Bugs in per-layer Q8_0 scales, legacy RoPE skipping, and late tokenizer
records survive early header rejection. Byte-count checks also allow
same-length layout mistakes, so accepted fixtures need content assertions.

### Proposed approach

Build a deterministic corpus from small valid FP32, Q8_0 v2, and vocabulary
seeds with distinguishable payloads. Derive expected offsets in the fixtures.
Mutate individual fields and cut immediately before and after header, payload,
scale, and record boundaries. Keep a bounded set of accepted mutations and
run a minimal forward or tokenizer round trip to test the parse-to-use
handoff. Print the seed, offset, and operation for exact offline replay.

### Milestones

1. Produce tied and untied model seeds with auditable offsets, plus a
   vocabulary with valid fallback IDs and records of different lengths.
2. Add a table of boundary operations and expected outcomes. Assert the
   intended tensor or record was reached, even when the error is expected.
3. Add a short corpus to the normal Rust gate and a bounded longer sweep that
   runs on demand on the same CPU.

**Rough size** · M, 4–6 days.

**Dependencies** · None. Roadmap item 4 can add numeric payload cases once its
error policy is settled.

### Done when

Debug and release tests reach every named model tensor span, both legacy RoPE
spans, v2 layer-local scale boundaries, and early and late vocabulary
records. Each seed has accepted content assertions and specific rejection
assertions. A deliberate scale-offset or late-record check regression fails
at the expected case, and the printed seed and operation replay the case
without downloads.

## 8. Allocate KV state for the requested token span

### Problem

`State::new` sizes both KV caches and the score scratch at the checkpoint's
maximum context. Q8_0 embeds the same state. The CLI already knows the length
of an exact-token run or the prompt-plus-generation budget before creating
state, but allocates for the full horizon. Every forward path derives the
layer stride from that full horizon. [src/model.rs:630](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/model.rs#L630) · [src/model.rs:729](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/model.rs#L729) ·
[src/quant.rs:478](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/quant.rs#L478) · [src/pool.rs:392](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/pool.rs#L392) · [src/main.rs:367](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/main.rs#L367) · [src/main.rs:466](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/main.rs#L466)

### Why it matters

A short run pays for the larger context every time. For example, with eight
layers and KV width 128, the two FP32 caches hold 32 MiB at 4,096 positions
and 1 MiB at 128 positions. This cost applies even when the weights are
quantized.

### Proposed approach

Add an explicit context capacity to state construction, checked against the
checkpoint's ceiling. Budget cache rows and score scratch from that capacity
and keep the same contiguous FP32 layout and absolute token positions. Have
the CLI select the required capacity from its validated token span. Offer
full capacity through the default library constructor and allocate once
before the decode loop.

### Milestones

1. Add fallible limited-capacity constructors for both formats and a shared
   size and stride calculation.
2. Wire the runtime capacity into guards, attention slices, and CLI
   construction in both modes. Update the cache-size proof and citations.
3. Document bytes per position, the requested versus architectural context,
   and the diagnostics for exceeding either limit.

**Rough size** · M, 4–6 days.

**Dependencies** · Roadmap item 2 for the valid-prefix contract. Use item 6's
shared range helpers for the capacity-based indexing.

### Done when

Full- and reduced-capacity states produce bit-identical logits for the same
legal span in direct and pooled runs. Tests hit the exact capacity boundary,
the checked overflow path, and reset on a reduced-capacity state. The
8-layer example reports the predicted payload sizes, and a bounded Linux
subprocess comparison records peak RSS to show the observed impact.

## 9. Pin the inputs to CPU reference and proof CI

### Problem

The CPU reference requirements leave NumPy unconstrained and select Torch
with a version ceiling. The trained checkpoint is fetched from a moving
`main` URL and cached under a URL-derived key, with no digest gate before
the reference invokes `torch.load`. The proof job checks the Verus ZIP on
cache misses and restores the extracted distribution on cache hits.
[reference/requirements.txt:1](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/reference/requirements.txt#L1) · [.github/workflows/ci.yml:201](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/.github/workflows/ci.yml#L201) ·
[.github/workflows/ci.yml:257](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/.github/workflows/ci.yml#L257) · [reference/llama2c/export.py:356](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/reference/llama2c/export.py#L356) ·
[.github/workflows/ci.yml:316](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/.github/workflows/ci.yml#L316)

### Why it matters

Two CI runs of the same commit can use different reference inputs. A result
then becomes harder to reproduce, and cache integrity is especially important
for artifacts consumed by Python deserialization or executed as tools.

### Proposed approach

Record immutable CPU reference inputs in a manifest. Pin the trained
checkpoint revision, size, and SHA-256 and verify the file before Python uses
it on either cache path. Lock CPU wheels plus transitive dependencies for the
CI Python version and Linux x86-64 with hashes. Verify Verus from the pinned
archive on both paths and record the reference and proof tool versions in
job output. Keep this instrumentation in CI and the reference scripts.

### Milestones

1. Add a stdlib manifest checker with valid, missing, short, and modified-file
   self-tests. Key caches from the verified input identities.
2. Share the locked reference setup between differential and real-weights
   jobs. Use the trusted pinned checkpoint at the PyTorch loading boundary.
3. Exercise cold and warm cache paths and document how a maintainer updates
   each pin and reruns the evidence.

**Rough size** · M, 4–6 days.

**Dependencies** · None.

### Done when

The hosted Linux jobs report the same artifact digests and wheel versions
after clean and warm setups. A tampered cache entry fails verification before
loading or executing that artifact. Existing CPU oracle and proof jobs pass
with the pinned inputs, and the stdlib manifest self-test also runs offline.

## 10. Scale exact BPE merges to long prompts

### Problem

Each BPE merge rescans every adjacent pair, rebuilds each candidate string,
and shifts the token vector when it removes the winning neighbor. With a
linear number of merges, there can be a quadratic number of candidate
checks. Generation tokenizes the entire prompt before the sequence length
check. [src/tokenizer.rs:342](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/tokenizer.rs#L342) · [src/main.rs:466](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/main.rs#L466) · [src/model.rs:1019](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/model.rs#L1019)

### Why it matters

For long prompts with repeated mergeable text, tokenization can dominate
startup on one CPU core, including for prompts whose final BPE length fits
the model. Exact token IDs matter because an alternate merge order changes
model input.

### Proposed approach

Use a std `BinaryHeap` of eligible adjacent merges and index-based links
between live tokens. Recompute only pairs touching a merge, using version
checks to discard stale candidates. Order by score and then leftmost live
position. Preserve the score sentinel, byte fallback, and BOS/EOS behavior.
Use the current scan as a small test oracle.

### Milestones

1. Pin ambiguous overlap and score ties with synthetic vocabularies, and
   expand the existing Meta-vector tests with multilingual and repeated text.
2. Implement incremental merges while sharing the existing input splitting
   and vocabulary lookup. Cover stale candidates and equal score edge cases.
3. Record candidate counts and release timings for a bounded workload of
   long, highly mergeable text.

**Rough size** · M, 4–6 days.

**Dependencies** · None.

### Done when

The heap encoder gives exact ID parity against the scan across generated
cases and against the existing Meta vectors. Tests exercise leftmost ties,
scores at the sentinel, signed-zero ties, and split UTF-8 byte fallback.
Candidate lookups are bounded by the initial adjacent-pair count plus two per
successful merge, with a CI assertion on that count and local timing results
for several input sizes.

## 11. Document and test the CLI with offline fixtures

### Problem

The quick start uses a downloaded FP32 checkpoint, and the text CLI loads
every vocabulary with 32,000 records even though the in-memory tokenizer
parser accepts a vocabulary size. A mismatched model can reach prompt output
before token validity is established. The README's byte-identity claim is
broader than the tested stories15M invocation. For example, the Rust text
decoder suppresses EOS pieces, and the vendored C generation loop prints the
decoded piece after checking for BOS. [README.md:23](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/README.md#L23) · [README.md:41](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/README.md#L41) ·
[src/tokenizer.rs:125](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/tokenizer.rs#L125) · [src/tokenizer.rs:465](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/tokenizer.rs#L465) · [src/main.rs:451](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/main.rs#L451) ·
[reference/llama2c/run.c:762](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/reference/llama2c/run.c#L762) · [.github/workflows/ci.yml:282](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/.github/workflows/ci.yml#L282)

### Why it matters

A reviewer needs a way to reproduce both formats without a large download.
A CLI user needs to know which vocabulary fits, what `-n` counts, and how
to interpret raw logit dumps and streamed text.

### Proposed approach

Load text vocabularies using the checkpoint's declared vocabulary size and
validate the prompt and requested span before echoing. Add an offline
fixture generator for paired tiny FP32 and Q8_0 checkpoints and a tokenizer
with known token IDs. Make an end-to-end CLI check the source of a short
compatibility guide covering formats, tokenizer pairing, output streams, and
the scope of the C comparison.

### Milestones

1. Exercise vocabularies matching the model and reject record-count
   mismatches with a diagnostic before output. Document that the caller
   supplies the correct token-to-ID mapping for the model.
2. Test the compiled CLI against generated inputs with known output,
   including early BOS, EOS text handling, invalid tokens, and a real pipe
   closure.
3. Publish a runnable offline walkthrough for text generation and exact
   tokens with both formats. Document byte order, dump shape, the FP32
   C comparison's step-budget translation, and its stdout behavior in the
   README and synced docs.

**Rough size** · M, 4–6 days.

**Dependencies** · None. Reuse roadmap item 7's fixture conventions where
they fit.

### Done when

A fresh offline checkout can generate and run both fixtures using Cargo and
the fixture generator alone. Subprocess tests assert exit codes, stdout
bytes, error diagnostics, and the expected little-endian logit rows. In the
Linux CI comparison, the documented FP32 parity cases match the vendored C
reference. The static site checks verify the published guide.

## 12. Measure inference stages on Linux x86-64

### Problem

The published throughput table is for single-threaded FP32 on an Apple M3.
`bench.py` reads a legacy header, runs implementations in blocks, and
extracts rates from stderr. The generation timer covers prompt forward and
output flushing together. Its displayed processed count includes the final
emitted token even when the loop exits before forwarding it. [docs/performance.md:11](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/docs/performance.md#L11) ·
[reference/bench.py:54](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/reference/bench.py#L54) · [reference/bench.py:113](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/reference/bench.py#L113) · [reference/bench.py:199](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/reference/bench.py#L199) ·
[src/main.rs:484](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/main.rs#L484) · [src/main.rs:569](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/main.rs#L569) · [src/model.rs:1052](https://github.com/blackdragoon26/proofinfer/blob/4c2df0961d1c915661aac12d2a8badfbe0e7ed16/src/model.rs#L1052)

### Why it matters

One rate makes it hard to see whether the CPU is spending time encoding the
prompt, filling the KV cache, decoding, or writing output. That makes thread
scaling and context-length regressions difficult to measure on Linux.

### Proposed approach

Add an opt-in Linux benchmark that records phase timings and actual work
counts for FP32 and Q8_0. Use fixed token traces to measure prefill and cached
decode and measure text tokenization and output time on an accompanying CLI
workload. Use warmups and interleaved trials at one and two threads. Emit
machine-readable inputs and results with the fixture identity, shape,
compiler, CPU, median, and spread.

### Milestones

1. Instrument the existing inference entry points for actual forwards,
   emitted tokens, and phase durations. Define first-token latency and the
   report for zero emitted tokens.
2. Implement a small fixture matrix with short and long prompts, including
   a model that crosses the pool threshold. Add timeouts and a result
   checksum for comparable runs.
3. Add a CI smoke check for schema, counts, and output parity. Record a
   one-machine Linux baseline with per-trial results in the performance
   docs.

**Rough size** · M, 4–6 days.

**Dependencies** · Roadmap item 11's fixtures can seed the CLI workload.
Instrumentation and the fixed-token driver can start independently.

### Done when

The report accounts correctly for zero-token runs, early BOS, and ordinary
generation where the last emitted token is never forwarded. Runs on generated
models verify the expected logits or token IDs and report prefill and decode
separately for both formats and thread counts. CI asserts reproducible work
and outputs, with elapsed-time ratios reported from paired Linux trials.
