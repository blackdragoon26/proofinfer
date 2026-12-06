# KV-cache, weight-slice, and Q8_0 index safety in Verus

The Verus development covers KV-cache indexing for `pos < seq_len`, checked
cache allocation, FP32 weight-layer slicing, and Q8_0 block and scale indexing.

- [kv_cache_bounds.rs](kv_cache_bounds.rs) contains the proof template and the
  contracts for the two cache helpers.
- [generate_proof.py](generate_proof.py) takes the Rust signatures and
  executable bodies from [src/cache.rs](../src/cache.rs). It adds the Verus
  return names, contracts, and proof blocks, then checks the generated
  executable bodies against the runtime source.
- [check_citations.py](check_citations.py) checks the four forward call sites
  and the correspondence of the remaining model fragments to cited code.

## 1. The property, precisely

**The shapes.** `n_layers`, `n_heads`, `n_kv_heads`, `head_size`, `seq_len` are
integers, and `kv_dim = head_size * n_kv_heads` and
`kv_layer_stride = seq_len * kv_dim`. The KV cache is
`n_layers * kv_layer_stride` floats, so layer `l` occupies
`[l * kv_layer_stride, (l + 1) * kv_layer_stride)`.

**The structural preconditions**, transcribed from the checks the loader
actually performs: `n_layers > 0`, `n_heads > 0`, `n_kv_heads > 0`,
`seq_len > 0`, `head_size > 0`, and `n_heads % n_kv_heads == 0`.

**Claim 1 — the shapes and checked cache bounds follow from the loader and `State::new`.**
`lemma_shapes_from_config` shows that anything passing
`model.rs::Config::validate` and `ops.rs::AttentionDims::try_new` yields a
shape tuple satisfying the preconditions above. The only non-obvious part is
`head_size > 0`, which the loader never checks explicitly: it computes
`head_size = dim / n_heads` only after rejecting `dim == 0` and
`dim % n_heads != 0`, and a divisor of a positive number is positive.
`lemma_kv_dim_le_dim` proves `head_size * n_kv_heads <= dim <= usize::MAX` from
those same checks, and `exec_checked_cache_len` proves that `model.rs::State::new`'s
`checked_mul` chain plus `isize::MAX` byte-capacity bound guarantees
`seq_len * kv_dim <= usize::MAX`, `n_layers * (seq_len * kv_dim) <= usize::MAX`,
and `cache * 4 <= isize::MAX`.

**Claim 2 — the attention read is in bounds** (`lemma_attention_row_in_layer`).
For every `t` with `0 <= t <= pos` and every `kv` with `kv < n_kv_heads`:

```text
t*kv_dim + kv*head_size  <  t*kv_dim + (kv+1)*head_size  <=  (pos+1)*kv_dim  <=  kv_layer_stride
```

That is: the half-open range
`[t*kv_dim + kv*head_size, t*kv_dim + (kv+1)*head_size)` is non-empty and lies
inside the `pos + 1` live rows, hence inside the layer. Supporting facts:
`lemma_limit_rows_fit_in_layer` (the `pos + 1` live rows fit in a layer,
because `pos < seq_len`) and `lemma_gqa_head_in_range` (`kv = h / kv_mul` is in
`0..n_kv_heads` for `h < n_heads`).

**Claim 3 — the per-layer write is in bounds** (`lemma_cache_write_in_cache`).
For every `l < n_layers` and `pos < seq_len`:

```text
l*kv_layer_stride + pos*kv_dim + kv_dim  <=  cache_len
l*kv_layer_stride + pos*kv_dim + kv_dim  <=  l*kv_layer_stride + kv_layer_stride
```

The helper contracts also require the exact endpoints. For layer `l`,
`cache.rs::cache_layer_range` returns
`[l * stride, (l + 1) * stride)`. Given that layer's start `start`,
`cache.rs::cache_row_range` returns
`[start + pos * kv_dim, start + (pos + 1) * kv_dim)`. The contracts give
ordered endpoints within `usize` and non-empty ranges for positive widths.
`lemma_layer_slice_in_cache` and the composition proof establish that those
ranges fit the actual cache and that the row fits its layer.

**Claim 4 — end-to-end `forward` to `attention` composition**
(`lemma_attention_row_in_cache` and `exec_forward_cache_write_and_layer_slice`).
`lemma_attention_row_in_cache` folds the layer offset into the attention
bound. `exec_forward_cache_write_and_layer_slice` calls the generated
helpers and uses their postconditions to bound the key and value row slots.
It then passes the returned layer slices directly to `exec_attention_read`
and checks its buffer-length preconditions.

**Claim 5 — the remaining attention scratch slices.**
`lemma_query_head_in_q` (`&q[h*head_size..(h+1)*head_size]` and
`&mut out[h*head_size..(h+1)*head_size]` in `ops.rs::attention`) and
`lemma_scores_window_in_scratch` (`&mut scores[..limit]` in `ops.rs::attention`).

**Claim 6 — parametric per-layer weight slicing** (`lemma_layer_tensor_slice`
and `exec_weight_layer_slice`).
For any per-layer weight tensor of length `n_layers * per_layer` and any layer
`l < n_layers`, `model.rs::Weights::layer`'s slice
`&buf[start..start + per_layer]` (where `start = l * per_layer`) is non-empty,
overflow-free, and in bounds. This covers all nine per-layer weight accessors
(`rms_att`, `rms_ffn`, `wq`, `wk`, `wv`, `wo`, `w1`, `w2`, `w3`) uniformly.

**Claim 7 — Q8_0 quantized block and scale indexing**
(`lemma_q80_groups_tile_dim`, `lemma_q80_group_slice_in_row`,
`lemma_q80_row_and_scale_in_matrix`, `exec_q80_dot_bounds`, and
`exec_q80_matmul_bounds`).
For any `d > 0`, `group_size > 0` with `d % group_size == 0`, every `i8` block
slice `&w.q[start..end]` and `&x.q[start..end]` and every per-group scale access
`w.s[g]` / `x.s[g]` in `ops.rs::dot_q80` is non-empty, overflow-free, and in
bounds; and `exec_q80_matmul_bounds` composes the row/scale slicing in
`ops.rs::matmul_q80` directly into `exec_q80_dot_bounds`.

## 2. Where each claim lands in the Rust source

Citations are symbol-scoped rather than line-numbered and are verified
bidirectionally against both `src/` and `verus/kv_cache_bounds.rs` by
`verus/check_citations.py`.

| Rust symbol | Expression | Verus |
|---|---|---|
| `ops.rs::attention` | `&q[h*head_size..(h+1)*head_size]`, `&mut out[h*head_size..(h+1)*head_size]` | `lemma_query_head_in_q`, `exec_attention_read` |
| `ops.rs::attention` | `&mut scores[..limit]` | `lemma_scores_window_in_scratch`, `exec_attention_read` |
| `ops.rs::attention` | `&key_cache[t*kv_dim + kv*head_size .. t*kv_dim + (kv+1)*head_size]` | `lemma_attention_row_in_layer`, `exec_attention_read` |
| `ops.rs::attention` | `&value_cache[t*kv_dim + kv*head_size .. t*kv_dim + (kv+1)*head_size]` | `lemma_attention_row_in_layer`, `exec_attention_read` |
| `ops.rs::attention` | `let kv = h / kv_mul` | `lemma_gqa_head_in_range`, `exec_attention_read` |
| `ops.rs::attention` | `let limit = pos + 1` | `lemma_limit_rows_fit_in_layer`, `exec_attention_read` |
| `ops.rs::attention` | `debug_assert!`s on buffer lengths | the `requires` of `exec_attention_read` |
| `ops.rs::AttentionDims::kv_dim` / `ops.rs::AttentionDims::kv_mul` / `ops.rs::AttentionDims::q_dim` | `kv_dim` / `kv_mul` / `q_dim` | `Shapes::kv_dim`, `kv_mul`, `q_dim`, `lemma_kv_dim_le_dim` |
| `ops.rs::AttentionDims::try_new` | shape validation checks | `Shapes::valid`, `lemma_shapes_from_config`, `lemma_kv_dim_le_dim` |
| `model.rs::Config::validate` | non-zero config checks + `attention_dims()` | `Shapes::valid`, `lemma_shapes_from_config` |
| `model.rs::Weights::layer` | `let start = l * per_layer; &buf[start..start + per_layer]` | `lemma_layer_tensor_slice`, `exec_weight_layer_slice` |
| `model.rs::State::new`, `model.rs::try_zeroed_f32_vec` | Checked cache allocation and standard-library byte-capacity bound | `exec_checked_cache_len` |
| `quant.rs::QuantizedState::new` | Reuses `State::new` for the cache and score buffers | Same allocation model |
| `cache.rs::cache_layer_range`, `cache.rs::cache_row_range` | Whole executable bodies from Cargo's source | Exact range contracts in the generated Verus input |
| `model.rs::State::check_config`, `quant.rs::QuantizedState::check_weights` | Reject mismatched configuration or Q8_0 group size with `StateMismatch` | Support the assumption that weights and state share the dimensions used to allocate the buffers |
| `model.rs::State::check_step` | Reject `pos >= self.config.seq_len` with `PositionOutOfRange` and `pos != self.next_pos` with `PositionOutOfOrder` | The context guard supplies `pos < seq_len` |
| `model.rs::State::new`, `model.rs::State::reset`, `model.rs::State::commit_step` | Initialize and reset `next_pos` to `0`, then advance it to `pos + 1` on success | Runtime committed-prefix contract |
| `model.rs::State::forward`, `quant.rs::QuantizedState::forward`, `pool.rs::forward_fp32_pooled`, `pool.rs::forward_q80_pooled` | Validation calls, layer stride and loop, row writes using helper results, layer slices passed to `attention`, and commit after logits | `exec_forward_cache_write_and_layer_slice` calls the generated helpers and `exec_attention_read` |
| `ops.rs::dot_q80` | `let n_groups = d / group_size; &w.q[start..end], &x.q[start..end], w.s[g], x.s[g]` | `lemma_q80_group_slice_in_row`, `exec_q80_dot_bounds` |
| `ops.rs::matmul_q80` | `&w.q[i*d..i*d+d]`, `&w.s[i*row_groups..i*row_groups+row_groups]` | `lemma_q80_row_and_scale_in_matrix`, `exec_q80_matmul_bounds` calling `exec_q80_dot_bounds` |

## 3. Proof scope and assumptions

The generated input exposes the helpers' actual `usize` arithmetic to Verus.
The composition proof uses their exact endpoints to connect cache writes and
layer slicing to the modeled attention reads. The helpers require the
mathematical end of the range to fit in `usize`. The composition model
establishes this from the cache shape, checked size, and legal indices.
It assumes that the validated model dimensions agree with the configuration
that allocated the state buffers.

The citation checker checks the guards in their shared helpers. In all four
forward paths it checks the source order of validation, range helper calls,
row copies, the complete attention call, the classifier, and the commit. Its
self-test exercises changes to the shared guards and cursor updates, and
bypasses validation, moves the position check after cache writes, and bypasses
the range helpers and attention layer slice in each forward path. These are
syntactic checks of cited expressions and their order in the source.

The allocation and loader checks, forward loop and cache slice handoff,
attention body, weight slicing, and Q8_0 bounds are modeled separately.
The `isize::MAX` byte limit comes from the standard library allocation
contract. Weight slicing assumes the loader's tensor lengths because
`model.rs::checked_tensor_len`'s iterator product is outside the proof.
The model uses shared slices for the cache write slots, attention output, and
scores to check indexing. It does not model mutation or floating-point
semantics.

The runtime enforces the position contract in `model.rs::State::forward@doc`.
The committed prefix is `0..next_pos`. An accepted step writes row `pos`
in each layer before attention reads `0..pos + 1`, then advances `next_pos`
after computing logits. A returned error leaves the committed prefix intact.
The composition model uses the exact row-range postcondition to place the end
of the written row at the end of that layer's attention window. It proves
index arithmetic for one position. Rust tests exercise the sequence
transitions. Cache contents, the correctness of the GQA head mapping,
numerical correctness, worker dispatch, and whole-crate memory safety are
outside the proof scope. The exact endpoint postconditions reject in-bounds
layout errors in the two generated helpers.

## 4. Reproducing the check

Verus is not a dependency of this crate and is not vendored. It is obtained as
a prebuilt release; `cargo install vargo` is **not** needed.

### Linux x86_64 (matching CI)

```sh
# 1. Prebuilt Verus for Linux/x86_64 (~485 MB).
curl -fSL -o verus-x86-linux.zip \
  'https://github.com/verus-lang/verus/releases/download/release%2F0.2026.09.20.aef82ed/verus-0.2026.09.20.aef82ed-x86-linux.zip'
echo '7b870fa12bc589015c2fab60a8b3d9f07c7b1adb3444eb0fadffcbf7f0447b33  verus-x86-linux.zip' | sha256sum --check --strict -
unzip -q verus-x86-linux.zip -d verus-dist

# 2. Verus requires a matching rustc (1.98.1 for this release).
#    Using an isolated RUSTUP_HOME keeps your host toolchain untouched:
RUSTUP_HOME="$PWD/.verus-rustup" rustup toolchain install 1.98.1-x86_64-unknown-linux-gnu

# 3. Check and generate the proof input.
python3 verus/check_citations.py --self-test
python3 verus/check_citations.py
python3 verus/generate_proof.py --self-test
python3 verus/generate_proof.py target/verus/kv_cache_bounds.rs
python3 verus/generate_proof.py target/verus/kv_cache_bounds.rs --check

# 4. Verify the baseline and exercise the exact-row contract.
export RUSTUP_HOME="$PWD/.verus-rustup"
./verus-dist/verus-x86-linux/verus \
  --crate-type lib --no-cheating target/verus/kv_cache_bounds.rs
python3 verus/generate_proof.py target/verus/kv_cache_bounds.rs \
  --check-row-mutation ./verus-dist/verus-x86-linux/verus
```

### macOS arm64

```sh
# 1. Prebuilt Verus for macOS/arm64 (449 MB).
curl -fSL -o verus-arm64-macos.zip \
  'https://github.com/verus-lang/verus/releases/download/release%2F0.2026.09.20.aef82ed/verus-0.2026.09.20.aef82ed-arm64-macos.zip'
echo '3f89fd250d1e9792ed6d0c7c3ad72c03c02fdbca3f0638987af6e153d69377bc  verus-arm64-macos.zip' | shasum -a 256 --check -
unzip -q verus-arm64-macos.zip -d verus-dist

# 2. Install the matching rustc into an isolated RUSTUP_HOME:
RUSTUP_HOME="$PWD/.verus-rustup" rustup toolchain install 1.98.1-aarch64-apple-darwin

# 3. Check and generate the proof input.
python3 verus/check_citations.py --self-test
python3 verus/check_citations.py
python3 verus/generate_proof.py --self-test
python3 verus/generate_proof.py target/verus/kv_cache_bounds.rs
python3 verus/generate_proof.py target/verus/kv_cache_bounds.rs --check

# 4. Verify the baseline and exercise the exact-row contract.
export RUSTUP_HOME="$PWD/.verus-rustup"
./verus-dist/verus-arm64-macos/verus \
  --crate-type lib --no-cheating target/verus/kv_cache_bounds.rs
python3 verus/generate_proof.py target/verus/kv_cache_bounds.rs \
  --check-row-mutation ./verus-dist/verus-arm64-macos/verus
```

`--crate-type lib` is required because the generated input has no `main`.
`--no-cheating` rejects `assume`, `admit`, and `external_body`. The row
mutation is a software-only negative control that returns the first row of
the layer for every position. CI requires a completed verification with an
exact-range postcondition failure after the baseline verifies. The generator
and citation self-tests run offline with the Python standard library.

## 5. Verification status

The previous standalone model at `4c2df09` recorded
`verification results:: 46 verified, 0 errors` under Verus
`0.2026.09.20.aef82ed` with `--no-cheating`, in an emulated Linux x86-64
environment. That historical result covers the transcribed model. The
generated helpers and the exact-row mutation require a fresh Verus run in
the proof job. Proof and mutation checks are software-only evidence.
