//! Half-open ranges in the layer-major KV cache, in units of `f32` elements.
//!
//! `verus/generate_proof.py` takes these helper bodies directly from this file.

/// Bounds of a layer. The stride is positive and the layer fits in the cache.
#[inline]
pub(crate) fn cache_layer_range(layer: usize, stride: usize) -> (usize, usize) {
    let start = layer * stride;
    (start, start + stride)
}

/// Bounds of a row within a layer. The width is positive and the row fits in
/// the layer starting at `layer_start`.
#[inline]
pub(crate) fn cache_row_range(layer_start: usize, pos: usize, kv_dim: usize) -> (usize, usize) {
    let start = layer_start + pos * kv_dim;
    (start, start + kv_dim)
}

#[cfg(test)]
mod tests {
    use super::{cache_layer_range, cache_row_range};

    #[test]
    fn layers_and_rows_are_exact_half_open_ranges() {
        let mut next = 0;
        for layer in 0..3 {
            let (start, end) = cache_layer_range(layer, 28);
            assert_eq!((start, end), (next, next + 28));
            for pos in 0..4 {
                assert_eq!(cache_row_range(start, pos, 7), (next, next + 7));
                next += 7;
            }
            assert_eq!(next, end);
        }
    }

    #[test]
    fn exclusive_end_can_reach_usize_max() {
        let layer = usize::MAX / 3 - 1;
        assert_eq!(cache_layer_range(layer, 3), (usize::MAX - 3, usize::MAX));
        assert_eq!(
            cache_row_range(usize::MAX - 3, 2, 1),
            (usize::MAX - 1, usize::MAX)
        );
    }
}
