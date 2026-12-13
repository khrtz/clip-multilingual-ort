//! Small vector helpers shared by the encoders and by [`crate::search`].

/// Scales `v` to unit L2 length in place. A zero vector is left as zeros.
pub fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

/// Averages token vectors over the positions where `mask` is non-zero.
///
/// `tokens` is a row-major `[seq_len, dim]` matrix (one batch item). This is
/// the `pooling_mode_mean_tokens` of sentence-transformers: padded positions
/// (mask 0) are excluded from both the sum and the count. Returns a zero
/// vector when every position is masked.
///
/// # Panics
/// If `tokens.len() != mask.len() * dim`.
pub fn mean_pool(tokens: &[f32], mask: &[i64], dim: usize) -> Vec<f32> {
    assert_eq!(
        tokens.len(),
        mask.len() * dim,
        "mean_pool: tokens must be [mask.len(), dim]"
    );
    let mut out = vec![0.0f32; dim];
    let mut count = 0.0f32;
    for (row, &m) in tokens.chunks_exact(dim).zip(mask) {
        if m == 0 {
            continue;
        }
        for (o, x) in out.iter_mut().zip(row) {
            *o += x;
        }
        count += 1.0;
    }
    if count > 0.0 {
        for o in out.iter_mut() {
            *o /= count;
        }
    }
    out
}

/// Dot product. Equal to cosine similarity when both inputs are L2-normalized,
/// which every embedding returned by [`crate::ClipModel`] is.
///
/// # Panics
/// If the lengths differ.
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "cosine: length mismatch");
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Serializes an embedding as little-endian `f32` bytes (4 bytes per value),
/// for storing in a database BLOB or a flat file.
pub fn to_le_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Inverse of [`to_le_bytes`]. Trailing bytes that do not make a whole `f32`
/// are ignored.
pub fn from_le_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn l2_normalize_gives_unit_length() {
        let mut v = vec![3.0, 4.0];
        l2_normalize(&mut v);
        assert!((v[0] - 0.6).abs() < 1e-6);
        assert!((v[1] - 0.8).abs() < 1e-6);
        let n: f32 = v.iter().map(|x| x * x).sum();
        assert!((n - 1.0).abs() < 1e-6);
    }

    #[test]
    fn l2_normalize_leaves_zero_vector() {
        let mut v = vec![0.0; 4];
        l2_normalize(&mut v);
        assert_eq!(v, vec![0.0; 4]);
    }

    #[test]
    fn mean_pool_ignores_masked_tokens() {
        // 3 tokens, dim 2; the last token is padding with large values.
        let tokens = [1.0, 2.0, 3.0, 4.0, 100.0, 100.0];
        let mask = [1, 1, 0];
        assert_eq!(mean_pool(&tokens, &mask, 2), vec![2.0, 3.0]);
    }

    #[test]
    fn mean_pool_all_masked_is_zero() {
        let tokens = [5.0, 5.0];
        assert_eq!(mean_pool(&tokens, &[0], 2), vec![0.0, 0.0]);
    }

    #[test]
    fn mean_pool_matches_padding_free_mean() {
        // Padding a sequence must not change the pooled vector.
        let short = [1.0, -1.0, 0.5, 0.5];
        let padded = [1.0, -1.0, 0.5, 0.5, 9.0, 9.0, 9.0, 9.0];
        let a = mean_pool(&short, &[1, 1], 2);
        let b = mean_pool(&padded, &[1, 1, 0, 0], 2);
        assert_eq!(a, b);
    }

    #[test]
    fn bytes_round_trip() {
        let v = vec![0.25, -1.5, f32::MIN_POSITIVE, 3.0e8];
        assert_eq!(from_le_bytes(&to_le_bytes(&v)), v);
    }

    #[test]
    fn cosine_of_normalized_vectors() {
        let mut a = vec![1.0, 1.0];
        let mut b = vec![1.0, 0.0];
        l2_normalize(&mut a);
        l2_normalize(&mut b);
        assert!((cosine(&a, &b) - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
    }
}
