//! 64-bit DCT perceptual hash and near-duplicate grouping.
//!
//! Pipeline: resize to 32x32 grayscale -> 2-D DCT-II -> keep the 8x8
//! lowest-frequency block -> drop the DC term -> compare the 63 remaining
//! coefficients with their median, one bit each. Two images that differ only
//! by re-encoding, resizing or small edits get hashes with a small Hamming
//! distance.
//!
//! Bit 63 is always zero (63 coefficients fill bits 0..=62).

use image::{imageops::FilterType, DynamicImage};
use std::collections::HashMap;

/// Side of the grayscale image the DCT runs on.
pub const DCT_SIZE: usize = 32;
/// Side of the low-frequency block the hash bits come from.
pub const HASH_BLOCK: usize = 8;
/// Default Hamming-distance threshold for [`cluster_duplicates`].
///
/// See the README for the distances measured on re-encoded, resized and
/// cropped copies versus unrelated photos.
pub const DEFAULT_THRESHOLD: u32 = 8;

/// Hash of an image. Equal images give equal hashes.
pub fn phash(img: &DynamicImage) -> u64 {
    let small = img
        .resize_exact(DCT_SIZE as u32, DCT_SIZE as u32, FilterType::Lanczos3)
        .to_luma8();
    let mut grid = [[0f64; DCT_SIZE]; DCT_SIZE];
    for (x, y, p) in small.enumerate_pixels() {
        grid[y as usize][x as usize] = p[0] as f64;
    }
    hash_from_block(&dct_low_freq(&grid))
}

/// Opens and hashes an image file.
pub fn phash_file(path: impl AsRef<std::path::Path>) -> crate::Result<u64> {
    Ok(phash(&image::open(path)?))
}

/// Number of differing bits.
#[inline]
pub fn hamming(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Unnormalized 2-D DCT-II of a 32x32 grid, returning only the 8x8
/// lowest frequencies as `block[v][u]` (v vertical, u horizontal).
///
/// `block[v][u] = sum_y sum_x grid[y][x] cos(pi (2x+1) u / 64) cos(pi (2y+1) v / 64)`
pub fn dct_low_freq(grid: &[[f64; DCT_SIZE]; DCT_SIZE]) -> [[f64; HASH_BLOCK]; HASH_BLOCK] {
    let mut cos = [[0f64; DCT_SIZE]; HASH_BLOCK];
    for (k, row) in cos.iter_mut().enumerate() {
        for (n, c) in row.iter_mut().enumerate() {
            *c = (std::f64::consts::PI * (2.0 * n as f64 + 1.0) * k as f64
                / (2.0 * DCT_SIZE as f64))
                .cos();
        }
    }
    // Rows first: row_dct[y][u]
    let mut row_dct = [[0f64; HASH_BLOCK]; DCT_SIZE];
    for y in 0..DCT_SIZE {
        for u in 0..HASH_BLOCK {
            row_dct[y][u] = (0..DCT_SIZE).map(|x| grid[y][x] * cos[u][x]).sum();
        }
    }
    let mut block = [[0f64; HASH_BLOCK]; HASH_BLOCK];
    for v in 0..HASH_BLOCK {
        for u in 0..HASH_BLOCK {
            block[v][u] = (0..DCT_SIZE).map(|y| row_dct[y][u] * cos[v][y]).sum();
        }
    }
    block
}

/// Turns an 8x8 coefficient block into hash bits: bit `i` is set when the
/// `i`-th non-DC coefficient (row-major) is above the median of the 63.
pub fn hash_from_block(block: &[[f64; HASH_BLOCK]; HASH_BLOCK]) -> u64 {
    let ac: Vec<f64> = block
        .iter()
        .flatten()
        .skip(1) // DC term
        .copied()
        .collect();
    let mut sorted = ac.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median = sorted[sorted.len() / 2];
    ac.iter()
        .enumerate()
        .filter(|(_, &c)| c > median)
        .fold(0u64, |bits, (i, _)| bits | (1u64 << i))
}

/// Groups items whose hashes are within `threshold` bits of each other.
///
/// Single-link: two items share a group when a chain of pairs, each within
/// `threshold`, connects them, so members at the two ends of a chain can be
/// further apart than `threshold`. Only groups with two or more members are
/// returned; members keep input order, and groups are sorted largest first
/// (then by first member's position). `O(n^2)` comparisons, which is a few
/// seconds for tens of thousands of hashes.
pub fn cluster_duplicates<K: Clone>(items: &[(K, u64)], threshold: u32) -> Vec<Vec<K>> {
    let n = items.len();
    let mut parent: Vec<usize> = (0..n).collect();

    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }

    for i in 0..n {
        for j in (i + 1)..n {
            if hamming(items[i].1, items[j].1) <= threshold {
                let a = find(&mut parent, i);
                let b = find(&mut parent, j);
                if a != b {
                    parent[a.max(b)] = a.min(b);
                }
            }
        }
    }

    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..n {
        let r = find(&mut parent, i);
        groups.entry(r).or_default().push(i);
    }
    let mut out: Vec<Vec<usize>> = groups.into_values().filter(|g| g.len() > 1).collect();
    out.sort_by(|a, b| b.len().cmp(&a.len()).then(a[0].cmp(&b[0])));
    out.into_iter()
        .map(|g| g.into_iter().map(|i| items[i].0.clone()).collect())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, Luma};

    fn grid_from(f: impl Fn(usize, usize) -> f64) -> [[f64; DCT_SIZE]; DCT_SIZE] {
        let mut g = [[0f64; DCT_SIZE]; DCT_SIZE];
        for (y, row) in g.iter_mut().enumerate() {
            for (x, v) in row.iter_mut().enumerate() {
                *v = f(x, y);
            }
        }
        g
    }

    #[test]
    fn dct_of_constant_is_dc_only() {
        let b = dct_low_freq(&grid_from(|_, _| 10.0));
        assert!((b[0][0] - 10.0 * 32.0 * 32.0).abs() < 1e-6);
        for (v, row) in b.iter().enumerate() {
            for (u, c) in row.iter().enumerate() {
                if (u, v) != (0, 0) {
                    assert!(c.abs() < 1e-6, "({u},{v}) = {c}");
                }
            }
        }
    }

    #[test]
    fn dct_picks_out_a_single_cosine() {
        // A horizontal cosine at frequency u=3 lands in block[0][3] only.
        let pi = std::f64::consts::PI;
        let g = grid_from(|x, _| (pi * (2.0 * x as f64 + 1.0) * 3.0 / 64.0).cos());
        let b = dct_low_freq(&g);
        // sum_x cos^2 = 16, times 32 rows
        assert!((b[0][3] - 16.0 * 32.0).abs() < 1e-6);
        for (v, row) in b.iter().enumerate() {
            for (u, c) in row.iter().enumerate() {
                if (u, v) != (3, 0) {
                    assert!(c.abs() < 1e-6, "({u},{v}) = {c}");
                }
            }
        }
    }

    #[test]
    fn hash_bits_follow_median() {
        // Non-DC coefficients 1..=63 in order: values above the median (32)
        // are coefficients 33..=63, i.e. bit indices 32..=62.
        let mut block = [[0f64; HASH_BLOCK]; HASH_BLOCK];
        for (i, c) in block.iter_mut().flatten().enumerate() {
            *c = i as f64;
        }
        let h = hash_from_block(&block);
        assert_eq!(h, ((1u64 << 31) - 1) << 32 & !(1u64 << 63));
        assert_eq!(h.count_ones(), 31);
        assert_eq!(h >> 63, 0);
    }

    fn gradient(w: u32, h: u32, flip: bool) -> DynamicImage {
        DynamicImage::ImageLuma8(GrayImage::from_fn(w, h, |x, y| {
            let v = ((x * 7 + y * 3) % 256) as u8;
            let v = if (x / 8 + y / 8) % 2 == 0 { v } else { 255 - v };
            Luma([if flip { 255 - v } else { v }])
        }))
    }

    #[test]
    fn resized_copy_is_close_and_inverted_is_far() {
        let a = phash(&gradient(256, 256, false));
        let b = phash(&gradient(256, 256, false).resize_exact(180, 180, FilterType::Triangle));
        let c = phash(&gradient(256, 256, true));
        assert!(
            hamming(a, b) <= DEFAULT_THRESHOLD,
            "resized: {}",
            hamming(a, b)
        );
        assert!(hamming(a, c) > 20, "inverted: {}", hamming(a, c));
    }

    #[test]
    fn hamming_counts_bits() {
        assert_eq!(hamming(0, 0), 0);
        assert_eq!(hamming(0b1011, 0b0001), 2);
        assert_eq!(hamming(u64::MAX, 0), 64);
    }

    #[test]
    fn clusters_are_single_link() {
        // 0 -- 1 -- 2 is a chain (distance 3 each, 6 end to end); 3 is alone;
        // 4 and 5 are identical.
        let items = [
            ("a", 0u64),
            ("b", 0b111),
            ("c", 0b111_111),
            ("d", u64::MAX),
            ("e", 0xF0F0),
            ("f", 0xF0F0),
        ];
        let groups = cluster_duplicates(&items, 3);
        assert_eq!(groups, vec![vec!["a", "b", "c"], vec!["e", "f"]]);
        // With threshold 2 the chain breaks.
        assert_eq!(cluster_duplicates(&items, 2), vec![vec!["e", "f"]]);
    }

    #[test]
    fn empty_and_singletons() {
        assert!(cluster_duplicates::<u32>(&[], 8).is_empty());
        assert!(cluster_duplicates(&[(1, 0u64), (2, u64::MAX)], 8).is_empty());
    }
}
