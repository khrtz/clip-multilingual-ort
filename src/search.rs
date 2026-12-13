//! Brute-force nearest-neighbour search over embeddings.
//!
//! Every stored vector is compared with the query. For 512-d vectors this is
//! about 0.5 M multiply-adds per 1,000 images, so a linear scan stays fast
//! for personal collections; use a vector index for millions of items.

use crate::embed::cosine;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// One search result.
#[derive(Debug, Clone, PartialEq)]
pub struct Hit<K> {
    /// The key the caller stored with the vector (path, id, ...).
    pub key: K,
    /// Cosine similarity with the query (dot product of unit vectors).
    pub score: f32,
}

struct Entry<K> {
    score: f32,
    order: usize,
    key: K,
}

// Ordered so that the heap's top is the *worst* kept entry: lowest score,
// and among equal scores the one seen last.
impl<K> Ord for Entry<K> {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.order.cmp(&other.order))
    }
}
impl<K> PartialOrd for Entry<K> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl<K> PartialEq for Entry<K> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl<K> Eq for Entry<K> {}

/// Returns the `k` items most similar to `query`, best first.
///
/// Ties keep the input order. Runs in `O(n log k)` with `O(k)` memory, so
/// `items` can be a lazy iterator over a large store.
///
/// # Panics
/// If an item's vector length differs from the query's.
///
/// ```
/// use clip_multilingual_ort::search::top_k;
/// let items = vec![("a", vec![1.0, 0.0]), ("b", vec![0.0, 1.0]), ("c", vec![0.6, 0.8])];
/// let hits = top_k(&[0.0, 1.0], items.iter().map(|(k, v)| (*k, v.as_slice())), 2);
/// assert_eq!(hits[0].key, "b");
/// assert_eq!(hits[1].key, "c");
/// ```
pub fn top_k<'a, K, I>(query: &[f32], items: I, k: usize) -> Vec<Hit<K>>
where
    I: IntoIterator<Item = (K, &'a [f32])>,
{
    if k == 0 {
        return Vec::new();
    }
    let mut heap: BinaryHeap<Entry<K>> = BinaryHeap::with_capacity(k + 1);
    for (order, (key, v)) in items.into_iter().enumerate() {
        let score = cosine(query, v);
        if heap.len() < k {
            heap.push(Entry { score, order, key });
        } else if let Some(worst) = heap.peek() {
            if score > worst.score {
                heap.pop();
                heap.push(Entry { score, order, key });
            }
        }
    }
    // into_sorted_vec is ascending by Ord, i.e. best first here.
    heap.into_sorted_vec()
        .into_iter()
        .map(|e| Hit {
            key: e.key,
            score: e.score,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::l2_normalize;

    fn unit(v: &[f32]) -> Vec<f32> {
        let mut v = v.to_vec();
        l2_normalize(&mut v);
        v
    }

    #[test]
    fn returns_best_first() {
        let items = [
            (0, unit(&[1.0, 0.0, 0.0])),
            (1, unit(&[0.9, 0.1, 0.0])),
            (2, unit(&[0.0, 1.0, 0.0])),
            (3, unit(&[0.7, 0.7, 0.0])),
        ];
        let q = unit(&[1.0, 0.0, 0.0]);
        let hits = top_k(&q, items.iter().map(|(k, v)| (*k, v.as_slice())), 3);
        let keys: Vec<_> = hits.iter().map(|h| h.key).collect();
        assert_eq!(keys, vec![0, 1, 3]);
        assert!(hits.windows(2).all(|w| w[0].score >= w[1].score));
        assert!((hits[0].score - 1.0).abs() < 1e-6);
    }

    #[test]
    fn matches_full_sort() {
        // Deterministic pseudo-random vectors; compare with sort-everything.
        let mut seed = 12345u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        };
        let items: Vec<(usize, Vec<f32>)> = (0..500)
            .map(|i| (i, unit(&(0..16).map(|_| rnd()).collect::<Vec<_>>())))
            .collect();
        let q = unit(&(0..16).map(|_| rnd()).collect::<Vec<_>>());
        let hits = top_k(&q, items.iter().map(|(k, v)| (*k, v.as_slice())), 10);

        let mut all: Vec<(usize, f32)> = items.iter().map(|(k, v)| (*k, cosine(&q, v))).collect();
        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        let expect: Vec<usize> = all.iter().take(10).map(|x| x.0).collect();
        assert_eq!(hits.iter().map(|h| h.key).collect::<Vec<_>>(), expect);
    }

    #[test]
    fn ties_keep_input_order() {
        let v = unit(&[1.0, 1.0]);
        let items = [
            ("first", v.clone()),
            ("second", v.clone()),
            ("third", v.clone()),
        ];
        let hits = top_k(&v, items.iter().map(|(k, v)| (*k, v.as_slice())), 2);
        assert_eq!(hits[0].key, "first");
        assert_eq!(hits[1].key, "second");
    }

    #[test]
    fn k_larger_than_items_and_zero() {
        let items = [(1, vec![1.0f32]), (2, vec![-1.0])];
        let it = || items.iter().map(|(k, v)| (*k, v.as_slice()));
        assert_eq!(top_k(&[1.0], it(), 10).len(), 2);
        assert!(top_k(&[1.0], it(), 0).is_empty());
    }
}
