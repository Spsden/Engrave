//! Deterministic mock embedder for offline tests.
//!
//! Produces stable, content-derived embeddings so the engine's vector pipeline
//! (cosine similarity, BM25 fusion) can be exercised without any network.

use async_trait::async_trait;
use sha2::{Digest, Sha256};

use crate::embeddings::Embedder;
use crate::utils::error::Result;

/// Embedding dimension used by [`MockEmbedder::default`].
pub const DEFAULT_DIM: u32 = 64;

/// Deterministic embedder. The same text always yields the same vector, and
/// lexically similar texts produce similar vectors (a simple bag-of-tokens
/// scheme) so cosine ranking is meaningful in tests.
pub struct MockEmbedder {
    dimension: u32,
}

impl MockEmbedder {
    /// Create a mock embedder producing `dimension`-length vectors.
    pub fn new(dimension: u32) -> Self {
        Self {
            dimension: dimension.max(1),
        }
    }
}

impl Default for MockEmbedder {
    fn default() -> Self {
        Self::new(DEFAULT_DIM)
    }
}

#[async_trait]
impl Embedder for MockEmbedder {
    async fn embed(&self, text: &str) -> Result<Vec<f32>> {
        Ok(encode(text, self.dimension))
    }
}

/// Encode text into a fixed-length float vector.
///
/// Each whitespace token hashes (SHA-256) into the vector space, with the
/// token's weight spread across slots. This keeps `embed(a) ≈ embed(a)` and
/// gives partial overlap for shared tokens.
fn encode(text: &str, dimension: u32) -> Vec<f32> {
    let dim = dimension as usize;
    let mut v = vec![0.0f32; dim];
    let lower = text.to_lowercase();
    let tokens: Vec<&str> = lower.split_whitespace().collect();
    if tokens.is_empty() {
        // Hash the raw string so even empty-ish inputs are deterministic.
        let mut hasher = Sha256::new();
        hasher.update(text.as_bytes());
        let digest = hasher.finalize();
        for (i, byte) in digest.iter().enumerate().take(dim) {
            v[i] = *byte as f32 / 255.0;
        }
        return v;
    }
    for token in tokens {
        let mut hasher = Sha256::new();
        hasher.update(token.as_bytes());
        let digest = hasher.finalize();
        // Use 4 bytes at a time to pick a slot and a weight.
        let mut acc = 0.0f32;
        for chunk in digest.chunks_exact(4) {
            let slot = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize % dim;
            let weight = (chunk[0] as f32) / 255.0;
            v[slot] += weight;
            acc += 1.0;
        }
        let _ = acc;
    }
    // L2-normalize so cosine similarity is well-defined.
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn deterministic_for_same_text() {
        let e = MockEmbedder::default();
        let a = e.embed("hello world").await.unwrap();
        let b = e.embed("hello world").await.unwrap();
        assert_eq!(a, b);
    }

    #[tokio::test]
    async fn similar_texts_are_closer_than_unrelated() {
        let e = MockEmbedder::default();
        let a = e.embed("the quick brown fox").await.unwrap();
        let b = e.embed("the quick brown dog").await.unwrap();
        let c = e.embed("rust async runtime internals").await.unwrap();
        let cos_ab = cosine(&a, &b);
        let cos_ac = cosine(&a, &c);
        assert!(cos_ab > cos_ac, "{cos_ab} should exceed {cos_ac}");
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let dot = a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        dot // a and b are unit vectors
    }
}
