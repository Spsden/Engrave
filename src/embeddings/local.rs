//! On-device embedding provider (ONNX Runtime).
//!
//! Gated behind the `local-embed` feature. This is the integration point for
//! fully-offline embeddings inside a Flutter / embedded app — no network, no
//! API key. A real deployment needs:
//!
//! 1. A sentence-embedding model exported to ONNX (e.g. `gte-Qwen2` / `bge` /
//!    `MiniLM` quantized — the `Fatboi` drive already has several GGUF models
//!    which can be converted).
//! 2. A tokenizer to turn text into model input ids (the `tokenizers` crate or
//!    a bundled `tokenizer.json`).
//!
//! Because the exact model + tokenizer are deployment-specific, this module
//! includes a deterministic hash-based embedding path for development. The
//! embedding dimension is still explicit config.
//!
//! Swap the fallback for a real `ort::Session` + tokenizer in `embed`/`embed_batch`
//! to get transformer-quality vectors.

#![cfg(feature = "local-embed")]

use async_trait::async_trait;
use sha2::{Digest, Sha256};

use crate::embeddings::Embedder;
use crate::types::EmbeddingConfig;
use crate::utils::error::{Mem0Error, Result};

/// On-device embedder.
///
/// When `model_path` is `None`, it uses a deterministic hash-based fallback.
/// Set `model_path` (and implement the tokenizer hook) to route through ONNX
/// Runtime.
pub struct LocalEmbedder {
    dimension: u32,
    #[allow(dead_code)]
    model_path: Option<String>,
}

impl LocalEmbedder {
    /// Build from an [`EmbeddingConfig`]. Honors `embedding_dims` and a
    /// `modelPath`/`model` string for the ONNX file location.
    pub fn new(config: &EmbeddingConfig) -> Result<Self> {
        let dimension = config
            .embedding_dims
            .ok_or_else(|| Mem0Error::config("`embedder.config.embedding_dims` is required"))?;
        let model_path = config
            .model
            .as_ref()
            .and_then(|m| match m {
                crate::types::ModelSpec::Named(s) => Some(s.clone()),
                crate::types::ModelSpec::Custom(_) => None,
            })
            .or_else(|| {
                config
                    .model_properties
                    .as_ref()
                    .and_then(|p| p.get("modelPath"))
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
            });
        Ok(Self {
            dimension,
            model_path,
        })
    }

    /// Construct with an explicit dimension (test convenience).
    pub fn with_dimension(dimension: u32) -> Self {
        Self {
            dimension,
            model_path: None,
        }
    }
}

#[async_trait]
impl Embedder for LocalEmbedder {
    async fn embed(&self, text: &str) -> Result<Vec<f32>> {
        // Fallback path: deterministic hash-based encoding. Replace this block
        // with an `ort::Session::run` + tokenizer pass when a real model is
        // configured (see module docs).
        if self.model_path.is_some() {
            return Err(Mem0Error::Embedding(
                "ONNX model session wiring is not compiled into this build; \
                 the local-embed module ships a fallback encoder. Provide a \
                 tokenizer + wire ort::Session in embeddings/local.rs."
                    .into(),
            ));
        }
        Ok(encode_fallback(text, self.dimension))
    }
}

/// Deterministic fallback encoder (mirrors [`crate::embeddings::MockEmbedder`]).
fn encode_fallback(text: &str, dimension: u32) -> Vec<f32> {
    let dim = dimension.max(1) as usize;
    let mut v = vec![0.0f32; dim];
    let lower = text.to_lowercase();
    let tokens: Vec<&str> = lower.split_whitespace().collect();
    if tokens.is_empty() {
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
        for chunk in digest.chunks_exact(4) {
            let slot = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize % dim;
            v[slot] += (chunk[0] as f32) / 255.0;
        }
    }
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
    async fn fallback_is_deterministic() {
        let e = LocalEmbedder::with_dimension(64);
        let a = e.embed("hello world").await.unwrap();
        let b = e.embed("hello world").await.unwrap();
        assert_eq!(a, b);
    }
}
