//! Embedding provider trait.
//!
//! 1:1 port of: [`mem0-ts/oss/src/embeddings/base.ts`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/embeddings/base.ts)

use async_trait::async_trait;

use crate::utils::error::Result;

/// The embedding contract every provider (`openai`, `ollama`, `google`, ...)
/// implements. Also implemented by the mock embedder used in tests.
#[async_trait]
pub trait Embedder: Send + Sync {
    /// Embed a single text into a vector.
    ///
    /// Mirrors `embed(text): Promise<number[]>`.
    async fn embed(&self, text: &str) -> Result<Vec<f32>>;

    /// Embed a batch of texts.
    ///
    /// Mirrors `embedBatch(texts): Promise<number[][]>`. The default
    /// implementation forwards to [`Embedder::embed`] one-by-one; providers may
    /// override it with a true batched endpoint.
    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(texts.len());
        for t in texts {
            out.push(self.embed(t).await?);
        }
        Ok(out)
    }
}
