//! OpenAI-compatible embedding provider.
//!
//! 1:1 port of: [`mem0-ts/oss/src/embeddings/openai.ts`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/embeddings/openai.ts)
//!
//! Speaks the standard OpenAI `/v1/embeddings` schema, so any compatible
//! endpoint works by setting `base_url`: OpenAI, Ollama (`/v1`), LMStudio
//! (`/v1`), vLLM, LocalAI, OpenRouter, Google's Gemini OpenAI-compat endpoint, etc.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::time::Duration;

use crate::embeddings::Embedder;
use crate::types::EmbeddingConfig;
use crate::utils::error::{Mem0Error, Result};

const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";
const DEFAULT_MODEL: &str = "text-embedding-3-small";
const MAX_BATCH: usize = 100;

/// OpenAI-compatible embedder (mirrors `OpenAIEmbedder`).
#[derive(Debug)]
pub struct OpenAiEmbedder {
    client: reqwest::Client,
    base_url: String,
    api_key: Option<String>,
    model: String,
    embedding_dims: Option<u32>,
}

impl OpenAiEmbedder {
    /// Construct from an [`EmbeddingConfig`].
    pub fn new(config: &EmbeddingConfig) -> Result<Self> {
        let base_url = config
            .base_url
            .clone()
            .or_else(|| config.url.clone())
            .unwrap_or_else(|| DEFAULT_BASE_URL.to_string())
            .trim_end_matches('/')
            .to_string();
        let model = config
            .model
            .as_ref()
            .and_then(|m| m.name())
            .unwrap_or(DEFAULT_MODEL)
            .to_string();

        let mut builder = reqwest::Client::builder();
        if let Some(t) = config
            .model_properties
            .as_ref()
            .and_then(|m| m.get("timeout"))
            .and_then(|v| v.as_u64())
        {
            builder = builder.timeout(Duration::from_millis(t));
        }
        let client = builder.build().map_err(Mem0Error::from)?;

        Ok(Self {
            client,
            base_url,
            api_key: config.api_key.clone(),
            model,
            embedding_dims: config.embedding_dims,
        })
    }

    fn endpoint(&self) -> String {
        format!("{}/embeddings", self.base_url)
    }

    async fn embed_inputs(&self, inputs: Vec<String>) -> Result<Vec<Vec<f32>>> {
        let body = EmbeddingsRequest {
            model: &self.model,
            input: &inputs,
            encoding_format: "float",
            dimensions: self.embedding_dims,
        };
        let mut req = self.client.post(self.endpoint()).json(&body);
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }
        let resp = req.send().await.map_err(Mem0Error::from)?;
        let status = resp.status();
        let text = resp.text().await.map_err(Mem0Error::from)?;
        if !status.is_success() {
            return Err(Mem0Error::Embedding(format!(
                "embeddings request failed ({status}): {text}"
            )));
        }
        let parsed: EmbeddingsResponse = serde_json::from_str(&text).map_err(Mem0Error::from)?;
        // Restore server ordering by `index`.
        let mut data = parsed.data;
        data.sort_by_key(|d| d.index);
        Ok(data.into_iter().map(|d| d.embedding).collect())
    }
}

#[async_trait]
impl Embedder for OpenAiEmbedder {
    async fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let mut out = self.embed_inputs(vec![text.to_string()]).await?;
        Ok(out.remove(0))
    }

    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let mut all = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(MAX_BATCH) {
            let mut part = self.embed_inputs(chunk.to_vec()).await?;
            all.append(&mut part);
        }
        Ok(all)
    }
}

#[derive(Serialize)]
struct EmbeddingsRequest<'a> {
    model: &'a str,
    input: &'a [String],
    encoding_format: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    dimensions: Option<u32>,
}

#[derive(Deserialize)]
struct EmbeddingsResponse {
    data: Vec<EmbeddingData>,
}

#[derive(Deserialize)]
struct EmbeddingData {
    embedding: Vec<f32>,
    index: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn builds_with_defaults() {
        let e = OpenAiEmbedder::new(&EmbeddingConfig::default()).unwrap();
        assert_eq!(e.base_url, DEFAULT_BASE_URL);
        assert_eq!(e.model, DEFAULT_MODEL);
        assert!(e.api_key.is_none());
    }

    #[test]
    fn honors_custom_base_url_and_model() {
        let cfg = EmbeddingConfig {
            base_url: Some("http://localhost:11434/v1/".into()),
            model: Some("nomic-embed".into()),
            ..Default::default()
        };
        let e = OpenAiEmbedder::new(&cfg).unwrap();
        assert_eq!(e.base_url, "http://localhost:11434/v1"); // trailing slash trimmed
        assert_eq!(e.model, "nomic-embed");
    }

    #[test]
    fn deserializes_openai_response() {
        let payload = json!({
            "data": [
                { "embedding": [0.1, 0.2], "index": 1 },
                { "embedding": [0.3, 0.4], "index": 0 }
            ]
        });
        let parsed: EmbeddingsResponse = serde_json::from_value(payload).unwrap();
        let mut data = parsed.data;
        data.sort_by_key(|d| d.index);
        assert_eq!(data[0].index, 0);
    }
}
