//! Provider factories.
//!
//! 1:1 port of: [`mem0-ts/oss/src/utils/factory.ts`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/utils/factory.ts)
//!
//! The TS factory switches over dozens of provider classes. In this port the
//! OpenAI-compatible client covers OpenAI-compatible endpoints and Ollama via
//! explicit `base_url`, so the switch is much smaller. Anthropic is the only
//! genuinely different spec and gets its own branch.

use crate::embeddings::{Embedder, MockEmbedder, OpenAiEmbedder};
use crate::llms::{AnthropicLlm, Llm, MockLlm, OpenAiLlm};
use crate::storage::{DummyHistoryManager, HistoryManager, MemoryHistoryManager, SqliteManager};
use crate::types::{EmbeddingConfig, HistoryStoreConfig, LlmConfig, VectorStoreConfig};
use crate::utils::error::{Mem0Error, Result};
use crate::vector_stores::{MemoryVectorStore, VectorStore};

/// Embedder factory (mirrors `EmbedderFactory`).
pub struct EmbedderFactory;

impl EmbedderFactory {
    /// Instantiate an embedder by provider name.
    pub fn create(provider: &str, config: EmbeddingConfig) -> Result<Box<dyn Embedder>> {
        match provider.to_ascii_lowercase().as_str() {
            "openai" | "ollama" => Ok(Box::new(OpenAiEmbedder::new(&config)?)),
            "mock" => Ok(Box::new(MockEmbedder::default())),
            #[cfg(feature = "local-embed")]
            "local" => Ok(Box::new(crate::embeddings::LocalEmbedder::new(&config)?)),
            other => Err(Mem0Error::config(format!(
                "Unsupported embedder provider: {other}"
            ))),
        }
    }
}

/// LLM factory (mirrors `LLMFactory`).
pub struct LlmFactory;

impl LlmFactory {
    /// Instantiate an LLM by provider name.
    pub fn create(provider: &str, config: LlmConfig) -> Result<Box<dyn Llm>> {
        match provider.to_ascii_lowercase().as_str() {
            "openai" | "openai_structured" | "ollama" | "groq" | "openrouter" | "gemini"
            | "google" => Ok(Box::new(OpenAiLlm::new(&config)?)),
            "anthropic" => Ok(Box::new(AnthropicLlm::new(&config)?)),
            "mock" => Ok(Box::new(MockLlm::default())),
            other => Err(Mem0Error::config(format!(
                "Unsupported LLM provider: {other}"
            ))),
        }
    }
}

/// Vector store factory (mirrors `VectorStoreFactory`).
pub struct VectorStoreFactory;

impl VectorStoreFactory {
    /// Instantiate a vector store by provider name.
    pub fn create(provider: &str, config: VectorStoreConfig) -> Result<Box<dyn VectorStore>> {
        match provider.to_ascii_lowercase().as_str() {
            "memory" => Ok(Box::new(MemoryVectorStore::try_new(&config)?)),
            #[cfg(feature = "persistent")]
            "redb" => Ok(Box::new(crate::vector_stores::RedbVectorStore::new(
                &config,
            )?)),
            other => Err(Mem0Error::config(format!(
                "Unsupported vector store provider: {other}"
            ))),
        }
    }
}

/// History store factory (mirrors `HistoryManagerFactory`).
pub struct HistoryManagerFactory;

impl HistoryManagerFactory {
    /// Instantiate a history store by provider name.
    pub fn create(provider: &str, config: &HistoryStoreConfig) -> Result<Box<dyn HistoryManager>> {
        match provider.to_ascii_lowercase().as_str() {
            "sqlite" => {
                let path = config.config.history_db_path.as_deref().ok_or_else(|| {
                    Mem0Error::config(
                        "`history_store.config.history_db_path` is required for sqlite history",
                    )
                })?;
                Ok(Box::new(SqliteManager::new(path)?))
            }
            "memory" => Ok(Box::new(MemoryHistoryManager::default())),
            "dummy" => Ok(Box::new(DummyHistoryManager)),
            other => Err(Mem0Error::config(format!(
                "Unsupported history store provider: {other}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_openai_embedder() {
        let _e = EmbedderFactory::create(
            "openai",
            EmbeddingConfig {
                base_url: Some("https://api.openai.com/v1".into()),
                model: Some("text-embedding-3-small".into()),
                ..Default::default()
            },
        )
        .unwrap();
    }

    #[test]
    fn ollama_requires_explicit_base_url() {
        assert!(EmbedderFactory::create(
            "ollama",
            EmbeddingConfig {
                model: Some("nomic-embed-text".into()),
                ..Default::default()
            }
        )
        .is_err());
    }

    #[test]
    fn unknown_embedder_errors() {
        assert!(EmbedderFactory::create("nope", EmbeddingConfig::default()).is_err());
    }

    #[test]
    fn creates_llms() {
        let _ = LlmFactory::create(
            "openai",
            LlmConfig {
                base_url: Some("https://api.openai.com/v1".into()),
                model: Some("gpt-5-mini".into()),
                ..Default::default()
            },
        )
        .unwrap();
        let _ = LlmFactory::create(
            "groq",
            LlmConfig {
                base_url: Some("https://api.groq.com/openai/v1".into()),
                model: Some("llama-3.1-8b-instant".into()),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(LlmFactory::create("unknown", LlmConfig::default()).is_err());
    }

    #[test]
    fn anthropic_requires_key() {
        std::env::remove_var("ANTHROPIC_API_KEY");
        assert!(LlmFactory::create("anthropic", LlmConfig::default()).is_err());
    }

    #[test]
    fn creates_memory_vector_store() {
        let _ = VectorStoreFactory::create(
            "memory",
            VectorStoreConfig {
                dimension: Some(8),
                db_path: Some(":memory:".into()),
                ..Default::default()
            },
        )
        .unwrap();
    }

    #[test]
    fn creates_sqlite_history() {
        let cfg = HistoryStoreConfig {
            provider: "sqlite".into(),
            config: crate::types::HistoryStoreConnection {
                history_db_path: Some(":memory:".into()),
                ..Default::default()
            },
        };
        let _ = HistoryManagerFactory::create("sqlite", &cfg).unwrap();
    }
}
