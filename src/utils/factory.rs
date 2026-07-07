//! Provider factories.
//!
//! 1:1 port of: [`mem0-ts/oss/src/utils/factory.ts`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/utils/factory.ts)
//!
//! The TS factory switches over dozens of provider classes. In this port the
//! OpenAI-compatible client covers OpenAI / Ollama / LMStudio / Groq /
//! OpenRouter / Gemini (OpenAI-compat) / vLLM / LocalAI via `base_url`, so the
//! switch is much smaller. Anthropic is the only genuinely different spec and
//! gets its own branch.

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
    pub fn create(provider: &str, mut config: EmbeddingConfig) -> Result<Box<dyn Embedder>> {
        match provider.to_ascii_lowercase().as_str() {
            "openai" => Ok(Box::new(OpenAiEmbedder::new(&config)?)),
            // OpenAI-compatible local servers. Default their base URL when the
            // caller didn't supply one.
            "ollama" => {
                default_local_base(&mut config, "http://localhost:11434/v1");
                Ok(Box::new(OpenAiEmbedder::new(&config)?))
            }
            "lmstudio" => {
                default_local_base(&mut config, "http://localhost:1234/v1");
                Ok(Box::new(OpenAiEmbedder::new(&config)?))
            }
            "mock" => Ok(Box::new(MockEmbedder::default())),
            #[cfg(feature = "local-embed")]
            "local" => Ok(Box::new(crate::embeddings::LocalEmbedder::new(&config))),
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
    pub fn create(provider: &str, mut config: LlmConfig) -> Result<Box<dyn Llm>> {
        match provider.to_ascii_lowercase().as_str() {
            "openai" | "openai_structured" => Ok(Box::new(OpenAiLlm::new(&config)?)),
            // All OpenAI-compatible providers route through the OpenAI client.
            "ollama" => {
                default_local_llm_base(&mut config, "http://localhost:11434/v1");
                Ok(Box::new(OpenAiLlm::new(&config)?))
            }
            "lmstudio" => {
                default_local_llm_base(&mut config, "http://localhost:1234/v1");
                Ok(Box::new(OpenAiLlm::new(&config)?))
            }
            "groq" => {
                default_local_llm_base(&mut config, "https://api.groq.com/openai/v1");
                Ok(Box::new(OpenAiLlm::new(&config)?))
            }
            "openrouter" => {
                default_local_llm_base(&mut config, "https://openrouter.ai/api/v1");
                Ok(Box::new(OpenAiLlm::new(&config)?))
            }
            "gemini" | "google" => {
                default_local_llm_base(
                    &mut config,
                    "https://generativelanguage.googleapis.com/v1beta/openai",
                );
                Ok(Box::new(OpenAiLlm::new(&config)?))
            }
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
                let path = config
                    .config
                    .history_db_path
                    .as_deref()
                    .unwrap_or("memory.db");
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

fn default_local_base(config: &mut EmbeddingConfig, default_url: &str) {
    if config.base_url.is_none() && config.url.is_none() {
        config.base_url = Some(default_url.to_string());
    }
}

fn default_local_llm_base(config: &mut LlmConfig, default_url: &str) {
    if config.base_url.is_none() && config.url.is_none() {
        config.base_url = Some(default_url.to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_openai_embedder() {
        let _e = EmbedderFactory::create("openai", EmbeddingConfig::default()).unwrap();
    }

    #[test]
    fn ollama_defaults_its_base_url() {
        let mut cfg = EmbeddingConfig::default();
        let _e = EmbedderFactory::create("ollama", cfg.clone()).unwrap();
        // The embedder copy gets a base_url; the caller's cfg is untouched
        // (factories take ownership), so just confirm no error path.
        cfg.api_key = Some("k".into());
        assert!(EmbedderFactory::create("ollama", cfg).is_ok());
    }

    #[test]
    fn unknown_embedder_errors() {
        assert!(EmbedderFactory::create("nope", EmbeddingConfig::default()).is_err());
    }

    #[test]
    fn creates_llms() {
        let _ = LlmFactory::create("openai", LlmConfig::default()).unwrap();
        let _ = LlmFactory::create("groq", LlmConfig::default()).unwrap();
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
