//! Default configuration values.
//!
//! 1:1 port of: [`mem0-ts/oss/src/config/defaults.ts`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/config/defaults.ts)
//!
//! The only adaptation is reading `OPENAI_API_KEY` via [`std::env::var`] instead
//! of `process.env.OPENAI_API_KEY`; the fallback to an empty string is identical.

use once_cell::sync::Lazy;

use crate::types::{
    EmbeddingConfig, HistoryStoreConfig, HistoryStoreConnection, LlmConfig, MemoryConfig,
    ModelSpec, ProviderConfig, VectorStoreConfig,
};

/// Reads the OpenAI API key from the environment, defaulting to `""` exactly
/// like the TS `process.env.OPENAI_API_KEY || ""`.
fn openai_api_key() -> String {
    std::env::var("OPENAI_API_KEY").unwrap_or_default()
}

/// The fully-resolved default configuration, equivalent to
/// `DEFAULT_MEMORY_CONFIG` in the TS source.
///
/// Constructed lazily so the env lookup happens on first access (and is
/// re-evaluated if the env var is set later in the same process — matching TS
/// semantics where the constant is evaluated at module load).
pub fn default_memory_config() -> MemoryConfig {
    let api_key = openai_api_key();
    MemoryConfig {
        version: Some(DEFAULT_VERSION.to_string()),
        embedder: ProviderConfig {
            provider: "openai".to_string(),
            config: EmbeddingConfig {
                api_key: Some(api_key.clone()),
                model: Some(ModelSpec::Named("text-embedding-3-small".to_string())),
                ..Default::default()
            },
        },
        vector_store: ProviderConfig {
            provider: "memory".to_string(),
            config: VectorStoreConfig {
                collection_name: Some("memories".to_string()),
                dimension: Some(1536),
                ..Default::default()
            },
        },
        llm: ProviderConfig {
            provider: "openai".to_string(),
            config: LlmConfig {
                base_url: Some("https://api.openai.com/v1".to_string()),
                api_key: Some(api_key),
                model: Some(ModelSpec::Named("gpt-5-mini".to_string())),
                model_properties: None,
                ..Default::default()
            },
        },
        history_store: Some(HistoryStoreConfig {
            provider: "sqlite".to_string(),
            config: HistoryStoreConnection {
                history_db_path: Some("memory.db".to_string()),
                ..Default::default()
            },
        }),
        disable_history: Some(false),
        history_db_path: Some("memory.db".to_string()),
        custom_instructions: None,
    }
}

/// The version string baked into the default config.
pub const DEFAULT_VERSION: &str = "v1.1";

/// Lazily-initialized snapshot of the default config.
///
/// Exposed for callers that want a cheap `&MemoryConfig` clone source.
pub static DEFAULT_MEMORY_CONFIG: Lazy<MemoryConfig> = Lazy::new(default_memory_config);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_ts_source() {
        let cfg = default_memory_config();
        assert_eq!(cfg.version.as_deref(), Some("v1.1"));
        assert_eq!(cfg.embedder.provider, "openai");
        assert_eq!(
            cfg.embedder.config.model.as_ref().and_then(|m| m.name()),
            Some("text-embedding-3-small")
        );
        assert_eq!(cfg.vector_store.provider, "memory");
        assert_eq!(
            cfg.vector_store.config.collection_name.as_deref(),
            Some("memories")
        );
        assert_eq!(cfg.vector_store.config.dimension, Some(1536));
        assert_eq!(cfg.llm.provider, "openai");
        assert_eq!(
            cfg.llm.config.base_url.as_deref(),
            Some("https://api.openai.com/v1")
        );
        assert_eq!(
            cfg.llm.config.model.as_ref().and_then(|m| m.name()),
            Some("gpt-5-mini")
        );
        let history = cfg.history_store.unwrap();
        assert_eq!(history.provider, "sqlite");
        assert_eq!(history.config.history_db_path.as_deref(), Some("memory.db"));
    }

    #[test]
    fn openai_key_defaults_to_empty_when_unset() {
        // NOTE: we cannot reliably mutate the process env in a parallel test
        // suite, so only assert the "unset → empty" contract via the helper.
        std::env::remove_var("OPENAI_API_KEY");
        assert_eq!(openai_api_key(), "");
    }
}
