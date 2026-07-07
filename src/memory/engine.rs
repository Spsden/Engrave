//! The memory-management engine.
//!
//! 1:1 port of: [`mem0-ts/oss/src/memory/index.ts`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/memory/index.ts)
//!
//! This is the `Memory` class: the additive-extraction add pipeline, hybrid
//! search (semantic + BM25 + entity boost), get/update/delete/reset/getAll, and
//! the entity-linking graph. Telemetry/notice call-sites are inert.

use md5::{Digest, Md5};
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use tokio::sync::OnceCell;

use crate::config::{ConfigManager, PartialMemoryConfig};
use crate::embeddings::Embedder;
use crate::llms::{GenerateOptions, Llm, SimpleMessage};
use crate::memory::types::{
    AddMemoryOptions, DeleteAllMemoryOptions, GetAllMemoryOptions, SearchMemoryOptions,
    UpdateProjectOptions,
};
use crate::prompts::{
    generate_additive_extraction_prompt, parse_additive_extraction, AdditiveExtractionInputs,
    ADDITIVE_EXTRACTION_PROMPT, AGENT_CONTEXT_SUFFIX,
};
use crate::storage::HistoryManager;
use crate::types::{
    MemoryConfig, MemoryItem, Message, SearchFilters, SearchResult, VectorStoreResult,
};
use crate::utils::entity_extraction::{extract_entities, extract_entities_batch, EntityType};
use crate::utils::error::{Mem0Error, Result};
use crate::utils::factory::{
    EmbedderFactory, HistoryManagerFactory, LlmFactory, VectorStoreFactory,
};
use crate::utils::lemmatization::lemmatize_for_bm25;
use crate::utils::notices;
use crate::utils::scoring::{
    get_bm25_params, normalize_bm25, score_and_rank, SemanticCandidate, ENTITY_BOOST_WEIGHT,
};
use crate::utils::sqlite::get_default_vector_store_db_path;
use crate::utils::telemetry;
use crate::vector_stores::VectorStore;

/// Entity params that must be passed via `filters`, never top-level.
const ENTITY_PARAMS: &[&str] = &[
    "user_id", "agent_id", "run_id", "userId", "agentId", "runId",
];

const PAYLOAD_KEYS_EXCLUDED_FROM_META: &[&str] = &[
    "user_id",
    "agent_id",
    "run_id",
    "hash",
    "data",
    "createdAt",
    "updatedAt",
    "textLemmatized",
    "attributedTo",
];

/// The memory engine (mirrors the TS `Memory` class).
pub struct Memory {
    config: MemoryConfig,
    custom_instructions: Option<String>,
    embedder: Arc<dyn Embedder>,
    llm: Arc<dyn Llm>,
    db: Arc<dyn HistoryManager>,
    collection_name: Option<String>,
    #[allow(dead_code)]
    api_version: String,
    telemetry_id: std::sync::Mutex<String>,
    /// Dimension auto-detected by probing the embedder, when the user did not
    /// pin one in `vectorStore.config.dimension`.
    dimension_override: std::sync::Mutex<Option<u32>>,
    vector_store: OnceCell<Arc<dyn VectorStore>>,
    entity_store: OnceCell<Arc<dyn VectorStore>>,
}

impl Memory {
    /// Construct from a partial (user) configuration. Mirrors `new Memory(config)`.
    pub fn new(config: PartialMemoryConfig) -> Result<Self> {
        let merged = ConfigManager::merge_config(config)?;
        Self::from_merged(merged, None, None, None)
    }

    /// Construct from a raw JSON config dict. Mirrors `Memory.fromConfig`.
    pub fn from_config(value: Value) -> Result<Self> {
        let partial = PartialMemoryConfig::from_json(value)?;
        Self::new(partial)
    }

    /// Build from an already-merged config, optionally injecting providers
    /// (used by tests and benchmarks to wire mock LLM/embedder and a chosen
    /// history store; also a dependency-injection seam for FFI embedders).
    pub fn from_merged(
        config: MemoryConfig,
        inject_embedder: Option<Arc<dyn Embedder>>,
        inject_llm: Option<Arc<dyn Llm>>,
        inject_db: Option<Arc<dyn HistoryManager>>,
    ) -> Result<Self> {
        let embedder = inject_embedder.unwrap_or_else(|| {
            Arc::from(
                EmbedderFactory::create(&config.embedder.provider, config.embedder.config.clone())
                    .expect("embedder factory failed"),
            )
        });
        let llm = inject_llm.unwrap_or_else(|| {
            Arc::from(
                LlmFactory::create(&config.llm.provider, config.llm.config.clone())
                    .expect("LLM factory failed"),
            )
        });
        let db = inject_db.unwrap_or_else(|| {
            let hs =
                config
                    .history_store
                    .clone()
                    .unwrap_or_else(|| crate::types::HistoryStoreConfig {
                        provider: "sqlite".into(),
                        config: crate::types::HistoryStoreConnection {
                            history_db_path: Some("memory.db".into()),
                            ..Default::default()
                        },
                    });
            Arc::from(
                HistoryManagerFactory::create(&hs.provider, &hs).expect("history factory failed"),
            )
        });

        let collection_name = config.vector_store.config.collection_name.clone();
        let api_version = config.version.clone().unwrap_or_else(|| "v1.0".to_string());

        // If the user didn't pin a dimension, we leave it unset so the
        // auto-initializer can probe the embedder for it.
        Ok(Self {
            config,
            custom_instructions: None,
            embedder,
            llm,
            db,
            collection_name,
            api_version,
            telemetry_id: std::sync::Mutex::new("anonymous".to_string()),
            dimension_override: std::sync::Mutex::new(None),
            vector_store: OnceCell::new(),
            entity_store: OnceCell::new(),
        })
    }

    /// Expose the merged configuration (read-only).
    pub fn config(&self) -> &MemoryConfig {
        &self.config
    }

    // -----------------------------------------------------------------
    // Initialization (mirrors `_autoInitialize` / `_ensureInitialized`)
    // -----------------------------------------------------------------

    async fn ensure_initialized(&self) -> Result<()> {
        self.vector_store
            .get_or_try_init(|| async { self.auto_initialize().await })
            .await
            .map(|arc| arc.clone())
            .map(|_| ())
    }

    async fn auto_initialize(&self) -> Result<Arc<dyn VectorStore>> {
        // Resolve the dimension: explicit config wins, else probe the embedder.
        let dim = match self.config.vector_store.config.dimension {
            Some(d) => Some(d),
            None => {
                let probed = self
                    .embedder
                    .embed("dimension probe")
                    .await
                    .map(|v| v.len() as u32)
                    .map_err(|e| {
                        Mem0Error::Initialization(format!(
                            "Failed to auto-detect embedding dimension from provider '{}': {}. \
                             Please set 'dimension' in vectorStore.config or 'embeddingDims' in \
                             embedder.config explicitly.",
                            self.config.embedder.provider, e
                        ))
                    })?;
                if let Ok(mut guard) = self.dimension_override.lock() {
                    *guard = Some(probed);
                }
                Some(probed)
            }
        };

        let mut vs_config = self.config.vector_store.config.clone();
        if vs_config.dimension.is_none() {
            vs_config.dimension = dim;
        }
        let store = VectorStoreFactory::create(&self.config.vector_store.provider, vs_config)?;
        let store: Arc<dyn VectorStore> = Arc::from(store);
        store.initialize().await?;
        self.initialize_telemetry(&store).await;
        Ok(store)
    }

    async fn initialize_telemetry(&self, _store: &Arc<dyn VectorStore>) {
        // Telemetry is inert; ensure a stable anonymous id is set.
        if let Ok(mut id) = self.telemetry_id.lock() {
            if id.is_empty() {
                *id = "anonymous".to_string();
            }
        }
    }

    async fn get_entity_store(&self) -> Result<Arc<dyn VectorStore>> {
        self.entity_store
            .get_or_try_init(|| async { self.build_entity_store().await })
            .await
            .map(|arc| arc.clone())
    }

    async fn build_entity_store(&self) -> Result<Arc<dyn VectorStore>> {
        let mut entity_config = self.config.vector_store.config.clone();
        let entity_collection = format!(
            "{}_entities",
            self.collection_name.as_deref().unwrap_or("memories")
        );
        entity_config.collection_name = Some(entity_collection);
        if self.config.vector_store.provider == "memory" {
            let base_path = entity_config.db_path.clone().unwrap_or_else(|| {
                get_default_vector_store_db_path()
                    .to_string_lossy()
                    .into_owned()
            });
            entity_config.db_path = Some(entity_db_path(&base_path));
        }
        if entity_config.dimension.is_none() {
            entity_config.dimension = self.resolved_dimension();
        }
        let store = VectorStoreFactory::create(&self.config.vector_store.provider, entity_config)?;
        let store: Arc<dyn VectorStore> = Arc::from(store);
        store.initialize().await?;
        Ok(store)
    }

    fn resolved_dimension(&self) -> Option<u32> {
        if let Some(d) = self.config.vector_store.config.dimension {
            return Some(d);
        }
        if let Ok(guard) = self.dimension_override.lock() {
            return *guard;
        }
        None
    }

    fn session_filters_from_payload(&self, payload: &Map<String, Value>) -> SearchFilters {
        let mut f = SearchFilters::default();
        if let Some(u) = payload.get("user_id").and_then(|v| v.as_str()) {
            f.user_id = Some(u.to_string());
        }
        if let Some(a) = payload.get("agent_id").and_then(|v| v.as_str()) {
            f.agent_id = Some(a.to_string());
        }
        if let Some(r) = payload.get("run_id").and_then(|v| v.as_str()) {
            f.run_id = Some(r.to_string());
        }
        f
    }

    fn normalize_entity_text(&self, value: &str) -> String {
        value
            .trim()
            .to_lowercase()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn build_session_scope(&self, filters: &SearchFilters) -> String {
        let mut parts: Vec<String> = Vec::new();
        for key in ["agent_id", "run_id", "user_id"] {
            let val = match key {
                "agent_id" => filters.agent_id.as_deref(),
                "run_id" => filters.run_id.as_deref(),
                "user_id" => filters.user_id.as_deref(),
                _ => None,
            };
            if let Some(v) = val {
                parts.push(format!("{key}={v}"));
            }
        }
        parts.join("&")
    }

    async fn capture_event(&self, _method: &str) {
        // Inert telemetry: kept as a no-op call-site for parity.
        let _ = telemetry::is_telemetry_enabled();
    }

    // -----------------------------------------------------------------
    // add()
    // -----------------------------------------------------------------

    /// Add messages to memory. Mirrors `Memory.add`.
    pub async fn add(
        &self,
        messages: MessageInput,
        options: AddMemoryOptions,
    ) -> Result<SearchResult> {
        if options.timestamp.is_some() {
            return Err(Mem0Error::invalid_args(
                notices::get_temporal_feature_error_message(true).await,
            ));
        }

        let messages = messages.into_messages()?;

        // Validate entity ids.
        let user_id = validate_and_trim_entity_id(options.entity.user_id.as_deref(), "userId")?;
        let agent_id = validate_and_trim_entity_id(options.entity.agent_id.as_deref(), "agentId")?;
        let run_id = validate_and_trim_entity_id(options.entity.run_id.as_deref(), "runId")?;

        let mut metadata = options.metadata.clone().unwrap_or_default();
        let mut filters = options.filters.clone().unwrap_or_default();
        if let Some(u) = &user_id {
            filters.user_id = Some(u.clone());
            metadata.insert("user_id".into(), Value::String(u.clone()));
        }
        if let Some(a) = &agent_id {
            filters.agent_id = Some(a.clone());
            metadata.insert("agent_id".into(), Value::String(a.clone()));
        }
        if let Some(r) = &run_id {
            filters.run_id = Some(r.clone());
            metadata.insert("run_id".into(), Value::String(r.clone()));
        }

        if filters.user_id.is_none() && filters.agent_id.is_none() && filters.run_id.is_none() {
            return Err(Mem0Error::invalid_args(
                "One of the filters: userId, agentId or runId is required!",
            ));
        }

        let infer = options.infer.unwrap_or(true);

        self.ensure_initialized().await?;
        self.capture_event("add").await;

        let result = self
            .add_to_vector_store(&messages, metadata, &filters, infer)
            .await?;

        Ok(SearchResult { results: result })
    }

    async fn add_to_vector_store(
        &self,
        messages: &[Message],
        metadata: Map<String, Value>,
        filters: &SearchFilters,
        infer: bool,
    ) -> Result<Vec<MemoryItem>> {
        if !infer {
            let mut returned: Vec<MemoryItem> = Vec::new();
            for message in messages {
                if message.role == "system" {
                    continue;
                }
                let memory_id = self
                    .create_memory(
                        &message.content_str().to_string(),
                        &HashMap::new(),
                        metadata.clone(),
                    )
                    .await?;
                returned.push(MemoryItem {
                    id: memory_id,
                    memory: message.content_str().to_string(),
                    metadata: Some(single_map("event", Value::String("ADD".into()))),
                    ..Default::default()
                });
            }
            return Ok(returned);
        }

        // Phase 0: context gathering.
        let session_scope = self.build_session_scope(filters);
        let mut last_messages: Vec<(String, String)> = Vec::new();
        match self.db.get_last_messages(&session_scope, Some(10)).await {
            Ok(msgs) => {
                for m in msgs {
                    last_messages.push((m.role, m.content));
                }
            }
            Err(_) => { /* getLastMessages unsupported — proceed */ }
        }

        let parsed_messages: String = messages
            .iter()
            .map(|m| format!("{}: {}", m.role, m.content_str()))
            .collect::<Vec<_>>()
            .join("\n");

        // Phase 1: existing memory retrieval.
        let query_embedding = self.embedder.embed(&parsed_messages).await?;
        let existing_results = self
            .vector_store()
            .search(query_embedding, Some(10), Some(filters.clone()))
            .await?;

        let existing_memories: Vec<(String, String)> = existing_results
            .iter()
            .enumerate()
            .map(|(idx, r)| {
                (
                    idx.to_string(),
                    r.payload
                        .get("data")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                )
            })
            .collect();

        // Phase 2: LLM extraction.
        let is_agent_scoped = filters.agent_id.is_some() && filters.user_id.is_none();
        let system_prompt = if is_agent_scoped {
            format!("{}{}", ADDITIVE_EXTRACTION_PROMPT, AGENT_CONTEXT_SUFFIX)
        } else {
            ADDITIVE_EXTRACTION_PROMPT.to_string()
        };
        let user_prompt = generate_additive_extraction_prompt(&AdditiveExtractionInputs {
            existing_memories: &existing_memories,
            new_messages: Some(&parsed_messages),
            last_k_messages: &last_messages,
            custom_instructions: self.custom_instructions.as_deref(),
            current_date: None,
            observation_date: None,
        });

        let response = match self
            .llm
            .generate_response(
                vec![
                    SimpleMessage {
                        role: "system".into(),
                        content: system_prompt,
                    },
                    SimpleMessage {
                        role: "user".into(),
                        content: user_prompt,
                    },
                ],
                Some(GenerateOptions::response_format_json()),
            )
            .await
        {
            Ok(v) => v,
            Err(_) => return Ok(Vec::new()),
        };

        let response_text = match response {
            Value::String(s) => s,
            other => other.to_string(),
        };

        let extracted = match parse_additive_extraction(&response_text) {
            Ok(p) => p.memory,
            Err(_) => Vec::new(),
        };

        if extracted.is_empty() {
            let _ = self.save_turn_messages(messages, &session_scope).await;
            return Ok(Vec::new());
        }

        // Phase 3: batch embed all extracted memory texts.
        let mem_texts: Vec<String> = extracted
            .iter()
            .map(|m| m.text.clone())
            .filter(|t| !t.is_empty())
            .collect();
        let mut embed_map: HashMap<String, Vec<f32>> = HashMap::new();
        match self.embedder.embed_batch(&mem_texts).await {
            Ok(vecs) => {
                for (text, vec_) in mem_texts.iter().zip(vecs.into_iter()) {
                    embed_map.insert(text.clone(), vec_);
                }
            }
            Err(_) => {
                for text in &mem_texts {
                    if let Ok(v) = self.embedder.embed(text).await {
                        embed_map.insert(text.clone(), v);
                    }
                }
            }
        }

        // Phase 4-5: hash dedup.
        let existing_hashes: HashSet<String> = existing_results
            .iter()
            .filter_map(|r| {
                r.payload
                    .get("hash")
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
            })
            .collect();

        struct Record {
            memory_id: String,
            text: String,
            embedding: Vec<f32>,
            payload: Map<String, Value>,
        }
        let mut records: Vec<Record> = Vec::new();
        let mut seen_hashes: HashSet<String> = HashSet::new();

        for mem in &extracted {
            let text = &mem.text;
            if text.is_empty() || !embed_map.contains_key(text) {
                continue;
            }
            let mem_hash = md5_hex(text);
            if existing_hashes.contains(&mem_hash) || seen_hashes.contains(&mem_hash) {
                continue;
            }
            seen_hashes.insert(mem_hash.clone());

            let text_lemmatized = lemmatize_for_bm25(text);
            let memory_id = uuid::Uuid::new_v4().to_string();
            let now = now_iso();

            let mut payload = metadata.clone();
            payload.insert("data".into(), Value::String(text.clone()));
            payload.insert("textLemmatized".into(), Value::String(text_lemmatized));
            payload.insert("hash".into(), Value::String(mem_hash));
            payload.insert("createdAt".into(), Value::String(now.clone()));
            payload.insert("updatedAt".into(), Value::String(now));
            if let Some(attr) = &mem.attributed_to {
                payload.insert("attributedTo".into(), Value::String(attr.clone()));
            }
            if let Some(u) = &filters.user_id {
                payload.insert("user_id".into(), Value::String(u.clone()));
            }
            if let Some(a) = &filters.agent_id {
                payload.insert("agent_id".into(), Value::String(a.clone()));
            }
            if let Some(r) = &filters.run_id {
                payload.insert("run_id".into(), Value::String(r.clone()));
            }

            records.push(Record {
                memory_id,
                text: text.clone(),
                embedding: embed_map.get(text).cloned().unwrap_or_default(),
                payload,
            });
        }

        if records.is_empty() {
            let _ = self.save_turn_messages(messages, &session_scope).await;
            return Ok(Vec::new());
        }

        // Phase 6: batch persist.
        let all_vectors: Vec<Vec<f32>> = records.iter().map(|r| r.embedding.clone()).collect();
        let all_ids: Vec<String> = records.iter().map(|r| r.memory_id.clone()).collect();
        let all_payloads: Vec<Map<String, Value>> =
            records.iter().map(|r| r.payload.clone()).collect();
        if let Err(_) = self
            .vector_store()
            .insert(all_vectors.clone(), all_ids.clone(), all_payloads.clone())
            .await
        {
            for ((v, id), p) in all_vectors
                .into_iter()
                .zip(all_ids.into_iter())
                .zip(all_payloads.into_iter())
            {
                let _ = self.vector_store().insert(vec![v], vec![id], vec![p]).await;
            }
        }

        // Batch history.
        let history_records: Vec<crate::storage::BatchHistoryRecord> = records
            .iter()
            .map(|r| crate::storage::BatchHistoryRecord {
                memory_id: r.memory_id.clone(),
                previous_value: None,
                new_value: Some(r.text.clone()),
                action: "ADD".into(),
                created_at: r
                    .payload
                    .get("createdAt")
                    .and_then(|v| v.as_str())
                    .map(str::to_string),
                updated_at: None,
                is_deleted: Some(0),
            })
            .collect();
        if self.db.batch_add_history(&history_records).await.is_err() {
            for hr in &history_records {
                let _ = self
                    .db
                    .add_history(
                        &hr.memory_id,
                        None,
                        hr.new_value.as_deref(),
                        "ADD",
                        hr.created_at.as_deref(),
                        None,
                        None,
                    )
                    .await;
            }
        }

        // Phase 7: batch entity linking (best-effort; failures are swallowed).
        let record_refs: Vec<(String, String)> = records
            .iter()
            .map(|r| (r.memory_id.clone(), r.text.clone()))
            .collect();
        let _ = self.link_entities_batch(&record_refs, filters).await;

        // Phase 8: save messages + return.
        let _ = self.save_turn_messages(messages, &session_scope).await;

        Ok(records
            .into_iter()
            .map(|r| MemoryItem {
                id: r.memory_id,
                memory: r.text,
                metadata: Some(single_map("event", Value::String("ADD".into()))),
                ..Default::default()
            })
            .collect())
    }

    async fn save_turn_messages(&self, messages: &[Message], session_scope: &str) -> Result<()> {
        let stored: Vec<crate::storage::StoredMessage> = messages
            .iter()
            .map(|m| crate::storage::StoredMessage {
                role: m.role.clone(),
                content: m.content_str().to_string(),
                name: None,
                created_at: None,
            })
            .collect();
        self.db.save_messages(&stored, session_scope).await
    }

    async fn link_entities_batch(
        &self,
        records: &[(String, String)],
        filters: &SearchFilters,
    ) -> Result<()> {
        let all_texts: Vec<String> = records.iter().map(|(_, t)| t.clone()).collect();
        let all_entities = extract_entities_batch(&all_texts);

        // Global dedup across all memories.
        struct GlobalEntity {
            entity_type: EntityType,
            entity_text: String,
            memory_ids: HashSet<String>,
        }
        let mut global: HashMap<String, GlobalEntity> = HashMap::new();
        for (idx, (memory_id, _text)) in records.iter().enumerate() {
            let entities = all_entities.get(idx).cloned().unwrap_or_default();
            for entity in entities {
                let key = entity.text.trim().to_lowercase();
                let entry = global.entry(key).or_insert_with(|| GlobalEntity {
                    entity_type: entity.kind,
                    entity_text: entity.text.clone(),
                    memory_ids: HashSet::new(),
                });
                entry.memory_ids.insert(memory_id.clone());
            }
        }

        if global.is_empty() {
            return Ok(());
        }

        let entity_texts: Vec<String> = global.values().map(|g| g.entity_text.clone()).collect();
        let entity_embeddings: Vec<Option<Vec<f32>>> =
            match self.embedder.embed_batch(&entity_texts).await {
                Ok(v) => v.into_iter().map(Some).collect(),
                Err(_) => {
                    let mut out = Vec::new();
                    for t in &entity_texts {
                        out.push(self.embedder.embed(t).await.ok());
                    }
                    out
                }
            };

        let entity_store = self.get_entity_store().await?;
        let exact_matches = self
            .existing_entities_by_text(&entity_store, filters)
            .await
            .unwrap_or_default();

        let mut to_insert_vectors: Vec<Vec<f32>> = Vec::new();
        let mut to_insert_ids: Vec<String> = Vec::new();
        let mut to_insert_payloads: Vec<Map<String, Value>> = Vec::new();

        for (i, (key, g)) in global.iter().enumerate() {
            let entity_vec = match entity_embeddings.get(i).cloned().flatten() {
                Some(v) => v,
                None => continue,
            };

            let mut matches = Vec::new();
            if !exact_matches.contains_key(key) {
                matches = entity_store
                    .search(entity_vec.clone(), Some(1), Some(filters.clone()))
                    .await
                    .unwrap_or_default();
            }
            let semantic_match = matches
                .first()
                .filter(|m| m.score.unwrap_or(0.0) >= 0.95)
                .cloned();
            let exact_match = exact_matches.get(key).cloned();

            if let Some(matched) = exact_match.or(semantic_match) {
                let mut payload = matched.payload.clone();
                let mut linked: HashSet<String> = payload
                    .get("linkedMemoryIds")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                for mid in &g.memory_ids {
                    linked.insert(mid.clone());
                }
                let sorted: Vec<Value> = {
                    let mut v: Vec<String> = linked.into_iter().collect();
                    v.sort();
                    v.into_iter().map(Value::String).collect()
                };
                payload.insert("linkedMemoryIds".into(), Value::Array(sorted));
                let _ = entity_store.update(&matched.id, entity_vec, payload).await;
            } else {
                let mut payload = Map::new();
                payload.insert("data".into(), Value::String(g.entity_text.clone()));
                payload.insert(
                    "entityType".into(),
                    Value::String(format!("{:?}", g.entity_type).to_lowercase()),
                );
                let mut sorted: Vec<String> = g.memory_ids.iter().cloned().collect();
                sorted.sort();
                payload.insert(
                    "linkedMemoryIds".into(),
                    Value::Array(sorted.into_iter().map(Value::String).collect()),
                );
                if let Some(u) = &filters.user_id {
                    payload.insert("user_id".into(), Value::String(u.clone()));
                }
                if let Some(a) = &filters.agent_id {
                    payload.insert("agent_id".into(), Value::String(a.clone()));
                }
                if let Some(r) = &filters.run_id {
                    payload.insert("run_id".into(), Value::String(r.clone()));
                }
                to_insert_vectors.push(entity_vec);
                to_insert_ids.push(uuid::Uuid::new_v4().to_string());
                to_insert_payloads.push(payload);
            }
        }

        if !to_insert_vectors.is_empty() {
            let _ = entity_store
                .insert(to_insert_vectors, to_insert_ids, to_insert_payloads)
                .await;
        }
        Ok(())
    }

    async fn existing_entities_by_text(
        &self,
        entity_store: &Arc<dyn VectorStore>,
        filters: &SearchFilters,
    ) -> Result<HashMap<String, VectorStoreResult>> {
        let mut out: HashMap<String, VectorStoreResult> = HashMap::new();
        let (rows, _) = entity_store
            .list(Some(filters.clone()), Some(10000))
            .await?;
        for row in rows {
            if let Some(text) = row.payload.get("data").and_then(|v| v.as_str()) {
                let key = self.normalize_entity_text(text);
                if !key.is_empty() {
                    out.entry(key).or_insert(row);
                }
            }
        }
        Ok(out)
    }

    // -----------------------------------------------------------------
    // get()
    // -----------------------------------------------------------------

    /// Fetch a single memory by id. Mirrors `Memory.get`.
    pub async fn get(&self, memory_id: &str) -> Result<Option<MemoryItem>> {
        self.ensure_initialized().await?;
        let memory = self.vector_store().get(memory_id).await?;
        let Some(memory) = memory else {
            return Ok(None);
        };

        let payload = memory.payload;
        let mut item = MemoryItem {
            id: memory.id,
            memory: payload
                .get("data")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            hash: payload
                .get("hash")
                .and_then(|v| v.as_str())
                .map(str::to_string),
            created_at: payload
                .get("createdAt")
                .and_then(|v| v.as_str())
                .map(str::to_string),
            updated_at: payload
                .get("updatedAt")
                .and_then(|v| v.as_str())
                .map(str::to_string),
            ..Default::default()
        };

        let mut meta = Map::new();
        for (k, v) in &payload {
            if !PAYLOAD_KEYS_EXCLUDED_FROM_META.contains(&k.as_str()) {
                meta.insert(k.clone(), v.clone());
            }
        }
        item.metadata = Some(meta);

        if let Some(u) = payload.get("user_id").and_then(|v| v.as_str()) {
            item.metadata
                .get_or_insert_with(Map::new)
                .insert("user_id".into(), Value::String(u.to_string()));
        }
        if let Some(a) = payload.get("agent_id").and_then(|v| v.as_str()) {
            item.metadata
                .get_or_insert_with(Map::new)
                .insert("agent_id".into(), Value::String(a.to_string()));
        }
        if let Some(r) = payload.get("run_id").and_then(|v| v.as_str()) {
            item.metadata
                .get_or_insert_with(Map::new)
                .insert("run_id".into(), Value::String(r.to_string()));
        }
        if let Some(attr) = payload.get("attributedTo").and_then(|v| v.as_str()) {
            item.attributed_to = Some(attr.to_string());
        }

        Ok(Some(item))
    }

    // -----------------------------------------------------------------
    // search()
    // -----------------------------------------------------------------

    /// Hybrid search. Mirrors `Memory.search`.
    pub async fn search(&self, query: &str, options: SearchMemoryOptions) -> Result<SearchResult> {
        if options.reference_date.is_some() {
            return Err(Mem0Error::invalid_args(
                notices::get_temporal_feature_error_message(false).await,
            ));
        }

        validate_search_params(options.threshold, options.top_k.map(|x| x as i64))?;

        let mut filters = options.filters.clone().unwrap_or_default();
        filters.user_id = validate_and_trim_entity_id(filters.user_id.as_deref(), "user_id")?;
        filters.agent_id = validate_and_trim_entity_id(filters.agent_id.as_deref(), "agent_id")?;
        filters.run_id = validate_and_trim_entity_id(filters.run_id.as_deref(), "run_id")?;

        self.ensure_initialized().await?;
        let top_k = options.top_k.unwrap_or(20);
        let threshold = options.threshold.unwrap_or(0.1);
        let explain = options.explain.unwrap_or(false);

        self.capture_event("search").await;

        if filters.user_id.is_none() && filters.agent_id.is_none() && filters.run_id.is_none() {
            return Err(Mem0Error::invalid_args(
                "filters must contain at least one of: user_id, agent_id, run_id. \
                 Example: filters: { user_id: 'u1' }",
            ));
        }

        let query_lemmatized = lemmatize_for_bm25(query);
        let query_entities = extract_entities(query);

        let query_embedding = self.embedder.embed(query).await?;

        let internal_limit = std::cmp::max(top_k * 4, 60) as u32;
        let semantic_results = self
            .vector_store()
            .search(query_embedding, Some(internal_limit), Some(filters.clone()))
            .await?;

        // Keyword (BM25) search.
        let mut bm25_scores: HashMap<String, f64> = HashMap::new();
        if let Ok(Some(keyword_results)) = self
            .vector_store()
            .keyword_search(
                &query_lemmatized,
                Some(internal_limit),
                Some(filters.clone()),
            )
            .await
        {
            let (midpoint, steepness) = get_bm25_params(query, Some(&query_lemmatized));
            for mem in keyword_results {
                if let Some(raw) = mem.score {
                    if raw > 0.0 {
                        bm25_scores.insert(mem.id, normalize_bm25(raw, midpoint, steepness));
                    }
                }
            }
        }

        // Entity boosts.
        let mut entity_boosts: HashMap<String, f64> = HashMap::new();
        if !query_entities.is_empty() {
            let mut seen: HashSet<String> = HashSet::new();
            let mut deduped: Vec<&crate::utils::entity_extraction::ExtractedEntity> = Vec::new();
            for entity in query_entities.iter().take(8) {
                let key = entity.text.trim().to_lowercase();
                if !key.is_empty() && seen.insert(key.clone()) {
                    deduped.push(entity);
                }
            }

            if !deduped.is_empty() {
                let entity_texts: Vec<String> = deduped.iter().map(|e| e.text.clone()).collect();
                if let Ok(embeddings) = self.embedder.embed_batch(&entity_texts).await {
                    if embeddings.len() == entity_texts.len() {
                        let entity_store = self.get_entity_store().await?;
                        let entity_filters = self.session_filters_from_search(&filters);
                        for (i, _entity) in deduped.iter().enumerate() {
                            let matches = match entity_store
                                .search(
                                    embeddings[i].clone(),
                                    Some(500),
                                    Some(entity_filters.clone()),
                                )
                                .await
                            {
                                Ok(m) => m,
                                Err(_) => continue,
                            };
                            for m in matches {
                                let similarity = m.score.unwrap_or(0.0);
                                if similarity < 0.5 {
                                    continue;
                                }
                                let linked: Vec<String> = m
                                    .payload
                                    .get("linkedMemoryIds")
                                    .and_then(|v| v.as_array())
                                    .map(|arr| {
                                        arr.iter()
                                            .filter_map(|x| x.as_str().map(str::to_string))
                                            .collect()
                                    })
                                    .unwrap_or_default();
                                let num_linked = linked.len().max(1) as f64;
                                let weight = 1.0 / (1.0 + 0.001 * (num_linked - 1.0).powi(2));
                                let boost = similarity * ENTITY_BOOST_WEIGHT * weight;
                                for mid in linked {
                                    let mem_key = mid;
                                    let entry = entity_boosts.entry(mem_key).or_insert(0.0);
                                    *entry = entry.max(boost);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Build candidate set + score.
        let candidates: Vec<SemanticCandidate> = semantic_results
            .iter()
            .map(|m| SemanticCandidate {
                id: Some(m.id.clone()),
                score: m.score.unwrap_or(0.0),
                payload: m.payload.clone(),
            })
            .collect();
        let scored = score_and_rank(
            &candidates,
            &bm25_scores,
            &entity_boosts,
            threshold,
            top_k as usize,
            explain,
        );

        let results: Vec<MemoryItem> = scored
            .into_iter()
            .filter(|s| s.payload.get("data").is_some())
            .map(|s| {
                let p = &s.payload;
                let mut meta = Map::new();
                for (k, v) in p {
                    if !PAYLOAD_KEYS_EXCLUDED_FROM_META.contains(&k.as_str()) {
                        meta.insert(k.clone(), v.clone());
                    }
                }
                MemoryItem {
                    id: s.id,
                    memory: p
                        .get("data")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    hash: p.get("hash").and_then(|v| v.as_str()).map(str::to_string),
                    created_at: p
                        .get("createdAt")
                        .and_then(|v| v.as_str())
                        .map(str::to_string),
                    updated_at: p
                        .get("updatedAt")
                        .and_then(|v| v.as_str())
                        .map(str::to_string),
                    score: Some(s.score),
                    metadata: Some(meta),
                    attributed_to: p
                        .get("attributedTo")
                        .and_then(|v| v.as_str())
                        .map(str::to_string),
                }
            })
            .collect();

        Ok(SearchResult { results })
    }

    fn session_filters_from_search(&self, filters: &SearchFilters) -> SearchFilters {
        filters.clone()
    }

    // -----------------------------------------------------------------
    // update / delete / deleteAll / history / reset / getAll
    // -----------------------------------------------------------------

    /// Update a memory's text. Mirrors `Memory.update`.
    pub async fn update(&self, memory_id: &str, data: &str) -> Result<String> {
        self.ensure_initialized().await?;
        let embedding = self.embedder.embed(data).await?;
        let mut map = HashMap::new();
        map.insert(data.to_string(), embedding);
        self.update_memory(memory_id, data, map).await?;
        Ok("Memory updated successfully!".to_string())
    }

    /// Delete a memory by id. Mirrors `Memory.delete`.
    pub async fn delete(&self, memory_id: &str) -> Result<String> {
        self.ensure_initialized().await?;
        self.delete_memory(memory_id).await?;
        Ok("Memory deleted successfully!".to_string())
    }

    /// Delete all memories for a scope. Mirrors `Memory.deleteAll`.
    pub async fn delete_all(&self, options: DeleteAllMemoryOptions) -> Result<String> {
        self.ensure_initialized().await?;
        let user_id = validate_and_trim_entity_id(options.user_id.as_deref(), "userId")?;
        let agent_id = validate_and_trim_entity_id(options.agent_id.as_deref(), "agentId")?;
        let run_id = validate_and_trim_entity_id(options.run_id.as_deref(), "runId")?;

        let mut filters = SearchFilters::default();
        if let Some(u) = user_id {
            filters.user_id = Some(u);
        }
        if let Some(a) = agent_id {
            filters.agent_id = Some(a);
        }
        if let Some(r) = run_id {
            filters.run_id = Some(r);
        }
        if filters.user_id.is_none() && filters.agent_id.is_none() && filters.run_id.is_none() {
            return Err(Mem0Error::invalid_args(
                "At least one filter is required to delete all memories. \
                 If you want to delete all memories, use the `reset()` method.",
            ));
        }

        let (memories, _) = self
            .vector_store()
            .list(Some(filters.clone()), Some(10000))
            .await?;
        for memory in memories {
            let _ = self.delete_memory(&memory.id).await;
        }
        Ok("Memories deleted successfully!".to_string())
    }

    /// Fetch the change history for a memory. Mirrors `Memory.history`.
    pub async fn history(&self, memory_id: &str) -> Result<Vec<crate::storage::HistoryRecord>> {
        self.ensure_initialized().await?;
        self.db.get_history(memory_id).await
    }

    /// Wipe everything (memories, history, entities). Mirrors `Memory.reset`.
    pub async fn reset(&self) -> Result<()> {
        self.ensure_initialized().await?;
        self.db.reset().await?;
        if self
            .config
            .vector_store
            .provider
            .eq_ignore_ascii_case("langchain")
        {
            tracing::warn!(
                "Memory.reset(): Skipping vector store collection deletion as 'langchain' \
                 provider is used."
            );
        } else {
            let _ = self.vector_store().delete_col().await;
        }
        // The OnceCell can't be reset; entity store cleanup is best-effort.
        Ok(())
    }

    /// List memories for a scope. Mirrors `Memory.getAll`.
    pub async fn get_all(&self, options: GetAllMemoryOptions) -> Result<SearchResult> {
        validate_search_params(None, options.top_k.map(|x| x as i64))?;
        self.ensure_initialized().await?;
        let top_k = options.top_k.unwrap_or(20);

        let mut filters = options.filters.clone().unwrap_or_default();
        filters.user_id = validate_and_trim_entity_id(filters.user_id.as_deref(), "user_id")?;
        filters.agent_id = validate_and_trim_entity_id(filters.agent_id.as_deref(), "agent_id")?;
        filters.run_id = validate_and_trim_entity_id(filters.run_id.as_deref(), "run_id")?;

        if filters.user_id.is_none() && filters.agent_id.is_none() && filters.run_id.is_none() {
            return Err(Mem0Error::invalid_args(
                "filters must contain at least one of: user_id, agent_id, run_id. \
                 Example: filters: { user_id: 'u1' }",
            ));
        }

        let (memories, _) = self.vector_store().list(Some(filters), Some(top_k)).await?;
        let results: Vec<MemoryItem> = memories
            .into_iter()
            .map(|mem| payload_to_memory_item(&mem))
            .collect();
        Ok(SearchResult { results })
    }

    /// `updateProject` — unsupported in OSS (mirrors the TS throw).
    pub async fn update_project(&self, options: UpdateProjectOptions) -> Result<()> {
        if options.decay == Some(true) {
            return Err(Mem0Error::invalid_args(
                notices::get_decay_feature_error_message().await,
            ));
        }
        Err(Mem0Error::invalid_args(
            "Project updates are not supported by the OSS Memory SDK.",
        ))
    }

    // -----------------------------------------------------------------
    // private create / update / delete (single-memory helpers)
    // -----------------------------------------------------------------

    async fn create_memory(
        &self,
        data: &str,
        existing_embeddings: &HashMap<String, Vec<f32>>,
        mut metadata: Map<String, Value>,
    ) -> Result<String> {
        let memory_id = uuid::Uuid::new_v4().to_string();
        let embedding = match existing_embeddings.get(data) {
            Some(v) => v.clone(),
            None => self.embedder.embed(data).await?,
        };
        let now = now_iso();
        metadata.insert("data".into(), Value::String(data.to_string()));
        metadata.insert("hash".into(), Value::String(md5_hex(data)));
        metadata.insert(
            "textLemmatized".into(),
            Value::String(lemmatize_for_bm25(data)),
        );
        metadata.insert("createdAt".into(), Value::String(now.clone()));
        self.vector_store()
            .insert(
                vec![embedding],
                vec![memory_id.clone()],
                vec![metadata.clone()],
            )
            .await?;
        self.db
            .add_history(&memory_id, None, Some(data), "ADD", Some(&now), None, None)
            .await?;
        Ok(memory_id)
    }

    async fn update_memory(
        &self,
        memory_id: &str,
        data: &str,
        existing_embeddings: HashMap<String, Vec<f32>>,
    ) -> Result<String> {
        let existing = self.vector_store().get(memory_id).await?.ok_or_else(|| {
            Mem0Error::invalid_args(format!("Memory with ID {memory_id} not found"))
        })?;
        let prev_value = existing
            .payload
            .get("data")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let embedding = existing_embeddings
            .get(data)
            .cloned()
            .unwrap_or(self.embedder.embed(data).await?);

        let mut new_metadata = existing.payload.clone();
        new_metadata.insert("data".into(), Value::String(data.to_string()));
        new_metadata.insert("hash".into(), Value::String(md5_hex(data)));
        new_metadata.insert(
            "textLemmatized".into(),
            Value::String(lemmatize_for_bm25(data)),
        );
        let now = now_iso();
        new_metadata.insert("updatedAt".into(), Value::String(now.clone()));
        let created_at = new_metadata
            .get("createdAt")
            .and_then(|v| v.as_str())
            .map(str::to_string);

        self.vector_store()
            .update(memory_id, embedding, new_metadata.clone())
            .await?;
        self.db
            .add_history(
                memory_id,
                Some(&prev_value),
                Some(data),
                "UPDATE",
                created_at.as_deref(),
                Some(&now),
                None,
            )
            .await?;

        // Entity cleanup + re-link (best-effort).
        let session = self.session_filters_from_payload(&new_metadata);
        let _ = self
            .remove_memory_from_entity_store(memory_id, &session)
            .await;
        let _ = self
            .link_entities_for_memory(memory_id, data, &session)
            .await;
        Ok(memory_id.to_string())
    }

    async fn delete_memory(&self, memory_id: &str) -> Result<String> {
        let existing = self.vector_store().get(memory_id).await?.ok_or_else(|| {
            Mem0Error::invalid_args(format!("Memory with ID {memory_id} not found"))
        })?;
        let prev_value = existing
            .payload
            .get("data")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let session = self.session_filters_from_payload(&existing.payload);
        self.vector_store().delete(memory_id).await?;
        self.db
            .add_history(
                memory_id,
                Some(&prev_value),
                None,
                "DELETE",
                None,
                None,
                Some(1),
            )
            .await?;
        let _ = self
            .remove_memory_from_entity_store(memory_id, &session)
            .await;
        Ok(memory_id.to_string())
    }

    async fn remove_memory_from_entity_store(
        &self,
        memory_id: &str,
        filters: &SearchFilters,
    ) -> Result<()> {
        let entity_store = match self.get_entity_store().await {
            Ok(s) => s,
            Err(_) => return Ok(()),
        };
        let (rows, _) = match entity_store.list(Some(filters.clone()), Some(10000)).await {
            Ok(r) => r,
            Err(_) => return Ok(()),
        };
        for row in rows {
            let linked: Vec<String> = row
                .payload
                .get("linkedMemoryIds")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            if !linked.iter().any(|id| id == memory_id) {
                continue;
            }
            let remaining: Vec<String> = linked.into_iter().filter(|id| id != memory_id).collect();
            if remaining.is_empty() {
                let _ = entity_store.delete(&row.id).await;
            } else {
                let entity_text = row
                    .payload
                    .get("data")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                if entity_text.is_empty() {
                    continue;
                }
                let vec_ = match self.embedder.embed(&entity_text).await {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                let mut payload = row.payload.clone();
                payload.insert(
                    "linkedMemoryIds".into(),
                    Value::Array(remaining.into_iter().map(Value::String).collect()),
                );
                let _ = entity_store.update(&row.id, vec_, payload).await;
            }
        }
        Ok(())
    }

    async fn link_entities_for_memory(
        &self,
        memory_id: &str,
        text: &str,
        filters: &SearchFilters,
    ) -> Result<()> {
        let entities = extract_entities(text);
        if entities.is_empty() {
            return Ok(());
        }
        let entity_store = self.get_entity_store().await?;
        let exact = self
            .existing_entities_by_text(&entity_store, filters)
            .await
            .unwrap_or_default();

        for entity in entities {
            let entity_vec = match self.embedder.embed(&entity.text).await {
                Ok(v) => v,
                Err(_) => continue,
            };
            let key = self.normalize_entity_text(&entity.text);
            let mut matches = Vec::new();
            if !exact.contains_key(&key) {
                matches = entity_store
                    .search(entity_vec.clone(), Some(1), Some(filters.clone()))
                    .await
                    .unwrap_or_default();
            }
            let semantic_match = matches
                .first()
                .filter(|m| m.score.unwrap_or(0.0) >= 0.95)
                .cloned();
            let exact_match = exact.get(&key).cloned();
            if let Some(matched) = exact_match.or(semantic_match) {
                let mut payload = matched.payload.clone();
                let mut linked: HashSet<String> = payload
                    .get("linkedMemoryIds")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                linked.insert(memory_id.to_string());
                let mut sorted: Vec<String> = linked.into_iter().collect();
                sorted.sort();
                payload.insert(
                    "linkedMemoryIds".into(),
                    Value::Array(sorted.into_iter().map(Value::String).collect()),
                );
                let _ = entity_store.update(&matched.id, entity_vec, payload).await;
            } else {
                let mut payload = Map::new();
                payload.insert("data".into(), Value::String(entity.text.clone()));
                payload.insert(
                    "entityType".into(),
                    Value::String(format!("{:?}", entity.kind).to_lowercase()),
                );
                payload.insert(
                    "linkedMemoryIds".into(),
                    Value::Array(vec![Value::String(memory_id.to_string())]),
                );
                if let Some(u) = &filters.user_id {
                    payload.insert("user_id".into(), Value::String(u.clone()));
                }
                if let Some(a) = &filters.agent_id {
                    payload.insert("agent_id".into(), Value::String(a.clone()));
                }
                if let Some(r) = &filters.run_id {
                    payload.insert("run_id".into(), Value::String(r.clone()));
                }
                let _ = entity_store
                    .insert(
                        vec![entity_vec],
                        vec![uuid::Uuid::new_v4().to_string()],
                        vec![payload],
                    )
                    .await;
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------
    // small helpers
    // -----------------------------------------------------------------

    fn vector_store(&self) -> &Arc<dyn VectorStore> {
        // SAFETY-ish: public methods always call `ensure_initialized` first.
        // The OnceCell is guaranteed populated after that.
        self.vector_store
            .get()
            .expect("vector store used before initialization")
    }
}

// ---------------------------------------------------------------------------
// Input handling for `add`
// ---------------------------------------------------------------------------

/// Accepts either a single string or a message list for `Memory::add`
/// (mirrors `messages: string | Message[]`).
#[derive(Debug, Clone)]
pub enum MessageInput {
    String(String),
    Messages(Vec<Message>),
}

impl MessageInput {
    /// Normalize into a `Vec<Message>`, validating non-emptiness.
    pub fn into_messages(self) -> Result<Vec<Message>> {
        match self {
            MessageInput::String(s) => {
                if s.trim().is_empty() {
                    return Err(Mem0Error::invalid_args(
                        "messages string cannot be empty. Provide non-empty content.",
                    ));
                }
                Ok(vec![Message::text("user", s)])
            }
            MessageInput::Messages(msgs) => {
                if msgs.is_empty() {
                    return Err(Mem0Error::invalid_args(
                        "messages array cannot be empty. Provide at least one message.",
                    ));
                }
                let all_blank = msgs
                    .iter()
                    .all(|m| matches!(&m.content, crate::types::MessageContent::Text(s) if s.trim().is_empty()));
                if all_blank {
                    return Err(Mem0Error::invalid_args(
                        "messages array cannot contain only blank content.",
                    ));
                }
                Ok(msgs)
            }
        }
    }
}

impl From<String> for MessageInput {
    fn from(s: String) -> Self {
        MessageInput::String(s)
    }
}

impl From<Vec<Message>> for MessageInput {
    fn from(v: Vec<Message>) -> Self {
        MessageInput::Messages(v)
    }
}

// ---------------------------------------------------------------------------
// Module-level helpers (mirrors the free functions in memory/index.ts)
// ---------------------------------------------------------------------------

fn validate_and_trim_entity_id(value: Option<&str>, name: &str) -> Result<Option<String>> {
    let Some(value) = value else {
        return Ok(None);
    };
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(Mem0Error::InvalidEntityId {
            name: name.to_string(),
            reason: "cannot be empty or whitespace-only. Provide a valid identifier.".into(),
        });
    }
    if trimmed.chars().any(|c| c.is_whitespace()) {
        return Err(Mem0Error::InvalidEntityId {
            name: name.to_string(),
            reason: "cannot contain whitespace. Provide an identifier without spaces.".into(),
        });
    }
    Ok(Some(trimmed.to_string()))
}

fn validate_search_params(threshold: Option<f64>, top_k: Option<i64>) -> Result<()> {
    if let Some(t) = threshold {
        if !(0.0..=1.0).contains(&t) {
            return Err(Mem0Error::InvalidSearchParams(format!(
                "Invalid threshold: {t}. Must be between 0 and 1 (inclusive)."
            )));
        }
    }
    if let Some(k) = top_k {
        if k < 0 {
            return Err(Mem0Error::InvalidSearchParams(format!(
                "Invalid topK: {k}. Must be a non-negative integer."
            )));
        }
    }
    Ok(())
}

/// Reject top-level entity params (mirrors `rejectTopLevelEntityParams`).
pub fn reject_top_level_entity_params(config: &Map<String, Value>, method: &str) -> Result<()> {
    let invalid: Vec<&str> = config
        .keys()
        .map(String::as_str)
        .filter(|k| ENTITY_PARAMS.contains(k))
        .collect();
    if !invalid.is_empty() {
        return Err(Mem0Error::invalid_args(format!(
            "Top-level entity parameters [{}] are not supported in {method}(). \
             Use filters: {{ userId: \"...\" }} instead.",
            invalid.join(", ")
        )));
    }
    Ok(())
}

fn single_map(key: &str, value: Value) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert(key.to_string(), value);
    m
}

fn md5_hex(text: &str) -> String {
    let mut hasher = Md5::new();
    hasher.update(text.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(32);
    for byte in digest.iter() {
        out.push_str(&format!("{:02x}", byte));
    }
    out
}

fn now_iso() -> String {
    chrono::Utc::now().to_rfc3339()
}

fn entity_db_path(base_path: &str) -> String {
    if base_path == ":memory:" || base_path.starts_with("file:") {
        return base_path.to_string();
    }
    if let Some(prefix) = base_path.strip_suffix(".db") {
        format!("{prefix}_entities.db")
    } else {
        format!("{base_path}_entities.db")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llms::MockLlm;
    use crate::memory::types::Entity;
    use crate::storage::DummyHistoryManager;
    use crate::types::{HistoryStoreConfig, HistoryStoreConnection};
    use serde_json::json;

    /// Build an engine wired entirely with in-process mocks (no network).
    fn mock_engine(llm_response: &str) -> Memory {
        // Use the real factory wiring but force mock providers and an explicit
        // dimension matching the mock embedder, so no probe call is required.
        let partial = PartialMemoryConfig::from_json(json!({
            "embedder": { "provider": "mock" },
            "vectorStore": {
                "provider": "memory",
                "config": { "dimension": 64, "dbPath": ":memory:" }
            },
            "llm": { "provider": "mock" },
            "historyStore": { "provider": "dummy" }
        }))
        .unwrap();
        let merged = ConfigManager::merge_config(partial).unwrap();
        let llm = Arc::new(MockLlm::single(llm_response.to_string()));
        let db = Arc::new(DummyHistoryManager) as Arc<dyn HistoryManager>;
        Memory::from_merged(merged, None, Some(llm), Some(db)).unwrap()
    }

    fn user_filter(id: &str) -> SearchFilters {
        SearchFilters {
            user_id: Some(id.to_string()),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn add_extracts_and_stores_memories() {
        let mem = mock_engine(
            r#"{"memory":[
                {"id":"0","text":"User likes Rust","attributed_to":"user"},
                {"id":"1","text":"User is building an embedded library","attributed_to":"user"}
            ]}"#,
        );

        let result = mem
            .add(
                MessageInput::String("I like Rust and I'm building an embedded library".into()),
                AddMemoryOptions {
                    entity: Entity {
                        user_id: Some("alice".into()),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .await
            .unwrap();

        assert_eq!(result.results.len(), 2);
        assert!(result.results.iter().any(|m| m.memory.contains("Rust")));
    }

    #[tokio::test]
    async fn search_finds_stored_memory() {
        let mem = mock_engine(r#"{"memory":[{"id":"0","text":"User loves Rust programming"}]}"#);
        mem.add(
            MessageInput::String("I love Rust programming".into()),
            AddMemoryOptions {
                entity: Entity {
                    user_id: Some("bob".into()),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .await
        .unwrap();

        let found = mem
            .search(
                "Rust programming",
                SearchMemoryOptions {
                    filters: Some(user_filter("bob")),
                    top_k: Some(5),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert!(!found.results.is_empty());
        assert_eq!(found.results[0].memory, "User loves Rust programming");
    }

    #[tokio::test]
    async fn get_all_returns_stored_memories() {
        let mem = mock_engine(r#"{"memory":[{"id":"0","text":"User drinks oat milk lattes"}]}"#);
        mem.add(
            MessageInput::String("I drink oat milk lattes".into()),
            AddMemoryOptions {
                entity: Entity {
                    user_id: Some("carol".into()),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .await
        .unwrap();

        let all = mem
            .get_all(GetAllMemoryOptions {
                filters: Some(user_filter("carol")),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(all.results.len(), 1);
    }

    #[tokio::test]
    async fn update_changes_memory_text() {
        let mem = mock_engine(r#"{"memory":[{"id":"0","text":"User likes tea"}]}"#);
        let added = mem
            .add(
                MessageInput::String("I like tea".into()),
                AddMemoryOptions {
                    entity: Entity {
                        user_id: Some("dan".into()),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let id = &added.results[0].id;

        mem.update(id, "User now prefers coffee").await.unwrap();
        let item = mem.get(id).await.unwrap().unwrap();
        assert_eq!(item.memory, "User now prefers coffee");
    }

    #[tokio::test]
    async fn delete_removes_memory() {
        let mem = mock_engine(r#"{"memory":[{"id":"0","text":"User likes hiking"}]}"#);
        let added = mem
            .add(
                MessageInput::String("I like hiking".into()),
                AddMemoryOptions {
                    entity: Entity {
                        user_id: Some("eve".into()),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let id = added.results[0].id.clone();

        mem.delete(&id).await.unwrap();
        assert!(mem.get(&id).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn requires_at_least_one_entity_filter() {
        let mem = mock_engine(r#"{"memory":[]}"#);
        let err = mem
            .add(
                MessageInput::String("hello".into()),
                AddMemoryOptions::default(),
            )
            .await
            .unwrap_err();
        assert!(err.to_string().contains("userId"));
    }

    #[test]
    fn history_store_config_compiles() {
        // sanity-check the config shape used by the engine.
        let _ = HistoryStoreConfig {
            provider: "dummy".into(),
            config: HistoryStoreConnection::default(),
        };
    }
}

fn payload_to_memory_item(mem: &VectorStoreResult) -> MemoryItem {
    let p = &mem.payload;
    let mut meta = Map::new();
    for (k, v) in p {
        if !PAYLOAD_KEYS_EXCLUDED_FROM_META.contains(&k.as_str()) {
            meta.insert(k.clone(), v.clone());
        }
    }
    MemoryItem {
        id: mem.id.clone(),
        memory: p
            .get("data")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
        hash: p.get("hash").and_then(|v| v.as_str()).map(str::to_string),
        created_at: p
            .get("createdAt")
            .and_then(|v| v.as_str())
            .map(str::to_string),
        updated_at: p
            .get("updatedAt")
            .and_then(|v| v.as_str())
            .map(str::to_string),
        score: mem.score,
        metadata: Some(meta),
        attributed_to: p
            .get("attributedTo")
            .and_then(|v| v.as_str())
            .map(str::to_string),
    }
}
