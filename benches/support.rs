//! Shared helpers for the `engine` and `kernels` benchmark crates.
//!
//! Everything runs fully offline: the `mock` LLM/embedder providers and the
//! `dummy` history store make no network calls, so timings reflect pure
//! in-process work (hashing, vector math, scoring, allocation).

use std::sync::Arc;
use std::sync::OnceLock;

use tokio::runtime::Runtime;

use mem0::config::{ConfigManager, PartialMemoryConfig};
use mem0::llms::MockLlm;
use mem0::memory::{AddMemoryOptions, Entity, Memory, MessageInput};
use mem0::storage::{DummyHistoryManager, HistoryManager};
use mem0::types::SearchFilters;
use serde_json::json;

/// Embedding dimension used by the mock embedder (see `embeddings/mock.rs`).
pub const DIM: u32 = 64;

/// A canned additive-extraction response the mock LLM returns on every call.
/// Two memories with an attribution — exercises embed + hash + insert +
/// entity-linking inside the `add` pipeline.
pub const EXTRACTION_JSON: &str = r#"{"memory":[
    {"id":"0","text":"User enjoys Rust programming and async runtimes","attributed_to":"user"},
    {"id":"1","text":"User maintains an open-source memory library","attributed_to":"user"}
]}"#;

/// Drive a future to completion on a single shared current-thread runtime.
///
/// Criterion measurement threads are not async contexts, so `block_on` is
/// safe. A current-thread runtime (no I/O driver) is enough — every provider
/// here is in-process.
pub fn run<F: std::future::Future>(fut: F) -> F::Output {
    static RT: OnceLock<Runtime> = OnceLock::new();
    let rt = RT.get_or_init(|| {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("failed to build bench runtime")
    });
    rt.block_on(fut)
}

const TOPICS: &[&str] = &[
    "rust",
    "async",
    "kubernetes",
    "postgres",
    "graphql",
    "webassembly",
    "tokio",
    "linux",
    "python",
    "redis",
    "react",
    "sqlite",
    "protobuf",
    "grpc",
    "kafka",
    "nginx",
];

/// Deterministic synthetic memory text. Adjacent indices share tokens so
/// keyword (BM25) search returns meaningful hits.
pub fn gen_text(i: usize) -> String {
    let a = TOPICS[i % TOPICS.len()];
    let b = TOPICS[(i.wrapping_mul(7).wrapping_add(3)) % TOPICS.len()];
    format!("the user is interested in {a} and contributes to {b} on weekends, project number {i}")
}

/// Build a memory engine wired entirely with offline mocks and a pinned
/// dimension (so no probe-embed round-trip is needed).
pub fn make_engine(llm_response: &str) -> Memory {
    let partial = PartialMemoryConfig::from_json(json!({
        "embedder": { "provider": "mock" },
        "vectorStore": { "provider": "memory", "config": { "dimension": DIM } },
        "llm": { "provider": "mock" },
        "historyStore": { "provider": "dummy" }
    }))
    .expect("partial config");
    let merged = ConfigManager::merge_config(partial).expect("merge config");
    let llm = Arc::new(MockLlm::single(llm_response));
    let db = Arc::new(DummyHistoryManager) as Arc<dyn HistoryManager>;
    Memory::from_merged(merged, None, Some(llm), Some(db)).expect("build engine")
}

/// Insert a single memory verbatim (`infer = false`, no LLM) and return its id.
pub async fn add_raw(engine: &Memory, user: &str, text: &str) -> String {
    let res = engine
        .add(
            MessageInput::String(text.to_string()),
            AddMemoryOptions {
                entity: Entity {
                    user_id: Some(user.into()),
                    ..Default::default()
                },
                infer: Some(false),
                ..Default::default()
            },
        )
        .await
        .expect("raw add");
    res.results[0].id.clone()
}

/// Populate an engine with `n` distinct verbatim memories for `user`.
pub async fn populate(engine: &Memory, user: &str, n: usize) {
    for i in 0..n {
        add_raw(engine, user, &gen_text(i)).await;
    }
}

/// A trivial `{ user_id }` filter.
pub fn user_filter(user: &str) -> SearchFilters {
    SearchFilters {
        user_id: Some(user.into()),
        ..Default::default()
    }
}
