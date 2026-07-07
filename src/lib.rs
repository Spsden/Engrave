//! # mem0 — embeddable memory layer for AI agents (Rust port)
//!
//! A 1:1 Rust port of [`mem0-ts/oss`](https://github.com/mem0ai/mem0/tree/main/mem0-ts/oss/src),
//! designed to compile as a dynamic library (`.so` / `.dylib` / `.dll`) and to
//! be consumable by `flutter_rust_bridge` for mobile embedding.
//!
//! ## Module layout (mirrors the TS `oss/src/` tree)
//!
//! | Rust module        | TypeScript source            |
//! |--------------------|------------------------------|
//! | [`types`]          | `types/index.ts`             |
//! | [`config`]         | `config/{defaults,manager}`  |
//! | [`memory`]         | `memory/{index,memory.types}`|
//! | [`llms`]           | `llms/base.ts`               |
//! | [`embeddings`]     | `embeddings/base.ts`         |
//! | [`vector_stores`]  | `vector_stores/base.ts`      |
//! | [`storage`]        | `storage/base.ts`            |
//! | [`utils`]          | `utils/*`                    |
//!
//! ## Progress
//! * **Step 1** — `Cargo.toml`, FFI targets, error layer. ✅
//! * **Step 2** — Core data models & config schemas. ✅
//! * **Step 3** — Provider trait layer (LLM / Embedder / VectorStore / History). ✅ (traits)
//! * Step 4 — `Memory` engine, extraction pipeline, scoring. ⏳
//! * Step 5 — CLI (`clap`) + Flutter Rust Bridge surface. ⏳
//!
//! ## Flutter Rust Bridge readiness
//! The crate compiles with `crate-type = ["rlib", "cdylib", "staticlib"]`. The
//! public API favours owned `String` / `Vec` / `Option` types and `async fn`,
//! which `flutter_rust_bridge` parses without wrappers. Enable the `frb`
//! feature to opt into the generated Dart bindings surface.

#![forbid(unsafe_code)]
// Item-level documentation is exhaustive (every public module, struct, trait,
// enum and function carries a `///` block). Field-level docs are intentionally
// omitted where the enclosing type doc already describes them, so we don't
// enable the `missing_docs` lint at the crate level — it would flag every
// individual struct field.
#![warn(clippy::all)]

#[cfg(feature = "frb")]
pub mod api;
pub mod config;
pub mod embeddings;
pub mod llms;
pub mod memory;
pub mod prompts;
pub mod storage;
pub mod types;
pub mod utils;
pub mod vector_stores;

// Public re-exports mirroring `oss/src/index.ts` `export *` statements,
// so downstream crates can `use mem0::{MemoryConfig, MemoryItem, ...}`.
pub use config::{ConfigManager, PartialMemoryConfig};
pub use embeddings::Embedder;
pub use llms::Llm;
pub use storage::HistoryManager;
pub use types::{
    EmbeddingConfig, HistoryStoreConfig, LlmConfig, MemoryConfig, MemoryItem, Message,
    SearchFilters, SearchResult, VectorStoreConfig, VectorStoreResult,
};
pub use utils::{Mem0Error, Result};
pub use vector_stores::VectorStore;

/// Crate-wide version string (kept in sync with `Cargo.toml`).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
