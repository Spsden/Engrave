//! Utility subsystem.
//!
//! Maps to: [`mem0-ts/oss/src/utils/`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/utils/)
//!
//! | Rust module          | TypeScript source         |
//! |----------------------|---------------------------|
//! | `error`              | (idiomatic, replaces exceptions) |
//! | `logger`             | `utils/logger.ts`         |
//! | `sqlite`             | `utils/sqlite.ts`         |
//! | `lemmatization`      | `utils/lemmatization.ts`  |
//! | `bm25`               | `utils/bm25.ts`           |
//! | `scoring`            | `utils/scoring.ts`        |
//! | `entity_extraction`  | `utils/entity_extraction.ts` |
//! | `memory`             | `utils/memory.ts`         |
//! | `telemetry`          | `utils/telemetry.ts` (inert) |
//! | `telemetry_types`    | `utils/telemetry.types.ts`|
//! | `notices`            | `utils/notices.ts` (inert)|
//! | `factory`            | `utils/factory.ts`        |

pub mod bm25;
pub mod entity_extraction;
pub mod error;
pub mod factory;
pub mod lemmatization;
pub mod logger;
pub mod memory;
pub mod notices;
pub mod scoring;
pub mod sqlite;
pub mod telemetry;
pub mod telemetry_types;

pub use error::{Mem0Error, Result};
pub use factory::{EmbedderFactory, HistoryManagerFactory, LlmFactory, VectorStoreFactory};
