//! History store trait + implementations.
//!
//! Maps to: [`mem0-ts/oss/src/storage/`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/storage/)
//!
//! | Rust module        | TypeScript source                |
//! |--------------------|----------------------------------|
//! | [`base`]           | `storage/base.ts`                |
//! | `dummy`            | `storage/DummyHistoryManager.ts` |
//! | `memory_history`   | `storage/MemoryHistoryManager.ts`|
//! | `sqlite`           | `storage/SQLiteManager.ts`       |

pub mod base;
pub mod dummy;
pub mod memory_history;
pub mod sqlite;

pub use base::{BatchHistoryRecord, HistoryManager, HistoryRecord, StoredMessage};
pub use dummy::DummyHistoryManager;
pub use memory_history::MemoryHistoryManager;
pub use sqlite::SqliteManager;
