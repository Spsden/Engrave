//! Configuration subsystem.
//!
//! Maps to: [`mem0-ts/oss/src/config/`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/config/)
//!
//! * [`defaults`] — `config/defaults.ts`
//! * [`manager`]  — `config/manager.ts`

pub mod defaults;
pub mod manager;

pub use manager::{ConfigManager, PartialHistoryStore, PartialMemoryConfig, PartialProviderConfig};
