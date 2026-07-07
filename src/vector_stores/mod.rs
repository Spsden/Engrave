//! Vector store trait + implementations.
//!
//! Maps to: [`mem0-ts/oss/src/vector_stores/`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/vector_stores/)
//!
//! | Rust module | TypeScript source      |
//! |-------------|------------------------|
//! | [`base`]    | `vector_stores/base.ts`|
//! | `memory`    | `vector_stores/memory.ts` (pure-Rust, in-process) |
//! | `redb`      | persistent disk store (`persistent` feature) |

pub mod base;
pub mod filter;
pub mod memory;

#[cfg(feature = "persistent")]
pub mod redb;

pub use base::VectorStore;
pub use memory::MemoryVectorStore;

#[cfg(feature = "persistent")]
pub use redb::RedbVectorStore;
