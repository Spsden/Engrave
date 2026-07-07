//! Memory-management subsystem.
//!
//! Maps to: [`mem0-ts/oss/src/memory/`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/memory/)
//!
//! | Rust module | TypeScript source      |
//! |-------------|------------------------|
//! | [`types`]   | `memory/memory.types.ts` |
//! | [`engine`]  | `memory/index.ts` (the `Memory` class) |

pub mod engine;
pub mod types;

pub use engine::{Memory, MessageInput};
pub use types::{
    AddMemoryOptions, DeleteAllMemoryOptions, Entity, GetAllMemoryOptions, SearchMemoryOptions,
    Timestamp, UpdateProjectOptions,
};
