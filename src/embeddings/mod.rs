//! Embedding provider trait + implementations.
//!
//! Maps to: [`mem0-ts/oss/src/embeddings/`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/embeddings/)
//!
//! | Rust module | TypeScript source     |
//! |-------------|-----------------------|
//! | [`base`]    | `embeddings/base.ts`  |
//! | `openai`    | `embeddings/openai.ts`|
//! | `mock`      | (test helper)         |
//! | `local`     | on-device ONNX (`local-embed` feature) |

pub mod base;
#[cfg(feature = "local-embed")]
pub mod local;
pub mod mock;
pub mod openai;

pub use base::Embedder;
#[cfg(feature = "local-embed")]
pub use local::LocalEmbedder;
pub use mock::MockEmbedder;
pub use openai::OpenAiEmbedder;
