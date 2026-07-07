//! LLM provider trait + implementations.
//!
//! Maps to: [`mem0-ts/oss/src/llms/`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/llms/)
//!
//! | Rust module | TypeScript source    |
//! |-------------|----------------------|
//! | [`base`]    | `llms/base.ts`       |
//! | `openai`    | `llms/openai.ts`     |
//! | `anthropic` | `llms/anthropic.ts`  |
//! | `mock`      | (test helper)        |

pub mod anthropic;
pub mod base;
pub mod mock;
pub mod openai;

pub use anthropic::AnthropicLlm;
pub use base::{GenerateOptions, Llm, LlmResponse, SimpleMessage, ToolCall};
pub use mock::MockLlm;
pub use openai::OpenAiLlm;
