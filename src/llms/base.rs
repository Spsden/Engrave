//! LLM provider trait.
//!
//! 1:1 port of: [`mem0-ts/oss/src/llms/base.ts`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/llms/base.ts)
//!
//! The TypeScript `LLM` interface becomes a Rust [`async_trait`] so that test
//! code can substitute a deterministic mock without touching any network.

use async_trait::async_trait;

use crate::types::Message;
use crate::utils::error::Result;

/// A parsed tool call emitted by an LLM response (mirrors `toolCalls[i]`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ToolCall {
    pub name: String,
    pub arguments: String,
}

/// A completed chat response (mirrors `LLMResponse`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LlmResponse {
    pub content: String,
    pub role: String,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub tool_calls: Vec<ToolCall>,
}

/// Optional structured-output / tool-call request parameters.
///
/// Mirrors the optional `response_format` and `tools` arguments of
/// `generateResponse`. Kept as plain JSON values to stay provider-agnostic,
/// exactly like the TS `any` types.
#[derive(Debug, Clone, Default)]
pub struct GenerateOptions {
    /// e.g. `{ "type": "json_object" }`.
    pub response_format: Option<serde_json::Value>,
    /// Provider-specific tool definitions.
    pub tools: Option<Vec<serde_json::Value>>,
}

impl GenerateOptions {
    /// Builder for a `response_format` body (mirrors `{ type }` shorthand).
    pub fn response_format_json() -> Self {
        Self {
            response_format: Some(serde_json::json!({ "type": "json_object" })),
            tools: None,
        }
    }
}

/// The LLM contract every provider (`openai`, `anthropic`, `ollama`, ...)
/// implements. Also implemented by the mock LLM used in tests.
#[async_trait]
pub trait Llm: Send + Sync {
    /// Generate a (possibly structured) response for a flat list of messages.
    ///
    /// Mirrors `generateResponse(messages, response_format?, tools?)`. The
    /// return value is `serde_json::Value` to match the TS `Promise<any>` —
    /// callers parse it into provider-specific shapes as needed.
    async fn generate_response(
        &self,
        messages: Vec<SimpleMessage>,
        options: Option<GenerateOptions>,
    ) -> Result<serde_json::Value>;

    /// Generate a chat response from a typed [`Message`] list.
    ///
    /// Mirrors `generateChat(messages)`.
    async fn generate_chat(&self, messages: Vec<Message>) -> Result<LlmResponse>;
}

/// A flattened `{ role, content }` pair used by `generateResponse`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SimpleMessage {
    pub role: String,
    pub content: String,
}

impl From<&Message> for SimpleMessage {
    fn from(m: &Message) -> Self {
        Self {
            role: m.role.clone(),
            content: m.content_str().to_string(),
        }
    }
}

impl From<Message> for SimpleMessage {
    fn from(m: Message) -> Self {
        Self::from(&m)
    }
}
