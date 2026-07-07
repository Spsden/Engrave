//! Deterministic mock LLM for offline tests.
//!
//! Returns canned responses in sequence, so the engine's extraction / update
//! pipeline can be tested end-to-end without touching any provider.

use async_trait::async_trait;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use crate::llms::{GenerateOptions, Llm, LlmResponse, SimpleMessage};
use crate::types::Message;
use crate::utils::error::Result;

/// A mock LLM backed by a FIFO queue of canned responses (thread-safe).
#[derive(Clone)]
pub struct MockLlm {
    responses: Arc<Mutex<VecDeque<String>>>,
    default_response: Arc<String>,
}

impl MockLlm {
    /// Build a mock that returns each entry of `responses` in order, then
    /// repeats the last one forever.
    pub fn new(responses: Vec<String>) -> Self {
        let default = responses.last().cloned().unwrap_or_default();
        Self {
            responses: Arc::new(Mutex::new(responses.into())),
            default_response: Arc::new(default),
        }
    }

    /// Build a mock that always returns the same response.
    pub fn single(response: impl Into<String>) -> Self {
        let s = response.into();
        Self::new(vec![s])
    }

    fn next(&self) -> String {
        match self.responses.lock() {
            Ok(mut q) => q
                .pop_front()
                .unwrap_or_else(|| (*self.default_response).clone()),
            Err(_) => (*self.default_response).clone(),
        }
    }
}

#[async_trait]
impl Llm for MockLlm {
    async fn generate_response(
        &self,
        _messages: Vec<SimpleMessage>,
        _options: Option<GenerateOptions>,
    ) -> Result<serde_json::Value> {
        let raw = self.next();
        // Prefer to return parsed JSON when the canned value is valid JSON,
        // otherwise return a plain string — mirroring provider behavior.
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
            Ok(v)
        } else {
            Ok(serde_json::Value::String(raw))
        }
    }

    async fn generate_chat(&self, _messages: Vec<Message>) -> Result<LlmResponse> {
        let raw = self.next();
        Ok(LlmResponse {
            content: raw,
            role: "assistant".into(),
            tool_calls: vec![],
        })
    }
}

impl Default for MockLlm {
    fn default() -> Self {
        Self::single("{}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn returns_responses_in_order() {
        let llm = MockLlm::new(vec![
            "{\"facts\":[\"a\"]}".to_string(),
            "{\"facts\":[\"b\"]}".to_string(),
        ]);
        let a = llm.generate_response(vec![], None).await.unwrap();
        let b = llm.generate_response(vec![], None).await.unwrap();
        assert_eq!(a["facts"][0], "a");
        assert_eq!(b["facts"][0], "b");
    }

    #[tokio::test]
    async fn repeats_last_when_exhausted() {
        let llm = MockLlm::new(vec!["only".to_string()]);
        let _ = llm.generate_response(vec![], None).await.unwrap();
        let second = llm.generate_response(vec![], None).await.unwrap();
        assert_eq!(second, serde_json::Value::String("only".into()));
    }

    #[tokio::test]
    async fn returns_plain_string_for_non_json() {
        let llm = MockLlm::single("not json");
        let v = llm.generate_response(vec![], None).await.unwrap();
        assert_eq!(v, serde_json::Value::String("not json".into()));
    }
}
