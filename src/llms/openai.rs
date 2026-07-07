//! OpenAI-compatible chat LLM provider.
//!
//! 1:1 port of: [`mem0-ts/oss/src/llms/openai.ts`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/llms/openai.ts)
//!
//! Raw HTTP against `/v1/chat/completions`. Works with OpenAI, Ollama, LMStudio,
//! Groq, OpenRouter, vLLM, LocalAI, and Google's Gemini OpenAI-compat endpoint
//! via `base_url`.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::time::Duration;

use crate::llms::{GenerateOptions, Llm, LlmResponse, SimpleMessage, ToolCall};
use crate::types::{LlmConfig, Message, MessageContent};
use crate::utils::error::{Mem0Error, Result};

const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";
const DEFAULT_MODEL: &str = "gpt-5-mini";

/// OpenAI-compatible LLM (mirrors `OpenAILLM`).
#[derive(Debug)]
pub struct OpenAiLlm {
    client: reqwest::Client,
    base_url: String,
    api_key: Option<String>,
    model: String,
}

impl OpenAiLlm {
    /// Construct from an [`LlmConfig`].
    pub fn new(config: &LlmConfig) -> Result<Self> {
        let base_url = config
            .base_url
            .clone()
            .or_else(|| config.url.clone())
            .unwrap_or_else(|| DEFAULT_BASE_URL.to_string())
            .trim_end_matches('/')
            .to_string();
        let model = config
            .model
            .as_ref()
            .and_then(|m| m.name())
            .unwrap_or(DEFAULT_MODEL)
            .to_string();

        let mut builder = reqwest::Client::builder();
        if let Some(t) = config.timeout {
            builder = builder.timeout(Duration::from_millis(t));
        }
        let client = builder.build().map_err(Mem0Error::from)?;

        Ok(Self {
            client,
            base_url,
            api_key: config.api_key.clone(),
            model,
        })
    }

    fn endpoint(&self) -> String {
        format!("{}/chat/completions", self.base_url)
    }

    async fn complete(
        &self,
        messages: Vec<SimpleMessage>,
        options: Option<GenerateOptions>,
    ) -> Result<ChatMessage> {
        let mapped: Vec<ApiMessage> = messages
            .into_iter()
            .map(|m| ApiMessage {
                role: m.role,
                content: m.content,
            })
            .collect();

        let body = ChatCompletionsRequest {
            model: &self.model,
            messages: mapped,
            response_format: options.as_ref().and_then(|o| o.response_format.clone()),
            tools: options.as_ref().and_then(|o| o.tools.clone()),
        };
        let mut req = self.client.post(self.endpoint()).json(&body);
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }
        let resp = req.send().await.map_err(Mem0Error::from)?;
        let status = resp.status();
        let text = resp.text().await.map_err(Mem0Error::from)?;
        if !status.is_success() {
            return Err(Mem0Error::Llm(format!(
                "chat completions request failed ({status}): {text}"
            )));
        }
        let parsed: ChatCompletionsResponse =
            serde_json::from_str(&text).map_err(Mem0Error::from)?;
        parsed
            .choices
            .into_iter()
            .next()
            .map(|c| c.message)
            .ok_or_else(|| Mem0Error::Llm("no choices in response".into()))
    }
}

#[async_trait]
impl Llm for OpenAiLlm {
    async fn generate_response(
        &self,
        messages: Vec<SimpleMessage>,
        options: Option<GenerateOptions>,
    ) -> Result<serde_json::Value> {
        let msg = self.complete(messages, options).await?;
        if !msg.tool_calls.is_empty() {
            Ok(serde_json::to_value(LlmResponse {
                content: msg.content,
                role: msg.role,
                tool_calls: msg.tool_calls,
            })?)
        } else {
            Ok(serde_json::Value::String(msg.content))
        }
    }

    async fn generate_chat(&self, messages: Vec<Message>) -> Result<LlmResponse> {
        let simple: Vec<SimpleMessage> = messages
            .iter()
            .map(|m| {
                let content = match &m.content {
                    MessageContent::Text(s) => s.clone(),
                    MessageContent::MultiModal(mm) => serde_json::to_string(mm).unwrap_or_default(),
                };
                SimpleMessage {
                    role: m.role.clone(),
                    content,
                }
            })
            .collect();
        let msg = self.complete(simple, None).await?;
        Ok(LlmResponse {
            content: msg.content,
            role: msg.role,
            tool_calls: msg.tool_calls,
        })
    }
}

impl Default for OpenAiLlm {
    fn default() -> Self {
        Self::new(&LlmConfig::default()).expect("default OpenAI LLM")
    }
}

// ---------------------------------------------------------------------------
// Wire types
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct ChatCompletionsRequest<'a> {
    model: &'a str,
    messages: Vec<ApiMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<serde_json::Value>>,
}

#[derive(Serialize, Deserialize)]
struct ApiMessage {
    role: String,
    content: String,
}

#[derive(Deserialize)]
struct ChatCompletionsResponse {
    choices: Vec<Choice>,
}

#[derive(Deserialize)]
struct Choice {
    message: ChatMessage,
}

#[derive(Deserialize)]
struct ChatMessage {
    #[serde(default)]
    content: String,
    role: String,
    #[serde(default)]
    tool_calls: Vec<ToolCall>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_with_defaults() {
        let llm = OpenAiLlm::new(&LlmConfig::default()).unwrap();
        assert_eq!(llm.base_url, DEFAULT_BASE_URL);
        assert_eq!(llm.model, DEFAULT_MODEL);
    }

    #[test]
    fn honors_custom_base_url() {
        let cfg = LlmConfig {
            base_url: Some("https://api.groq.com/openai/v1".into()),
            model: Some("llama-3.1-8b-instant".into()),
            ..Default::default()
        };
        let llm = OpenAiLlm::new(&cfg).unwrap();
        assert_eq!(llm.base_url, "https://api.groq.com/openai/v1");
    }

    #[test]
    fn deserializes_chat_completion() {
        let payload = serde_json::json!({
            "choices": [{
                "message": { "role": "assistant", "content": "hi" }
            }]
        });
        let parsed: ChatCompletionsResponse = serde_json::from_value(payload).unwrap();
        assert_eq!(parsed.choices[0].message.content, "hi");
    }
}
