//! Native Anthropic Messages-API LLM provider.
//!
//! 1:1 port of: [`mem0-ts/oss/src/llms/anthropic.ts`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/llms/anthropic.ts)
//!
//! Anthropic does **not** speak the OpenAI spec, so this hits `/v1/messages`
//! directly. (For OpenAI-compat routing use [`crate::llms::openai::OpenAiLlm`].)

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::llms::{GenerateOptions, Llm, LlmResponse, SimpleMessage, ToolCall};
use crate::types::{LlmConfig, Message, MessageContent};
use crate::utils::error::{Mem0Error, Result};

const DEFAULT_BASE_URL: &str = "https://api.anthropic.com";
const DEFAULT_MODEL: &str = "claude-sonnet-4-6";
const ANTHROPIC_VERSION: &str = "2023-06-01";

/// Native Anthropic LLM (mirrors `AnthropicLLM`).
#[derive(Debug)]
pub struct AnthropicLlm {
    client: reqwest::Client,
    base_url: String,
    api_key: String,
    model: String,
    max_tokens: u32,
    temperature: Option<f32>,
    top_p: Option<f32>,
}

impl AnthropicLlm {
    /// Construct from an [`LlmConfig`]. Requires an API key (from config or
    /// `ANTHROPIC_API_KEY`).
    pub fn new(config: &LlmConfig) -> Result<Self> {
        let api_key = config
            .api_key
            .clone()
            .or_else(|| std::env::var("ANTHROPIC_API_KEY").ok())
            .ok_or_else(|| Mem0Error::Llm("Anthropic API key is required".into()))?;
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
        let max_tokens = config.max_tokens.unwrap_or(2000);
        let temperature = config.temperature.or(Some(0.1));
        let top_p = config.top_p;

        Ok(Self {
            client: reqwest::Client::new(),
            base_url,
            api_key,
            model,
            max_tokens,
            temperature,
            top_p,
        })
    }

    fn endpoint(&self) -> String {
        format!("{}/v1/messages", self.base_url)
    }

    async fn create_message(
        &self,
        messages: Vec<SimpleMessage>,
        system: Option<String>,
        tools: Option<Vec<serde_json::Value>>,
    ) -> Result<AnthropicResponse> {
        let mapped: Vec<AnthropicMessage> = messages
            .into_iter()
            .map(|m| AnthropicMessage {
                role: m.role,
                content: m.content,
            })
            .collect();

        // Anthropic rejects requests that include both temperature and top_p;
        // prefer temperature (parity with the Python provider).
        let (temp, top_p) = match self.temperature {
            Some(t) => (Some(t), None),
            None => (None, self.top_p),
        };

        let body = AnthropicRequest {
            model: &self.model,
            messages: mapped,
            system: system.as_deref(),
            max_tokens: self.max_tokens,
            temperature: temp,
            top_p,
            tools: tools.as_deref(),
        };

        let resp = self
            .client
            .post(self.endpoint())
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", ANTHROPIC_VERSION)
            .json(&body)
            .send()
            .await
            .map_err(Mem0Error::from)?;
        let status = resp.status();
        let text = resp.text().await.map_err(Mem0Error::from)?;
        if !status.is_success() {
            return Err(Mem0Error::Llm(format!(
                "anthropic request failed ({status}): {text}"
            )));
        }
        serde_json::from_str(&text).map_err(Mem0Error::from)
    }

    fn split_system(messages: Vec<SimpleMessage>) -> (Vec<SimpleMessage>, Option<String>) {
        let mut system = None;
        let mut rest = Vec::with_capacity(messages.len());
        for m in messages {
            if m.role == "system" {
                if system.is_none() {
                    system = Some(m.content);
                }
            } else {
                rest.push(m);
            }
        }
        (rest, system)
    }
}

#[async_trait]
impl Llm for AnthropicLlm {
    async fn generate_response(
        &self,
        messages: Vec<SimpleMessage>,
        options: Option<GenerateOptions>,
    ) -> Result<serde_json::Value> {
        let tools = options.and_then(|o| o.tools);
        let requested_tools = tools.is_some();
        let (rest, system) = Self::split_system(messages);
        let resp = self.create_message(rest, system, tools).await?;

        if requested_tools {
            let mut content = String::new();
            let mut tool_calls: Vec<ToolCall> = Vec::new();
            for block in resp.content {
                match block {
                    AnthropicBlock::Text { text } => content = text,
                    AnthropicBlock::ToolUse { name, input } => {
                        tool_calls.push(ToolCall {
                            name,
                            arguments: serde_json::to_string(&input)?,
                        });
                    }
                }
            }
            return Ok(serde_json::to_value(LlmResponse {
                content,
                role: "assistant".into(),
                tool_calls,
            })?);
        }

        // Plain text: take the first text block.
        let text = resp
            .content
            .into_iter()
            .find_map(|b| match b {
                AnthropicBlock::Text { text } => Some(text),
                _ => None,
            })
            .ok_or_else(|| Mem0Error::Llm("Unexpected response type from Anthropic API".into()))?;
        Ok(serde_json::Value::String(text))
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
        let value = self.generate_response(simple, None).await?;
        match value {
            serde_json::Value::String(s) => Ok(LlmResponse {
                content: s,
                role: "assistant".into(),
                tool_calls: vec![],
            }),
            other => {
                let resp: LlmResponse = serde_json::from_value(other)?;
                Ok(resp)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Wire types
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct AnthropicRequest<'a> {
    model: &'a str,
    messages: Vec<AnthropicMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<&'a str>,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "top_p")]
    top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<&'a [serde_json::Value]>,
}

#[derive(Serialize, Deserialize)]
struct AnthropicMessage {
    role: String,
    content: String,
}

#[derive(Deserialize)]
struct AnthropicResponse {
    content: Vec<AnthropicBlock>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AnthropicBlock {
    Text {
        text: String,
    },
    ToolUse {
        name: String,
        input: serde_json::Value,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requires_api_key() {
        std::env::remove_var("ANTHROPIC_API_KEY");
        let err = AnthropicLlm::new(&LlmConfig::default()).unwrap_err();
        assert!(err.to_string().contains("API key"));
    }

    #[test]
    fn builds_with_explicit_key() {
        let cfg = LlmConfig {
            api_key: Some("sk-test".into()),
            model: Some("claude-3-5-sonnet".into()),
            max_tokens: Some(512),
            temperature: Some(0.2),
            ..Default::default()
        };
        let llm = AnthropicLlm::new(&cfg).unwrap();
        assert_eq!(llm.model, "claude-3-5-sonnet");
        assert_eq!(llm.max_tokens, 512);
    }

    #[test]
    fn split_system_extracts_system_message() {
        let (rest, sys) = AnthropicLlm::split_system(vec![
            SimpleMessage {
                role: "system".into(),
                content: "rules".into(),
            },
            SimpleMessage {
                role: "user".into(),
                content: "hi".into(),
            },
        ]);
        assert_eq!(sys.as_deref(), Some("rules"));
        assert_eq!(rest.len(), 1);
        assert_eq!(rest[0].role, "user");
    }

    #[test]
    fn deserializes_text_response() {
        let payload = serde_json::json!({
            "content": [{ "type": "text", "text": "hello" }]
        });
        let parsed: AnthropicResponse = serde_json::from_value(payload).unwrap();
        match &parsed.content[0] {
            AnthropicBlock::Text { text } => assert_eq!(text, "hello"),
            _ => panic!("expected text block"),
        }
    }
}
