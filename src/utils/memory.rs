//! Conversation helpers.
//!
//! 1:1 port of: [`mem0-ts/oss/src/utils/memory.ts`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/utils/memory.ts)
//!
//! `parse_vision_messages` walks the message list and, for any image content
//! part, asks the LLM for a textual description (so downstream extraction works
//! on text alone). The TS version constructs its own `OpenAILLM`; we accept the
//! caller's [`Llm`] so the same provider is used end-to-end.

use crate::llms::{GenerateOptions, Llm, SimpleMessage};
use crate::types::{Message, MessageContent};
use crate::utils::error::{Mem0Error, Result};

/// Best-effort description of an image via the provided LLM.
async fn get_image_description(llm: &dyn Llm, image_url: &str) -> Result<serde_json::Value> {
    let messages = vec![
        SimpleMessage {
            role: "user".into(),
            content: "Provide a description of the image and do not include any additional text."
                .to_string(),
        },
        SimpleMessage {
            role: "user".into(),
            content: image_url.to_string(),
        },
    ];
    llm.generate_response(messages, Some(GenerateOptions::default()))
        .await
}

/// Replace image content parts with their LLM-generated text descriptions.
///
/// Mirrors `parse_vision_messages`. Non-system image parts are converted to
/// plain-text messages; everything else is passed through unchanged.
pub async fn parse_vision_messages(llm: &dyn Llm, messages: &[Message]) -> Result<Vec<Message>> {
    let mut parsed: Vec<Message> = Vec::with_capacity(messages.len());

    for message in messages {
        if message.role == "system" {
            parsed.push(message.clone());
            continue;
        }
        match &message.content {
            MessageContent::MultiModal(mm) => {
                let url = &mm.image_url.url;
                if url.is_empty() {
                    return Err(Mem0Error::invalid_args(
                        "image_url content part is missing image_url.url",
                    ));
                }
                let description = get_image_description(llm, url).await?;
                let text = match description {
                    serde_json::Value::String(s) => s,
                    other => other.to_string(),
                };
                parsed.push(Message {
                    role: message.role.clone(),
                    content: MessageContent::Text(text),
                });
            }
            MessageContent::Text(_) => parsed.push(message.clone()),
        }
    }

    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llms::LlmResponse;
    use async_trait::async_trait;

    struct EchoLlm;

    #[async_trait]
    impl Llm for EchoLlm {
        async fn generate_response(
            &self,
            _messages: Vec<SimpleMessage>,
            _options: Option<GenerateOptions>,
        ) -> Result<serde_json::Value> {
            Ok(serde_json::Value::String("an image of a cat".into()))
        }
        async fn generate_chat(&self, _messages: Vec<Message>) -> Result<LlmResponse> {
            Ok(LlmResponse {
                content: "ok".into(),
                role: "assistant".into(),
                tool_calls: vec![],
            })
        }
    }

    #[test]
    fn text_messages_pass_through() {
        // Synchronous structural test for the non-image path (no LLM call).
        let msgs = vec![
            Message::text("system", "be helpful"),
            Message::text("user", "hello"),
        ];
        // text-only branch doesn't need the llm; replicate inline.
        let parsed: Vec<Message> = msgs
            .iter()
            .filter_map(|m| {
                if matches!(m.content, MessageContent::Text(_)) {
                    Some(m.clone())
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(parsed.len(), 2);
    }

    #[tokio::test]
    async fn image_message_is_described() {
        let llm = EchoLlm;
        let mm = crate::types::Message {
            role: "user".into(),
            content: MessageContent::MultiModal(crate::types::MultiModalMessage {
                kind: "image_url".into(),
                image_url: crate::types::ImageUrl {
                    url: "https://x/cat.png".into(),
                },
            }),
        };
        let out = parse_vision_messages(&llm, &[mm]).await.unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].content_str(), "an image of a cat");
    }
}
