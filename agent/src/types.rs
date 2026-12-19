//! Core domain types and structured errors for the local coding agent.

use serde::{Deserialize, Serialize};
use shared::MessageRole;
use thiserror::Error;

fn is_false(v: &bool) -> bool {
    !*v
}

/// One message in the agent's internal transcript.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentMessage {
    pub role: MessageRole,
    pub content: String,
    /// Tool calls requested by the model (assistant role only).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// Set on tool-role messages: the call this result belongs to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// True for mid-turn steering guidance injected inside an active turn.
    #[serde(default, skip_serializing_if = "is_false")]
    pub is_steering: bool,
    /// Mesaja eklenmiş görseller (kullanıcı eki veya view_image sonucu).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<Attachment>,
}

/// Base64 olarak taşınan görsel eki.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Attachment {
    #[serde(default)]
    pub name: String,
    pub mime: String,
    pub data_b64: String,
    #[serde(default)]
    pub width: u32,
    #[serde(default)]
    pub height: u32,
}

impl Attachment {
    pub fn data_url(&self) -> String {
        format!("data:{};base64,{}", self.mime, self.data_b64)
    }
}

impl AgentMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: MessageRole::System,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            is_steering: false,
            images: Vec::new(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: MessageRole::User,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            is_steering: false,
            images: Vec::new(),
        }
    }

    pub fn steering(content: impl Into<String>) -> Self {
        Self {
            role: MessageRole::User,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            is_steering: true,
            images: Vec::new(),
        }
    }

    /// Görselli kullanıcı mesajı.
    pub fn user_with_images(content: impl Into<String>, images: Vec<Attachment>) -> Self {
        Self { images, ..Self::user(content) }
    }

    pub fn assistant(content: impl Into<String>, tool_calls: Vec<ToolCall>) -> Self {
        Self {
            role: MessageRole::Assistant,
            content: content.into(),
            tool_calls,
            tool_call_id: None,
            is_steering: false,
            images: Vec::new(),
        }
    }

    pub fn tool_result(call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: MessageRole::Tool,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: Some(call_id.into()),
            is_steering: false,
            images: Vec::new(),
        }
    }
}

/// A tool invocation requested by the model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// Raw JSON arguments string, accumulated from the provider stream.
    pub arguments: String,
}

/// Incremental tool-call delta from a streaming provider.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCallDelta {
    /// Slot index used to merge fragments across chunks.
    pub index: usize,
    pub id: Option<String>,
    pub name: Option<String>,
    pub arguments: Option<String>,
}

/// A tool exposed to the model with its JSON schema.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: serde_json::Value,
}

/// Token usage for one provider round or a whole turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
}

impl Usage {
    /// Merge two cumulative usage reports, keeping the largest known value.
    pub fn merge_cumulative(&mut self, other: Usage) {
        self.input_tokens = self.input_tokens.max(other.input_tokens);
        self.output_tokens = self.output_tokens.max(other.output_tokens);
    }
}

/// Neutral streaming chunk produced by every provider implementation.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamChunk {
    ThinkingDelta(String),
    TextDelta(String),
    ToolCallDelta(ToolCallDelta),
    Usage(Usage),
    /// Emitted when the provider stops due to max output tokens (`length` / `max_tokens`).
    Truncated,
    Done,
}

/// What the model produced for one round.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AssistantReply {
    pub content: String,
    pub thinking: String,
    pub tool_calls: Vec<ToolCall>,
    pub usage: Usage,
    /// True when the provider stopped early due to output token limit.
    pub truncated: bool,
}

/// Result of a finished tool execution.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolOutcome {
    pub ok: bool,
    /// One-line human summary for the UI.
    pub summary: String,
    /// Bounded output text fed back to the model.
    pub output: String,
    pub diff: Option<String>,
}

/// Structured agent errors.
#[derive(Debug, Error)]
pub enum AgentError {
    #[error("config error: {0}")]
    Config(String),
    #[error("provider error: {0}")]
    Provider(String),
    #[error("http error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("tool error: {0}")]
    Tool(String),
    #[error("path outside workspace: {0}")]
    PathOutsideWorkspace(String),
    #[error("cancelled")]
    Cancelled,
    #[error("approval timed out")]
    ApprovalTimeout,
    #[error("max tool rounds exceeded")]
    MaxRounds,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn message_constructors_set_role_and_fields() {
        let sys = AgentMessage::system("you are an agent");
        assert_eq!(sys.role, MessageRole::System);
        assert_eq!(sys.content, "you are an agent");
        assert!(sys.tool_calls.is_empty());
        assert_eq!(sys.tool_call_id, None);

        let user = AgentMessage::user("hi");
        assert_eq!(user.role, MessageRole::User);

        let call = ToolCall {
            id: "c1".into(),
            name: "read_file".into(),
            arguments: "{\"path\": \"a.txt\"}".into(),
        };
        let assistant = AgentMessage::assistant("let me look", vec![call.clone()]);
        assert_eq!(assistant.role, MessageRole::Assistant);
        assert_eq!(assistant.tool_calls, vec![call]);

        let tool = AgentMessage::tool_result("c1", "file contents");
        assert_eq!(tool.role, MessageRole::Tool);
        assert_eq!(tool.tool_call_id.as_deref(), Some("c1"));
    }

    #[test]
    fn message_serde_roundtrip_and_omissions() {
        let call = ToolCall {
            id: "c1".into(),
            name: "read_file".into(),
            arguments: "{}".into(),
        };
        let assistant = AgentMessage::assistant("ok", vec![call]);
        let text = serde_json::to_string(&assistant).expect("serialize");
        assert!(text.contains("\"tool_calls\""));
        let back: AgentMessage = serde_json::from_str(&text).expect("deserialize");
        assert_eq!(back, assistant);

        // Empty tool_calls and None tool_call_id are omitted from the wire.
        let user = AgentMessage::user("plain");
        let text = serde_json::to_string(&user).expect("serialize");
        assert!(!text.contains("tool_calls"));
        assert!(!text.contains("tool_call_id"));
        let back: AgentMessage = serde_json::from_str(&text).expect("deserialize");
        assert_eq!(back, user);
    }

    #[test]
    fn tool_call_delta_serde_roundtrip() {
        let delta = ToolCallDelta {
            index: 2,
            id: Some("c9".into()),
            name: None,
            arguments: Some("{\"a\":".into()),
        };
        let text = serde_json::to_string(&delta).expect("serialize");
        let back: ToolCallDelta = serde_json::from_str(&text).expect("deserialize");
        assert_eq!(back, delta);
    }

    #[test]
    fn usage_merge_keeps_largest_values() {
        let mut a = Usage {
            input_tokens: 10,
            output_tokens: 50,
        };
        a.merge_cumulative(Usage {
            input_tokens: 20,
            output_tokens: 30,
        });
        assert_eq!(a.input_tokens, 20);
        assert_eq!(a.output_tokens, 50);

        a.merge_cumulative(Usage::default());
        assert_eq!(a.input_tokens, 20);
        assert_eq!(a.output_tokens, 50);
    }

    #[test]
    fn assistant_reply_default_is_empty() {
        let reply = AssistantReply::default();
        assert!(reply.content.is_empty());
        assert!(reply.thinking.is_empty());
        assert!(reply.tool_calls.is_empty());
        assert_eq!(reply.usage, Usage::default());
    }

    #[test]
    fn tool_spec_roundtrip() {
        let spec = ToolSpec {
            name: "read_file".into(),
            description: "read a file".into(),
            parameters: json!({"type": "object"}),
        };
        let text = serde_json::to_string(&spec).expect("serialize");
        let back: ToolSpec = serde_json::from_str(&text).expect("deserialize");
        assert_eq!(back, spec);
    }

    #[test]
    fn agent_error_display_messages() {
        assert_eq!(
            AgentError::Tool("bad args".into()).to_string(),
            "tool error: bad args"
        );
        assert_eq!(
            AgentError::PathOutsideWorkspace("../etc".into()).to_string(),
            "path outside workspace: ../etc"
        );
        assert_eq!(AgentError::Cancelled.to_string(), "cancelled");
        assert_eq!(AgentError::MaxRounds.to_string(), "max tool rounds exceeded");
    }
}