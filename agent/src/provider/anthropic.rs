//! Anthropic Messages API streaming provider.
//!
//! Native `POST /v1/messages` with `anthropic-version`, streaming SSE
//! (`thinking_delta`, `text_delta`, `input_json_delta`) and explicit
//! extended-thinking budgets mapped from [`ThinkingLevel`].

use std::future::Future;
use std::pin::Pin;

use futures_util::StreamExt;
use serde_json::{json, Value};
use shared::MessageRole;
use tokio::sync::mpsc::UnboundedSender;

use crate::provider::{
    anthropic_thinking_budget, format_http_error, CompletionRequest, Provider, ReplyAccumulator,
    SseParser,
};
use crate::types::{AgentError, AssistantReply, AgentMessage, StreamChunk, ToolCallDelta, Usage};

pub struct AnthropicClient {
    client: reqwest::Client,
    base_url: String,
    api_key: Option<String>,
}

impl AnthropicClient {
    pub fn new(base_url: String, api_key: Option<String>) -> Self {
        Self {
            client: reqwest::Client::new(),
            base_url,
            api_key,
        }
    }

    /// Build the `/v1/messages` request body (pure, unit-testable).
    ///
    /// Fails when the thinking budget does not leave room below `max_tokens`,
    /// which the Anthropic API rejects.
    pub fn build_request(req: &CompletionRequest) -> Result<Value, AgentError> {
        let mut body = json!({
            "model": req.model,
            "max_tokens": req.max_output_tokens,
            "stream": true,
            "messages": to_messages(&req.messages),
        });
        if let Some(sys) = req.system.as_deref().filter(|s| !s.is_empty()) {
            body["system"] = json!(sys);
        }
        if let Some(budget) = anthropic_thinking_budget(req.effort) {
            if budget >= req.max_output_tokens {
                return Err(AgentError::Provider(format!(
                    "thinking budget {budget} must be below max_tokens {}",
                    req.max_output_tokens
                )));
            }
            body["thinking"] = json!({"type": "enabled", "budget_tokens": budget});
            // Anthropic requires temperature = 1 when thinking is enabled;
            // omit any custom temperature in that case.
        } else if let Some(temp) = req.temperature {
            body["temperature"] = json!(temp);
        }
        if !req.tools.is_empty() {
            let tools: Vec<Value> = req
                .tools
                .iter()
                .map(|t| {
                    json!({
                        "name": t.name,
                        "description": t.description,
                        "input_schema": t.parameters,
                    })
                })
                .collect();
            body["tools"] = Value::Array(tools);
        }
        Ok(body)
    }
}

/// Convert the neutral transcript to Anthropic message blocks.
///
/// - `System` messages are skipped (they belong in the top-level `system`).
/// - Tool results become `user` messages with `tool_result` blocks.
/// - Consecutive user-role blocks are merged (Anthropic role rules).
/// - Assistant tool calls become `tool_use` blocks with parsed `input`.
pub fn to_messages(messages: &[AgentMessage]) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    let mut pending_user: Vec<Value> = Vec::new();
    for m in messages {
        match m.role {
            MessageRole::System => {}
            MessageRole::User => {
                flush_pending(&mut out, &mut pending_user);
                push_user_text(&mut out, &m.content);
                if !m.images.is_empty() {
                    if let Some(arr) = out.last_mut().and_then(|v| v.get_mut("content")).and_then(Value::as_array_mut) {
                        arr.extend(m.images.iter().map(image_block));
                    }
                }
            }
            MessageRole::Assistant => {
                flush_pending(&mut out, &mut pending_user);
                let mut blocks = Vec::new();
                if !m.content.is_empty() {
                    blocks.push(json!({"type": "text", "text": m.content}));
                }
                for c in &m.tool_calls {
                    let input: Value =
                        serde_json::from_str(&c.arguments).unwrap_or_else(|_| json!({}));
                    blocks.push(json!({
                        "type": "tool_use",
                        "id": c.id,
                        "name": c.name,
                        "input": input,
                    }));
                }
                if blocks.is_empty() {
                    blocks.push(json!({"type": "text", "text": ""}));
                }
                out.push(json!({"role": "assistant", "content": blocks}));
            }
            MessageRole::Tool if !m.images.is_empty() => {
                let mut content = vec![json!({"type": "text", "text": m.content})];
                content.extend(m.images.iter().map(image_block));
                pending_user.push(json!({
                    "type": "tool_result",
                    "tool_use_id": m.tool_call_id.clone().unwrap_or_default(),
                    "content": content,
                }));
            }
            MessageRole::Tool => pending_user.push(json!({
                "type": "tool_result",
                "tool_use_id": m.tool_call_id.clone().unwrap_or_default(),
                "content": m.content,
            })),
        }
    }
    flush_pending(&mut out, &mut pending_user);
    out
}

fn image_block(img: &crate::types::Attachment) -> Value {
    json!({"type": "image", "source": {"type": "base64", "media_type": img.mime, "data": img.data_b64}})
}

fn flush_pending(out: &mut Vec<Value>, pending: &mut Vec<Value>) {
    if !pending.is_empty() {
        out.push(json!({"role": "user", "content": Value::Array(std::mem::take(pending))}));
    }
}

fn push_user_text(out: &mut Vec<Value>, text: &str) {
    let last_is_user = out
        .last()
        .and_then(|v| v.get("role"))
        .and_then(Value::as_str)
        == Some("user");
    if last_is_user {
        if let Some(arr) = out
            .last_mut()
            .and_then(|v| v.get_mut("content"))
            .and_then(Value::as_array_mut)
        {
            arr.push(json!({"type": "text", "text": text}));
            return;
        }
    }
    out.push(json!({"role": "user", "content": [{"type": "text", "text": text}]}));
}

/// Parse one Anthropic SSE event into neutral chunks (pure, unit-testable).
///
/// The event type comes from the SSE `event:` field, falling back to the
/// JSON `type` field. Unknown events (ping, content_block_stop, ...) yield
/// no chunks; an `error` event becomes a structured provider error.
pub fn parse_event(event: Option<&str>, data: &str) -> Result<Vec<StreamChunk>, AgentError> {
    let trimmed = data.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let v: Value = serde_json::from_str(trimmed)?;
    let etype = event
        .map(str::to_string)
        .or_else(|| {
            v.get("type")
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .unwrap_or_default();

    match etype.as_str() {
        "message_start" => {
            let base = v
                .pointer("/message/usage/input_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let cache_create = v
                .pointer("/message/usage/cache_creation_input_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let cache_read = v
                .pointer("/message/usage/cache_read_input_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            Ok(vec![StreamChunk::Usage(Usage {
                input_tokens: base.saturating_add(cache_create).saturating_add(cache_read),
                output_tokens: 0,
            })])
        }
        "content_block_start" => {
            let index = v.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
            let block = v.get("content_block");
            let is_tool = block
                .and_then(|b| b.get("type"))
                .and_then(Value::as_str)
                == Some("tool_use");
            if is_tool {
                let id = block
                    .and_then(|b| b.get("id"))
                    .and_then(Value::as_str)
                    .map(str::to_string);
                let name = block
                    .and_then(|b| b.get("name"))
                    .and_then(Value::as_str)
                    .map(str::to_string);
                Ok(vec![StreamChunk::ToolCallDelta(ToolCallDelta {
                    index,
                    id,
                    name,
                    arguments: None,
                })])
            } else {
                Ok(Vec::new())
            }
        }
        "content_block_delta" => {
            let index = v.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
            let delta = v.get("delta");
            let dtype = delta
                .and_then(|d| d.get("type"))
                .and_then(Value::as_str)
                .unwrap_or("");
            match dtype {
                "thinking_delta" => {
                    let t = delta
                        .and_then(|d| d.get("thinking"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    Ok(if t.is_empty() {
                        Vec::new()
                    } else {
                        vec![StreamChunk::ThinkingDelta(t.to_string())]
                    })
                }
                "text_delta" => {
                    let t = delta
                        .and_then(|d| d.get("text"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    Ok(if t.is_empty() {
                        Vec::new()
                    } else {
                        vec![StreamChunk::TextDelta(t.to_string())]
                    })
                }
                "input_json_delta" => {
                    let partial = delta
                        .and_then(|d| d.get("partial_json"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    Ok(vec![StreamChunk::ToolCallDelta(ToolCallDelta {
                        index,
                        id: None,
                        name: None,
                        arguments: Some(partial.to_string()),
                    })])
                }
                // signature_delta and anything else carry no user-visible text.
                _ => Ok(Vec::new()),
            }
        }
        "message_delta" => {
            let output = v
                .pointer("/usage/output_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let mut chunks = vec![StreamChunk::Usage(Usage {
                input_tokens: 0,
                output_tokens: output,
            })];
            if v.pointer("/delta/stop_reason").and_then(Value::as_str) == Some("max_tokens") {
                chunks.push(StreamChunk::Truncated);
            }
            Ok(chunks)
        }
        "message_stop" => Ok(vec![StreamChunk::Done]),
        "error" => {
            let msg = v
                .pointer("/error/message")
                .and_then(Value::as_str)
                .unwrap_or("unknown error");
            Err(AgentError::Provider(msg.to_string()))
        }
        _ => Ok(Vec::new()),
    }
}

impl Provider for AnthropicClient {
    fn kind(&self) -> &'static str {
        "anthropic"
    }

    fn stream<'a>(
        &'a self,
        req: &'a CompletionRequest,
        sink: UnboundedSender<StreamChunk>,
    ) -> Pin<Box<dyn Future<Output = Result<AssistantReply, AgentError>> + Send + 'a>> {
        Box::pin(async move {
            if req.model.trim().is_empty() {
                return Err(AgentError::Config("Select a provider and model with /connect first".into()));
            }
            let url = format!("{}/v1/messages", self.base_url.trim_end_matches('/'));
            // Ensure max_tokens always leaves room above the requested thinking budget
            // so High/Xhigh effort never fails on models with small default output caps.
            let mut effective = req.clone();
            if let Some(budget) = anthropic_thinking_budget(effective.effort) {
                if budget >= effective.max_output_tokens {
                    effective.max_output_tokens = budget.saturating_add(4_096).min(64_000);
                }
            }
            let mut body = Self::build_request(&effective)?;

            // Enable Anthropic ephemeral prompt caching on system prompt & last tool spec.
            if let Some(sys_str) = body.get("system").and_then(Value::as_str).map(str::to_string) {
                body["system"] = json!([{
                    "type": "text",
                    "text": sys_str,
                    "cache_control": { "type": "ephemeral" }
                }]);
            }
            if let Some(tools) = body.get_mut("tools").and_then(Value::as_array_mut) {
                if let Some(last) = tools.last_mut().and_then(Value::as_object_mut) {
                    last.insert("cache_control".into(), json!({ "type": "ephemeral" }));
                }
            }

            tracing::debug!(url = %url, model = %effective.model, "anthropic streaming request");

            let mut builder = self
                .client
                .post(&url)
                .header("anthropic-version", "2023-06-01")
                .header("content-type", "application/json")
                .json(&body);
            if anthropic_thinking_budget(effective.effort).is_some() && !effective.tools.is_empty() {
                builder = builder.header("anthropic-beta", "interleaved-thinking-2025-05-14");
            }
            if let Some(key) = self.api_key.as_deref() {
                builder = builder.header("x-api-key", key);
            }
            let resp = builder.send().await?;
            if !resp.status().is_success() {
                let status = resp.status();
                let headers = resp.headers().clone();
                let text = resp.text().await.unwrap_or_default();
                return Err(AgentError::Provider(format_http_error(status, &headers, &text)));
            }

            let mut parser = SseParser::new();
            let mut acc = ReplyAccumulator::new();
            let mut stream = resp.bytes_stream();
            while let Some(item) = stream.next().await {
                let bytes = item?;
                for ev in parser.feed(&bytes) {
                    for chunk in parse_event(ev.event.as_deref(), &ev.data)? {
                        acc.push(chunk.clone());
                        let _ = sink.send(chunk);
                    }
                }
            }
            Ok(acc.finish())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ToolCall, ToolSpec};
    use serde_json::json;
    use shared::ThinkingLevel;

    fn sample_request(effort: ThinkingLevel, max_output_tokens: u32) -> CompletionRequest {
        CompletionRequest {
            model: "claude-sonnet-4-5".into(),
            max_output_tokens,
            system: Some("be helpful".into()),
            messages: vec![AgentMessage::user("hi")],
            tools: vec![ToolSpec {
                name: "read_file".into(),
                description: "read a file".into(),
                parameters: json!({"type": "object"}),
            }],
            effort,
            temperature: Some(0.5),
        }
    }

    #[test]
    fn build_request_thinking_budgets_per_effort() {
        let cases = [
            (ThinkingLevel::Low, 2_048u32),
            (ThinkingLevel::Medium, 8_192),
            (ThinkingLevel::High, 16_384),
            (ThinkingLevel::Xhigh, 32_768),
        ];
        for (effort, budget) in cases {
            let body =
                AnthropicClient::build_request(&sample_request(effort, 64_000)).expect("build");
            assert_eq!(body["thinking"]["type"], "enabled");
            assert_eq!(body["thinking"]["budget_tokens"], budget);
            // Temperature is omitted while thinking is enabled.
            assert!(body.get("temperature").is_none());
        }
    }

    #[test]
    fn build_request_off_effort_keeps_temperature_no_thinking() {
        let body =
            AnthropicClient::build_request(&sample_request(ThinkingLevel::Off, 64_000))
                .expect("build");
        assert!(body.get("thinking").is_none());
        assert_eq!(body["temperature"], 0.5);
    }

    #[test]
    fn build_request_rejects_budget_above_max_tokens() {
        // xhigh budget (32768) does not fit below 16384 max_tokens.
        let err = AnthropicClient::build_request(&sample_request(ThinkingLevel::Xhigh, 16_384))
            .expect_err("must fail");
        assert!(matches!(err, AgentError::Provider(_)));
    }

    #[test]
    fn build_request_tools_and_system_shape() {
        let body =
            AnthropicClient::build_request(&sample_request(ThinkingLevel::High, 64_000))
                .expect("build");
        assert_eq!(body["model"], "claude-sonnet-4-5");
        assert_eq!(body["max_tokens"], 64_000);
        assert_eq!(body["stream"], true);
        assert_eq!(body["system"], "be helpful");
        let tools = body["tools"].as_array().expect("tools");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["name"], "read_file");
        assert_eq!(tools[0]["input_schema"]["type"], "object");
    }

    #[test]
    fn to_messages_converts_and_merges_user_blocks() {
        let messages = vec![
            AgentMessage::user("hi"),
            AgentMessage::assistant(
                "ok",
                vec![ToolCall {
                    id: "c1".into(),
                    name: "read_file".into(),
                    arguments: "{\"path\": \"a.txt\"}".into(),
                }],
            ),
            AgentMessage::tool_result("c1", "file contents"),
            AgentMessage::user("again"),
        ];
        let out = to_messages(&messages);
        assert_eq!(out.len(), 3);

        // [0] plain user text.
        assert_eq!(out[0]["role"], "user");
        assert_eq!(out[0]["content"][0]["type"], "text");
        assert_eq!(out[0]["content"][0]["text"], "hi");

        // [1] assistant with text + tool_use block (input parsed).
        assert_eq!(out[1]["role"], "assistant");
        assert_eq!(out[1]["content"][0]["type"], "text");
        assert_eq!(out[1]["content"][1]["type"], "tool_use");
        assert_eq!(out[1]["content"][1]["id"], "c1");
        assert_eq!(out[1]["content"][1]["name"], "read_file");
        assert_eq!(out[1]["content"][1]["input"]["path"], "a.txt");

        // [2] tool_result merged with the following user text.
        assert_eq!(out[2]["role"], "user");
        let blocks = out[2]["content"].as_array().expect("blocks");
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0]["type"], "tool_result");
        assert_eq!(blocks[0]["tool_use_id"], "c1");
        assert_eq!(blocks[1]["type"], "text");
        assert_eq!(blocks[1]["text"], "again");
    }

    #[test]
    fn to_messages_malformed_tool_args_fall_back_to_empty_object() {
        let messages = vec![AgentMessage::assistant(
            "bad",
            vec![ToolCall {
                id: "c1".into(),
                name: "read_file".into(),
                arguments: "not-json".into(),
            }],
        )];
        let out = to_messages(&messages);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0]["content"][1]["input"], json!({}));
    }

    #[test]
    fn parse_event_covers_all_event_types() {
        // message_start carries input usage.
        let chunks = parse_event(
            Some("message_start"),
            r#"{"type":"message_start","message":{"usage":{"input_tokens":100,"output_tokens":0}}}"#,
        )
        .expect("message_start");
        assert_eq!(
            chunks,
            vec![StreamChunk::Usage(Usage {
                input_tokens: 100,
                output_tokens: 0,
            })]
        );

        // content_block_start with tool_use emits id+name delta.
        let chunks = parse_event(
            Some("content_block_start"),
            r#"{"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_1","name":"read_file"}}"#,
        )
        .expect("block start");
        assert_eq!(
            chunks,
            vec![StreamChunk::ToolCallDelta(ToolCallDelta {
                index: 2,
                id: Some("toolu_1".into()),
                name: Some("read_file".into()),
                arguments: None,
            })]
        );

        // content_block_start with text yields nothing.
        assert!(parse_event(
            Some("content_block_start"),
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"text"}}"#
        )
        .expect("text block")
        .is_empty());

        // thinking_delta / text_delta / input_json_delta.
        assert_eq!(
            parse_event(
                Some("content_block_delta"),
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"hmm"}}"#
            )
            .expect("thinking"),
            vec![StreamChunk::ThinkingDelta("hmm".into())]
        );
        assert_eq!(
            parse_event(
                Some("content_block_delta"),
                r#"{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"hi"}}"#
            )
            .expect("text"),
            vec![StreamChunk::TextDelta("hi".into())]
        );
        assert_eq!(
            parse_event(
                Some("content_block_delta"),
                r#"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"a\":"}}"#
            )
            .expect("json"),
            vec![StreamChunk::ToolCallDelta(ToolCallDelta {
                index: 2,
                id: None,
                name: None,
                arguments: Some("{\"a\":".into()),
            })]
        );

        // signature_delta and unknown events yield nothing.
        assert!(parse_event(
            Some("content_block_delta"),
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"abc"}}"#
        )
        .expect("signature")
        .is_empty());
        assert!(parse_event(Some("ping"), r#"{"type":"ping"}"#)
            .expect("ping")
            .is_empty());

        // message_delta carries cumulative output usage.
        assert_eq!(
            parse_event(
                Some("message_delta"),
                r#"{"type":"message_delta","usage":{"output_tokens":77}}"#
            )
            .expect("message_delta"),
            vec![StreamChunk::Usage(Usage {
                input_tokens: 0,
                output_tokens: 77,
            })]
        );

        // message_stop -> Done.
        assert_eq!(
            parse_event(Some("message_stop"), r#"{"type":"message_stop"}"#)
                .expect("stop"),
            vec![StreamChunk::Done]
        );

        // error event -> structured provider error.
        let err = parse_event(
            Some("error"),
            r#"{"type":"error","error":{"type":"overloaded_error","message":"overloaded"}}"#,
        )
        .expect_err("error event");
        assert!(matches!(err, AgentError::Provider(ref m) if m == "overloaded"));

        // Missing event field: falls back to JSON type.
        assert_eq!(
            parse_event(None, r#"{"type":"message_stop"}"#).expect("fallback"),
            vec![StreamChunk::Done]
        );

        // Malformed JSON is a structured error.
        assert!(matches!(parse_event(None, "{oops"), Err(AgentError::Json(_))));
    }

    #[test]
    fn anthropic_stream_assembly_from_canned_sse() {
        let feed = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":100,\"output_tokens\":0}}}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"analyzing\"}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hi there\"}}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"read_file\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"pat\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"h\\\": \\\"b.txt\\\"}\"}}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":77}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );

        let mut parser = SseParser::new();
        let mut acc = ReplyAccumulator::new();
        for ev in parser.feed(feed.as_bytes()) {
            for chunk in parse_event(ev.event.as_deref(), &ev.data).expect("parse event") {
                acc.push(chunk);
            }
        }

        let reply = acc.finish();
        assert_eq!(reply.content, "Hi there");
        assert_eq!(reply.thinking, "analyzing");
        assert_eq!(reply.tool_calls.len(), 1);
        assert_eq!(reply.tool_calls[0].id, "toolu_1");
        assert_eq!(reply.tool_calls[0].name, "read_file");
        assert_eq!(reply.tool_calls[0].arguments, "{\"path\": \"b.txt\"}");
        assert_eq!(reply.usage.input_tokens, 100);
        assert_eq!(reply.usage.output_tokens, 77);
        assert!(!reply.truncated);
    }

    #[test]
    fn parse_event_sums_prompt_cache_tokens_and_flags_max_tokens_truncation() {
        let start = r#"{"type":"message_start","message":{"usage":{"input_tokens":50,"cache_creation_input_tokens":120,"cache_read_input_tokens":830}}}"#;
        let chunks = parse_event(Some("message_start"), start).expect("parse start");
        assert_eq!(
            chunks,
            vec![StreamChunk::Usage(Usage {
                input_tokens: 1000,
                output_tokens: 0,
            })]
        );

        let delta = r#"{"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":{"output_tokens":4096}}"#;
        let dchunks = parse_event(Some("message_delta"), delta).expect("parse delta");
        assert!(dchunks.contains(&StreamChunk::Truncated));
    }
}