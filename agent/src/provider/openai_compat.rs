//! OpenAI-compatible streaming provider.
//!
//! Works with OpenAI, local Strata (`http://127.0.0.1:8080/v1`), Ollama,
//! llama.cpp and OpenRouter. Supports `reasoning_effort`, streaming
//! `reasoning_content` plus inline `<think>` tag parsing, incremental
//! `tool_calls` assembly and final usage reporting.

use std::future::Future;
use std::pin::Pin;

use futures_util::StreamExt;
use serde_json::json;
use shared::MessageRole;
use tokio::sync::mpsc::UnboundedSender;

use crate::provider::{
    format_http_error, openai_reasoning_effort, Provider, ReplyAccumulator, SseParser,
};
use crate::types::{AgentError, AssistantReply, StreamChunk, ToolCallDelta, Usage};

pub struct OpenAiCompat {
    client: reqwest::Client,
    base_url: String,
    api_key: Option<String>,
}

impl OpenAiCompat {
    pub fn new(base_url: String, api_key: Option<String>) -> Self {
        Self {
            client: reqwest::Client::new(),
            base_url,
            api_key,
        }
    }

    /// Build the `chat/completions` request body (pure, unit-testable).
    pub fn build_request(req: &crate::provider::CompletionRequest) -> serde_json::Value {
        let mut messages = Vec::new();
        if let Some(sys) = req.system.as_deref().filter(|s| !s.is_empty()) {
            messages.push(json!({"role": "system", "content": sys}));
        }
        // Araç sonucu görselleri araç mesajı içinde taşınamaz; ardışık araç
        // mesajları bitince tek bir kullanıcı mesajıyla eklenir.
        let mut tool_images: Vec<serde_json::Value> = Vec::new();
        let image_part = |img: &crate::types::Attachment| json!({"type": "image_url", "image_url": {"url": img.data_url()}});
        for m in &req.messages {
            if m.role != MessageRole::Tool && !tool_images.is_empty() {
                let mut parts = vec![json!({"type": "text", "text": "Images returned by the tool calls above:"})];
                parts.append(&mut tool_images);
                messages.push(json!({"role": "user", "content": parts}));
            }
            match m.role {
                MessageRole::System => {
                    messages.push(json!({"role": "system", "content": m.content}));
                }
                MessageRole::User if !m.images.is_empty() => {
                    let mut parts = vec![json!({"type": "text", "text": m.content})];
                    parts.extend(m.images.iter().map(image_part));
                    messages.push(json!({"role": "user", "content": parts}));
                }
                MessageRole::User => {
                    messages.push(json!({"role": "user", "content": m.content}));
                }
                MessageRole::Assistant => {
                    let mut msg = json!({"role": "assistant", "content": m.content});
                    if !m.tool_calls.is_empty() {
                        let calls: Vec<serde_json::Value> = m
                            .tool_calls
                            .iter()
                            .map(|c| {
                                json!({
                                    "id": c.id,
                                    "type": "function",
                                    "function": {"name": c.name, "arguments": c.arguments},
                                })
                            })
                            .collect();
                        msg["tool_calls"] = serde_json::Value::Array(calls);
                    }
                    messages.push(msg);
                }
                MessageRole::Tool => {
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": m.tool_call_id.clone().unwrap_or_default(),
                        "content": m.content,
                    }));
                    tool_images.extend(m.images.iter().map(image_part));
                }
            }
        }
        if !tool_images.is_empty() {
            let mut parts = vec![json!({"type": "text", "text": "Images returned by the tool calls above:"})];
            parts.append(&mut tool_images);
            messages.push(json!({"role": "user", "content": parts}));
        }

        let mut body = json!({
            "model": req.model,
            "messages": messages,
            "stream": true,
            "stream_options": {"include_usage": true},
            "max_tokens": req.max_output_tokens,
        });
        if let Some(temp) = req.temperature {
            body["temperature"] = json!(temp);
        }
        if let Some(effort) = openai_reasoning_effort(req.effort) {
            body["reasoning_effort"] = json!(effort);
        }
        if !req.tools.is_empty() {
            let tools: Vec<serde_json::Value> = req
                .tools
                .iter()
                .map(|t| {
                    json!({
                        "type": "function",
                        "function": {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters,
                        },
                    })
                })
                .collect();
            body["tools"] = serde_json::Value::Array(tools);
            body["tool_choice"] = json!("auto");
        }
        body
    }

    /// Parse one SSE `data:` payload into neutral chunks (pure, unit-testable).
    ///
    /// Handles `[DONE]`, content deltas, `reasoning_content` deltas,
    /// incremental `tool_calls` deltas and the final usage-only chunk.
    pub fn parse_chunk(data: &str) -> Result<Vec<StreamChunk>, AgentError> {
        let trimmed = data.trim();
        if trimmed == "[DONE]" {
            return Ok(vec![StreamChunk::Done]);
        }
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        let v: serde_json::Value = serde_json::from_str(trimmed)?;
        // Errors can arrive inside an HTTP 200 stream; never turn them into an
        // empty reply.
        if let Some(err) = v.get("error").filter(|e| !e.is_null()) {
            let msg = err.get("message").and_then(serde_json::Value::as_str).unwrap_or("unknown error");
            let kind = err.get("type").and_then(serde_json::Value::as_str).unwrap_or("error");
            return Err(AgentError::Provider(format!("stream error ({kind}): {msg}")));
        }
        let mut chunks = Vec::new();

        // Usage may arrive in its own final chunk (stream_options.include_usage)
        // or alongside a delta; never skip the delta in that case.
        if let Some(u) = v.get("usage").filter(|u| !u.is_null()) {
            let usage = Usage {
                input_tokens: u
                    .get("prompt_tokens")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(0),
                output_tokens: u
                    .get("completion_tokens")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(0),
            };
            chunks.push(StreamChunk::Usage(usage));
        }

        let finish_reason = v
            .pointer("/choices/0/finish_reason")
            .and_then(serde_json::Value::as_str);

        let Some(delta) = v.pointer("/choices/0/delta") else {
            if finish_reason == Some("length") {
                chunks.push(StreamChunk::Truncated);
            }
            return Ok(chunks); // role-only or keep-alive chunk
        };
        if let Some(text) = delta
            .get("content")
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
        {
            chunks.push(StreamChunk::TextDelta(text.to_string()));
        }
        let reason = delta
            .get("reasoning_content")
            .or_else(|| delta.get("reasoning"))
            .or_else(|| delta.get("thinking"))
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty());
        if let Some(reason) = reason {
            chunks.push(StreamChunk::ThinkingDelta(reason.to_string()));
        }
        if let Some(calls) = delta.get("tool_calls").and_then(serde_json::Value::as_array) {
            for c in calls {
                let index = c
                    .get("index")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(0) as usize;
                let id = c
                    .get("id")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_string);
                let func = c.get("function");
                let name = func
                    .and_then(|f| f.get("name"))
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_string);
                let args = func
                    .and_then(|f| f.get("arguments"))
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_string);
                chunks.push(StreamChunk::ToolCallDelta(ToolCallDelta {
                    index,
                    id,
                    name,
                    arguments: args,
                }));
            }
        }
        if finish_reason == Some("length") {
            chunks.push(StreamChunk::Truncated);
        }
        Ok(chunks)
    }
}

impl Provider for OpenAiCompat {
    fn kind(&self) -> &'static str {
        "openai_compat"
    }

    fn stream<'a>(
        &'a self,
        req: &'a crate::provider::CompletionRequest,
        sink: UnboundedSender<StreamChunk>,
    ) -> Pin<Box<dyn Future<Output = Result<AssistantReply, AgentError>> + Send + 'a>> {
        Box::pin(async move {
            if req.model.trim().is_empty() {
                return Err(AgentError::Config("Select a provider and model with /connect first".into()));
            }
            let url = format!("{}/chat/completions", self.base_url.trim_end_matches('/'));
            let mut body = Self::build_request(req);
            // OpenAI official API rejects "xhigh" and requires max_completion_tokens
            // (with no custom temperature) on o1/o3/o4/gpt-5 reasoning models.
            if self.base_url.contains("api.openai.com") {
                if body.get("reasoning_effort").and_then(|v| v.as_str()) == Some("xhigh") {
                    body["reasoning_effort"] = json!("high");
                }
                let ml = req.model.to_ascii_lowercase();
                if ml.starts_with("o1") || ml.starts_with("o3") || ml.starts_with("o4") || ml.starts_with("gpt-5") {
                    if let Some(max_t) = body.as_object_mut().and_then(|o| o.remove("max_tokens")) {
                        body["max_completion_tokens"] = max_t;
                    }
                    if let Some(o) = body.as_object_mut() {
                        o.remove("temperature");
                    }
                }
            }
            tracing::debug!(url = %url, model = %req.model, "openai_compat streaming request");
            let mut emitted = false;
            match self.send_stream(&url, &body, &sink, &mut emitted).await {
                // Some hosted models reject one particular effort level (NVIDIA's
                // Qwen refuses "medium"). Nothing was shown yet, so retry once
                // with the server's default reasoning instead of failing the turn.
                Err(AgentError::Provider(msg)) if !emitted && body.get("reasoning_effort").is_some() && is_invalid_request(&msg) => {
                    tracing::warn!(error = %msg, "provider rejected reasoning_effort; retrying without it");
                    if let Some(o) = body.as_object_mut() {
                        o.remove("reasoning_effort");
                    }
                    self.send_stream(&url, &body, &sink, &mut emitted).await
                }
                other => other,
            }
        })
    }
}

impl OpenAiCompat {
    /// Send one streaming request and forward its chunks; `emitted` turns true
    /// once anything reached the sink (a retry would then duplicate output).
    async fn send_stream(
        &self,
        url: &str,
        body: &serde_json::Value,
        sink: &UnboundedSender<StreamChunk>,
        emitted: &mut bool,
    ) -> Result<AssistantReply, AgentError> {
        let mut builder = self.client.post(url).json(body);
        if let Some(key) = self.api_key.as_deref() {
            builder = builder.bearer_auth(key);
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
        let mut filter = ThinkTagFilter::new();
        let mut stream = resp.bytes_stream();
        let mut forward = |c: StreamChunk, acc: &mut ReplyAccumulator| {
            *emitted = true;
            acc.push(c.clone());
            let _ = sink.send(c);
        };
        while let Some(item) = stream.next().await {
            let bytes = item?;
            for ev in parser.feed(&bytes) {
                for chunk in Self::parse_chunk(&ev.data)? {
                    match chunk {
                        // Servers that inline thinking into content get the
                        // <think> tags split out here.
                        StreamChunk::TextDelta(t) => {
                            let (think, rest) = filter.push(&t);
                            if !think.is_empty() {
                                forward(StreamChunk::ThinkingDelta(think), &mut acc);
                            }
                            if !rest.is_empty() {
                                forward(StreamChunk::TextDelta(rest), &mut acc);
                            }
                        }
                        other => forward(other, &mut acc),
                    }
                }
            }
        }
        // End of stream: release any held-back partial tag tail.
        let (think, rest) = filter.flush();
        if !think.is_empty() {
            forward(StreamChunk::ThinkingDelta(think), &mut acc);
        }
        if !rest.is_empty() {
            forward(StreamChunk::TextDelta(rest), &mut acc);
        }
        Ok(acc.finish())
    }
}

fn is_invalid_request(msg: &str) -> bool {
    msg.contains("HTTP 400") || msg.contains("invalid_request")
}

/// Splits inline `<think>...</think>` segments out of streamed content.
///
/// Some OpenAI-compatible servers (and some local quantizations) inline
/// reasoning into `content` instead of emitting `reasoning_content`. The
/// filter is stateful across chunks so tags may split at any boundary: a
/// trailing fragment that could still grow into a tag is held back in
/// `pending` until the next chunk resolves it.
#[derive(Debug, Default)]
pub struct ThinkTagFilter {
    in_think: bool,
    pending: String,
}

const OPEN_TAG: &str = "<think>";
const CLOSE_TAG: &str = "</think>";

/// Length of the longest suffix of `text` that is a proper prefix of `tag`,
/// so split tags can be held back across chunk boundaries.
fn tag_prefix_hold(text: &str, tag: &str) -> usize {
    let bytes = text.as_bytes();
    for k in (1..tag.len()).rev() {
        if bytes.len() >= k && bytes[bytes.len() - k..] == tag.as_bytes()[..k] {
            return k;
        }
    }
    0
}

impl ThinkTagFilter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed a content fragment; returns `(thinking_out, content_out)`.
    pub fn push(&mut self, text: &str) -> (String, String) {
        let mut buf = std::mem::take(&mut self.pending);
        buf.push_str(text);
        let mut thinking = String::new();
        let mut content = String::new();
        let mut rest: &str = &buf;
        loop {
            if self.in_think {
                match rest.find(CLOSE_TAG) {
                    Some(i) => {
                        thinking.push_str(&rest[..i]);
                        rest = &rest[i + CLOSE_TAG.len()..];
                        self.in_think = false;
                    }
                    None => {
                        let hold = tag_prefix_hold(rest, CLOSE_TAG);
                        let split = rest.len() - hold;
                        thinking.push_str(&rest[..split]);
                        self.pending = rest[split..].to_string();
                        return (thinking, content);
                    }
                }
            } else {
                match rest.find(OPEN_TAG) {
                    Some(i) => {
                        content.push_str(&rest[..i]);
                        rest = &rest[i + OPEN_TAG.len()..];
                        self.in_think = true;
                    }
                    None => {
                        let hold = tag_prefix_hold(rest, OPEN_TAG);
                        let split = rest.len() - hold;
                        content.push_str(&rest[..split]);
                        self.pending = rest[split..].to_string();
                        return (thinking, content);
                    }
                }
            }
        }
    }

    /// End of stream: release any held-back tail. Inside an unclosed think
    /// block the tail is thinking; otherwise it is literal content.
    pub fn flush(&mut self) -> (String, String) {
        let tail = std::mem::take(&mut self.pending);
        let in_think = std::mem::take(&mut self.in_think);
        if in_think {
            (tail, String::new())
        } else {
            (String::new(), tail)
        }
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn images_follow_all_tool_results() {
        use crate::types::{AgentMessage, Attachment, ToolCall};
        let img = Attachment { name: "a.png".into(), mime: "image/png".into(), data_b64: "AAAA".into(), width: 1, height: 1 };
        let mut first = AgentMessage::tool_result("1", "ok");
        first.images = vec![img.clone()];
        let req = crate::provider::CompletionRequest {
            model: "gpt-5".into(),
            max_output_tokens: 100,
            system: None,
            messages: vec![
                AgentMessage::user_with_images("look", vec![img]),
                AgentMessage::assistant("", vec![
                    ToolCall { id: "1".into(), name: "view_image".into(), arguments: "{}".into() },
                    ToolCall { id: "2".into(), name: "read_file".into(), arguments: "{}".into() },
                ]),
                first,
                AgentMessage::tool_result("2", "text"),
            ],
            tools: vec![],
            effort: shared::ThinkingLevel::Off,
            temperature: None,
        };
        let body = OpenAiCompat::build_request(&req);
        let msgs = body["messages"].as_array().unwrap();
        assert_eq!(msgs[0]["content"][1]["image_url"]["url"], "data:image/png;base64,AAAA");
        let roles: Vec<&str> = msgs.iter().map(|m| m["role"].as_str().unwrap()).collect();
        assert_eq!(roles, ["user", "assistant", "tool", "tool", "user"]);
    }
    use super::*;
    use crate::provider::CompletionRequest;
    use crate::types::{AgentMessage, ToolCall, ToolSpec};
    use serde_json::json;
    use shared::ThinkingLevel;

    fn sample_request(effort: ThinkingLevel) -> CompletionRequest {
        CompletionRequest {
            model: "qwen4-35b-a3b-ud-iq4_xs".into(),
            max_output_tokens: 4096,
            system: Some("you are a coding agent".into()),
            messages: vec![
                AgentMessage::user("fix the bug"),
                AgentMessage::assistant(
                    "let me look",
                    vec![ToolCall {
                        id: "c1".into(),
                        name: "read_file".into(),
                        arguments: "{\"path\": \"a.txt\"}".into(),
                    }],
                ),
                AgentMessage::tool_result("c1", "file contents here"),
            ],
            tools: vec![ToolSpec {
                name: "read_file".into(),
                description: "read a file".into(),
                parameters: json!({"type": "object", "properties": {"path": {"type": "string"}}}),
            }],
            effort,
            temperature: Some(0.5),
        }
    }

    #[test]
    fn build_request_full_shape() {
        let body = OpenAiCompat::build_request(&sample_request(ThinkingLevel::High));

        assert_eq!(body["model"], "qwen4-35b-a3b-ud-iq4_xs");
        assert_eq!(body["stream"], true);
        assert_eq!(body["stream_options"]["include_usage"], true);
        assert_eq!(body["max_tokens"], 4096);
        assert_eq!(body["reasoning_effort"], "high");
        assert_eq!(body["temperature"], 0.5);
        assert_eq!(body["tool_choice"], "auto");

        let msgs = body["messages"].as_array().expect("messages array");
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[0]["content"], "you are a coding agent");
        assert_eq!(msgs[1]["role"], "user");
        assert_eq!(msgs[2]["role"], "assistant");
        assert_eq!(msgs[2]["tool_calls"][0]["function"]["name"], "read_file");
        assert_eq!(msgs[2]["tool_calls"][0]["type"], "function");
        assert_eq!(msgs[3]["role"], "tool");
        assert_eq!(msgs[3]["tool_call_id"], "c1");

        let tools = body["tools"].as_array().expect("tools array");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["type"], "function");
        assert_eq!(tools[0]["function"]["name"], "read_file");
        assert_eq!(tools[0]["function"]["parameters"]["type"], "object");
    }

    #[test]
    fn build_request_off_effort_omits_reasoning_and_optionals() {
        let mut req = sample_request(ThinkingLevel::Off);
        req.temperature = None;
        req.tools.clear();
        req.system = None;
        let body = OpenAiCompat::build_request(&req);
        assert!(body.get("reasoning_effort").is_none());
        assert!(body.get("temperature").is_none());
        assert!(body.get("tools").is_none());
        assert!(body.get("tool_choice").is_none());
        // No leading system message when system is None.
        let msgs = body["messages"].as_array().expect("messages");
        assert_eq!(msgs[0]["role"], "user");
    }

    #[test]
    fn parse_chunk_surfaces_in_stream_errors() {
        let err = OpenAiCompat::parse_chunk(r#"{"error":{"message":"Invalid request","type":"invalid_request_error","code":400}}"#)
            .expect_err("error chunk must fail the stream");
        let msg = err.to_string();
        assert!(msg.contains("Invalid request") && is_invalid_request(&msg), "{msg}");
        assert!(!is_invalid_request("HTTP 429 Too Many Requests"));
    }

    #[test]
    fn parse_chunk_covers_all_delta_shapes() {
        // [DONE] sentinel.
        assert_eq!(
            OpenAiCompat::parse_chunk("[DONE]").expect("done"),
            vec![StreamChunk::Done]
        );
        // Empty payload.
        assert!(OpenAiCompat::parse_chunk("  ").expect("empty").is_empty());
        // Role-only chunk (no delta).
        assert!(OpenAiCompat::parse_chunk(r#"{"choices":[{"delta":{"role":"assistant"}}]}"#)
            .expect("role chunk")
            .is_empty());
        // Content delta.
        assert_eq!(
            OpenAiCompat::parse_chunk(r#"{"choices":[{"delta":{"content":"hi"}}]}"#)
                .expect("content"),
            vec![StreamChunk::TextDelta("hi".into())]
        );
        // reasoning_content delta.
        assert_eq!(
            OpenAiCompat::parse_chunk(
                r#"{"choices":[{"delta":{"reasoning_content":"think"}}]}"#
            )
            .expect("reasoning"),
            vec![StreamChunk::ThinkingDelta("think".into())]
        );
        // tool_calls delta.
        let chunks = OpenAiCompat::parse_chunk(
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"read_file","arguments":"{\"p"}}]}}]}"#,
        )
        .expect("tool delta");
        assert_eq!(
            chunks,
            vec![StreamChunk::ToolCallDelta(ToolCallDelta {
                index: 0,
                id: Some("c1".into()),
                name: Some("read_file".into()),
                arguments: Some("{\"p".into()),
            })]
        );
        // Usage-only chunk.
        assert_eq!(
            OpenAiCompat::parse_chunk(r#"{"usage":{"prompt_tokens":15,"completion_tokens":42}}"#)
                .expect("usage"),
            vec![StreamChunk::Usage(Usage {
                input_tokens: 15,
                output_tokens: 42,
            })]
        );
        // Malformed JSON is a structured error.
        assert!(matches!(
            OpenAiCompat::parse_chunk("{not json"),
            Err(AgentError::Json(_))
        ));
    }

    #[test]
    fn think_tag_filter_plain_text_passes_through() {
        let mut f = ThinkTagFilter::new();
        assert_eq!(f.push("hello world"), (String::new(), "hello world".into()));
        assert_eq!(f.push(" more"), (String::new(), " more".into()));
    }

    #[test]
    fn think_tag_filter_full_and_split_across_chunks() {
        let mut f = ThinkTagFilter::new();
        assert_eq!(f.push("<think>think "), ("think ".into(), String::new()));
        assert_eq!(f.push("ing</think>answer"), ("ing".into(), "answer".into()));
        assert_eq!(f.push("tail"), (String::new(), "tail".into()));
    }

    #[test]
    fn think_tag_filter_unclosed_and_multiple_segments() {
        let mut f = ThinkTagFilter::new();
        // Unclosed tag: everything after <think> stays "thinking".
        assert_eq!(f.push("x<think>y"), ("y".into(), "x".into()));
        assert_eq!(f.push("z"), ("z".into(), String::new()));
        // flush() releases the held tail as thinking when unclosed.
        assert_eq!(f.flush(), (String::new(), String::new()));

        let mut g = ThinkTagFilter::new();
        assert_eq!(
            g.push("a<think>x</think>b<think>y</think>c"),
            ("xy".into(), "abc".into())
        );
    }

    #[test]
    fn think_tag_filter_split_across_chunk_boundaries() {
        let mut f = ThinkTagFilter::new();
        // Opening tag split: "<thi" + "nk>".
        assert_eq!(f.push("<thi"), (String::new(), String::new()));
        assert_eq!(f.push("nk>inner</thi"), ("inner".into(), String::new()));
        // Closing tag split: "</thi" + "nk>".
        assert_eq!(f.push("nk>after"), (String::new(), "after".into()));
        assert_eq!(f.flush(), (String::new(), String::new()));

        // Single-character splits of the closing tag also work.
        let mut g = ThinkTagFilter::new();
        assert_eq!(g.push("a<think>b"), ("b".into(), "a".into()));
        assert_eq!(g.push("<"), (String::new(), String::new()));
        assert_eq!(g.push("/"), (String::new(), String::new()));
        assert_eq!(g.push("think>tail"), (String::new(), "tail".into()));
    }

    #[test]
    fn openai_stream_assembly_from_canned_sse() {
        // Simulates a Strata/Qwen4 stream: reasoning_content + content +
        // fragmented tool_calls + usage + [DONE], fed in two byte chunks to
        // also exercise parser buffering.
        let feed1 = r#"data: {"choices":[{"delta":{"role":"assistant"}}]}

data: {"choices":[{"delta":{"reasoning_content":"let me "}}]}

data: {"choices":[{"delta":{"reasoning_content":"think"}}]}

data: {"choices":[{"delta":{"content":"Hello! "}}]}

data: {"choices":[{"delta":{"content":"world"}}]}

data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","fun"#;
        let feed2 = r#"ction":{"name":"read_file","arguments":"{\"path\":"}}]}}]}

data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"a.txt\"}"}}]}}]}

data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}

data: {"usage":{"prompt_tokens":15,"completion_tokens":42}}

data: [DONE]

"#;

        let mut parser = SseParser::new();
        let mut acc = ReplyAccumulator::new();
        let mut filter = ThinkTagFilter::new();
        for feed in [feed1, feed2] {
            for ev in parser.feed(feed.as_bytes()) {
                for chunk in OpenAiCompat::parse_chunk(&ev.data).expect("parse chunk") {
                    let chunks = match chunk {
                        StreamChunk::TextDelta(t) => {
                            let (think, rest) = filter.push(&t);
                            let mut out = Vec::new();
                            if !think.is_empty() {
                                out.push(StreamChunk::ThinkingDelta(think));
                            }
                            if !rest.is_empty() {
                                out.push(StreamChunk::TextDelta(rest));
                            }
                            out
                        }
                        other => vec![other],
                    };
                    for c in chunks {
                        acc.push(c);
                    }
                }
            }
        }

        let reply = acc.finish();
        assert_eq!(reply.content, "Hello! world");
        assert_eq!(reply.thinking, "let me think");
        assert_eq!(reply.tool_calls.len(), 1);
        assert_eq!(reply.tool_calls[0].id, "call_1");
        assert_eq!(reply.tool_calls[0].name, "read_file");
        assert_eq!(reply.tool_calls[0].arguments, "{\"path\":\"a.txt\"}");
        assert_eq!(reply.usage.input_tokens, 15);
        assert_eq!(reply.usage.output_tokens, 42);
        assert!(!reply.truncated);
    }

    #[test]
    fn parse_chunk_emits_truncated_on_length_finish_reason() {
        let raw = r#"{"choices":[{"delta":{"content":"cut"},"finish_reason":"length"}]}"#;
        let chunks = OpenAiCompat::parse_chunk(raw).expect("parse chunk");
        assert!(chunks.contains(&StreamChunk::TextDelta("cut".into())));
        assert!(chunks.contains(&StreamChunk::Truncated));
    }
}