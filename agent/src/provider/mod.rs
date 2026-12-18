//! Provider trait, registry, SSE parsing and effort/thinking mapping.
//!
//! Every LLM backend (OpenAI-compatible or Anthropic) implements [`Provider`]
//! and emits neutral [`StreamChunk`]s; the engine fans those out as protocol
//! events. The [`SseParser`] and [`ReplyAccumulator`] here are shared by both
//! provider implementations and are fully unit-testable without network.

pub mod anthropic;
pub mod openai_compat;

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use shared::{MessageRole, ModelInfo, ThinkingLevel};

use crate::config::{AppConfig, ProviderTemplate};
use crate::types::{
    AgentError, AgentMessage, AssistantReply, StreamChunk, ToolCall, ToolCallDelta, ToolSpec,
    Usage,
};

/// One provider round request, provider-neutral.
#[derive(Debug, Clone)]
pub struct CompletionRequest {
    pub model: String,
    pub max_output_tokens: u32,
    pub system: Option<String>,
    pub messages: Vec<AgentMessage>,
    pub tools: Vec<ToolSpec>,
    pub effort: ThinkingLevel,
    pub temperature: Option<f32>,
}

/// One LLM provider backend (OpenAI-compatible or Anthropic).
///
/// The method is manually boxed so the trait stays dyn-compatible without
/// pulling in an async-trait dependency.
pub trait Provider: Send + Sync {
    /// Short identifier, e.g. `"openai_compat"` or `"anthropic"`.
    fn kind(&self) -> &'static str;

    /// Stream one completion round.
    ///
    /// Neutral [`StreamChunk`]s are pushed to `sink` as they arrive; the
    /// fully assembled [`AssistantReply`] is returned when the stream ends.
    fn stream<'a>(
        &'a self,
        req: &'a CompletionRequest,
        sink: tokio::sync::mpsc::UnboundedSender<StreamChunk>,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<AssistantReply, AgentError>> + Send + 'a>,
    >;
}

// ---------------------------------------------------------------------------
// Effort / thinking mapping (PLAN 4.1)
// ---------------------------------------------------------------------------

/// Map an effort level to the OpenAI-compatible `reasoning_effort` value.
/// `Off` omits the field entirely (equivalent to `"none"` on most servers).
pub fn openai_reasoning_effort(level: ThinkingLevel) -> Option<&'static str> {
    match level {
        ThinkingLevel::Off => None,
        ThinkingLevel::Low => Some("low"),
        ThinkingLevel::Medium => Some("medium"),
        ThinkingLevel::High => Some("high"),
        ThinkingLevel::Xhigh => Some("xhigh"),
    }
}

/// Map an effort level to the Anthropic extended-thinking budget in tokens.
/// `Off` omits the thinking block entirely.
pub fn anthropic_thinking_budget(level: ThinkingLevel) -> Option<u32> {
    match level {
        ThinkingLevel::Off => None,
        ThinkingLevel::Low => Some(2_048),
        ThinkingLevel::Medium => Some(8_192),
        ThinkingLevel::High => Some(16_384),
        ThinkingLevel::Xhigh => Some(32_768),
    }
}

// ---------------------------------------------------------------------------
// Provider factory / registry
// ---------------------------------------------------------------------------

/// Build a provider from its config template.
pub fn create_provider(
    template: &ProviderTemplate,
    api_key: Option<String>,
) -> Result<Arc<dyn Provider>, AgentError> {
    match template.kind.as_str() {
        "openai_compat" => Ok(Arc::new(openai_compat::OpenAiCompat::new(
            template.base_url.clone(),
            api_key,
        ))),
        "anthropic" => Ok(Arc::new(anthropic::AnthropicClient::new(
            template.base_url.clone(),
            api_key,
        ))),
        other => Err(AgentError::Config(format!("unknown provider kind: {other}"))),
    }
}

/// Build the provider named in the app config, resolving its API key.
pub fn provider_from_config(
    cfg: &AppConfig,
    provider_name: &str,
) -> Result<Arc<dyn Provider>, AgentError> {
    let template = cfg
        .find_provider(provider_name)
        .ok_or_else(|| AgentError::Config(format!("unknown provider: {provider_name}")))?;
    let api_key = cfg.resolve_api_key(provider_name);
    create_provider(template, api_key)
}

/// Live-fetch available models directly from a provider's API.
///
/// Supports Anthropic (`/v1/models`), OpenAI-compatible (`/models` across
/// OpenAI, OpenRouter, Gemini, DeepSeek, Groq, xAI, Strata, llama.cpp, Custom),
/// and Ollama (`/v1/models` with `/api/tags` fallback).
pub async fn fetch_provider_models(
    template: &ProviderTemplate,
    api_key: Option<&str>,
) -> Result<Vec<ModelInfo>, AgentError> {
    if template.requires_key() && api_key.map(str::trim).unwrap_or("").is_empty() {
        return Err(AgentError::Provider(format!(
            "API key required for {}",
            template.display_label()
        )));
    }

    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(15))
        .build()?;
    let base = template.base_url.trim_end_matches('/');

    let (url, is_anthropic) = if template.kind == "anthropic" {
        (format!("{base}/v1/models?limit=100"), true)
    } else {
        (format!("{base}/models"), false)
    };

    let mut req = client.get(&url);
    if is_anthropic {
        req = req.header("anthropic-version", "2023-06-01");
        if let Some(k) = api_key.map(str::trim).filter(|s| !s.is_empty()) {
            req = req.header("x-api-key", k);
        }
    } else if let Some(k) = api_key.map(str::trim).filter(|s| !s.is_empty()) {
        req = req.bearer_auth(k);
    }

    let resp = match req.send().await {
        Ok(r) => r,
        Err(e) => {
            if template.name == "ollama" {
                // Fallback to native Ollama /api/tags when /v1/models is unavailable.
                let tags_url = format!("{}/api/tags", base.trim_end_matches("/v1"));
                if let Ok(tag_resp) = client.get(&tags_url).send().await {
                    if tag_resp.status().is_success() {
                        let body: serde_json::Value = tag_resp.json().await?;
                        let models = parse_models_response(template, &body);
                        if !models.is_empty() {
                            return Ok(models);
                        }
                    }
                }
            }
            return Err(AgentError::Provider(format!(
                "Cannot reach {}: {e}",
                template.base_url
            )));
        }
    };

    let status = resp.status();
    if status.as_u16() == 401 || status.as_u16() == 403 {
        return Err(AgentError::Provider(format!(
            "Authentication failed ({status}) for {}: check your API key",
            template.display_label()
        )));
    }
    if !status.is_success() {

        return Err(AgentError::Provider(format!(
            "{} returned {status}",
            template.display_label()
        )));
    }

    let body: serde_json::Value = resp.json().await?;
    let models = parse_models_response(template, &body);
    // Strata omits the configured model from /models until the engine is warm.
    if models.is_empty() && template.name == "strata" {
        let url = format!("{}/health", base.trim_end_matches("/v1"));
        let health: serde_json::Value = client.get(url).send().await?.error_for_status()?.json().await?;
        if health["service"] == "strata" && health["status"] == "ok" {
            let data = serde_json::json!({"data": [{
                "id": health["model"], "context_length": health["max_context"]
            }]});
            let configured = parse_models_response(template, &data);
            if !configured.is_empty() {
                return Ok(configured);
            }
        }
    }
    if models.is_empty() {
        return Err(AgentError::Provider(format!(
            "{} returned 0 usable chat models",
            template.display_label()
        )));
    }
    Ok(models)
}

/// Pure JSON parser for live `/models` and Ollama `/api/tags` responses.
pub fn parse_models_response(
    template: &ProviderTemplate,
    body: &serde_json::Value,
) -> Vec<ModelInfo> {
    let entries = body
        .get("data")
        .and_then(serde_json::Value::as_array)
        .or_else(|| body.get("models").and_then(serde_json::Value::as_array))
        .or_else(|| body.as_array());

    let Some(items) = entries else {
        return Vec::new();
    };

    let mut out: Vec<ModelInfo> = Vec::new();
    for item in items {
        let raw_id = item
            .get("id")
            .or_else(|| item.get("name"))
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .unwrap_or("");
        if raw_id.is_empty() {
            continue;
        }
        // Google Gemini OpenAI-compat sometimes prefixes "models/".
        let id = raw_id.strip_prefix("models/").unwrap_or(raw_id).to_string();
        if item.pointer("/capabilities/completion_chat").and_then(|v| v.as_bool()) == Some(false)
            || matches!(item.get("type").and_then(|v| v.as_str()), Some("embedding" | "image" | "rerank" | "audio"))
            || is_non_chat_model(&template.name, &id) {
            continue;
        }
        if out.iter().any(|m| m.id == id) {
            continue;
        }

        let context_window = item
            .get("context_length")
            .or_else(|| item.get("context_window"))
            .or_else(|| item.get("max_model_len"))
            .or_else(|| item.pointer("/meta/n_ctx_train"))
            .or_else(|| item.pointer("/top_provider/context_length"))
            .and_then(serde_json::Value::as_u64)
            .filter(|&v| v >= 2048)
            .unwrap_or_else(|| default_context_for(&template.name, &id));

        let max_output_tokens = item
            .get("max_output_tokens")
            .or_else(|| item.pointer("/top_provider/max_completion_tokens"))
            .and_then(serde_json::Value::as_u64)
            .filter(|&v| v >= 1024)
            .unwrap_or_else(|| default_output_for(&template.name, &id));

        let supports_thinking = infer_supports_thinking(&template.name, &id);
        let default_effort = if supports_thinking {
            ThinkingLevel::High
        } else {
            ThinkingLevel::Off
        };

        out.push(ModelInfo {
            id,
            provider: template.name.clone(),
            base_url: template.base_url.clone(),
            api_key_env: template.api_key_env.clone(),
            context_window,
            max_output_tokens,
            supports_thinking,
            default_effort,
        });
    }

    out.sort_by(|a, b| a.id.cmp(&b.id));
    out
}

fn is_non_chat_model(provider: &str, id: &str) -> bool {
    if !matches!(provider, "openai" | "groq" | "google" | "nvidia" | "together" | "fireworks" | "mistral" | "huggingface" | "cohere" | "novita") {
        return false;
    }
    let l = id.to_ascii_lowercase();
    const BLOCKED: &[&str] = &[
        "embedding", "embed-", "rerank", "stable-diffusion", "flux.1", "guard-",
        "whisper",
        "tts-",
        "dall-e",
        "moderation",
        "babbage",
        "davinci",
        "sora",
        "transcribe",
        "realtime",
        "audio-preview",
        "imagen",
        "veo",
        "aqa",
    ];
    BLOCKED.iter().any(|tok| l.contains(tok))
}

fn default_context_for(provider: &str, id: &str) -> u64 {
    let l = id.to_ascii_lowercase();
    if provider == "strata" {
        204_800
    } else if provider == "anthropic" || l.contains("claude") {
        200_000
    } else if provider == "google" || l.contains("gemini") || l.contains("gpt-4.1") || l.contains("gpt-5") {
        1_000_000
    } else {
        128_000
    }
}

fn default_output_for(provider: &str, id: &str) -> u64 {
    let l = id.to_ascii_lowercase();
    if provider == "anthropic" || l.contains("claude") {
        64_000
    } else if provider == "strata" {
        32_768
    } else if l.contains("o1") || l.contains("o3") || l.contains("o4") || l.contains("gemini") {
        65_536
    } else {
        16_384
    }
}

fn infer_supports_thinking(provider: &str, id: &str) -> bool {
    let l = id.to_ascii_lowercase();
    if provider == "strata" || provider == "llamacpp" {
        return true;
    }
    l.contains("claude-3-7")
        || l.contains("claude-3.7")
        || l.contains("claude-sonnet-4")
        || l.contains("claude-opus-4")
        || l.contains("claude-haiku-4")
        || l.contains("claude-4")
        || l.starts_with("o1")
        || l.starts_with("o3")
        || l.starts_with("o4")
        || l.contains("/o1")
        || l.contains("/o3")
        || l.contains("/o4")
        || l.contains("gpt-5")
        || l.contains("reasoner")
        || l.contains("-r1")
        || l.contains("qwen")
        || l.contains("qwq")
        || l.contains("thinking")
        || l.contains("gemini-2.5")
        || l.contains("gemini-3")
        || l.contains("grok-3")
        || l.contains("grok-4")
        || l.contains("kimi-k2")
        || l.contains("glm-4")
        || l.contains("nemotron")
}

// ---------------------------------------------------------------------------
// Transient error classification & exponential retry backoff (Pi-inspired)
// ---------------------------------------------------------------------------

/// Retry decision for a transient provider failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetryHint {
    pub delay_ms: u64,
    pub reason: String,
    /// Total retries allowed for this kind of error (shown as `retry n/max`).
    pub max: usize,
}

/// Transient errors get 3 retries; rate limits get 5 with longer waits, since
/// hosted free tiers (and parallel subagents) hit per-minute quotas.
const MAX_RETRIES: usize = 3;
const MAX_RATE_LIMIT_RETRIES: usize = 5;

/// Classify whether a provider error is transient (HTTP 408/429/500/502/503/504/529
/// or transient transport error) and compute a bounded backoff delay (max 3 retries).
pub fn classify_retryable_error(err: &AgentError, attempt: usize) -> Option<RetryHint> {
    if attempt >= MAX_RATE_LIMIT_RETRIES {
        return None;
    }
    let msg = match err {
        AgentError::Provider(s) => s.as_str(),
        AgentError::Http(e) => {
            let reason = if e.is_timeout() {
                "request timed out"
            } else if e.is_connect() {
                "connection failed"
            } else {
                "transient HTTP error"
            };
            let delay_ms = (1000u64 << attempt).min(12_000);
            return (attempt < MAX_RETRIES).then(|| RetryHint {
                delay_ms,
                reason: reason.to_string(),
                max: MAX_RETRIES,
            });
        }
        _ => return None,
    };

    let lower = msg.to_ascii_lowercase();
    let retryable = lower.contains("http 429")
        || lower.contains("http 408")
        || lower.contains("http 500")
        || lower.contains("http 502")
        || lower.contains("http 503")
        || lower.contains("http 504")
        || lower.contains("http 529")
        || lower.contains("rate limit")
        || lower.contains("rate_limit")
        || lower.contains("overloaded")
        || lower.contains("temporarily unavailable");
    if !retryable {
        return None;
    }

    let rate_limited = lower.contains("429") || lower.contains("rate");
    let max = if rate_limited { MAX_RATE_LIMIT_RETRIES } else { MAX_RETRIES };
    if attempt >= max {
        return None;
    }
    let backoff_ms = if rate_limited { (2000u64 << attempt).min(30_000) } else { (1000u64 << attempt).min(12_000) };
    let delay_ms = extract_retry_after_secs(&lower)
        .map(|s| if s == 0 { 50 } else { s.min(60) * 1000 })
        .unwrap_or(backoff_ms);
    let reason = if rate_limited {
        "rate limited"
    } else if lower.contains("529") || lower.contains("overloaded") {
        "provider overloaded"
    } else {
        "transient server error"
    };
    Some(RetryHint {
        delay_ms,
        reason: reason.to_string(),
        max,
    })
}

fn extract_retry_after_secs(lower_msg: &str) -> Option<u64> {
    let idx = lower_msg.find("retry-after:")?;
    let rest = lower_msg[idx + "retry-after:".len()..].trim_start();
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<u64>().ok()
}

/// Format an HTTP provider failure, preserving `Retry-After` if present so the
/// engine's retry loop honors server-specified backoff windows.
pub fn format_http_error(
    status: reqwest::StatusCode,
    headers: &reqwest::header::HeaderMap,
    body: &str,
) -> String {
    let retry_hint = headers
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| format!(" [retry-after: {s}]"))
        .unwrap_or_default();
    let clipped: String = body.chars().take(600).collect();
    format!("HTTP {status}{retry_hint}: {clipped}")
}

// ---------------------------------------------------------------------------
// Cross-provider transcript sanitizer (Pi transform-messages inspired)
// ---------------------------------------------------------------------------

/// Sanitize a conversation transcript right before sending to a provider:
/// 1. Drops empty orphan assistant turns (e.g. from aborted/failed rounds).
/// 2. Normalizes cross-provider `tool_call_id`s for Anthropic (`^[a-zA-Z0-9_-]{1,64}$`).
/// 3. Enforces strict 1-to-1 `tool_call` <-> `tool_result` pairing, synthesizing
///    placeholder error results for orphaned calls and dropping stray tool results.
pub fn sanitize_messages_for_provider(
    messages: &[AgentMessage],
    provider_kind: &str,
) -> Vec<AgentMessage> {
    let normalize_ids = provider_kind == "anthropic";
    let mut id_map: HashMap<String, String> = HashMap::new();
    let mut used_ids: HashSet<String> = HashSet::new();

    let mut map_id = |raw: &str| -> String {
        if !normalize_ids {
            return raw.to_string();
        }
        if let Some(existing) = id_map.get(raw) {
            return existing.clone();
        }
        let mut clean: String = raw
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
            .take(56)
            .collect();
        if clean.is_empty() {
            clean = "tc".to_string();
        }
        let mut candidate = clean.clone();
        let mut suffix = 1usize;
        while !used_ids.insert(candidate.clone()) {
            candidate = format!("{clean}_{suffix}");
            suffix += 1;
        }
        id_map.insert(raw.to_string(), candidate.clone());
        candidate
    };

    // Pass 1: clean assistant/tool ids and strip empty assistant messages.
    let mut pass1: Vec<AgentMessage> = Vec::with_capacity(messages.len());
    for m in messages {
        match m.role {
            MessageRole::Assistant => {
                if m.content.is_empty() && m.tool_calls.is_empty() {
                    continue;
                }
                let mut cloned = m.clone();
                for tc in &mut cloned.tool_calls {
                    tc.id = map_id(&tc.id);
                }
                pass1.push(cloned);
            }
            MessageRole::Tool => {
                let mut cloned = m.clone();
                if let Some(ref raw) = cloned.tool_call_id {
                    cloned.tool_call_id = Some(map_id(raw));
                }
                pass1.push(cloned);
            }
            _ => pass1.push(m.clone()),
        }
    }

    // Pass 2: enforce strict tool_call -> tool_result pairing in exact call order.
    let mut out: Vec<AgentMessage> = Vec::with_capacity(pass1.len());
    let mut i = 0usize;
    while i < pass1.len() {
        let msg = &pass1[i];
        if msg.role == MessageRole::Assistant && !msg.tool_calls.is_empty() {
            let expected: Vec<String> = msg.tool_calls.iter().map(|c| c.id.clone()).collect();
            let expected_set: HashSet<&str> = expected.iter().map(String::as_str).collect();
            out.push(msg.clone());
            i += 1;

            let mut matched: HashMap<String, AgentMessage> = HashMap::new();
            let mut deferred: Vec<AgentMessage> = Vec::new();
            while i < pass1.len() {
                let next = &pass1[i];
                if next.role == MessageRole::Tool {
                    if let Some(cid) = next.tool_call_id.as_deref() {
                        if expected_set.contains(cid) && !matched.contains_key(cid) {
                            matched.insert(cid.to_string(), next.clone());
                            i += 1;
                            if matched.len() == expected.len() {
                                break;
                            }
                            continue;
                        }
                    }
                    // Stray / duplicate tool result: drop it.
                    i += 1;
                    continue;
                }
                if next.role == MessageRole::System {
                    deferred.push(next.clone());
                    i += 1;
                    continue;
                }
                break;
            }

            for cid in expected {
                if let Some(res) = matched.remove(&cid) {
                    out.push(res);
                } else {
                    out.push(AgentMessage::tool_result(
                        cid,
                        "No result provided (previous turn was interrupted).",
                    ));
                }
            }
            out.extend(deferred);
        } else if msg.role == MessageRole::Tool {
            // Orphan tool result with no preceding assistant tool call: drop.
            i += 1;
        } else {
            out.push(msg.clone());
            i += 1;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// SSE parsing (shared by both providers)
// ---------------------------------------------------------------------------

/// One dispatched server-sent event.
#[derive(Debug, Clone, PartialEq)]
pub struct SseEvent {
    /// Value of the `event:` field, if present.
    pub event: Option<String>,
    /// All `data:` lines joined with `\n`.
    pub data: String,
}

/// Incremental Server-Sent Events parser.
///
/// Follows the WHATWG SSE rules: lines end with `\n` or `\r\n`, `:` prefixes
/// comments, fields are `name: value` (one optional leading space), and an
/// empty line dispatches the buffered event (only when data is non-empty).
/// Byte fragments may split across `feed` calls.
#[derive(Debug, Default)]
pub struct SseParser {
    buf: Vec<u8>,
    event: Option<String>,
    data: Vec<String>,
}

impl SseParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed raw bytes; returns every event completed by this feed.
    pub fn feed(&mut self, bytes: &[u8]) -> Vec<SseEvent> {
        let mut out = Vec::new();
        self.buf.extend_from_slice(bytes);
        while let Some(pos) = self.buf.iter().position(|b| *b == b'\n') {
            let mut line: Vec<u8> = self.buf.drain(..=pos).collect();
            line.pop(); // strip \n
            if line.last() == Some(&b'\r') {
                line.pop(); // strip \r of CRLF
            }
            if let Some(ev) = self.process_line(&line) {
                out.push(ev);
            }
        }
        out
    }

    fn process_line(&mut self, line: &[u8]) -> Option<SseEvent> {
        if line.is_empty() {
            // Empty line: dispatch if (and only if) data was buffered.
            if self.data.is_empty() {
                self.event = None;
                return None;
            }
            let data = self.data.join("\n");
            self.data.clear();
            let event = self.event.take();
            return Some(SseEvent { event, data });
        }
        if line.first() == Some(&b':') {
            return None; // comment / keep-alive
        }
        let text = String::from_utf8_lossy(line);
        let (field, value) = match text.find(':') {
            Some(i) => {
                let mut v = &text[i + 1..];
                if v.starts_with(' ') {
                    v = &v[1..];
                }
                (&text[..i], v)
            }
            None => (&text[..], ""),
        };
        match field {
            "data" => self.data.push(value.to_string()),
            "event" => self.event = Some(value.to_string()),
            _ => {} // unknown fields are ignored
        }
        None
    }
}

// ---------------------------------------------------------------------------
// Reply accumulation
// ---------------------------------------------------------------------------

/// Accumulates neutral stream chunks into one [`AssistantReply`].
#[derive(Debug, Default)]
pub struct ReplyAccumulator {
    content: String,
    thinking: String,
    tool_deltas: Vec<ToolCallDelta>,
    usage: Usage,
    truncated: bool,
}

impl ReplyAccumulator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, chunk: StreamChunk) {
        match chunk {
            StreamChunk::ThinkingDelta(t) => self.thinking.push_str(&t),
            StreamChunk::TextDelta(t) => self.content.push_str(&t),
            StreamChunk::ToolCallDelta(d) => merge_tool_delta(&mut self.tool_deltas, d),
            StreamChunk::Usage(u) => self.usage.merge_cumulative(u),
            StreamChunk::Truncated => self.truncated = true,
            StreamChunk::Done => {}
        }
    }

    pub fn finish(mut self) -> AssistantReply {
        AssistantReply {
            content: self.content,
            thinking: self.thinking,
            tool_calls: assemble_tool_calls(std::mem::take(&mut self.tool_deltas)),
            usage: self.usage,
            truncated: self.truncated,
        }
    }
}

/// Merge one delta into the per-index slot list, padding as needed.
fn merge_tool_delta(slots: &mut Vec<ToolCallDelta>, delta: ToolCallDelta) {
    while slots.len() <= delta.index {
        slots.push(ToolCallDelta {
            index: slots.len(),
            id: None,
            name: None,
            arguments: None,
        });
    }
    let slot = &mut slots[delta.index];
    if slot.id.is_none() {
        slot.id = delta.id;
    }
    if slot.name.is_none() {
        slot.name = delta.name;
    }
    if let Some(args) = delta.arguments {
        slot.arguments.get_or_insert_with(String::new).push_str(&args);
    }
}

/// Assemble merged tool-call deltas into complete [`ToolCall`]s.
/// Slots without a name (padding or malformed) are dropped; a missing id
/// falls back to a deterministic `call_<index>` value.
pub fn assemble_tool_calls(deltas: Vec<ToolCallDelta>) -> Vec<ToolCall> {
    let mut slots: Vec<ToolCallDelta> = Vec::new();
    for delta in deltas {
        merge_tool_delta(&mut slots, delta);
    }
    slots
        .into_iter()
        .filter_map(|slot| {
            let name = slot.name?;
            Some(ToolCall {
                id: slot.id.unwrap_or_else(|| format!("call_{}", slot.index)),
                name,
                arguments: slot.arguments.unwrap_or_default(),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn template(name: &str, kind: &str, base_url: &str) -> ProviderTemplate {
        ProviderTemplate {
            name: name.to_string(),
            display_name: None,
            kind: kind.to_string(),
            base_url: base_url.to_string(),
            api_key_env: None,
        }
    }

    #[test]
    fn sse_parser_single_event() {
        let mut p = SseParser::new();
        let events = p.feed(b"data: hello\n\n");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].data, "hello");
        assert_eq!(events[0].event, None);
    }

    #[test]
    fn sse_parser_multiline_data_and_event_field() {
        let mut p = SseParser::new();
        let events = p.feed(b"event: message_start\ndata: {\"a\":1}\ndata: b\n\n");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].event.as_deref(), Some("message_start"));
        assert_eq!(events[0].data, "{\"a\":1}\nb");
    }

    #[test]
    fn sse_parser_comments_crlf_and_no_data_dispatch() {
        let mut p = SseParser::new();
        // Comment line, then empty line with no buffered data: no dispatch.
        let events = p.feed(b": keep-alive\r\n\r\n");
        assert!(events.is_empty());
        // CRLF line endings still work.
        let events = p.feed(b"data: crlf\r\n\r\n");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].data, "crlf");
    }

    #[test]
    fn sse_parser_partial_fragments_across_feeds() {
        let mut p = SseParser::new();
        assert!(p.feed(b"data: hel").is_empty());
        assert!(p.feed(b"lo\n").is_empty());
        let events = p.feed(b"\n");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].data, "hello");
    }

    #[test]
    fn sse_parser_multiple_events_in_one_feed() {
        let mut p = SseParser::new();
        let events = p.feed(b"data: a\n\ndata: b\n\n");
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].data, "a");
        assert_eq!(events[1].data, "b");
    }

    #[test]
    fn openai_effort_mapping() {
        assert_eq!(openai_reasoning_effort(ThinkingLevel::Off), None);
        assert_eq!(openai_reasoning_effort(ThinkingLevel::Low), Some("low"));
        assert_eq!(
            openai_reasoning_effort(ThinkingLevel::Medium),
            Some("medium")
        );
        assert_eq!(openai_reasoning_effort(ThinkingLevel::High), Some("high"));
        assert_eq!(openai_reasoning_effort(ThinkingLevel::Xhigh), Some("xhigh"));
    }

    #[test]
    fn anthropic_budget_mapping() {
        assert_eq!(anthropic_thinking_budget(ThinkingLevel::Off), None);
        assert_eq!(anthropic_thinking_budget(ThinkingLevel::Low), Some(2_048));
        assert_eq!(anthropic_thinking_budget(ThinkingLevel::Medium), Some(8_192));
        assert_eq!(anthropic_thinking_budget(ThinkingLevel::High), Some(16_384));
        assert_eq!(anthropic_thinking_budget(ThinkingLevel::Xhigh), Some(32_768));
    }

    #[test]
    fn assemble_tool_calls_merges_by_index() {
        let calls = assemble_tool_calls(vec![
            ToolCallDelta {
                index: 0,
                id: Some("c1".into()),
                name: Some("read_file".into()),
                arguments: Some("{\"pa".into()),
            },
            ToolCallDelta {
                index: 0,
                id: None,
                name: None,
                arguments: Some("th\": \"a.txt\"}".into()),
            },
            ToolCallDelta {
                index: 1,
                id: Some("c2".into()),
                name: Some("write_file".into()),
                arguments: Some("{}".into()),
            },
        ]);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].id, "c1");
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments, "{\"path\": \"a.txt\"}");
        assert_eq!(calls[1].id, "c2");
        assert_eq!(calls[1].arguments, "{}");
    }

    #[test]
    fn assemble_tool_calls_skips_padding_and_falls_back_to_index_id() {
        // A delta for index 2 pads slots 0 and 1 (no name -> dropped).
        let calls = assemble_tool_calls(vec![ToolCallDelta {
            index: 2,
            id: None,
            name: Some("late_tool".into()),
            arguments: None,
        }]);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_2");
        assert_eq!(calls[0].name, "late_tool");
        assert_eq!(calls[0].arguments, "");
    }

    #[test]
    fn reply_accumulator_finishes_reply() {
        let mut acc = ReplyAccumulator::new();
        acc.push(StreamChunk::ThinkingDelta("hmm ".into()));
        acc.push(StreamChunk::TextDelta("He".into()));
        acc.push(StreamChunk::ThinkingDelta("ok".into()));
        acc.push(StreamChunk::TextDelta("llo".into()));
        acc.push(StreamChunk::Usage(Usage {
            input_tokens: 10,
            output_tokens: 20,
        }));
        acc.push(StreamChunk::Usage(Usage {
            input_tokens: 10,
            output_tokens: 50,
        }));
        acc.push(StreamChunk::Done);
        let reply = acc.finish();
        assert_eq!(reply.content, "Hello");
        assert_eq!(reply.thinking, "hmm ok");
        assert!(reply.tool_calls.is_empty());
        assert_eq!(reply.usage.input_tokens, 10);
        assert_eq!(reply.usage.output_tokens, 50);
    }

    #[test]
    fn factory_creates_providers_and_rejects_unknown() {
        let strata = template("strata", "openai_compat", "http://127.0.0.1:8080/v1");
        let p = create_provider(&strata, None).expect("strata provider");
        assert_eq!(p.kind(), "openai_compat");

        let anthropic = template("anthropic", "anthropic", "https://api.anthropic.com");
        let p = create_provider(&anthropic, Some("key".into())).expect("anthropic provider");
        assert_eq!(p.kind(), "anthropic");

        let bogus = template("bogus", "quantum", "http://example.com");
        let err = match create_provider(&bogus, None) {
            Ok(_) => panic!("unknown kind must fail"),
            Err(e) => e,
        };
        assert!(matches!(err, AgentError::Config(_)));
    }

    #[test]
    fn provider_from_config_uses_default_templates() {
        let cfg = AppConfig::default();
        let p = provider_from_config(&cfg, "strata").expect("strata");
        assert_eq!(p.kind(), "openai_compat");
        let p = provider_from_config(&cfg, "anthropic").expect("anthropic");
        assert_eq!(p.kind(), "anthropic");
        let err = match provider_from_config(&cfg, "nope") {
            Ok(_) => panic!("unknown provider must fail"),
            Err(e) => e,
        };
        assert!(matches!(err, AgentError::Config(_)));
    }

    #[test]
    fn parse_models_response_handles_openai_anthropic_openrouter_and_ollama() {
        let openai = template("openai", "openai_compat", "https://api.openai.com/v1");
        let parsed = parse_models_response(
            &openai,
            &serde_json::json!({
                "data": [
                    { "id": "gpt-4.1" },
                    { "id": "o3-mini" },
                    { "id": "text-embedding-3-large" },
                    { "id": "whisper-1" }
                ]
            }),
        );
        let ids: Vec<&str> = parsed.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, vec!["gpt-4.1", "o3-mini"]);
        assert!(parsed.iter().find(|m| m.id == "o3-mini").expect("o3").supports_thinking);

        let openrouter = template("openrouter", "openai_compat", "https://openrouter.ai/api/v1");
        let parsed_or = parse_models_response(
            &openrouter,
            &serde_json::json!({
                "data": [
                    { "id": "anthropic/claude-sonnet-4", "context_length": 200000 }
                ]
            }),
        );
        assert_eq!(parsed_or.len(), 1);
        assert_eq!(parsed_or[0].context_window, 200000);
        assert!(parsed_or[0].supports_thinking);

        let ollama = template("ollama", "openai_compat", "http://127.0.0.1:11434/v1");
        let parsed_ol = parse_models_response(
            &ollama,
            &serde_json::json!({
                "models": [
                    { "name": "qwen3:32b" }
                ]
            }),
        );
        assert_eq!(parsed_ol.len(), 1);
        assert_eq!(parsed_ol[0].id, "qwen3:32b");
    }

    #[test]
    fn sanitize_messages_normalizes_anthropic_ids_and_repairs_orphans() {
        let msgs = vec![
            AgentMessage::user("hi"),
            // Empty orphan assistant message (e.g. cancelled before streaming).
            AgentMessage::assistant("", vec![]),
            // Tool call with invalid Anthropic chars and missing tool_result for call #2.
            AgentMessage::assistant(
                "calling tools",
                vec![
                    ToolCall { id: "call:one/a".into(), name: "read_file".into(), arguments: "{}".into() },
                    ToolCall { id: "call:two/b".into(), name: "list_dir".into(), arguments: "{}".into() },
                ],
            ),
            AgentMessage::tool_result("call:one/a", "ok-1"),
            // Stray orphan tool result not matching any call.
            AgentMessage::tool_result("ghost-99", "orphan"),
            AgentMessage::user("continue"),
        ];
        let cleaned = sanitize_messages_for_provider(&msgs, "anthropic");
        assert_eq!(cleaned.len(), 5);
        assert_eq!(cleaned[1].role, MessageRole::Assistant);
        assert_eq!(cleaned[1].tool_calls[0].id, "call_one_a");
        assert_eq!(cleaned[1].tool_calls[1].id, "call_two_b");
        assert_eq!(cleaned[2].tool_call_id.as_deref(), Some("call_one_a"));
        assert_eq!(cleaned[2].content, "ok-1");
        assert_eq!(cleaned[3].tool_call_id.as_deref(), Some("call_two_b"));
        assert!(cleaned[3].content.contains("interrupted"));
        assert_eq!(cleaned[4].content, "continue");
    }

    #[test]
    fn classify_retryable_error_handles_status_and_retry_after() {
        let e429 = AgentError::Provider("HTTP 429 Too Many Requests [retry-after: 3]: slow down".into());
        let hint = classify_retryable_error(&e429, 0).expect("429 must be retryable");
        assert_eq!(hint.delay_ms, 3000);
        assert!(hint.reason.contains("rate"));

        let e529 = AgentError::Provider("HTTP 529: overloaded".into());
        let hint2 = classify_retryable_error(&e529, 1).expect("529 must be retryable");
        assert_eq!(hint2.delay_ms, 2000);
        assert!(classify_retryable_error(&e529, 3).is_none(), "must stop after max retries");

        let bare429 = AgentError::Provider("HTTP 429 Too Many Requests: {}".into());
        assert_eq!(classify_retryable_error(&bare429, 3).expect("rate limits retry longer").delay_ms, 16_000);
        assert!(classify_retryable_error(&bare429, 5).is_none());

        let e401 = AgentError::Provider("HTTP 401 Unauthorized: invalid key".into());
        assert!(classify_retryable_error(&e401, 0).is_none(), "401 must not retry");
    }
}