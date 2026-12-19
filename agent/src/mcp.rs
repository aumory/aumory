//! Model Context Protocol (MCP) client and tool adapter.
//!
//! Speaks newline-delimited JSON-RPC 2.0 over stdio child processes or HTTP
//! endpoints. Discovered tools are namespaced as `mcp__<server>__<tool>` and
//! registered into the agent tool registry behind the permission gate.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use shared::McpTransport;

use crate::tools::{Tool, ToolContext, ToolRegistry};
use crate::types::{AgentError, ToolOutcome};

/// Key-store entry holding a server's secret HTTP headers as a JSON object.
/// Secrets live in `auth.json`, never in `mcp.json`, so project configs can be shared.
pub fn auth_key(server: &str) -> String {
    format!("mcp:{server}")
}

fn stored_headers(server: &str) -> Vec<(String, String)> {
    let mut headers: Vec<(String, String)> = crate::config::AuthStore::load()
        .get(&auth_key(server))
        .and_then(|raw| serde_json::from_str::<HashMap<String, String>>(raw).ok())
        .map(|map| map.into_iter().collect())
        .unwrap_or_default();
    headers.extend(runtime_headers(server));
    headers
}

type HeaderMap = HashMap<String, Vec<(String, String)>>;

fn runtime_header_map() -> &'static std::sync::RwLock<HeaderMap> {
    static MAP: std::sync::OnceLock<std::sync::RwLock<HeaderMap>> = std::sync::OnceLock::new();
    MAP.get_or_init(Default::default)
}

/// Yalnızca bellekte tutulan başlıklar (bağlı hesapların cihaz token'ı gibi).
/// Diske, `mcp.json`'a veya anahtar deposuna hiç yazılmaz.
pub fn set_runtime_headers(server: &str, headers: Vec<(String, String)>) {
    let mut map = runtime_header_map().write().unwrap_or_else(|e| e.into_inner());
    if headers.is_empty() {
        map.remove(server);
    } else {
        map.insert(server.to_string(), headers);
    }
}

fn runtime_headers(server: &str) -> Vec<(String, String)> {
    runtime_header_map().read().unwrap_or_else(|e| e.into_inner()).get(server).cloned().unwrap_or_default()
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// One configured MCP server.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct McpServerConfig {
    pub name: String,
    pub transport: McpTransport,
    /// Executable for stdio transport.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: HashMap<String, String>,
    /// Endpoint URL for http/sse transports.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Environment variable holding the bearer token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bearer_token_env: Option<String>,
    #[serde(default = "default_enabled")]
    pub enabled: bool,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
}

fn default_enabled() -> bool {
    true
}

fn default_timeout_secs() -> u64 {
    30
}

/// On-disk shape of `mcp.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpConfigFile {
    #[serde(default)]
    pub servers: Vec<McpServerConfig>,
}

impl McpConfigFile {
    /// Load config from `path`; missing files yield an empty config.
    pub fn load_from(path: &Path) -> Result<Self, AgentError> {
        match std::fs::read_to_string(path) {
            Ok(text) => Ok(serde_json::from_str(&text)?),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self {
                servers: Vec::new(),
            }),
            Err(e) => Err(AgentError::Io(e)),
        }
    }

    /// Persist config to `path`, creating parent directories.
    pub fn save_to(&self, path: &Path) -> Result<(), AgentError> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let text = serde_json::to_string_pretty(self)?;
        std::fs::write(path, text)?;
        Ok(())
    }

    /// Merge global and project configs. Project servers override global
    /// servers with the same name; project-only servers are appended.
    pub fn merge_global_and_project(
        global_path: &Path,
        project_path: &Path,
    ) -> Result<Self, AgentError> {
        let global = Self::load_from(global_path)?;
        let project = Self::load_from(project_path)?;
        let mut servers = global.servers;
        for ps in project.servers {
            match servers.iter_mut().find(|s| s.name == ps.name) {
                Some(existing) => *existing = ps,
                None => servers.push(ps),
            }
        }
        Ok(Self { servers })
    }
}

/// A tool discovered from an MCP server.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpToolDef {
    pub name: String,
    pub description: String,
    pub input_schema: serde_json::Value,
    /// True when the MCP server declares `annotations.readOnlyHint == true`.
    #[serde(default)]
    pub read_only: bool,
}

/// Extract clean human/LLM-readable text from an MCP `tools/call` result,
/// concatenating `content[].text` / `content[].resource.text` blocks instead
/// of dumping raw JSON envelopes when possible.
pub fn extract_mcp_content(result: &serde_json::Value) -> String {
    if let Some(items) = result.get("content").and_then(serde_json::Value::as_array) {
        let mut parts = Vec::new();
        for item in items {
            if let Some(text) = item.get("text").and_then(serde_json::Value::as_str) {
                parts.push(text.to_string());
            } else if let Some(res) = item.get("resource") {
                if let Some(text) = res.get("text").and_then(serde_json::Value::as_str) {
                    parts.push(text.to_string());
                } else if let Some(uri) = res.get("uri").and_then(serde_json::Value::as_str) {
                    parts.push(format!("[resource: {uri}]"));
                }
            }
        }
        if !parts.is_empty() {
            return parts.join("\n");
        }
    }
    result.to_string()
}

// ---------------------------------------------------------------------------
// JSON-RPC 2.0 helpers (pure)
// ---------------------------------------------------------------------------

/// Build a JSON-RPC 2.0 request frame.
pub fn build_jsonrpc_request(id: u64, method: &str, params: serde_json::Value) -> serde_json::Value {
    serde_json::json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": method,
        "params": params,
    })
}

/// Parse one JSON-RPC 2.0 response line into `(id, result)`.
pub fn parse_jsonrpc_response(line: &str) -> Result<(u64, serde_json::Value), AgentError> {
    let value: serde_json::Value = serde_json::from_str(line)?;
    if let Some(err) = value.get("error") {
        let message = err
            .get("message")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("unknown error");
        return Err(AgentError::Tool(message.to_string()));
    }
    let id = value
        .get("id")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| AgentError::Tool("response missing numeric id".into()))?;
    let result = value
        .get("result")
        .cloned()
        .ok_or_else(|| AgentError::Tool("response missing result".into()))?;
    Ok((id, result))
}

/// Namespace a tool name: `mcp__<server>__<tool>`.
pub fn namespaced_tool_name(server: &str, tool: &str) -> String {
    format!("mcp__{server}__{tool}")
}

// ---------------------------------------------------------------------------
// Client transports
// ---------------------------------------------------------------------------

enum Transport {
    Stdio(Box<tokio::process::Child>, tokio::io::BufReader<tokio::process::ChildStdout>),
    Http(Option<reqwest::header::HeaderValue>),
}

/// Stateful MCP client for one server.
pub struct McpClient {
    config: McpServerConfig,
    tools: Mutex<Vec<McpToolDef>>,
    transport: tokio::sync::Mutex<Transport>,
    http: reqwest::Client,
    next_id: AtomicU64,
    /// Secret HTTP headers (bearer token, API keys) from the key store.
    auth_headers: Vec<(String, String)>,
}

impl McpClient {
    /// Spawn a stdio child process and perform the MCP handshake.
    pub async fn connect_stdio(config: &McpServerConfig) -> Result<Self, AgentError> {
        let command = config.command.as_deref().ok_or_else(|| {
            AgentError::Tool(format!("mcp server '{}' has no command", config.name))
        })?;
        let mut cmd = tokio::process::Command::new(command);
        cmd.args(&config.args)
            .envs(&config.env)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .kill_on_drop(true);
        let mut child = match cmd.spawn() {
            Ok(child) => child,
            // `npx`, `uvx` and friends are .cmd shims on Windows; let cmd.exe resolve them.
            #[cfg(windows)]
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => tokio::process::Command::new("cmd")
                .arg("/C").arg(command).args(&config.args).envs(&config.env)
                .stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::null()).kill_on_drop(true).spawn()?,
            Err(e) => return Err(e.into()),
        };
        let stdout = child.stdout.take().ok_or_else(|| AgentError::Tool("Missing MCP stdout".into()))?;
        let client = Self {
            config: config.clone(),
            tools: Mutex::new(Vec::new()),
            transport: tokio::sync::Mutex::new(Transport::Stdio(Box::new(child), tokio::io::BufReader::new(stdout))),
            http: reqwest::Client::new(),
            next_id: AtomicU64::new(1),
            auth_headers: Vec::new(),
        };
        client.initialize().await?;
        client.list_tools().await?;
        Ok(client)
    }

    /// Connect to an HTTP/SSE endpoint and perform the MCP handshake.
    pub async fn connect_http(config: &McpServerConfig) -> Result<Self, AgentError> {
        let url = config.url.as_deref().ok_or_else(|| {
            AgentError::Tool(format!("mcp server '{}' has no url", config.name))
        })?;
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .build()?;
        let client = Self {
            config: config.clone(),
            tools: Mutex::new(Vec::new()),
            transport: tokio::sync::Mutex::new(Transport::Http(None)),
            http,
            next_id: AtomicU64::new(1),
            auth_headers: stored_headers(&config.name),
        };
        // Perform handshake eagerly so the caller sees connection errors.
        let _ = url;
        client.initialize().await?;
        client.list_tools().await?;
        Ok(client)
    }

    /// True if the underlying transport is still alive (stdio child has not exited).
    pub async fn is_alive(&self) -> bool {
        let mut transport = self.transport.lock().await;
        match &mut *transport {
            Transport::Stdio(child, _) => child.try_wait().ok().flatten().is_none(),
            Transport::Http(_) => true,
        }
    }

    /// Invoke a discovered tool by its bare name.
    pub async fn call_tool(
        &self,
        tool_name: &str,
        args: serde_json::Value,
    ) -> Result<String, AgentError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let request = build_jsonrpc_request(
            id,
            "tools/call",
            serde_json::json!({ "name": tool_name, "arguments": args }),
        );
        let response = self.send(request).await?;
        let (_id, result) = parse_jsonrpc_response(&response)?;
        let text = extract_mcp_content(&result);
        if result["isError"] == true {
            return Err(AgentError::Tool(text));
        }
        Ok(text)
    }

    /// Gracefully shut down the underlying transport.
    pub async fn shutdown(&self) {
        let mut transport = self.transport.lock().await;
        if let Transport::Stdio(ref mut child, _) = *transport {
            let _ = child.start_kill();
            let _ = child.wait().await;
        }
    }

    /// Namespaced tool names exposed by this server.
    pub fn tool_names(&self) -> Vec<String> {
        self.tools
            .lock()
            .expect("mcp tools lock")
            .iter()
            .map(|t| namespaced_tool_name(&self.config.name, &t.name))
            .collect()
    }

    /// Discovered tool definitions.
    pub fn tools(&self) -> Vec<McpToolDef> {
        self.tools.lock().expect("mcp tools lock").clone()
    }

    async fn initialize(&self) -> Result<(), AgentError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let request = build_jsonrpc_request(
            id,
            "initialize",
            serde_json::json!({
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": { "name": "codeagent", "version": env!("CARGO_PKG_VERSION") }
            }),
        );
        parse_jsonrpc_response(&self.send(request).await?)?;

        // Notification, no response expected.
        let notification = serde_json::json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        });
        self.send_notification(notification).await?;
        Ok(())
    }

    async fn list_tools(&self) -> Result<(), AgentError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let request = build_jsonrpc_request(id, "tools/list", serde_json::json!({}));
        let response = self.send(request).await?;
        let (_id, result) = parse_jsonrpc_response(&response)?;
        let tools = result
            .get("tools")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| AgentError::Tool("tools/list missing tools array".into()))?;
        let mut defs = Vec::new();
        for tool in tools {
            let name = tool
                .get("name")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| AgentError::Tool("tool missing name".into()))?;
            let description = tool
                .get("description")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .to_string();
            let input_schema = tool
                .get("inputSchema")
                .cloned()
                .unwrap_or_else(|| serde_json::json!({ "type": "object" }));
            let read_only = tool
                .pointer("/annotations/readOnlyHint")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            defs.push(McpToolDef {
                name: name.to_string(),
                description,
                input_schema,
                read_only,
            });
        }
        *self.tools.lock().expect("mcp tools lock") = defs;
        Ok(())
    }

    async fn send(&self, request: serde_json::Value) -> Result<String, AgentError> {
        let timeout = Duration::from_secs(self.config.timeout_secs);
        let mut transport = self.transport.lock().await;
        match &mut *transport {
            Transport::Stdio(child, reader) => {
                let stdin = child
                    .stdin
                    .as_mut()
                    .ok_or_else(|| AgentError::Tool("stdio stdin unavailable".into()))?;
                use tokio::io::{AsyncBufReadExt, AsyncWriteExt};
                tokio::time::timeout(timeout, async {
                    let line = serde_json::to_string(&request)? + "\n";
                    stdin.write_all(line.as_bytes()).await?;
                    stdin.flush().await?;
                    let mut response = String::new();
                    let mut ignored_noise = 0usize;
                    loop {
                        response.clear();
                        if reader.read_line(&mut response).await? == 0 {
                            return Err(AgentError::Tool("MCP server closed stdout".into()));
                        }
                        let trimmed = response.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        let Ok(frame) = serde_json::from_str::<serde_json::Value>(trimmed) else {
                            // Ignore stray server startup/log lines on stdout up to a safe cap.
                            ignored_noise += 1;
                            if ignored_noise > 200 {
                                return Err(AgentError::Tool("MCP server emitted excessive non-JSON output".into()));
                            }
                            continue;
                        };
                        if frame["id"] == request["id"] && frame.get("method").is_none() {
                            return Ok(trimmed.to_string());
                        }
                    }
                }).await.map_err(|_| AgentError::Tool("mcp request timed out".into()))?
            }
            Transport::Http(session) => {
                use futures_util::StreamExt;
                tokio::time::timeout(timeout, async {
                    let response = self.post_http(&request, session).await?;
                    if response.headers().get("content-type").and_then(|v| v.to_str().ok())
                        .is_some_and(|v| v.starts_with("text/event-stream")) {
                        let mut parser = crate::provider::SseParser::new();
                        let mut stream = response.bytes_stream();
                        while let Some(chunk) = stream.next().await {
                            for frame in parser.feed(&chunk?) {
                                let Ok(data) = serde_json::from_str::<serde_json::Value>(&frame.data) else {
                                    continue;
                                };
                                if data["id"] == request["id"] { return Ok(frame.data); }
                            }
                        }
                        return Err(AgentError::Tool("MCP stream ended before the reply".into()));
                    }
                    let response = response.text().await?;
                    if serde_json::from_str::<serde_json::Value>(&response)?["id"] != request["id"] {
                        return Err(AgentError::Tool("Unexpected MCP response ID".into()));
                    }
                    Ok(response)
                }).await.map_err(|_| AgentError::Tool("mcp HTTP request timed out".into()))?
            }
        }
    }

    async fn post_http(&self, body: &serde_json::Value, session: &mut Option<reqwest::header::HeaderValue>)
        -> Result<reqwest::Response, AgentError> {
        let url = self.config.url.as_deref().ok_or_else(|| AgentError::Tool("Missing MCP URL".into()))?;
        let mut request = self.http.post(url)
            .timeout(Duration::from_secs(self.config.timeout_secs))
            .header("Accept", "application/json, text/event-stream").json(body);
        if let Some(id) = session.as_ref() { request = request.header("Mcp-Session-Id", id); }
        if let Some(var) = &self.config.bearer_token_env {
            if let Ok(key) = std::env::var(var) { request = request.bearer_auth(key); }
        }
        for (name, value) in &self.auth_headers { request = request.header(name, value); }
        let response = request.send().await?.error_for_status()?;
        if let Some(id) = response.headers().get("Mcp-Session-Id") { *session = Some(id.clone()); }
        Ok(response)
    }

    async fn send_notification(&self, notification: serde_json::Value) -> Result<(), AgentError> {
        let mut transport = self.transport.lock().await;
        match &mut *transport {
            Transport::Stdio(child, _) => {
                let stdin = child
                    .stdin
                    .as_mut()
                    .ok_or_else(|| AgentError::Tool("stdio stdin unavailable".into()))?;
                use tokio::io::AsyncWriteExt;
                let line = serde_json::to_string(&notification)? + "\n";
                stdin.write_all(line.as_bytes()).await?;
                stdin.flush().await?;
                Ok(())
            }
            Transport::Http(session) => {
                // Notifications may return 202/204 or be ignored by legacy servers.
                let _ = self.post_http(&notification, session).await;
                Ok(())
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tool adapter
// ---------------------------------------------------------------------------

/// Adapter exposing one MCP tool through the agent `Tool` trait.
pub struct McpToolAdapter {
    namespaced_name: String,
    bare_name: String,
    description: String,
    schema: serde_json::Value,
    read_only: bool,
    client: Arc<McpClient>,
}

impl McpToolAdapter {
    pub fn new(client: Arc<McpClient>, server_name: &str, def: &McpToolDef) -> Self {
        Self {
            namespaced_name: namespaced_tool_name(server_name, &def.name),
            bare_name: def.name.clone(),
            description: def.description.clone(),
            schema: def.input_schema.clone(),
            read_only: def.read_only,
            client,
        }
    }
}

impl Tool for McpToolAdapter {
    fn name(&self) -> &str {
        &self.namespaced_name
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn parameters_schema(&self) -> serde_json::Value {
        self.schema.clone()
    }

    fn is_mutating(&self) -> bool {
        !self.read_only
    }

    fn execute<'a>(
        &'a self,
        args: serde_json::Value,
        _ctx: ToolContext,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<ToolOutcome, AgentError>> + Send + 'a>,
    > {
        let client = self.client.clone();
        let name = self.bare_name.clone();
        Box::pin(async move {
            let output = client.call_tool(&name, args).await?;
            Ok(ToolOutcome {
                ok: true,
                summary: format!("mcp tool {name} completed"),
                output,
                diff: None,
            })
        })
    }
}

// ---------------------------------------------------------------------------
// Manager
// ---------------------------------------------------------------------------

struct ManagedServer {
    config: McpServerConfig,
    client: Option<Arc<McpClient>>,
}

/// Manages configured MCP servers and registers their tools.
#[derive(Default)]
pub struct McpManager {
    servers: Vec<ManagedServer>,
}

impl McpManager {
    pub fn new() -> Self {
        Self::default()
    }

    /// Load manager state from a config file.
    pub fn from_config_file(file: McpConfigFile) -> Self {
        Self {
            servers: file
                .servers
                .into_iter()
                .map(|config| ManagedServer { config, client: None })
                .collect(),
        }
    }

    /// Add or replace a server config.
    pub fn add_server(&mut self, config: McpServerConfig) {
        match self.servers.iter_mut().find(|s| s.config.name == config.name) {
            Some(existing) => {
                existing.config = config;
                existing.client = None;
            }
            None => self.servers.push(ManagedServer { config, client: None }),
        }
    }

    /// Remove a server by name. Returns `true` when removed.
    pub fn remove_server(&mut self, name: &str) -> bool {
        let before = self.servers.len();
        self.servers.retain(|s| s.config.name != name);
        self.servers.len() < before
    }

    /// Enable or disable a server. Returns `true` when the name exists.
    pub fn set_enabled(&mut self, name: &str, enabled: bool) -> bool {
        match self.servers.iter_mut().find(|s| s.config.name == name) {
            Some(server) => {
                server.config.enabled = enabled;
                if !enabled {
                    server.client = None;
                }
                true
            }
            None => false,
        }
    }

    /// UI-facing info for all servers.
    pub fn list_info(&self) -> Vec<shared::McpServerInfo> {
        self.servers
            .iter()
            .map(|server| {
                let tool_count = server
                    .client
                    .as_ref()
                    .map(|c| c.tools().len() as u32)
                    .unwrap_or(0);
                let target = match server.config.transport {
                    McpTransport::Stdio => {
                        let cmd = server.config.command.as_deref().unwrap_or("");
                        let mut line = cmd.to_string();
                        for arg in &server.config.args {
                            line.push(' ');
                            line.push_str(arg);
                        }
                        line.trim().to_string()
                    }
                    _ => server.config.url.clone().unwrap_or_default(),
                };
                shared::McpServerInfo {
                    name: server.config.name.clone(),
                    transport: server.config.transport,
                    target,
                    enabled: server.config.enabled,
                    description: server.config.description.clone(),
                    tool_count,
                }
            })
            .collect()
    }

    /// Preserve live connections only while their configuration is unchanged.
    pub fn sync(&mut self, file: McpConfigFile) {
        self.servers.retain(|s| file.servers.contains(&s.config));
        for config in file.servers {
            if !self.servers.iter().any(|s| s.config == config) {
                self.add_server(config);
            }
        }
    }

    /// A failed server must not prevent healthy servers from registering.
    /// Automatically drops dead stdio connections so crashed servers reconnect cleanly.
    pub async fn connect_all(&mut self) -> Result<(), AgentError> {
        for server in &mut self.servers {
            if let Some(client) = &server.client {
                if !client.is_alive().await {
                    server.client = None;
                }
            }
        }
        let pending = self.servers.iter_mut().filter(|s| s.config.enabled && s.client.is_none());
        let results = futures_util::future::join_all(pending.map(|server| async move {
            let client = match server.config.transport {
                McpTransport::Stdio => McpClient::connect_stdio(&server.config).await,
                _ => McpClient::connect_http(&server.config).await,
            };
            match client {
                Ok(client) => { server.client = Some(Arc::new(client)); None }
                Err(err) => Some(format!("{}: {err}", server.config.name)),
            }
        })).await;
        let errors: Vec<_> = results.into_iter().flatten().collect();
        if errors.is_empty() { Ok(()) } else { Err(AgentError::Tool(errors.join(", "))) }
    }

    /// Register tools from connected servers into `registry`.
    pub fn register_all_tools(&self, registry: &mut ToolRegistry) {
        for server in &self.servers {
            if !server.config.enabled {
                continue;
            }
            let Some(client) = &server.client else {
                continue;
            };
            for def in client.tools() {
                let adapter = McpToolAdapter::new(client.clone(), &server.config.name, &def);
                registry.register(Arc::new(adapter));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_config(name: &str) -> McpServerConfig {
        McpServerConfig {
            name: name.into(),
            transport: McpTransport::Stdio,
            command: Some("node".into()),
            args: vec!["server.js".into()],
            env: HashMap::new(),
            url: None,
            bearer_token_env: None,
            enabled: true,
            description: "test server".into(),
            timeout_secs: 30,
        }
    }

    #[test]
    fn jsonrpc_request_frame() {
        let req = build_jsonrpc_request(7, "tools/list", json!({}));
        assert_eq!(req["jsonrpc"], "2.0");
        assert_eq!(req["id"], 7);
        assert_eq!(req["method"], "tools/list");
        assert_eq!(req["params"], json!({}));
    }

    #[test]
    fn jsonrpc_response_parsing() {
        let ok = r#"{"jsonrpc":"2.0","id":3,"result":{"tools":[]}}"#;
        let (id, result) = parse_jsonrpc_response(ok).expect("parse ok");
        assert_eq!(id, 3);
        assert_eq!(result["tools"], json!([]));

        let err = r#"{"jsonrpc":"2.0","id":4,"error":{"code":-1,"message":"bad"}}"#;
        let e = parse_jsonrpc_response(err).expect_err("must fail");
        assert!(matches!(e, AgentError::Tool(msg) if msg == "bad"));

        let bad = r#"{"jsonrpc":"2.0","id":"x","result":{}}"#;
        assert!(parse_jsonrpc_response(bad).is_err());
    }

    #[test]
    fn namespaced_tool_name_format() {
        assert_eq!(namespaced_tool_name("ctx7", "search"), "mcp__ctx7__search");
    }

    #[test]
    fn config_load_save_and_merge() {
        let dir = std::env::temp_dir().join(format!("codeagent-mcp-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        let global_path = dir.join("global.json");
        let project_path = dir.join("project.json");

        let global = McpConfigFile {
            servers: vec![sample_config("a"), sample_config("b")],
        };
        global.save_to(&global_path).expect("save global");

        let mut project = McpConfigFile {
            servers: vec![{
                let mut c = sample_config("a");
                c.command = Some("python".into());
                c
            }],
        };
        project.servers.push(sample_config("c"));
        project.save_to(&project_path).expect("save project");

        let merged =
            McpConfigFile::merge_global_and_project(&global_path, &project_path).expect("merge");
        assert_eq!(merged.servers.len(), 3);
        let a = merged.servers.iter().find(|s| s.name == "a").expect("a");
        assert_eq!(a.command.as_deref(), Some("python"));

        // Load back and verify roundtrip.
        let loaded = McpConfigFile::load_from(&global_path).expect("load");
        assert_eq!(loaded.servers.len(), 2);

        // Missing file yields empty config.
        let missing = McpConfigFile::load_from(&dir.join("missing.json")).expect("missing");
        assert!(missing.servers.is_empty());
    }

    #[test]
    fn manager_add_remove_toggle_and_info() {
        let mut manager = McpManager::new();
        manager.add_server(sample_config("s1"));
        assert_eq!(manager.list_info().len(), 1);
        assert!(manager.set_enabled("s1", false));
        assert!(!manager.list_info()[0].enabled);
        assert!(manager.remove_server("s1"));
        assert!(!manager.remove_server("s1"));
        assert!(manager.list_info().is_empty());
    }

    #[test]
    fn extract_mcp_content_joins_text_and_resource_blocks() {
        let res = json!({
            "content": [
                { "type": "text", "text": "line 1" },
                { "type": "resource", "resource": { "uri": "file:///a", "text": "line 2" } }
            ]
        });
        assert_eq!(extract_mcp_content(&res), "line 1\nline 2");
        let raw = json!({ "status": "ok" });
        assert_eq!(extract_mcp_content(&raw), raw.to_string());
    }
}