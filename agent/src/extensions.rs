//! Tools that let the agent install MCP servers and skills when the user asks.
//!
//! Both are mutating, so the user approves each call, and both take effect at
//! once: a new MCP server's tools are usable in the same turn, a new skill is
//! listed in the next prompt. Secrets (tokens, API-key headers) go to the key
//! store, never to `mcp.json`, so a project config can be committed.

use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};

use serde_json::{json, Value};
use shared::McpTransport;

use crate::config::AuthStore;
use crate::mcp::{McpConfigFile, McpServerConfig};
use crate::tools::{Tool, ToolContext};
use crate::types::{AgentError, ToolOutcome};

pub const MCP_TOOL: &str = "mcp";
pub const SKILL_TOOL: &str = "skill";

const MAX_SKILL_FILES: usize = 100;
const MAX_SKILL_BYTES: usize = 5 * 1024 * 1024;

/// Where an install lands: for this user, or only for this project.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    Global,
    Project,
}

impl Scope {
    fn parse(args: &Value) -> Result<Self, String> {
        match args["scope"].as_str().unwrap_or("global") {
            "global" => Ok(Self::Global),
            "project" => Ok(Self::Project),
            other => Err(format!("scope must be `global` or `project`, not `{other}`")),
        }
    }

    /// The `.codeagent` directory for this scope.
    pub fn dir(self, home: &Path, workspace: &Path) -> PathBuf {
        match self {
            Self::Global => home.join(".codeagent"),
            Self::Project => workspace.join(".codeagent"),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Global => "global",
            Self::Project => "project",
        }
    }
}

pub fn valid_name(name: &str) -> bool {
    !name.is_empty() && name.len() <= 48 && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// `Code Review Helper` -> `code-review-helper`.
fn slug(raw: &str) -> String {
    let mut out = String::new();
    for c in raw.trim().chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            out.push(c.to_ascii_lowercase());
        } else if !out.ends_with('-') && !out.is_empty() {
            out.push('-');
        }
    }
    out.trim_end_matches('-').chars().take(48).collect()
}

// ---------------------------------------------------------------------------
// MCP
// ---------------------------------------------------------------------------

/// A server to add: its config, the secret headers for the key store, and where it goes.
#[derive(Debug, PartialEq)]
pub struct McpAdd {
    pub config: McpServerConfig,
    pub headers: HashMap<String, String>,
    pub scope: Scope,
}

fn str_map(v: &Value) -> HashMap<String, String> {
    v.as_object()
        .map(|m| {
            m.iter()
                .filter_map(|(k, v)| {
                    let value = match v {
                        Value::String(s) => s.clone(),
                        Value::Number(n) => n.to_string(),
                        Value::Bool(b) => b.to_string(),
                        _ => return None,
                    };
                    Some((k.clone(), value))
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Accept the snippets MCP docs show: `{"mcpServers": {"name": {...}}}`
/// (Claude, Cursor), `{"mcp": {"name": {...}}}` (OpenCode), or one server object.
fn unwrap_snippet(v: &Value) -> Result<(Option<String>, Value), String> {
    for key in ["mcpServers", "mcp", "servers"] {
        if let Some(map) = v.get(key).and_then(Value::as_object) {
            return match map.len() {
                1 => {
                    let (name, server) = map.iter().next().expect("one entry");
                    Ok((Some(name.clone()), server.clone()))
                }
                0 => Err("config has no servers".into()),
                n => Err(format!("config lists {n} servers; add them one at a time")),
            };
        }
    }
    Ok((None, v.clone()))
}

pub fn parse_mcp_add(args: &Value) -> Result<McpAdd, String> {
    let scope = Scope::parse(args)?;
    let mut spec = args.as_object().cloned().unwrap_or_default();
    if let Some(snippet) = args.get("config").filter(|v| !v.is_null()) {
        let snippet = match snippet {
            Value::String(s) => serde_json::from_str(s).map_err(|e| format!("config is not valid JSON: {e}"))?,
            other => other.clone(),
        };
        let (name, server) = unwrap_snippet(&snippet)?;
        if let Some(name) = name {
            spec.entry("name").or_insert(Value::String(name));
        }
        if let Some(server) = server.as_object() {
            for (k, v) in server {
                let key = if k == "environment" { "env" } else { k.as_str() };
                spec.entry(key.to_string()).or_insert(v.clone());
            }
        }
    }
    let spec = Value::Object(spec);

    let name = spec["name"].as_str().unwrap_or_default().trim().to_string();
    if name.is_empty() {
        return Err("give the server a short `name`, e.g. github or context7".into());
    }
    if !valid_name(&name) {
        return Err("name: use letters, numbers, - or _ (at most 48)".into());
    }
    let description = spec["description"].as_str().unwrap_or_default().to_string();
    let mut headers = str_map(&spec["headers"]);
    if let Some(token) = spec["token"].as_str().map(str::trim).filter(|t| !t.is_empty()) {
        let value = if token.to_ascii_lowercase().starts_with("bearer ") { token.to_string() } else { format!("Bearer {token}") };
        headers.insert("Authorization".into(), value);
    }
    let env = str_map(&spec["env"]);
    let timeout_secs = spec["timeout_secs"].as_u64().unwrap_or(60).clamp(5, 300);

    let config = if let Some(url) = spec["url"].as_str().map(str::trim).filter(|u| !u.is_empty()) {
        let parsed = reqwest::Url::parse(url).map_err(|_| format!("url is not valid: {url}"))?;
        if !matches!(parsed.scheme(), "https" | "http") {
            return Err("url must start with https:// or http://".into());
        }
        let sse = spec["type"].as_str() == Some("sse") || parsed.path().trim_end_matches('/').ends_with("/sse");
        McpServerConfig {
            name,
            transport: if sse { McpTransport::Sse } else { McpTransport::Http },
            command: None,
            args: Vec::new(),
            env: HashMap::new(),
            url: Some(url.to_string()),
            bearer_token_env: None,
            enabled: true,
            description,
            timeout_secs,
        }
    } else {
        // `command` may be a string ("npx -y pkg") or OpenCode's array form.
        let mut parts: Vec<String> = match &spec["command"] {
            Value::String(s) if spec["args"].is_null() => s.split_whitespace().map(String::from).collect(),
            Value::String(s) => vec![s.trim().to_string()],
            Value::Array(items) => items.iter().filter_map(Value::as_str).map(String::from).collect(),
            _ => Vec::new(),
        };
        if let Some(items) = spec["args"].as_array() {
            parts.extend(items.iter().filter_map(Value::as_str).map(String::from));
        }
        if parts.is_empty() || parts[0].is_empty() {
            return Err("give `url` for a remote server or `command` for a local one".into());
        }
        if !headers.is_empty() {
            return Err("token and headers apply to url servers; give a local server its secrets in `env`".into());
        }
        if scope == Scope::Project && !env.is_empty() {
            return Err("`env` may hold secrets and project mcp.json can be committed: use scope `global`".into());
        }
        let command = parts.remove(0);
        McpServerConfig {
            name,
            transport: McpTransport::Stdio,
            command: Some(command),
            args: parts,
            env,
            url: None,
            bearer_token_env: None,
            enabled: true,
            description,
            timeout_secs,
        }
    };
    Ok(McpAdd { config, headers, scope })
}

/// Store (or with `None`/empty, delete) a server's secret headers; returns the old entry.
pub fn set_secret_headers(store_path: &Path, server: &str, headers: Option<&HashMap<String, String>>) -> Result<Option<String>, String> {
    let mut store = AuthStore::load_from(store_path).map_err(|e| e.to_string())?;
    let key = crate::mcp::auth_key(server);
    let previous = store.get(&key).map(String::from);
    let value = headers.filter(|h| !h.is_empty()).map(|h| serde_json::to_string(h).expect("string map"));
    store.set(key, value.unwrap_or_default());
    store.save_to(store_path).map_err(|e| e.to_string())?;
    Ok(previous)
}

pub fn restore_secret(store_path: &Path, server: &str, previous: Option<String>) {
    if let Ok(mut store) = AuthStore::load_from(store_path) {
        store.set(crate::mcp::auth_key(server), previous.unwrap_or_default());
        let _ = store.save_to(store_path);
    }
}

/// Add or replace a server by name. Returns `true` when it replaced one.
pub fn upsert_server(path: &Path, config: McpServerConfig) -> Result<bool, String> {
    let mut file = McpConfigFile::load_from(path).map_err(|e| e.to_string())?;
    let before = file.servers.len();
    file.servers.retain(|s| s.name != config.name);
    let replaced = file.servers.len() != before;
    file.servers.push(config);
    file.save_to(path).map_err(|e| e.to_string())?;
    Ok(replaced)
}

pub fn remove_server(path: &Path, name: &str) -> Result<bool, String> {
    let mut file = McpConfigFile::load_from(path).map_err(|e| e.to_string())?;
    let before = file.servers.len();
    file.servers.retain(|s| s.name != name);
    if file.servers.len() == before {
        return Ok(false);
    }
    file.save_to(path).map_err(|e| e.to_string())?;
    Ok(true)
}

pub fn describe_servers(servers: &[shared::McpServerInfo]) -> String {
    if servers.is_empty() {
        return "No MCP servers configured.".into();
    }
    servers
        .iter()
        .map(|s| {
            let state = if !s.enabled { "disabled".to_string() } else if s.tool_count == 0 { "not connected".to_string() } else { format!("{} tools", s.tool_count) };
            format!("- {} ({state}): {}", s.name, s.target)
        })
        .collect::<Vec<_>>()
        .join("\n")
}

// ---------------------------------------------------------------------------
// Skills
// ---------------------------------------------------------------------------

/// Where a skill comes from.
#[derive(Debug, PartialEq, Eq)]
pub enum SkillSource {
    /// A single SKILL.md (raw link or GitHub blob link).
    File(String),
    /// A GitHub folder holding SKILL.md and its scripts and references.
    GitHub { owner: String, repo: String, git_ref: Option<String>, path: String },
}

pub fn parse_skill_source(source: &str) -> Result<SkillSource, String> {
    let url = reqwest::Url::parse(source.trim()).map_err(|_| format!("not a link: {source}"))?;
    let segments: Vec<&str> = url.path_segments().map(|s| s.filter(|p| !p.is_empty()).collect()).unwrap_or_default();
    match url.host_str() {
        Some("github.com" | "www.github.com") if segments.len() >= 2 => {
            let owner = segments[0].to_string();
            let repo = segments[1].trim_end_matches(".git").to_string();
            match segments.get(2) {
                None => Ok(SkillSource::GitHub { owner, repo, git_ref: None, path: String::new() }),
                Some(&"tree") if segments.len() >= 4 => Ok(SkillSource::GitHub {
                    owner,
                    repo,
                    git_ref: Some(segments[3].to_string()),
                    path: segments[4..].join("/"),
                }),
                Some(&"blob") if segments.len() >= 5 => {
                    let rest = segments[3..].join("/");
                    if rest.to_ascii_lowercase().ends_with(".md") {
                        Ok(SkillSource::File(format!("https://raw.githubusercontent.com/{owner}/{repo}/{rest}")))
                    } else {
                        // A file inside the skill folder: install the folder.
                        let path = segments[4..segments.len() - 1].join("/");
                        Ok(SkillSource::GitHub { owner, repo, git_ref: Some(segments[3].to_string()), path })
                    }
                }
                _ => Err("use a GitHub repo, folder (/tree/...) or SKILL.md link".into()),
            }
        }
        Some(_) if matches!(url.scheme(), "https" | "http") => Ok(SkillSource::File(url.to_string())),
        _ => Err("skill links must use https://".into()),
    }
}

/// A relative path inside the skill folder, rejecting anything that could escape it.
fn safe_rel(rel: &str) -> Option<PathBuf> {
    let path = Path::new(rel);
    let ok = !rel.is_empty() && path.components().all(|c| matches!(c, Component::Normal(_)));
    ok.then(|| path.to_path_buf())
}

fn http() -> reqwest::Client {
    reqwest::Client::builder()
        .user_agent(concat!("aumory/", env!("CARGO_PKG_VERSION")))
        .timeout(std::time::Duration::from_secs(20))
        .build()
        .expect("http client")
}

async fn fetch(client: &reqwest::Client, url: &str, budget: &mut usize) -> Result<Vec<u8>, String> {
    let mut response = client.get(url).send().await.and_then(|r| r.error_for_status()).map_err(|e| format!("download failed: {e}"))?;
    let mut bytes = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|e| e.to_string())? {
        if bytes.len() + chunk.len() > *budget {
            return Err("skill is larger than 5 MiB".into());
        }
        bytes.extend_from_slice(&chunk);
    }
    *budget -= bytes.len();
    Ok(bytes)
}

/// Download a skill's files as (relative path, bytes). SKILL.md is always first.
pub async fn fetch_skill(source: &SkillSource) -> Result<Vec<(PathBuf, Vec<u8>)>, String> {
    let client = http();
    let mut budget = MAX_SKILL_BYTES;
    let mut files = match source {
        SkillSource::File(url) => vec![(PathBuf::from("SKILL.md"), fetch(&client, url, &mut budget).await?)],
        SkillSource::GitHub { owner, repo, git_ref, path } => {
            let api = |p: &str| {
                let mut url = format!("https://api.github.com/repos/{owner}/{repo}/contents/{p}");
                if let Some(r) = git_ref {
                    url.push_str(&format!("?ref={r}"));
                }
                url
            };
            let list = |url: String| {
                let client = client.clone();
                async move {
                    client.get(url).header("Accept", "application/vnd.github+json").send().await
                        .and_then(|r| r.error_for_status()).map_err(|e| format!("GitHub: {e}"))?
                        .json::<Value>().await.map_err(|e| format!("GitHub: {e}"))
                }
            };
            let root = list(api(path)).await?;
            let entries = root.as_array().ok_or("that link is a file; give its folder or the SKILL.md link")?;
            if !entries.iter().any(|e| e["name"] == "SKILL.md" && e["type"] == "file") {
                // A repo of many skills: name the folders so the user (or model) can pick one.
                let mut dirs: Vec<String> = entries.iter().filter(|e| e["type"] == "dir").filter_map(|e| e["name"].as_str().map(String::from)).collect();
                if let Some(skills_dir) = entries.iter().find(|e| e["type"] == "dir" && e["name"] == "skills") {
                    if let Some(inner) = list(api(skills_dir["path"].as_str().unwrap_or("skills"))).await?.as_array() {
                        dirs = inner.iter().filter(|e| e["type"] == "dir").filter_map(|e| e["path"].as_str().map(String::from)).collect();
                    }
                }
                return Err(format!(
                    "No SKILL.md in {}. Pick one folder and pass its link (github.com/{owner}/{repo}/tree/<branch>/<folder>): {}",
                    if path.is_empty() { "the repository root" } else { path },
                    if dirs.is_empty() { "no folders found".into() } else { dirs.join(", ") }
                ));
            }
            let mut out = Vec::new();
            let mut pending: Vec<Value> = entries.clone();
            let base = if path.is_empty() { String::new() } else { format!("{}/", path.trim_end_matches('/')) };
            while let Some(entry) = pending.pop() {
                let full = entry["path"].as_str().unwrap_or_default();
                let rel = full.strip_prefix(&base).unwrap_or(full);
                match entry["type"].as_str() {
                    Some("dir") if rel.matches('/').count() < 4 => {
                        if let Some(children) = list(api(full)).await?.as_array() {
                            pending.extend(children.iter().cloned());
                        }
                    }
                    Some("file") => {
                        let (Some(url), Some(rel)) = (entry["download_url"].as_str(), safe_rel(rel)) else { continue };
                        if out.len() >= MAX_SKILL_FILES {
                            return Err(format!("skill has more than {MAX_SKILL_FILES} files"));
                        }
                        out.push((rel, fetch(&client, url, &mut budget).await?));
                    }
                    _ => {}
                }
            }
            out
        }
    };
    let main = files.iter().position(|(p, _)| p == Path::new("SKILL.md")).ok_or("no SKILL.md found")?;
    files.swap(0, main);
    Ok(files)
}

/// Validate and write a skill folder. Returns the folder and the parsed skill.
pub fn write_skill(skills_dir: &Path, name: Option<&str>, files: &[(PathBuf, Vec<u8>)], replace: bool) -> Result<(PathBuf, crate::skills::Skill), String> {
    let (_, main) = files.first().ok_or("no files to install")?;
    let text = std::str::from_utf8(main).map_err(|_| "SKILL.md is not UTF-8 text")?;
    if text.trim().is_empty() || text.trim_start().starts_with('<') || text.contains('\0') {
        return Err("that link is not a raw SKILL.md (got HTML or an empty file)".into());
    }
    let parsed = crate::skills::parse_skill_md(&skills_dir.join("_").join("SKILL.md"), text).map_err(|e| e.to_string())?;
    let name = slug(name.filter(|n| !n.trim().is_empty()).unwrap_or(&parsed.info.name));
    if !valid_name(&name) || name == "_" {
        return Err("give the skill a `name` (letters, numbers, - or _)".into());
    }
    let dir = skills_dir.join(&name);
    if dir.exists() {
        if !replace {
            return Err(format!("skill `{name}` is already installed; pass replace: true to update it"));
        }
        std::fs::remove_dir_all(&dir).map_err(|e| e.to_string())?;
    }
    for (rel, bytes) in files {
        let target = dir.join(rel);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        std::fs::write(&target, bytes).map_err(|e| e.to_string())?;
    }
    let skill = crate::skills::parse_skill_md(&dir.join("SKILL.md"), text).map_err(|e| e.to_string())?;
    Ok((dir, skill))
}

// ---------------------------------------------------------------------------
// Tool declarations (executed by the engine, which owns MCP and config state)
// ---------------------------------------------------------------------------

pub struct McpTool;
pub struct SkillTool;

fn engine_only() -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<ToolOutcome, AgentError>> + Send + 'static>> {
    Box::pin(async { Err(AgentError::Tool("executed by the engine".into())) })
}

impl Tool for McpTool {
    fn name(&self) -> &str {
        MCP_TOOL
    }

    fn description(&self) -> &str {
        "Install, remove or list MCP servers when the user asks you to connect one. `add` connects first and saves \
         only if the server answers; its tools are usable right away as mcp__<name>__<tool>. Give `url` for a remote \
         server (with `token` or `headers` if it needs auth) or `command` for a local one (secrets in `env`). If the \
         user pastes a JSON config from the server's docs, pass it as `config`. Tokens are stored in the key store, \
         not in mcp.json. Use scope `project` only when the user wants it for this project alone."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "action": { "type": "string", "enum": ["add", "remove", "list"] },
                "name": { "type": "string", "description": "Short id, e.g. github or context7" },
                "url": { "type": "string", "description": "add: remote server endpoint" },
                "token": { "type": "string", "description": "add: bearer token for a url server" },
                "headers": { "type": "object", "description": "add: extra auth headers for a url server, e.g. {\"X-API-Key\": \"...\"}" },
                "command": { "type": "string", "description": "add: local server program, e.g. npx" },
                "args": { "type": "array", "items": { "type": "string" } },
                "env": { "type": "object", "description": "add: environment variables for a local server" },
                "config": { "description": "add: a JSON config pasted from the server's docs ({\"mcpServers\": {...}} or one server)" },
                "scope": { "type": "string", "enum": ["global", "project"], "description": "default global" },
                "description": { "type": "string" }
            },
            "required": ["action"]
        })
    }

    fn is_mutating(&self) -> bool {
        true
    }

    fn execute<'a>(&'a self, _args: Value, _ctx: ToolContext) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<ToolOutcome, AgentError>> + Send + 'a>> {
        engine_only()
    }
}

impl Tool for SkillTool {
    fn name(&self) -> &str {
        SKILL_TOOL
    }

    fn description(&self) -> &str {
        "Install, remove or list skills when the user asks. `install` takes a `source` link: a SKILL.md (raw or GitHub), \
         a GitHub folder (/tree/<branch>/<path>) or a repository; the whole folder is installed with its scripts and \
         references. The skill is available right away through read_skill. If a repository holds several skills the \
         reply lists them; ask the user which one unless they already said."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "action": { "type": "string", "enum": ["install", "remove", "list"] },
                "source": { "type": "string", "description": "install: link to SKILL.md, a GitHub folder or repository" },
                "name": { "type": "string", "description": "install: folder name (default: the skill's own name); remove: skill name" },
                "scope": { "type": "string", "enum": ["global", "project"], "description": "default global" },
                "replace": { "type": "boolean", "description": "install: update an installed skill" }
            },
            "required": ["action"]
        })
    }

    fn is_mutating(&self) -> bool {
        true
    }

    fn execute<'a>(&'a self, _args: Value, _ctx: ToolContext) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<ToolOutcome, AgentError>> + Send + 'a>> {
        engine_only()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_remote_server_with_token_into_secret_headers() {
        let add = parse_mcp_add(&json!({"action":"add","name":"github","url":"https://api.example.com/mcp","token":"ghp_x"})).unwrap();
        assert_eq!(add.config.transport, McpTransport::Http);
        assert_eq!(add.headers["Authorization"], "Bearer ghp_x");
        assert_eq!(add.scope, Scope::Global);
        let saved = serde_json::to_string(&add.config).unwrap();
        assert!(!saved.contains("ghp_x"), "tokens never reach mcp.json: {saved}");
    }

    #[test]
    fn accepts_pasted_configs_from_claude_and_opencode_docs() {
        let claude = parse_mcp_add(&json!({"action":"add","config":
            r#"{"mcpServers":{"context7":{"command":"npx","args":["-y","@upstash/context7-mcp"],"env":{"API_KEY":"k"}}}}"#})).unwrap();
        assert_eq!(claude.config.name, "context7");
        assert_eq!(claude.config.command.as_deref(), Some("npx"));
        assert_eq!(claude.config.args, ["-y", "@upstash/context7-mcp"]);
        assert_eq!(claude.config.env["API_KEY"], "k");

        let opencode = parse_mcp_add(&json!({"action":"add","config":
            {"mcp":{"docs":{"type":"remote","url":"https://mcp.example.com/sse","headers":{"X-API-Key":"s"}}}}})).unwrap();
        assert_eq!(opencode.config.transport, McpTransport::Sse);
        assert_eq!(opencode.headers["X-API-Key"], "s");

        let array = parse_mcp_add(&json!({"action":"add","name":"fs","command":["npx","-y","server-fs","."]})).unwrap();
        assert_eq!(array.config.args, ["-y", "server-fs", "."]);
        let line = parse_mcp_add(&json!({"action":"add","name":"fs","command":"npx -y server-fs ."})).unwrap();
        assert_eq!(line.config, array.config);
    }

    #[test]
    fn rejects_unsafe_or_incomplete_servers() {
        assert!(parse_mcp_add(&json!({"action":"add","name":"../x","url":"https://a.b"})).is_err());
        assert!(parse_mcp_add(&json!({"action":"add","name":"x"})).is_err());
        assert!(parse_mcp_add(&json!({"action":"add","name":"x","url":"file:///etc"})).is_err());
        assert!(parse_mcp_add(&json!({"action":"add","name":"x","command":"npx","token":"t"})).is_err());
        let secret_in_project = json!({"action":"add","name":"x","command":"npx","env":{"K":"v"},"scope":"project"});
        assert!(parse_mcp_add(&secret_in_project).unwrap_err().contains("global"));
        assert!(parse_mcp_add(&json!({"action":"add","config":{"mcpServers":{"a":{},"b":{}}}})).is_err());
    }

    #[test]
    fn upsert_and_remove_keep_other_servers_and_secrets_round_trip() {
        let dir = std::env::temp_dir().join(format!("ext-mcp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("mcp.json");
        let a = parse_mcp_add(&json!({"action":"add","name":"a","url":"https://a.example/mcp"})).unwrap().config;
        let b = parse_mcp_add(&json!({"action":"add","name":"b","command":"node srv.js"})).unwrap().config;
        assert!(!upsert_server(&path, a.clone()).unwrap());
        assert!(!upsert_server(&path, b).unwrap());
        assert!(upsert_server(&path, a).unwrap(), "same name replaces");
        assert!(remove_server(&path, "a").unwrap());
        assert!(!remove_server(&path, "a").unwrap());
        assert_eq!(McpConfigFile::load_from(&path).unwrap().servers.len(), 1);

        let store = dir.join("auth.json");
        let headers = HashMap::from([("Authorization".to_string(), "Bearer t".to_string())]);
        assert_eq!(set_secret_headers(&store, "a", Some(&headers)).unwrap(), None);
        let previous = set_secret_headers(&store, "a", None).unwrap();
        assert!(previous.unwrap().contains("Bearer t"));
        assert_eq!(AuthStore::load_from(&store).unwrap().get("mcp:a"), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reads_every_kind_of_skill_link() {
        assert_eq!(
            parse_skill_source("https://github.com/acme/skills/tree/main/skills/pdf").unwrap(),
            SkillSource::GitHub { owner: "acme".into(), repo: "skills".into(), git_ref: Some("main".into()), path: "skills/pdf".into() }
        );
        assert_eq!(
            parse_skill_source("https://github.com/acme/skills/blob/main/pdf/SKILL.md").unwrap(),
            SkillSource::File("https://raw.githubusercontent.com/acme/skills/main/pdf/SKILL.md".into())
        );
        assert_eq!(
            parse_skill_source("https://github.com/acme/pdf-skill.git").unwrap(),
            SkillSource::GitHub { owner: "acme".into(), repo: "pdf-skill".into(), git_ref: None, path: String::new() }
        );
        assert!(matches!(parse_skill_source("https://github.com/acme/skills/blob/main/pdf/scripts/run.py").unwrap(),
            SkillSource::GitHub { path, .. } if path == "pdf/scripts"));
        assert!(parse_skill_source("ftp://x/SKILL.md").is_err());
        assert!(parse_skill_source("not a link").is_err());
    }

    #[test]
    fn writes_skill_folders_safely() {
        let dir = std::env::temp_dir().join(format!("ext-skill-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let md = b"---\nname: Release Notes\ndescription: Write release notes\n---\nSteps".to_vec();
        let files = vec![(PathBuf::from("SKILL.md"), md.clone()), (PathBuf::from("scripts/run.py"), b"print(1)".to_vec())];
        let (folder, skill) = write_skill(&dir, None, &files, false).unwrap();
        assert_eq!(folder, dir.join("release-notes"));
        assert_eq!(skill.info.description, "Write release notes");
        assert!(folder.join("scripts/run.py").is_file());
        assert!(write_skill(&dir, None, &files, false).unwrap_err().contains("replace"));
        assert!(write_skill(&dir, None, &files, true).is_ok());
        assert!(write_skill(&dir, Some("x"), &[(PathBuf::from("SKILL.md"), b"<html>".to_vec())], false).is_err());
        assert!(safe_rel("../escape").is_none() && safe_rel("/abs").is_none() && safe_rel("a/b.md").is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
