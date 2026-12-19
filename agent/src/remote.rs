//! Remote relay client: device pairing, credential storage, and outbound
//! WebSocket bridge with exponential backoff reconnect.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use shared::{
    AgentEvent, ClientMessage, McpActionKind, McpTransport,
    ModelActionKind, PairInitRequest, PairInitResponse,
    SkillActionKind,
};
use tokio::sync::{broadcast, watch, RwLock};
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tracing::{debug, info, warn};

use crate::config::AppConfig;
use crate::engine::AgentEngine;
use crate::mcp::{McpConfigFile, McpServerConfig};
use crate::models_mgr;
use crate::permissions::is_catastrophic;
use crate::skills::SkillManager;
use crate::tools::shell::RunShell;
use crate::tools::{Tool, ToolContext};
use crate::types::AgentError;

/// Persisted device credentials stored at `~/.codeagent/device.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceCredentials {
    pub server_url: String,
    pub device_id: String,
    pub device_token: String,
}

impl DeviceCredentials {
    /// Default path: `~/.codeagent/device.json`.
    pub fn default_path() -> Result<PathBuf, AgentError> {
        if let Some(root) = crate::account::root() {
            return Ok(root.join("device.json"));
        }
        Ok(AppConfig::home_dir()?.join(".codeagent").join("device.json"))
    }

    /// Load credentials from `~/.codeagent/device.json`.
    pub fn load() -> Result<Self, AgentError> {
        let path = Self::default_path()?;
        Self::load_from(&path)
    }

    /// Load credentials from an explicit path.
    pub fn load_from(path: &Path) -> Result<Self, AgentError> {
        let text = std::fs::read_to_string(path)?;
        Ok(serde_json::from_str(&text)?)
    }

    /// Save credentials to `~/.codeagent/device.json`.
    pub fn save(&self) -> Result<PathBuf, AgentError> {
        let path = Self::default_path()?;
        self.save_to(&path)?;
        Ok(path)
    }

    /// Save credentials to an explicit path.
    pub fn save_to(&self, path: &Path) -> Result<(), AgentError> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let text = serde_json::to_string_pretty(self)?;
        std::fs::write(path, text)?;
        Ok(())
    }
}

/// Convert an HTTP(S) server base URL into the agent WebSocket URL.
pub fn build_agent_ws_url(server_url: &str) -> String {
    let trimmed = server_url.trim().trim_end_matches('/');
    let ws_base = if let Some(rest) = trimmed.strip_prefix("https://") {
        format!("wss://{rest}")
    } else if let Some(rest) = trimmed.strip_prefix("http://") {
        format!("ws://{rest}")
    } else if trimmed.starts_with("ws://") || trimmed.starts_with("wss://") {
        trimmed.to_string()
    } else {
        format!("ws://{trimmed}")
    };
    format!("{ws_base}/ws/agent")
}

pub(crate) fn current_hostname() -> String {
    std::env::var("COMPUTERNAME")
        .or_else(|_| std::env::var("HOSTNAME"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "codeagent-host".to_string())
}

fn canonical_workspace_string(workspace: &Path) -> String {
    workspace
        .canonicalize()
        .unwrap_or_else(|_| workspace.to_path_buf())
        .to_string_lossy()
        .into_owned()
}

/// A linked terminal issues an invitation without replacing its owner's credentials.
pub async fn invite(workspace: &Path) -> Result<PairInitResponse,AgentError> {
    let creds=DeviceCredentials::load()?;
    let client=reqwest::Client::builder().timeout(Duration::from_secs(8)).redirect(reqwest::redirect::Policy::none()).build()?;
    Ok(client.post(format!("{}/api/pair/init",creds.server_url.trim_end_matches('/')))
        .header("X-Device-Token",creds.device_token)
        .json(&PairInitRequest {hostname:current_hostname(),os:std::env::consts::OS.into(),
        workspace_path:canonical_workspace_string(workspace),agent_version:env!("CARGO_PKG_VERSION").into()})
        .send().await?.error_for_status()?.json().await?)
}

/// Resolve the clickable HTTPS web pairing URL returned by the backend.
pub fn pair_web_url(server_url: &str, init: &PairInitResponse) -> String {
    if let Some(ref url) = init.pair_url {
        if !url.trim().is_empty() {
            return url.clone();
        }
    }
    if init.qr_payload.starts_with("http://") || init.qr_payload.starts_with("https://") {
        return init.qr_payload.clone();
    }
    format!(
        "{}/?pair_code={}",
        server_url.trim().trim_end_matches('/'),
        init.short_code
    )
}

/// Best-effort open a URL in the user's default system web browser.
pub fn open_browser(url: &str) {
    let Ok(parsed) = reqwest::Url::parse(url) else {return};
    if parsed.scheme()!="https" && !(parsed.scheme()=="http" && matches!(parsed.host_str(), Some("localhost"|"127.0.0.1"))) {return}
    #[cfg(target_os = "windows")]
    {
        let _ = std::process::Command::new("rundll32.exe")
            .args(["url.dll,FileProtocolHandler", parsed.as_str()])
            .spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg(url).spawn();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = std::process::Command::new("xdg-open").arg(url).spawn();
    }
}

/// Initiate agent-side pairing (`POST /api/pair/init`), invoke `on_init` so the
/// caller can display the QR code / short code, then poll `GET /api/pair/poll/:pair_id`
/// until claimed and save credentials.
pub async fn pair_init_and_poll<F>(
    server_url: &str,
    workspace: &Path,
    on_init: F,
) -> Result<DeviceCredentials, AgentError>
where
    F: FnOnce(&PairInitResponse),
{
    let base = server_url.trim().trim_end_matches('/');
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(15))
        .build()?;
    let req = PairInitRequest {
        hostname: current_hostname(),
        os: std::env::consts::OS.to_string(),
        workspace_path: canonical_workspace_string(workspace),
        agent_version: if crate::account::required() {
            concat!(env!("CARGO_PKG_VERSION"), "-aumory").into()
        } else {
            env!("CARGO_PKG_VERSION").into()
        },
    };

    let resp = client
        .post(format!("{base}/api/pair/init"))
        .json(&req)
        .send()
        .await?;
    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(AgentError::Provider(format!(
            "pair/init failed ({status}): {body}"
        )));
    }
    let init: PairInitResponse = resp.json().await?;
    on_init(&init);

    let deadline = tokio::time::Instant::now() + Duration::from_secs(init.expires_in.max(30));
    loop {
        if tokio::time::Instant::now() >= deadline {
            return Err(AgentError::Provider("pairing session expired".into()));
        }
        tokio::time::sleep(Duration::from_secs(2)).await;

        let poll_resp = client
            .get(format!("{base}/api/pair/poll/{}", init.pair_id))
            .send()
            .await?;
        if !poll_resp.status().is_success() {
            continue;
        }
        let body: serde_json::Value = poll_resp.json().await?;
        if body.get("status").and_then(serde_json::Value::as_str) == Some("claimed") {
            let device_id = body
                .get("device_id")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| AgentError::Provider("poll response missing device_id".into()))?
                .to_string();
            let device_token = body
                .get("device_token")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| AgentError::Provider("poll response missing device_token".into()))?
                .to_string();
            let creds = DeviceCredentials {
                server_url: base.to_string(),
                device_id,
                device_token,
            };
            if !crate::account::required() { creds.save()?; }
            return Ok(creds);
        }
    }
}

/// Shared state used by the remote bridge command dispatcher.
struct BridgeContext {
    /// Röle kimlik bilgileri: bağlı hesap listesini sunucudan çekmek için.
    creds: std::sync::RwLock<Option<DeviceCredentials>>,
    engine: Arc<AgentEngine>,
    workspace: PathBuf,
    events_tx: broadcast::Sender<AgentEvent>,
    skills: Arc<SkillManager>,
    global_skills_dir: PathBuf,
    mcp_config_path: PathBuf,
    active_model_override: RwLock<Option<String>>,
    terminal_counter: AtomicU64,
}

impl BridgeContext {
    fn new(
        engine: Arc<AgentEngine>,
        workspace: PathBuf,
        events_tx: broadcast::Sender<AgentEvent>,
    ) -> Self {
        let home = AppConfig::home_dir().unwrap_or_else(|_| workspace.clone());
        let global_skills_dir = home.join(".codeagent").join("skills");
        let project_skills_dir = workspace.join(".codeagent").join("skills");
        let skills = SkillManager::discover(&global_skills_dir, Some(&project_skills_dir))
            .unwrap_or_else(|_| {
                SkillManager::discover(&global_skills_dir, None)
                    .expect("empty skill manager fallback")
            });
        let mcp_config_path = home.join(".codeagent").join("mcp.json");
        Self {
            creds: std::sync::RwLock::new(None),
            engine,
            workspace,
            events_tx,
            skills: Arc::new(skills),
            global_skills_dir,
            mcp_config_path,
            active_model_override: RwLock::new(None),
            terminal_counter: AtomicU64::new(0),
        }
    }

    async fn build_state_snapshot(&self) -> AgentEvent {
        let project_skills_dir = self.workspace.join(".codeagent").join("skills");
        let _ = self
            .skills
            .reload(&self.global_skills_dir, Some(&project_skills_dir));
        let skills = self.skills.list();
        let mcp_servers = self.engine.refresh_mcp(false).await;
        let mut snapshot = self.engine.state_snapshot(skills, mcp_servers).await;
        if let Some(ref override_model) = *self.active_model_override.read().await {
            if let AgentEvent::StateSnapshot { ref mut model, .. } = snapshot {
                *model = override_model.clone();
            }
        }
        snapshot
    }

    async fn current_active_model(&self) -> String {
        if let Some(ref override_model) = *self.active_model_override.read().await {
            return override_model.clone();
        }
        match self.engine.state_snapshot(Vec::new(), Vec::new()).await {
            AgentEvent::StateSnapshot { model, .. } => model,
            _ => String::new(),
        }
    }

    async fn build_model_files_list(&self) -> AgentEvent {
        let active_model = self.current_active_model().await;
        let available_models = self.engine.config_snapshot().await.models;
        match models_mgr::list_files(&active_model) {
            Ok((models_dir, files)) => AgentEvent::ModelFilesList {
                models_dir: models_dir.to_string_lossy().into_owned(),
                files,
                available_models,
            },
            Err(e) => {
                warn!(error = %e, "failed to list model files");
                AgentEvent::ModelFilesList {
                    models_dir: String::new(),
                    files: Vec::new(),
                    available_models,
                }
            }
        }
    }

    /// Web sitesinde bağlanan hesapları çekip ajana uygular.
    async fn refresh_connectors(&self) {
        let Some(creds) = self.creds.read().unwrap_or_else(|e| e.into_inner()).clone() else { return };
        match fetch_connectors(&creds).await {
            Ok(list) => self.engine.set_connectors(&list, &creds.device_token).await,
            Err(err) => debug!(error = %err, "connector list unavailable"),
        }
    }

    async fn broadcast_snapshot(&self) {
        let snap = self.build_state_snapshot().await;
        let _ = self.events_tx.send(snap);
    }

    async fn broadcast_models_list(&self) {
        let list = self.build_model_files_list().await;
        let _ = self.events_tx.send(list);
    }

    async fn broadcast_providers_list(&self) {
        let list = self.engine.providers_snapshot().await;
        let _ = self.events_tx.send(list);
    }

    fn emit_error(&self, message: impl Into<String>) {
        let _ = self.events_tx.send(AgentEvent::ErrorEvent {
            message: message.into(),
        });
    }
}

/// Run the outbound WebSocket bridge to the relay server with exponential backoff
/// reconnect (1s -> 2s -> 4s -> ... -> 30s).
pub async fn run_remote_bridge(
    creds: DeviceCredentials,
    engine: Arc<AgentEngine>,
    workspace: PathBuf,
    events_tx: broadcast::Sender<AgentEvent>,
) {
    run_remote_bridge_with_status(creds, engine, workspace, events_tx, None).await;
}

/// Same as [`run_remote_bridge`], additionally publishing live online/offline status.
pub async fn run_remote_bridge_with_status(
    creds: DeviceCredentials,
    engine: Arc<AgentEngine>,
    workspace: PathBuf,
    events_tx: broadcast::Sender<AgentEvent>,
    status_tx: Option<watch::Sender<bool>>,
) {
    let ctx = Arc::new(BridgeContext::new(engine, workspace, events_tx));
    *ctx.creds.write().unwrap_or_else(|e| e.into_inner()) = Some(creds.clone());
    use tokio_tungstenite::tungstenite::client::IntoClientRequest;
    let ws_url = build_agent_ws_url(&creds.server_url);
    let mut backoff = Duration::from_secs(1);
    let max_backoff = Duration::from_secs(30);

    loop {
        info!(server = %creds.server_url, device_id = %creds.device_id, "connecting to relay server");
        let Ok(mut request) = ws_url.as_str().into_client_request() else {return};
        let Ok(token) = creds.device_token.parse() else {return};
        request.headers_mut().insert("X-Device-Token",token);
        match tokio_tungstenite::connect_async(request).await {
            Ok((ws_stream, _resp)) => {
                info!(device_id = %creds.device_id, "connected to relay server");
                if let Some(ref st) = status_tx {
                    let _ = st.send(true);
                }
                let connected_at = tokio::time::Instant::now();
                // Bağlı hesaplar her bağlantıda tazelenir (web'de yapılan değişiklikler).
                let refresher = Arc::clone(&ctx);
                tokio::spawn(async move { refresher.refresh_connectors().await });
                if let Err(err) = run_connected_session(ws_stream, Arc::clone(&ctx)).await {
                    warn!(error = %err, "relay session ended with error");
                }
                if let Some(ref st) = status_tx {
                    let _ = st.send(false);
                }
                if connected_at.elapsed() >= Duration::from_secs(5) {
                    backoff = Duration::from_secs(1);
                }
            }
            Err(err) => {
                if let Some(ref st) = status_tx {
                    let _ = st.send(false);
                }
                warn!(error = %err, retry_secs = backoff.as_secs(), "failed to connect to relay server");
            }
        }

        tokio::time::sleep(backoff).await;
        backoff = (backoff * 2).min(max_backoff);
    }
}

/// Supervises the outbound WebSocket bridge: automatically starts or restarts it
/// whenever device credentials become available via localhost login or QR pairing.
pub async fn run_remote_supervisor(
    mut creds_rx: watch::Receiver<Option<DeviceCredentials>>,
    status_tx: watch::Sender<bool>,
    engine: Arc<AgentEngine>,
    workspace: PathBuf,
    events_tx: broadcast::Sender<AgentEvent>,
) {
    let mut active: Option<tokio::task::JoinHandle<()>> = None;
    loop {
        let current = creds_rx.borrow().clone();
        if let Some(handle) = active.take() {
            handle.abort();
        }
        let _ = status_tx.send(false);
        if let Some(creds) = current {
            let eng = Arc::clone(&engine);
            let ws = workspace.clone();
            let ev = events_tx.clone();
            let st = status_tx.clone();
            active = Some(tokio::spawn(async move {
                run_remote_bridge_with_status(creds, eng, ws, ev, Some(st)).await;
            }));
        }
        if creds_rx.changed().await.is_err() {
            break;
        }
    }
    if let Some(handle) = active {
        handle.abort();
    }
}

/// Render a crisp inline SVG QR code for any payload (pure ASCII SVG).
pub fn render_qr_svg(payload: &str) -> Result<String, AgentError> {
    let code = qrcode::QrCode::new(payload)
        .map_err(|e| AgentError::Config(format!("qr error: {e}")))?;
    let w = code.width();
    let quiet = 2usize;
    let total = w + quiet * 2;
    let mut rects = String::new();
    for y in 0..w {
        for x in 0..w {
            if code[(x, y)] == qrcode::Color::Dark {
                rects.push_str(&format!(
                    "<rect x=\"{}\" y=\"{}\" width=\"1\" height=\"1\" fill=\"#09090b\"/>",
                    x + quiet,
                    y + quiet
                ));
            }
        }
    }
    Ok(format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {total} {total}\" shape-rendering=\"crispEdges\"><rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>{rects}</svg>"
    ))
}

/// Start the lightweight localhost HTTP portal (`127.0.0.1:4789`, fallback `:0`)
/// so the user can sign into their account or pair via QR code directly in a
/// browser and automatically attach the running local agent to the relay server.
pub async fn start_localhost_portal(
    default_server: String,
    workspace: PathBuf,
    creds_tx: watch::Sender<Option<DeviceCredentials>>,
    status_rx: watch::Receiver<bool>,
) -> Result<std::net::SocketAddr, AgentError> {
    let listener = match tokio::net::TcpListener::bind("127.0.0.1:4789").await {
        Ok(l) => l,
        Err(_) => tokio::net::TcpListener::bind("127.0.0.1:0").await?,
    };
    let addr = listener.local_addr()?;
    let default_server = Arc::new(default_server);
    let workspace = Arc::new(workspace);

    tokio::spawn(async move {
        while let Ok((stream, _peer)) = listener.accept().await {
            let srv = Arc::clone(&default_server);
            let ws = Arc::clone(&workspace);
            let ctx_creds = creds_tx.clone();
            let rx_status = status_rx.clone();
            tokio::spawn(async move {
                let _ = handle_local_http(stream, &srv, &ws, ctx_creds, rx_status).await;
            });
        }
    });

    Ok(addr)
}

async fn handle_local_http(
    mut stream: tokio::net::TcpStream,
    default_server: &str,
    workspace: &Path,
    creds_tx: watch::Sender<Option<DeviceCredentials>>,
    status_rx: watch::Receiver<bool>,
) -> std::io::Result<()> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let mut buf = vec![0u8; 16384];
    let n = stream.read(&mut buf).await?;
    if n == 0 {
        return Ok(());
    }
    let raw = String::from_utf8_lossy(&buf[..n]);
    let mut parts = raw.splitn(2, "\r\n\r\n");
    let head = parts.next().unwrap_or("");
    
    let first_line = head.lines().next().unwrap_or("");
    let mut tokens = first_line.split_whitespace();
    let method = tokens.next().unwrap_or("GET");
    let path = tokens.next().unwrap_or("/");

    let expected = stream.local_addr()?.to_string();
    let header = |key: &str| head.lines().filter_map(|l|l.split_once(':')).find(|(k,_)|k.eq_ignore_ascii_case(key)).map(|(_,v)|v.trim()).unwrap_or("");
    if header("host")!=expected || (method=="POST" && header("origin")!=format!("http://{expected}")) {return Ok(())}
    let (status_line, content_type, resp_body) = match (method, path) {
        ("GET", "/") => (
            "200 OK",
            "text/html; charset=utf-8",
            LOCAL_PORTAL_HTML.replace("__DEFAULT_SERVER__", default_server),
        ),
        ("GET", "/local/status") => {
            let connected = *status_rx.borrow();
            let creds = creds_tx.borrow().clone();
            let payload = serde_json::json!({
                "connected": connected,
                "device_id": creds.as_ref().map(|c| c.device_id.clone()),
                "server_url": creds.as_ref().map(|c| c.server_url.clone()).unwrap_or_else(|| default_server.to_string()),
                "workspace": workspace.to_string_lossy(),
            });
            ("200 OK", "application/json", payload.to_string())
        }
        ("POST", "/local/qr") if creds_tx.borrow().is_none() => {
            let srv=default_server.trim_end_matches('/').to_string();
            let init_req = PairInitRequest {
                hostname: current_hostname(),
                os: std::env::consts::OS.to_string(),
                workspace_path: canonical_workspace_string(workspace),
                agent_version: env!("CARGO_PKG_VERSION").to_string(),
            };
            let client = reqwest::Client::new();
            match client.post(format!("{srv}/api/pair/init")).json(&init_req).send().await {
                Ok(resp) if resp.status().is_success() => {
                    match resp.json::<PairInitResponse>().await {
                        Ok(init) => {
                            let svg = render_qr_svg(&init.qr_payload).unwrap_or_default();
                            let poll_srv = srv.clone();
                            let pair_id = init.pair_id.clone();
                            let expires = init.expires_in;
                            let tx = creds_tx.clone();
                            tokio::spawn(async move {
                                let poll_client = reqwest::Client::new();
                                let deadline = tokio::time::Instant::now() + Duration::from_secs(expires);
                                while tokio::time::Instant::now() < deadline {
                                    tokio::time::sleep(Duration::from_secs(2)).await;
                                    let Ok(r) = poll_client.get(format!("{poll_srv}/api/pair/poll/{pair_id}")).send().await else { continue; };
                                    if !r.status().is_success() { continue; }
                                    let Ok(v) = r.json::<serde_json::Value>().await else { continue; };
                                    if v.get("status").and_then(|s| s.as_str()) == Some("claimed") {
                                        if let (Some(did), Some(tok)) = (
                                            v.get("device_id").and_then(|s| s.as_str()),
                                            v.get("device_token").and_then(|s| s.as_str()),
                                        ) {
                                            let creds = DeviceCredentials {
                                                server_url: poll_srv.clone(),
                                                device_id: did.to_string(),
                                                device_token: tok.to_string(),
                                            };
                                            let _ = creds.save();
                                            let _ = tx.send(Some(creds));
                                            break;
                                        }
                                    }
                                }
                            });
                            let out = serde_json::json!({
                                "ok": true,
                                "pair_id": init.pair_id,
                                "short_code": init.short_code,
                                "qr_payload": init.qr_payload,
                                "qr_svg": svg,
                                "expires_in": init.expires_in
                            });
                            ("200 OK", "application/json", out.to_string())
                        }
                        Err(e) => (
                            "502 Bad Gateway",
                            "application/json",
                            serde_json::json!({ "ok": false, "error": e.to_string() }).to_string(),
                        ),
                    }
                }
                Ok(resp) => (
                    "502 Bad Gateway",
                    "application/json",
                    serde_json::json!({ "ok": false, "error": format!("relay returned {}", resp.status()) }).to_string(),
                ),
                Err(e) => (
                    "502 Bad Gateway",
                    "application/json",
                    serde_json::json!({ "ok": false, "error": format!("cannot reach relay {srv}: {e}") }).to_string(),
                ),
            }
        }
        _ => ("404 Not Found", "text/plain", "not found".to_string()),
    };

    let response = format!(
        "HTTP/1.1 {status_line}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
        resp_body.len()
    );
    stream.write_all(response.as_bytes()).await?;
    stream.flush().await
}

const LOCAL_PORTAL_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CodeAgent Local Link</title>
<style>
:root{--bg:#0b0c10;--panel:#12141a;--border:#252732;--red:#a62c36;--red-hi:#c24650;--red-soft:#cf767d;--txt:#e4e6ed;--mut:#8f94a3;--ok:#44b574}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--txt);font:13px/1.5 -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;display:grid;place-items:center;min-height:100vh;padding:20px}
.card{width:100%;max-width:460px;background:var(--panel);border:1px solid var(--border);border-top:2px solid var(--red);border-radius:6px;padding:22px}
h1{margin:0 0 4px;font-size:15px;letter-spacing:.06em;text-transform:uppercase;color:var(--red-soft)}
.sub{color:var(--mut);font-size:12px;margin-bottom:16px}.pill{display:inline-block;padding:2px 8px;border-radius:3px;font:600 11px ui-monospace,monospace;border:1px solid rgba(166,44,54,.45);color:var(--red-soft);margin-bottom:14px}
.pill.on{border-color:rgba(68,181,116,.5);color:var(--ok)}label{display:block;font-size:11px;color:var(--mut);margin:10px 0 4px;text-transform:uppercase;letter-spacing:.06em}
input{width:100%;padding:8px 10px;background:#0d0e13;color:var(--txt);border:1px solid rgba(166,44,54,.45);border-radius:4px;outline:none;font:13px ui-monospace,monospace}
input:focus{border-color:var(--red-hi);box-shadow:0 0 0 2px rgba(166,44,54,.2)}
.row{display:flex;gap:8px;margin-top:12px}button{flex:1;padding:9px 12px;border-radius:4px;border:1px solid var(--red);background:var(--red);color:#fff;font-weight:600;cursor:pointer}
button.sec{background:transparent;color:var(--red-soft);border-color:rgba(166,44,54,.45)}button:hover{background:var(--red-hi);color:#fff;border-color:var(--red-hi)}
hr{border:0;border-top:1px solid var(--border);margin:18px 0}#qr-box{margin-top:12px;text-align:center}#qr-svg{width:180px;height:180px;margin:0 auto;border:6px solid #fff;border-radius:4px;background:#fff}
.code{font:700 20px ui-monospace,monospace;letter-spacing:.2em;color:var(--red-soft);margin-top:8px}.msg{margin-top:10px;font-size:12px;color:var(--red-soft);min-height:18px}.msg.ok{color:var(--ok)}
</style>
</head>
<body>
<div class="card">
  <h1>CodeAgent // Local Bridge</h1>
  <div class="sub">Sign in or pair via QR to link this local agent with your Web &amp; Android dashboard.</div>
  <div id="status-pill" class="pill">CHECKING...</div>
  <div class="row">
    <button class="sec" onclick="doQr()">Generate Scannable QR Code</button>
    <button class="sec" onclick="openDash()">Open Web Dashboard</button>
  </div>
  <div id="qr-box" style="display:none"><div id="qr-svg"></div><div id="qr-code" class="code"></div></div>
  <div id="msg" class="msg"></div>
</div>
<script>
const $=id=>document.getElementById(id);
function setMsg(t,ok){$('msg').textContent=t;$('msg').className='msg'+(ok?' ok':'');}
function openDash(){window.open('https://app.aumory.com','_blank','noopener');}
async function poll(){
  try{const r=await fetch('/local/status');const s=await r.json();
    const p=$('status-pill');
    p.textContent=s.connected?('REMOTE ONLINE // '+s.device_id):('LOCAL READY // '+(s.device_id?'RECONNECTING':'UNPAIRED'));
    p.className='pill'+(s.connected?' on':'');
  }catch{}
}
async function doQr(){
  setMsg('Requesting QR from relay...',false);
  const r=await fetch('/local/qr',{method:'POST',headers:{'content-type':'application/json'},
    body:'{}'});
  const d=await r.json();
  if(!d.ok){setMsg(d.error||'QR failed',false);return;}
  $('qr-box').style.display='block';$('qr-svg').innerHTML=d.qr_svg;$('qr-code').textContent=d.short_code;
  setMsg('Scan QR or enter '+d.short_code+' on Web/Android to auto-connect.',true);
}
poll();setInterval(poll,2500);
</script>
</body>
</html>"#;

async fn run_connected_session<S>(
    ws_stream: tokio_tungstenite::WebSocketStream<S>,
    ctx: Arc<BridgeContext>,
) -> anyhow::Result<()>
where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
{
    let (mut ws_sink, mut ws_incoming) = ws_stream.split();
    let mut engine_rx = ctx.engine.subscribe();
    let mut bridge_rx = ctx.events_tx.subscribe();

    // Send initial StateSnapshot, ModelFilesList, and ProvidersList immediately on connect.
    let snapshot = ctx.build_state_snapshot().await;
    ws_sink
        .send(WsMessage::Text(serde_json::to_string(&snapshot)?))
        .await?;
    let models = ctx.build_model_files_list().await;
    ws_sink
        .send(WsMessage::Text(serde_json::to_string(&models)?))
        .await?;
    let providers = ctx.engine.providers_snapshot().await;
    ws_sink
        .send(WsMessage::Text(serde_json::to_string(&providers)?))
        .await?;
    let conversations = ctx.engine.conversation_list(false).await;
    ws_sink
        .send(WsMessage::Text(serde_json::to_string(&conversations)?))
        .await?;
    let templates = AgentEvent::PromptTemplates {
        items: ctx.engine.prompt_templates(),
    };
    ws_sink
        .send(WsMessage::Text(serde_json::to_string(&templates)?))
        .await?;

    let mut ping_interval = tokio::time::interval(Duration::from_secs(25));
    ping_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    ping_interval.tick().await; // consume immediate tick

    loop {
        tokio::select! {
            _ = ping_interval.tick() => {
                ws_sink.send(WsMessage::Ping(Vec::new())).await?;
            }
            ev = engine_rx.recv() => {
                match ev {
                    Ok(event) => {
                        if let Ok(json) = serde_json::to_string(&event) {
                            ws_sink.send(WsMessage::Text(json)).await?;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(skipped)) => {
                        warn!(skipped, "engine event receiver lagged");
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
            ev = bridge_rx.recv() => {
                match ev {
                    Ok(event) => {
                        if let Ok(json) = serde_json::to_string(&event) {
                            ws_sink.send(WsMessage::Text(json)).await?;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(skipped)) => {
                        warn!(skipped, "bridge event receiver lagged");
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
            incoming = ws_incoming.next() => {
                match incoming {
                    Some(Ok(WsMessage::Text(text))) => {
                        if let Ok(frame)=serde_json::from_str::<serde_json::Value>(&text) {
                            if let (Some(actor),Some(kind))=(frame["actor"]["id"].as_str(),frame["type"].as_str()){
                                info!(actor,kind,"remote request");
                            }
                        }
                        match serde_json::from_str::<ClientMessage>(&text) {
                            Ok(msg) => {
                                handle_client_message(Arc::clone(&ctx), msg).await;
                            }
                            Err(err) => {
                                debug!(error = %err, "ignoring unrecognized client message");
                                ctx.emit_error(format!("invalid client message: {err}"));
                            }
                        }
                    }
                    Some(Ok(WsMessage::Ping(payload))) => {
                        ws_sink.send(WsMessage::Pong(payload)).await?;
                    }
                    Some(Ok(WsMessage::Close(_))) | None => break,
                    Some(Ok(_)) => {}
                    Some(Err(err)) => return Err(err.into()),
                }
            }
        }
    }

    Ok(())
}

/// `GET {sunucu}/api/connectors/runtime`: bu cihazın kullanabileceği bağlı hesaplar.
async fn fetch_connectors(creds: &DeviceCredentials) -> Result<Vec<crate::engine::RuntimeConnector>, AgentError> {
    #[derive(serde::Deserialize)]
    struct Reply {
        connectors: Vec<crate::engine::RuntimeConnector>,
    }
    let url = format!("{}/api/connectors/runtime", creds.server_url.trim_end_matches('/'));
    let reply = reqwest::Client::new()
        .get(url)
        .header("X-Device-Token", &creds.device_token)
        .timeout(Duration::from_secs(15))
        .send()
        .await
        .map_err(|e| AgentError::Provider(e.to_string()))?
        .error_for_status()
        .map_err(|e| AgentError::Provider(e.to_string()))?
        .json::<Reply>()
        .await
        .map_err(|e| AgentError::Provider(e.to_string()))?;
    Ok(reply.connectors)
}

/// Röle olmadan aynı istemci protokolünü konuşan yerel köprü (stdin/stdout
/// RPC modu ve editör entegrasyonları bunu kullanır).
pub struct LocalBridge(Arc<BridgeContext>);

impl LocalBridge {
    pub fn new(engine: Arc<AgentEngine>, workspace: PathBuf, events_tx: broadcast::Sender<AgentEvent>) -> Self {
        Self(Arc::new(BridgeContext::new(engine, workspace, events_tx)))
    }

    pub async fn handle(&self, msg: ClientMessage) {
        handle_client_message(Arc::clone(&self.0), msg).await;
    }
}

async fn handle_client_message(ctx: Arc<BridgeContext>, msg: ClientMessage) {
    match msg {
        ClientMessage::SendPrompt { session_id, text } => {
            let ctx = Arc::clone(&ctx);
            let expanded = if text.trim_start().starts_with('/') {
                ctx.engine
                    .expand_prompt_template(&text)
                    .map(|(_, body)| body)
                    .unwrap_or(text)
            } else {
                text
            };
            tokio::spawn(async move {
                // The engine publishes turn errors to every connected client.
                let _ = ctx.engine.run_turn(&session_id, &expanded).await;
            });
        }

        ClientMessage::RefreshConnectors => {
            ctx.refresh_connectors().await;
            ctx.broadcast_snapshot().await;
        }

        ClientMessage::AgentSettingsRequest => {
            let _ = ctx.events_tx.send(ctx.engine.agent_settings().await);
        }

        ClientMessage::UpdateToolSettings { settings } => {
            if let Err(err) = ctx.engine.update_tool_settings(settings).await {
                ctx.emit_error(err.to_string());
            }
            let _ = ctx.events_tx.send(ctx.engine.agent_settings().await);
        }

        ClientMessage::SetProjectTrust { trusted } => {
            if let Err(err) = crate::trust::set(&ctx.workspace, trusted) {
                ctx.emit_error(err);
            }
            let _ = ctx.events_tx.send(ctx.engine.agent_settings().await);
        }

        ClientMessage::CancelTurn { .. } => {
            let _ = ctx.engine.cancel_active_turn().await;
        }

        ClientMessage::ApprovalDecision {
            request_id,
            decision,
        } => {
            ctx.engine.permissions().resolve(&request_id, decision, "remote");
        }

        ClientMessage::UpdateSettings {
            provider,
            model,
            effort,
            permission_mode,
            agent_mode,
            auto_compact,
        } => {
            let model_changed = model.is_some() || provider.is_some();
            if provider.is_some() || model.is_some() || effort.is_some() || permission_mode.is_some()
            {
                if let Err(err) = ctx
                    .engine
                    .update_settings(provider, model.clone(), effort, permission_mode)
                    .await
                {
                    ctx.emit_error(err.to_string());
                } else if model_changed {
                    *ctx.active_model_override.write().await = None;
                }
            }
            if let Some(am) = agent_mode {
                ctx.engine.set_agent_mode(am).await;
            }
            if let Some(ac) = auto_compact {
                ctx.engine.set_auto_compact(ac).await;
            }
            ctx.broadcast_snapshot().await;
            if model_changed {
                ctx.broadcast_models_list().await;
                ctx.broadcast_providers_list().await;
            }
        }

        ClientMessage::ConfigureProvider {
            provider,
            api_key,
            base_url,
            model,
            effort,
        } => {
            if let Err(err) = ctx
                .engine
                .configure_provider(provider, api_key, base_url, model, effort)
                .await
            {
                ctx.emit_error(err.to_string());
            } else {
                *ctx.active_model_override.write().await = None;
            }
            ctx.broadcast_snapshot().await;
            ctx.broadcast_models_list().await;
            ctx.broadcast_providers_list().await;
        }

        ClientMessage::ListProviders => {
            ctx.broadcast_providers_list().await;
        }

        ClientMessage::FetchProviderModels {
            provider,
            api_key,
            base_url,
        } => {
            let ctx = Arc::clone(&ctx);
            tokio::spawn(async move {
                let _ = ctx
                    .engine
                    .fetch_models_for_provider(&provider, api_key, base_url)
                    .await;
                ctx.broadcast_models_list().await;
                ctx.broadcast_providers_list().await;
            });
        }

        ClientMessage::DisconnectProvider { provider } => {
            if let Err(err) = ctx.engine.disconnect_provider(&provider).await {
                ctx.emit_error(err.to_string());
            }
            ctx.broadcast_models_list().await;
            ctx.broadcast_providers_list().await;
        }

        ClientMessage::CompactSession { focus } => {
            if let Err(err) = ctx.engine.compact_session(focus.as_deref(), false).await {
                ctx.emit_error(format!("compact failed: {err}"));
            }
            ctx.broadcast_snapshot().await;
        }

        ClientMessage::McpAction {
            action,
            name,
            config,
        } => {
            handle_mcp_action(&ctx, action, &name, config).await;
            ctx.broadcast_snapshot().await;
        }

        ClientMessage::SkillAction {
            action,
            name,
            source,
        } => {
            handle_skill_action(&ctx, action, &name, source).await;
            ctx.broadcast_snapshot().await;
        }

        ClientMessage::ModelAction {
            action,
            model_id,
            url,
            filename,
        } => {
            handle_model_action(Arc::clone(&ctx), action, model_id, url, filename).await;
        }

        ClientMessage::TerminalExec { command, cwd } => {
            handle_terminal_exec(Arc::clone(&ctx), command, cwd);
        }

        ClientMessage::SwitchConversation { id } => {
            if let Err(err) = ctx.engine.switch_conversation(id).await {
                ctx.emit_error(err.to_string());
            }
        }
        ClientMessage::ForkConversation { turns } => {
            if let Err(err) = ctx.engine.fork_conversation(turns).await {
                ctx.emit_error(err.to_string());
            }
        }
        ClientMessage::SteerTurn { turn_id, text } => {
            if let Err(err) = ctx.engine.steer(&turn_id, text).await {
                ctx.emit_error(err.to_string());
            }
        }
        ClientMessage::RewindTurn {
            turn_index,
            restore_files,
        } => {
            if let Err(err) = ctx.engine.rewind_turn(turn_index, restore_files).await {
                ctx.emit_error(err.to_string());
            }
        }
        ClientMessage::ListWorkspaceFiles { query } => {
            let ws = ctx.workspace.clone();
            let q = query.unwrap_or_default();
            let q_resp = q.clone();
            let files = tokio::task::spawn_blocking(move || {
                crate::mentions::suggest(&ws, &q, 40)
            })
            .await
            .unwrap_or_default();
            let _ = ctx.events_tx.send(AgentEvent::WorkspaceFiles {
                query: q_resp,
                files,
            });
        }
        ClientMessage::RunInlineBash {
            command,
            include_in_context,
        } => {
            let ctx = Arc::clone(&ctx);
            tokio::spawn(async move {
                if let Err(err) = ctx
                    .engine
                    .run_inline_bash(&command, include_in_context)
                    .await
                {
                    ctx.emit_error(err.to_string());
                } else if include_in_context {
                    ctx.broadcast_snapshot().await;
                }
            });
        }
        ClientMessage::InspectContext => {
            let _ = ctx.engine.inspect_context().await;
        }
        ClientMessage::ExportSession => {
            if let Err(err) = ctx.engine.export_session(None).await {
                ctx.emit_error(err.to_string());
            }
        }
        ClientMessage::ClearSession => {
            ctx.engine.clear_messages().await;
            ctx.broadcast_snapshot().await;
        }

        ClientMessage::ListSubagents => {
            let _ = ctx.events_tx.send(ctx.engine.subagent_snapshot());
        }
        ClientMessage::StopSubagent { id } => {
            ctx.engine.stop_subagent(&id).await;
        }
        ClientMessage::RerunSubagent { id, task, timeout_secs, token_budget } => {
            if let Err(err) = ctx.engine.rerun_subagent(&id, task.as_deref(), timeout_secs, token_budget).await {
                ctx.emit_error(err.to_string());
            }
        }
        ClientMessage::AdjustSubagent { id, token_budget, timeout_secs } => {
            if let Err(err) = ctx.engine.adjust_subagent(&id, token_budget, timeout_secs) {
                ctx.emit_error(err.to_string());
            }
        }
        // The engine broadcasts the stored result, so every client (and the
        // terminal) sees the same, confirmed settings.
        ClientMessage::ListMemories => {
            let _ = ctx.events_tx.send(ctx.engine.memory_event());
        }
        ClientMessage::ForgetMemory { id } => {
            if let Err(err) = ctx.engine.forget_memory(id) {
                ctx.emit_error(err);
            }
            // The list the client shows is always what is stored now.
            let _ = ctx.events_tx.send(ctx.engine.memory_event());
        }
        ClientMessage::GetSubagentSettings => {
            let _ = ctx.events_tx.send(ctx.engine.subagent_settings());
        }
        ClientMessage::UpdateSubagentSettings { settings } => {
            ctx.engine.update_subagent_settings(settings).await;
        }
        ClientMessage::ResetSubagentSettings => {
            ctx.engine.reset_subagent_settings();
        }
        ClientMessage::MessageSubagent { to, text } => {
            if let Err(err) = ctx.engine.message_subagent(&to, &text) {
                ctx.emit_error(err.to_string());
            }
        }
        ClientMessage::SyncState => {
            let _ = ctx.events_tx.send(ctx.engine.conversation_list(false).await);
            let _ = ctx.events_tx.send(ctx.engine.subagent_snapshot());
            let _ = ctx.events_tx.send(ctx.engine.subagent_settings());
            let _ = ctx.events_tx.send(AgentEvent::Checkpoints {
                items: ctx.engine.checkpoint_infos().await,
            });
            let _ = ctx.events_tx.send(AgentEvent::PromptTemplates {
                items: ctx.engine.prompt_templates(),
            });
            ctx.broadcast_snapshot().await;
            ctx.broadcast_models_list().await;
            ctx.broadcast_providers_list().await;
        }
    }
}

async fn handle_mcp_action(
    ctx: &BridgeContext,
    action: McpActionKind,
    name: &str,
    config: Option<serde_json::Value>,
) {
    let mut cfg_file = match McpConfigFile::load_from(&ctx.mcp_config_path) {
        Ok(c) => c,
        Err(e) => {
            ctx.emit_error(format!("failed to load mcp.json: {e}"));
            return;
        }
    };

    match action {
        McpActionKind::Add => match parse_mcp_server_config(name, config) {
            Ok(server_cfg) => {
                cfg_file.servers.retain(|s| s.name != name);
                cfg_file.servers.push(server_cfg);
                if let Err(e) = cfg_file.save_to(&ctx.mcp_config_path) {
                    ctx.emit_error(format!("failed to save mcp.json: {e}"));
                }
            }
            Err(e) => ctx.emit_error(e.to_string()),
        },
        McpActionKind::Remove => {
            cfg_file.servers.retain(|s| s.name != name);
            if let Err(e) = cfg_file.save_to(&ctx.mcp_config_path) {
                ctx.emit_error(format!("failed to save mcp.json: {e}"));
            }
        }
        McpActionKind::Enable => {
            if let Some(s) = cfg_file.servers.iter_mut().find(|s| s.name == name) {
                s.enabled = true;
                if let Err(e) = cfg_file.save_to(&ctx.mcp_config_path) {
                    ctx.emit_error(format!("failed to save mcp.json: {e}"));
                }
            } else {
                ctx.emit_error(format!("MCP server '{name}' not found"));
            }
        }
        McpActionKind::Disable => {
            if let Some(s) = cfg_file.servers.iter_mut().find(|s| s.name == name) {
                s.enabled = false;
                if let Err(e) = cfg_file.save_to(&ctx.mcp_config_path) {
                    ctx.emit_error(format!("failed to save mcp.json: {e}"));
                }
            } else {
                ctx.emit_error(format!("MCP server '{name}' not found"));
            }
        }
        McpActionKind::Test => {
            let project_mcp = ctx.workspace.join(".codeagent").join("mcp.json");
            let merged = McpConfigFile::merge_global_and_project(&ctx.mcp_config_path, &project_mcp)
                .unwrap_or(cfg_file);
            if merged.servers.iter().any(|s| s.name == name && s.enabled) {
                ctx.engine.refresh_mcp(true).await;
            } else {
                ctx.emit_error(format!("Enable MCP server '{name}' before testing"));
            }
        }
    }
}

/// Parse an `McpAction::Add` JSON config into [`McpServerConfig`], accepting
/// either a full `McpServerConfig` or a shorthand `{ transport, target }` payload.
pub fn parse_mcp_server_config(
    name: &str,
    config: Option<serde_json::Value>,
) -> Result<McpServerConfig, AgentError> {
    let val = config.ok_or_else(|| AgentError::Config("missing MCP server config".into()))?;

    if let Ok(mut full) = serde_json::from_value::<McpServerConfig>(val.clone()) {
        full.name = name.to_string();
        return Ok(full);
    }

    let obj = val
        .as_object()
        .ok_or_else(|| AgentError::Config("MCP config must be a JSON object".into()))?;

    let transport = match obj
        .get("transport")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
    {
        "http" => McpTransport::Http,
        "sse" => McpTransport::Sse,
        "stdio" => McpTransport::Stdio,
        _ => {
            if obj.get("url").is_some() && obj.get("command").is_none() {
                McpTransport::Http
            } else {
                McpTransport::Stdio
            }
        }
    };

    let target = obj
        .get("target")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let mut command = obj
        .get("command")
        .and_then(serde_json::Value::as_str)
        .map(str::to_string);
    let mut args: Vec<String> = obj
        .get("args")
        .and_then(serde_json::Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(serde_json::Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let mut url = obj
        .get("url")
        .and_then(serde_json::Value::as_str)
        .map(str::to_string);

    if let Some(t) = target {
        match transport {
            McpTransport::Stdio => {
                if command.is_none() {
                    let mut parts = t.split_whitespace();
                    if let Some(cmd) = parts.next() {
                        command = Some(cmd.to_string());
                        if args.is_empty() {
                            args = parts.map(str::to_string).collect();
                        }
                    }
                }
            }
            McpTransport::Http | McpTransport::Sse => {
                if url.is_none() {
                    url = Some(t.to_string());
                }
            }
        }
    }

    let description = obj
        .get("description")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .to_string();
    let enabled = obj
        .get("enabled")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(true);
    let timeout_secs = obj
        .get("timeout_secs")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(30);
    let bearer_token_env = obj
        .get("bearer_token_env")
        .and_then(serde_json::Value::as_str)
        .map(str::to_string);
    let env: HashMap<String, String> = obj
        .get("env")
        .and_then(serde_json::Value::as_object)
        .map(|m| {
            m.iter()
                .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
                .collect()
        })
        .unwrap_or_default();

    Ok(McpServerConfig {
        name: name.to_string(),
        transport,
        command,
        args,
        env,
        url,
        bearer_token_env,
        enabled,
        description,
        timeout_secs,
    })
}

async fn handle_skill_action(
    ctx: &BridgeContext,
    action: SkillActionKind,
    name: &str,
    source: Option<String>,
) {
    match action {
        SkillActionKind::Install => {
            let Some(url) = source.filter(|s| !s.trim().is_empty()) else {
                ctx.emit_error("skill install requires a source URL");
                return;
            };
            if let Err(e) = ctx
                .skills
                .install_from_url(&ctx.global_skills_dir, name, &url)
                .await
            {
                ctx.emit_error(format!("failed to install skill '{name}': {e}"));
            }
        }
        SkillActionKind::Remove => {
            if let Err(e) = ctx.skills.remove(name) {
                ctx.emit_error(format!("failed to remove skill '{name}': {e}"));
            }
        }
        SkillActionKind::Enable => {
            if !ctx.skills.set_enabled(name, true) {
                ctx.emit_error(format!("skill '{name}' not found"));
            }
        }
        SkillActionKind::Disable => {
            if !ctx.skills.set_enabled(name, false) {
                ctx.emit_error(format!("skill '{name}' not found"));
            }
        }
    }
}

async fn handle_model_action(
    ctx: Arc<BridgeContext>,
    action: ModelActionKind,
    model_id: Option<String>,
    url: Option<String>,
    filename: Option<String>,
) {
    match action {
        ModelActionKind::List => {
            ctx.broadcast_models_list().await;
        }
        ModelActionKind::Download => {
            let Some(download_url) = url.filter(|u| !u.trim().is_empty()) else {
                ctx.emit_error("model download requires a url");
                return;
            };
            let events_tx = ctx.events_tx.clone();
            let ctx_bg = Arc::clone(&ctx);
            tokio::spawn(async move {
                let _ = models_mgr::download_model(&download_url, filename.as_deref(), events_tx)
                    .await;
                ctx_bg.broadcast_models_list().await;
            });
        }
        ModelActionKind::Delete => {
            let Some(target) = filename.or(model_id).filter(|s| !s.trim().is_empty()) else {
                ctx.emit_error("model delete requires a filename");
                return;
            };
            if let Err(e) = models_mgr::delete_file(&target) {
                ctx.emit_error(format!("failed to delete model '{target}': {e}"));
            }
            ctx.broadcast_models_list().await;
        }
        ModelActionKind::Activate => {
            let Some(requested) = model_id.or(filename).filter(|s| !s.trim().is_empty()) else {
                ctx.emit_error("model activate requires a model_id or filename");
                return;
            };
            let stem = Path::new(&requested)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(&requested)
                .to_string();

            let activated = ctx
                .engine
                .update_settings(None, Some(requested.clone()), None, None)
                .await
                .is_ok()
                || (stem != requested
                    && ctx
                        .engine
                        .update_settings(None, Some(stem), None, None)
                        .await
                        .is_ok());
            if activated {
                *ctx.active_model_override.write().await = None;
            } else {
                // Local model file not pre-listed in AppConfig::models: track active selection.
                *ctx.active_model_override.write().await = Some(requested);
            }

            ctx.broadcast_snapshot().await;
            ctx.broadcast_models_list().await;
        }
    }
}

fn handle_terminal_exec(ctx: Arc<BridgeContext>, command: String, cwd: Option<String>) {
    let call_num = ctx.terminal_counter.fetch_add(1, Ordering::SeqCst) + 1;
    let turn_id = "terminal".to_string();
    let call_id = format!("term-{call_num}");

    let _ = ctx.events_tx.send(AgentEvent::ToolStarted {
        turn_id: turn_id.clone(),
        call_id: call_id.clone(),
        name: "run_shell".to_string(),
        args_preview: command.clone(),
    });

    if is_catastrophic(&command) {
        let _ = ctx.events_tx.send(AgentEvent::ToolFinished {
            turn_id,
            call_id,
            ok: false,
            summary: "blocked catastrophic command".to_string(),
            diff: None,
        });
        ctx.emit_error("blocked catastrophic command");
        return;
    }

    tokio::spawn(async move {
        let (_cancel_tx, cancel_rx) = watch::channel(false);
        let tool_ctx = ToolContext {
            workspace: ctx.workspace.clone(),
            turn_id: turn_id.clone(),
            call_id: call_id.clone(),
            events: ctx.events_tx.clone(),
            cancel: cancel_rx,
        };
        let mut args = serde_json::json!({ "command": command });
        if let Some(dir) = cwd.filter(|s| !s.trim().is_empty()) {
            args["cwd"] = serde_json::Value::String(dir);
        }
        match RunShell.execute(args, tool_ctx).await {
            Ok(outcome) => {
                let _ = ctx.events_tx.send(AgentEvent::ToolFinished {
                    turn_id,
                    call_id,
                    ok: outcome.ok,
                    summary: outcome.summary,
                    diff: outcome.diff,
                });
            }
            Err(err) => {
                let _ = ctx.events_tx.send(AgentEvent::ToolFinished {
                    turn_id,
                    call_id,
                    ok: false,
                    summary: err.to_string(),
                    diff: None,
                });
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::{CompletionRequest, Provider};
    use crate::tools::ToolRegistry;
    use crate::types::{AssistantReply, StreamChunk};
    use std::future::Future;
    use std::pin::Pin;

    struct DummyProvider;
    impl Provider for DummyProvider {
        fn kind(&self) -> &'static str {
            "dummy"
        }
        fn stream<'a>(
            &'a self,
            _req: &'a CompletionRequest,
            _sink: tokio::sync::mpsc::UnboundedSender<StreamChunk>,
        ) -> Pin<Box<dyn Future<Output = Result<AssistantReply, AgentError>> + Send + 'a>> {
            Box::pin(async { Ok(AssistantReply::default()) })
        }
    }

    #[test]
    fn device_credentials_save_and_load_roundtrip() {
        let dir = std::env::temp_dir().join(format!("codeagent-creds-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("device.json");
        let creds = DeviceCredentials {
            server_url: "http://127.0.0.1:3000".into(),
            device_id: "dev-123".into(),
            device_token: "abcdef0123456789".into(),
        };
        creds.save_to(&path).expect("save");
        let loaded = DeviceCredentials::load_from(&path).expect("load");
        assert_eq!(loaded, creds);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_agent_ws_url_converts_schemes() {
        assert_eq!(
            build_agent_ws_url("http://127.0.0.1:3000/"),
            "ws://127.0.0.1:3000/ws/agent"
        );
        assert_eq!(
            build_agent_ws_url("https://relay.example.com"),
            "wss://relay.example.com/ws/agent"
        );
        assert_eq!(
            build_agent_ws_url("ws://localhost:3000"),
            "ws://localhost:3000/ws/agent"
        );
    }

    #[test]
    fn parse_mcp_server_config_supports_shorthand() {
        let stdio = parse_mcp_server_config(
            "ctx7",
            Some(serde_json::json!({ "transport": "stdio", "target": "npx -y @upstash/context7-mcp" })),
        )
        .expect("parse stdio");
        assert_eq!(stdio.transport, McpTransport::Stdio);
        assert_eq!(stdio.command.as_deref(), Some("npx"));
        assert_eq!(stdio.args, vec!["-y", "@upstash/context7-mcp"]);

        let http = parse_mcp_server_config(
            "docs",
            Some(serde_json::json!({ "transport": "http", "target": "https://mcp.example.com" })),
        )
        .expect("parse http");
        assert_eq!(http.transport, McpTransport::Http);
        assert_eq!(http.url.as_deref(), Some("https://mcp.example.com"));
    }

    #[tokio::test]
    async fn terminal_exec_blocks_catastrophic_and_runs_safe_command() {
        let ws = std::env::temp_dir().join(format!("codeagent-remote-term-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ws);
        std::fs::create_dir_all(&ws).expect("mkdir");

        let engine = Arc::new(AgentEngine::new(
            ws.clone(),
            AppConfig::default(),
            Arc::new(DummyProvider),
            ToolRegistry::with_builtins(),
        ));
        let (tx, mut rx) = broadcast::channel(64);
        let ctx = Arc::new(BridgeContext::new(engine, ws.clone(), tx));

        // 1. Catastrophic command must be blocked immediately.
        handle_client_message(
            Arc::clone(&ctx),
            ClientMessage::TerminalExec {
                command: "rm -rf /".into(),
                cwd: None,
            },
        )
        .await;

        let mut saw_blocked = false;
        while let Ok(ev) = rx.try_recv() {
            if let AgentEvent::ToolFinished { ok, summary, .. } = ev {
                assert!(!ok);
                assert!(summary.contains("catastrophic"));
                saw_blocked = true;
            }
        }
        assert!(saw_blocked);

        // 2. Safe command streams ToolOutput and ToolFinished(ok=true).
        handle_client_message(
            Arc::clone(&ctx),
            ClientMessage::TerminalExec {
                command: "echo remote-ok".into(),
                cwd: None,
            },
        )
        .await;

        let mut saw_output = false;
        let mut saw_finished = false;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        while tokio::time::Instant::now() < deadline && !(saw_output && saw_finished) {
            if let Ok(Ok(ev)) = tokio::time::timeout(Duration::from_secs(2), rx.recv()).await {
                match ev {
                    AgentEvent::ToolOutput { chunk, .. } if chunk.contains("remote-ok") => {
                        saw_output = true;
                    }
                    AgentEvent::ToolFinished { ok: true, .. } => {
                        saw_finished = true;
                    }
                    _ => {}
                }
            }
        }
        assert!(saw_output && saw_finished);

        let _ = std::fs::remove_dir_all(&ws);
    }
}
