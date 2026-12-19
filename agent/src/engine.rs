//! Core agent engine: the turn loop, event fan-out and session state.
//!
//! [`AgentEngine`] owns config, provider, tools, permissions and transcript.
//! [`AgentEngine::run_turn`] drives one user prompt through up to
//! `max_rounds` provider/tool rounds, streaming deltas as broadcast events.

use std::collections::{BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use shared::{
    AgentEvent, AgentMode, ChatMessage, McpServerInfo, MessageRole, ModelInfo, PermissionMode,
    PlanStep, SessionStats, SkillInfo, ThinkingLevel, TurnCheckpointInfo,
};
use tokio::sync::{broadcast, watch, RwLock};

use crate::config::{AppConfig, AuthStore, ProviderTemplate};
use crate::permissions::PermissionGate;
use crate::provider::{
    classify_retryable_error, sanitize_messages_for_provider, CompletionRequest, Provider,
};
use crate::tools::{
    parse_plan_steps, plan_checklist, plan_has_open_steps, plan_summary,
    resolve_workspace_path, ToolContext, ToolRegistry,
};
use crate::types::{
    AgentError, AgentMessage, StreamChunk, ToolCall, ToolOutcome,
};

/// Default cap on provider/tool rounds per turn.
const DEFAULT_MAX_ROUNDS: usize = 20;
/// Capacity of the agent event broadcast channel (sized for 100+ tok/s bursts).
const EVENT_CHANNEL_CAPACITY: usize = 4096;
/// Maximum file size snapshotted in-memory/on-disk for safe turn checkpoint rewind (2 MiB).
const MAX_CHECKPOINT_FILE_BYTES: usize = 2 * 1024 * 1024;
const SESSION_STORE_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
enum FileBackup {
    Absent,
    Text(String),
    Bytes(Vec<u8>),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct FileSnapshot {
    rel_path: String,
    before: FileBackup,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct TurnCheckpoint {
    turn_index: usize,
    message_index: usize,
    prompt: String,
    #[serde(default)]
    snapshots: Vec<FileSnapshot>,
}

impl TurnCheckpoint {
    fn to_info(&self) -> TurnCheckpointInfo {
        TurnCheckpointInfo {
            turn_index: self.turn_index,
            prompt: self.prompt.clone(),
            files: self.snapshots.iter().map(|s| s.rel_path.clone()).collect(),
        }
    }
}

#[derive(Default, Clone, Serialize, Deserialize)]
struct Conversation {
    title: String,
    messages: Vec<AgentMessage>,
    plan: Vec<PlanStep>,
    #[serde(default)]
    checkpoints: Vec<TurnCheckpoint>,
    /// Unix seconds; 0 in stores written before history existed.
    #[serde(default)]
    created: u64,
    #[serde(default)]
    updated: u64,
    /// Transcript-derived summary used by the `history` tool.
    #[serde(default)]
    summary: crate::history::ChatSummary,
}

struct Conversations {
    active: usize,
    items: Vec<Conversation>,
}

#[derive(Serialize, Deserialize)]
struct PersistedSessions {
    version: u32,
    workspace: String,
    active: usize,
    items: Vec<Conversation>,
}

struct ActiveTurn {
    id: String,
    cancel: watch::Sender<bool>,
    steering: VecDeque<String>,
}

enum ChatTarget {
    Existing(usize),
    New,
    Fork(Option<usize>),
}

fn unix_now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

const COMPACTION_HEADER: &str = "[Compacted Conversation Context]\n";

fn starts_turn(index: usize, msg: &AgentMessage) -> bool {
    msg.role == MessageRole::User && !msg.is_steering
        && !(index == 0 && msg.content.starts_with(COMPACTION_HEADER))
}

fn count_user_turns(messages: &[AgentMessage]) -> usize {
    messages
        .iter()
        .enumerate()
        .filter(|(i, m)| starts_turn(*i, m))
        .count()
}

fn reconstruct_plan(messages: &[AgentMessage]) -> Vec<PlanStep> {
    let mut last_plan = None;
    for (i, msg) in messages.iter().enumerate() {
        for (offset, call) in msg.tool_calls.iter().enumerate() {
            if call.name == "update_plan" {
                let ok = messages.get(i + 1 + offset).is_some_and(|r| {
                    r.role == MessageRole::Tool
                        && r.tool_call_id.as_ref() == Some(&call.id)
                        && r.content.starts_with("plan ")
                });
                if ok {
                    last_plan = Some(&call.arguments);
                }
            }
        }
    }
    last_plan
        .and_then(|args| serde_json::from_str(args).ok())
        .and_then(|args| parse_plan_steps(&args).ok())
        .unwrap_or_default()
}

impl Conversation {
    /// Keep the summary and whole turns. Reconstruct a historical plan from
    /// successful plan updates only, so later steps cannot leak into a fork.
    fn fork(
        title: String,
        messages: &[AgentMessage],
        plan: &[PlanStep],
        checkpoints: &[TurnCheckpoint],
        turns: Option<usize>,
    ) -> Result<Self, AgentError> {
        let mut count = 0;
        let mut end = messages.len();
        for (i, msg) in messages.iter().enumerate() {
            if starts_turn(i, msg) {
                if turns == Some(count) {
                    end = i;
                    break;
                }
                count += 1;
            }
            // The engine records tool results in request order. A cancelled
            // turn can end without all results, which providers reject.
            for (offset, call) in msg.tool_calls.iter().enumerate() {
                messages.get(i + 1 + offset).filter(|result| {
                    result.role == MessageRole::Tool
                        && result.tool_call_id.as_ref() == Some(&call.id)
                }).ok_or_else(|| AgentError::Config(
                    "Incomplete tool results. Fork from an earlier turn.".into(),
                ))?;
            }
        }
        if count == 0 || turns.is_some_and(|n| n > count) {
            return Err(AgentError::Config("Choose an existing turn, starting at 1.".into()));
        }
        let sliced = messages[..end].to_vec();
        let plan = if end == messages.len() {
            plan.to_vec()
        } else {
            reconstruct_plan(&sliced)
        };
        let checkpoints = checkpoints
            .iter()
            .filter(|cp| cp.message_index < end)
            .cloned()
            .collect();
        let now = unix_now();
        Ok(Self { title, messages: sliced, plan, checkpoints, created: now, updated: now, ..Default::default() })
    }
}

/// The local coding agent engine.
/// Tool result for a denied call: the model must not claim it ran or work around it.
const DENIED_NOTE: &str = "Permission denied: the user did not allow this call, so it was NOT executed. Do not retry it or work around the denial; tell the user and ask how to proceed.";

pub struct AgentEngine {
    workspace: PathBuf,
    /// Komut satırından (--append-system-prompt) gelen ek talimatlar.
    extra_instructions: std::sync::Mutex<String>,
    /// Web sitesinden bağlanan hesaplar (yalnızca bellekte MCP sunucusu olarak).
    connectors: std::sync::Mutex<Vec<crate::mcp::McpServerConfig>>,
    session_path: Option<PathBuf>,
    conversations: tokio::sync::Mutex<Conversations>,
    config: RwLock<AppConfig>,
    provider: RwLock<Arc<dyn Provider>>,
    tools: RwLock<ToolRegistry>,
    mcp: tokio::sync::Mutex<crate::mcp::McpManager>,
    permissions: Arc<PermissionGate>,
    events: broadcast::Sender<AgentEvent>,
    messages: RwLock<Vec<AgentMessage>>,
    plan: RwLock<Vec<PlanStep>>,
    checkpoints: RwLock<Vec<TurnCheckpoint>>,
    stats: RwLock<SessionStats>,
    active_turn: tokio::sync::Mutex<Option<ActiveTurn>>,
    turn_counter: AtomicU64,
    max_rounds: usize,
    /// Shared by the main agent and every sub-agent of its tree.
    subagents: Arc<crate::subagents::SubagentHub>,
    /// Set for sub-agents: their id and nesting depth (main agent = 0).
    agent_id: Option<String>,
    depth: u8,
    /// Total tokens this engine may spend (0 = unlimited) and spent so far.
    /// Atomic so a handoff can shrink a running agent's budget.
    token_budget: AtomicU64,
    tokens_used: AtomicU64,
    /// Prompt tokens the provider counts beyond our message estimate (system
    /// prompt, tool schemas, tokenizer drift), learned from real usage so that
    /// auto-compaction measures what the model actually receives.
    prompt_overhead: AtomicU64,
    budget_warned: AtomicBool,
    /// Wall-clock ceiling of a sub-agent run: (deadline, full allowance).
    deadline: std::sync::Mutex<Option<(Instant, std::time::Duration)>>,
    time_warned: AtomicBool,
    /// The sub-agent this engine runs, for its system prompt layer.
    profile: Option<shared::SubagentInfo>,
    /// Long-term user memory, shared with sub-agents (read-only for them).
    memory: Arc<crate::memory::MemoryStore>,
    /// Focus-mode contract and guards of this engine only.
    focus: std::sync::Mutex<crate::focus::Focus>,
}

impl AgentEngine {
    /// Both launchers share model discovery, tools and workspace persistence.
    pub async fn open(workspace: PathBuf, mut cfg: AppConfig) -> anyhow::Result<Arc<Self>> {
        use anyhow::Context;
        use crate::provider::create_provider;
        if cfg.active_model.is_empty() && cfg.active_provider == "strata" {
            if let Some(tpl) = cfg.find_provider("strata") {
                let found = {
                    tokio::time::timeout(std::time::Duration::from_secs(2),
                        crate::provider::fetch_provider_models(tpl, cfg.resolve_api_key("strata").as_deref())).await
                };
                if let Ok(Ok(models)) = found {
                    if let [only] = models.as_slice() {
                        cfg.active_model = only.id.clone();
                    }
                }
            }
        }
        let provider = create_provider(
            cfg.find_provider(&cfg.active_provider)
                .context("provider not found")?,
            cfg.resolve_api_key(&cfg.active_provider),
        )?;

        let mut tools = ToolRegistry::with_builtins();
        tools.register(Arc::new(crate::subagents::AgentRunTool));
        tools.register(Arc::new(crate::subagents::AgentControlTool));
        tools.register(Arc::new(crate::memory::MemoryTool));
        tools.register(Arc::new(crate::history::HistoryTool));
        tools.register(Arc::new(crate::extensions::McpTool));
        tools.register(Arc::new(crate::extensions::SkillTool));
        tools.register(Arc::new(crate::focus::FocusTool));
        for custom in crate::hooks::load_custom_tools(&workspace) {
            if tools.get(crate::tools::Tool::name(&custom)).is_none() {
                tools.register(Arc::new(custom));
            }
        }
        let mut raw_engine = AgentEngine::new(workspace.clone(), cfg, provider, tools);
        // Per user: in the user edition home_dir() is the account's own directory.
        raw_engine.memory = Arc::new(crate::memory::MemoryStore::open(
            AppConfig::home_dir().ok().map(|h| h.join(".codeagent").join("memory.json")),
        ));
        if let Ok(path) = AgentEngine::default_session_store_path(&workspace) {
            raw_engine = raw_engine.with_session_store(path);
        }
        Ok(Arc::new(raw_engine))
    }

    pub(crate) fn notify(&self, event: AgentEvent) {
        let _ = self.events.send(event);
    }

    /// Build an engine bound to `workspace` with the given provider and tools.
    pub fn new(
        workspace: PathBuf,
        config: AppConfig,
        provider: Arc<dyn Provider>,
        tools: ToolRegistry,
    ) -> Self {
        let (events, _) = broadcast::channel(EVENT_CHANNEL_CAPACITY);
        let permissions = Arc::new(PermissionGate::new(events.clone()));
        permissions.set_mode(config.permission_mode);
        Self {
            workspace,
            session_path: None,
            conversations: tokio::sync::Mutex::new(Conversations {
                active: 0, items: vec![Conversation::default()],
            }),
            extra_instructions: Default::default(),
            connectors: Default::default(),
            config: RwLock::new(config),
            provider: RwLock::new(provider),
            tools: RwLock::new(tools),
            mcp: Default::default(),
            permissions,
            messages: RwLock::new(Vec::new()),
            plan: RwLock::new(Vec::new()),
            checkpoints: RwLock::new(Vec::new()),
            stats: RwLock::new(SessionStats {
                prompt_tokens: 0,
                completion_tokens: 0,
                tokens_per_sec: 0.0,
                turns: 0,
            }),
            active_turn: tokio::sync::Mutex::new(None),
            turn_counter: AtomicU64::new(0),
            max_rounds: DEFAULT_MAX_ROUNDS,
            subagents: Arc::new(crate::subagents::SubagentHub::new(events.clone(), None, None)),
            events,
            agent_id: None,
            depth: 0,
            token_budget: AtomicU64::new(0),
            tokens_used: AtomicU64::new(0),
            prompt_overhead: AtomicU64::new(0),
            budget_warned: AtomicBool::new(false),
            deadline: std::sync::Mutex::new(None),
            time_warned: AtomicBool::new(false),
            profile: None,
            memory: Arc::new(crate::memory::MemoryStore::open(None)),
            focus: Default::default(),
        }
    }

    /// Stable per-workspace session file path under `~/.codeagent/sessions/`.
    pub fn default_session_store_path(workspace: &Path) -> Result<PathBuf, AgentError> {
        let canonical = workspace
            .canonicalize()
            .unwrap_or_else(|_| workspace.to_path_buf());
        let key = canonical.to_string_lossy().to_ascii_lowercase();
        let hash = fnv1a_64(key.as_bytes());
        Ok(AppConfig::home_dir()?
            .join(".codeagent")
            .join("sessions")
            .join(format!("{hash:016x}.json")))
    }

    /// Attach disk persistence for conversations, plans, and turn checkpoints,
    /// immediately restoring any previously saved sessions for this workspace.
    pub fn with_session_store(mut self, path: PathBuf) -> Self {
        if let Ok(raw) = std::fs::read_to_string(&path) {
            match serde_json::from_str::<PersistedSessions>(&raw) {
                Ok(mut saved) if !saved.items.is_empty() => {
                    // Every launch opens a fresh chat; earlier chats stay under /chat.
                    if saved.items.last().is_some_and(|c| !c.messages.is_empty()) {
                        saved.items.push(Conversation::default());
                    }
                    let active = saved.items.len() - 1;
                    let active_msgs = std::mem::take(&mut saved.items[active].messages);
                    let active_plan = std::mem::take(&mut saved.items[active].plan);
                    let active_cps = std::mem::take(&mut saved.items[active].checkpoints);
                    self.conversations = tokio::sync::Mutex::new(Conversations {
                        active,
                        items: saved.items,
                    });
                    self.messages = RwLock::new(active_msgs);
                    self.plan = RwLock::new(active_plan);
                    self.checkpoints = RwLock::new(active_cps);
                }
                Ok(_) => {}
                Err(err) => {
                    tracing::warn!(error = %err, path = %path.display(), "ignoring unreadable session store");
                }
            }
        }
        // Sub-agents live next to the chat sessions so they survive restarts.
        self.subagents = Arc::new(crate::subagents::SubagentHub::new(
            self.events.clone(),
            Some(path.with_extension("agents.json")),
            // User defaults are global: ~/.codeagent/subagents.json.
            AppConfig::home_dir().ok().map(|h| h.join(".codeagent").join("subagents.json")),
        ));
        self.session_path = Some(path);
        self
    }

    async fn persist_sessions(&self) {
        let Some(ref path) = self.session_path else {
            return;
        };
        let payload = {
            let threads = self.conversations.lock().await;
            let messages = self.messages.read().await;
            let plan = self.plan.read().await;
            let checkpoints = self.checkpoints.read().await;
            let mut items = threads.items.clone();
            if let Some(slot) = items.get_mut(threads.active) {
                slot.messages = messages.clone();
                slot.plan = plan.clone();
                slot.checkpoints = checkpoints.clone();
            }
            PersistedSessions {
                version: SESSION_STORE_VERSION,
                workspace: self.workspace.to_string_lossy().into_owned(),
                active: threads.active,
                items,
            }
        };
        if let Ok(json) = serde_json::to_string(&payload) {
            if let Err(err) = atomic_write_file(path, json.as_bytes()) {
                tracing::warn!(error = %err, path = %path.display(), "failed to persist session store");
            }
        }
    }

    /// Return rewindable checkpoints for the active conversation.
    pub async fn checkpoint_infos(&self) -> Vec<TurnCheckpointInfo> {
        self.checkpoints
            .read()
            .await
            .iter()
            .map(TurnCheckpoint::to_info)
            .collect()
    }

    /// Subscribe to the live agent event stream.
    pub fn subscribe(&self) -> broadcast::Receiver<AgentEvent> {
        self.events.subscribe()
    }

    /// Shared permission gate (for resolving approvals from clients).
    pub fn permissions(&self) -> Arc<PermissionGate> {
        self.permissions.clone()
    }

    /// Full session state snapshot for a newly connected client.
    pub async fn state_snapshot(
        &self,
        skills: Vec<SkillInfo>,
        mcp_servers: Vec<McpServerInfo>,
    ) -> AgentEvent {
        let config = self.config.read().await;
        let messages = self.messages.read().await;
        let plan = self.plan.read().await;
        let stats = self.stats.read().await;
        let estimated_context_tokens = estimate_messages_tokens(&messages);
        AgentEvent::StateSnapshot {
            workspace: self.workspace.to_string_lossy().into_owned(),
            provider: config.active_provider.clone(),
            model: config.active_model.clone(),
            effort: config.effort,
            permission_mode: config.permission_mode,
            agent_mode: config.agent_mode,
            auto_compact: config.auto_compact,
            context_window: config.active_context_window(),
            estimated_context_tokens,
            plan: plan.clone(),
            skills,
            mcp_servers,
            pending_approvals: self.permissions.pending_list(),
            messages: to_chat_messages(&messages),
            stats: stats.clone(),
        }
    }

    /// Web sitesinden bağlanan hesapları uygular. Her biri backend'deki MCP
    /// vekiline gider; hesabın token'ı hiçbir zaman bu bilgisayara gelmez.
    pub async fn set_connectors(&self, list: &[RuntimeConnector], device_token: &str) {
        let configs: Vec<crate::mcp::McpServerConfig> = list
            .iter()
            .filter_map(|c| {
                let name = connector_server_name(&c.id)?;
                crate::mcp::set_runtime_headers(&name, vec![("X-Device-Token".into(), device_token.to_string())]);
                serde_json::from_value(serde_json::json!({
                    "name": name, "transport": "http", "url": c.url, "enabled": true,
                    "description": format!("{} (connected on aumory.com) · {}", c.name, c.description),
                    "timeout_secs": 120,
                }))
                .ok()
            })
            .collect();
        let changed = {
            let mut current = self.connectors.lock().unwrap_or_else(|e| e.into_inner());
            let changed = *current != configs;
            for old in current.iter().filter(|o| !configs.iter().any(|n| n.name == o.name)) {
                crate::mcp::set_runtime_headers(&old.name, Vec::new());
            }
            *current = configs;
            changed
        };
        if changed {
            self.refresh_mcp(true).await;
        }
    }

    /// Bağlı hesapların adları (sistem promptu için).
    pub fn connector_names(&self) -> Vec<String> {
        self.connectors.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|c| c.name.clone()).collect()
    }

    /// Uzak istemcilerin ayarlar sayfası için ajan ayarları.
    pub async fn agent_settings(&self) -> AgentEvent {
        let tools = serde_json::to_value(&self.config.read().await.tools).unwrap_or_default();
        let hooks = crate::hooks::Hooks::load(&self.workspace).describe();
        AgentEvent::AgentSettings {
            tools,
            trusted: crate::trust::is_trusted(&self.workspace),
            has_project_automation: crate::trust::has_project_automation(&self.workspace),
            hooks: if hooks.starts_with("No hooks") { Vec::new() } else { hooks.lines().map(str::to_string).collect() },
            instruction_files: crate::prompt::instruction_files(&self.workspace)
                .iter()
                .map(|p| p.strip_prefix(&self.workspace).unwrap_or(p).display().to_string().replace('\\', "/"))
                .collect(),
            version: env!("CARGO_PKG_VERSION").to_string(),
        }
    }

    /// `[tools]` ayarlarını kısmen günceller ve kaydeder. Bilinmeyen alan veya
    /// yanlış tür reddedilir.
    pub async fn update_tool_settings(&self, patch: serde_json::Value) -> Result<(), AgentError> {
        let serde_json::Value::Object(changes) = patch else {
            return Err(AgentError::Config("tool settings must be an object".into()));
        };
        let mut config = self.config.write().await;
        let mut current = serde_json::to_value(&config.tools)?;
        for (key, value) in changes {
            match current.get_mut(&key) {
                Some(slot) => *slot = value,
                None => return Err(AgentError::Config(format!("unknown tool setting `{key}`"))),
            }
        }
        config.tools = serde_json::from_value(current).map_err(|e| AgentError::Config(format!("invalid tool setting: {e}")))?;
        self.save_config(&config);
        Ok(())
    }

    /// Safe catalog of providers and key configuration state (never exposes raw keys).
    pub async fn providers_snapshot(&self) -> AgentEvent {
        let config = self.config.read().await;
        AgentEvent::ProvidersList {
            providers: config.provider_infos(),
            active_provider: config.active_provider.clone(),
            active_model: config.active_model.clone(),
            effort: config.effort,
        }
    }

    /// Current live step-by-step plan.
    pub async fn current_plan(&self) -> Vec<PlanStep> {
        self.plan.read().await.clone()
    }

    /// Estimated token count of the active session messages.
    pub async fn estimated_context_tokens(&self) -> u64 {
        let messages = self.messages.read().await;
        estimate_messages_tokens(&messages)
    }

    /// Return a cloned snapshot of the active configuration.
    pub async fn config_snapshot(&self) -> AppConfig {
        self.config.read().await.clone()
    }

    /// Return the workspace directory path.
    /// Sistem promptunun sonuna eklenecek kalıcı talimatlar.
    pub async fn set_extra_instructions(&self, text: String) {
        *self.extra_instructions.lock().unwrap_or_else(|e| e.into_inner()) = text;
    }

    pub fn workspace(&self) -> &std::path::Path {
        &self.workspace
    }

    /// Broadcast an error message to all connected clients (TUI, Web, Android).
    pub fn emit_error(&self, message: impl Into<String>) {
        let _ = self.events.send(AgentEvent::ErrorEvent {
            message: message.into(),
        });
    }

    /// Live-switch provider, model, effort and permission mode.
    pub async fn update_settings(
        &self,
        provider_name: Option<String>,
        model: Option<String>,
        effort: Option<ThinkingLevel>,
        permission_mode: Option<PermissionMode>,
    ) -> Result<(), AgentError> {
        let mut config = self.config.write().await;
        let mut provider_changed = false;
        if let Some(name) = provider_name {
            if config.find_provider(&name).is_none() {
                return Err(AgentError::Config(format!("unknown provider: {name}")));
            }
            if config.active_provider != name {
                config.active_provider = name;
                provider_changed = true;
            }
        }
        if let Some(id) = model {
            if let Some(found) = config.find_model(&id).cloned() {
                if config.active_provider != found.provider {
                    config.active_provider = found.provider;
                    provider_changed = true;
                }
                config.active_model = id;
            } else {
                // Allow activating a live-fetched or custom model on the active provider.
                config.active_model = id;
            }
        }
        if let Some(level) = effort {
            config.effort = level;
        }
        if let Some(mode) = permission_mode {
            config.permission_mode = mode;
            self.permissions.set_mode(mode);
        }
        let rebuilt = if provider_changed {
            let tpl = config
                .find_provider(&config.active_provider)
                .ok_or_else(|| AgentError::Config(format!("unknown provider: {}", config.active_provider)))?
                .clone();
            let key = config.resolve_api_key(&config.active_provider);
            Some(crate::provider::create_provider(&tpl, key)?)
        } else {
            None
        };
        drop(config);
        if let Some(new_provider) = rebuilt {
            *self.provider.write().await = new_provider;
        }
        Ok(())
    }

    /// Toggle between Build (full tools) and Plan (read-only planning) modes.
    /// Only an engine opened from disk owns the user's config file. Engines
    /// built in tests and sub-agent engines never write it.
    fn persists_config(&self) -> bool {
        self.session_path.is_some() && self.agent_id.is_none()
    }

    fn save_config(&self, config: &AppConfig) {
        if self.persists_config() {
            let _ = config.save();
        }
    }

    pub async fn set_agent_mode(&self, mode: AgentMode) {
        let mut config = self.config.write().await;
        config.agent_mode = mode;
        self.save_config(&config);
    }

    /// Enable or disable automatic context compaction at ~80% context capacity.
    pub async fn set_auto_compact(&self, enabled: bool) {
        let mut config = self.config.write().await;
        config.auto_compact = enabled;
        self.save_config(&config);
    }

    /// Configure a provider (optional API key saved to `~/.codeagent/auth.json`,
    /// optional base URL, optional model & effort), rebuild the live provider,
    /// persist config, and broadcast `ProvidersList`.
    pub async fn configure_provider(
        &self,
        provider_name: String,
        api_key: Option<String>,
        base_url: Option<String>,
        model: Option<String>,
        effort: Option<ThinkingLevel>,
    ) -> Result<(), AgentError> {
        let provider_name = provider_name.trim().to_string();
        if provider_name.is_empty() {
            return Err(AgentError::Config("provider name cannot be empty".into()));
        }

        if let Some(raw_key) = api_key {
            let trimmed = raw_key.trim();
            if !trimmed.is_empty() {
                let mut store = AuthStore::load();
                store.set(provider_name.clone(), trimmed.to_string());
                store.save()?;
            }
        }

        let mut config = self.config.write().await;
        let clean_url = base_url
            .map(|u| u.trim().trim_end_matches('/').to_string())
            .filter(|u| !u.is_empty());

        if let Some(existing) = config
            .providers
            .iter_mut()
            .find(|p| p.name == provider_name)
        {
            if let Some(ref url) = clean_url {
                existing.base_url = url.clone();
            }
        } else {
            let url = clean_url
                .clone()
                .unwrap_or_else(|| "http://127.0.0.1:8080/v1".to_string());
            let kind = if provider_name == "anthropic" {
                "anthropic".to_string()
            } else {
                "openai_compat".to_string()
            };
            config.providers.push(ProviderTemplate {
                name: provider_name.clone(),
                display_name: None,
                kind,
                base_url: url,
                api_key_env: None,
            });
        }

        let resolved_tpl = config
            .find_provider(&provider_name)
            .ok_or_else(|| AgentError::Config(format!("unknown provider: {provider_name}")))?
            .clone();

        if let Some(ref url) = clean_url {
            for m in config
                .models
                .iter_mut()
                .filter(|m| m.provider == provider_name)
            {
                m.base_url = url.clone();
            }
        }

        config.active_provider = provider_name.clone();

        if let Some(m_id) = model.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
            if !config
                .models
                .iter()
                .any(|m| m.id == m_id && m.provider == provider_name)
            {
                config.models.push(ModelInfo {
                    id: m_id.clone(),
                    provider: provider_name.clone(),
                    base_url: resolved_tpl.base_url.clone(),
                    api_key_env: resolved_tpl.api_key_env.clone(),
                    context_window: 128_000,
                    max_output_tokens: 16_384,
                    supports_thinking: true,
                    default_effort: effort.unwrap_or(ThinkingLevel::Medium),
                });
            }
            config.active_model = m_id;
        } else if !config
            .models
            .iter()
            .any(|m| m.id == config.active_model && m.provider == provider_name)
        {
            if let Some(first) = config
                .models
                .iter()
                .find(|m| m.provider == provider_name)
                .cloned()
            {
                config.active_model = first.id;
            }
        }

        if let Some(level) = effort {
            config.effort = level;
        }

        let key = config.resolve_api_key(&provider_name);
        let new_provider = crate::provider::create_provider(&resolved_tpl, key)?;
        self.save_config(&config);
        let providers_ev = AgentEvent::ProvidersList {
            providers: config.provider_infos(),
            active_provider: config.active_provider.clone(),
            active_model: config.active_model.clone(),
            effort: config.effort,
        };
        drop(config);

        *self.provider.write().await = new_provider;
        let _ = self.events.send(providers_ev);
        Ok(())
    }

    /// Live-fetch available models directly from a provider's API.
    ///
    /// If `api_key` is provided and live verification succeeds, the key is saved
    /// to `~/.codeagent/auth.json`. On error, no invalid key is saved and an
    /// error `ProviderModelsFetched` event is emitted.
    pub async fn fetch_models_for_provider(
        &self,
        provider_name: &str,
        api_key: Option<String>,
        base_url: Option<String>,
    ) -> Result<Vec<ModelInfo>, AgentError> {
        let result = self.discover_models(provider_name, api_key, base_url).await;
        let _ = self.events.send(AgentEvent::ProviderModelsFetched {
            provider: provider_name.trim().to_string(),
            models: result.as_ref().cloned().unwrap_or_default(),
            error: result.as_ref().err().map(ToString::to_string),
        });
        result
    }

    async fn discover_models(
        &self, provider_name: &str, api_key: Option<String>, base_url: Option<String>,
    ) -> Result<Vec<ModelInfo>, AgentError> {
        let provider_name = provider_name.trim().to_string();
        let mut tpl = {
            let cfg = self.config.read().await;
            cfg.find_provider(&provider_name)
                .cloned()
                .ok_or_else(|| AgentError::Config(format!("unknown provider: {provider_name}")))?
        };
        if let Some(url) = base_url
            .map(|u| u.trim().trim_end_matches('/').to_string())
            .filter(|u| !u.is_empty())
        {
            if url != tpl.base_url.trim_end_matches('/') && api_key.as_deref().unwrap_or("").trim().is_empty()
                && self.config.read().await.resolve_api_key(&provider_name).is_some() {
                return Err(AgentError::Config("Enter a new key when changing the endpoint".into()));
            }
            tpl.base_url = url;
        }
        let supplied_key = api_key
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty());
        let effective_key = match &supplied_key {
            Some(k) => Some(k.clone()),
            None => self.config.read().await.resolve_api_key(&provider_name),
        };

        let models = crate::provider::fetch_provider_models(&tpl, effective_key.as_deref()).await?;
        if let Some(k) = supplied_key {
            let mut store = AuthStore::load();
            store.set(provider_name.clone(), k);
            store.save()?;
        }
        let providers_ev = {
            let mut cfg = self.config.write().await;
            if let Some(p) = cfg.providers.iter_mut().find(|p| p.name == provider_name) {
                p.base_url = tpl.base_url.clone();
            }
            cfg.set_provider_models(&provider_name, models.clone());
            if self.persists_config() {
                cfg.save()?;
            }
            AgentEvent::ProvidersList {
                providers: cfg.provider_infos(),
                active_provider: cfg.active_provider.clone(),
                active_model: cfg.active_model.clone(),
                effort: cfg.effort,
            }
        };
        let _ = self.events.send(providers_ev);
        Ok(models)
    }

    /// Remove stored credentials and cached models for a provider.
    pub async fn disconnect_provider(&self, provider_name: &str) -> Result<(), AgentError> {
        let mut store = AuthStore::load();
        store.remove(provider_name);
        store.save()?;

        let providers_ev = {
            let mut cfg = self.config.write().await;
            cfg.set_provider_models(provider_name, Vec::new());
            if cfg.active_provider == provider_name {
                cfg.active_model.clear();
                let provider = crate::provider::provider_from_config(&cfg, provider_name)?;
                *self.provider.write().await = provider;
            }
            if self.persists_config() {
                cfg.save()?;
            }
            AgentEvent::ProvidersList {
                providers: cfg.provider_infos(),
                active_provider: cfg.active_provider.clone(),
                active_model: cfg.active_model.clone(),
                effort: cfg.effort,
            }
        };
        let _ = self.events.send(providers_ev);
        Ok(())
    }

    /// Compact older conversation turns into a concise handover summary while
    /// preserving recent messages and active plan state.
    pub async fn compact_session(
        &self,
        focus: Option<&str>,
        auto: bool,
    ) -> Result<AgentEvent, AgentError> {
        if !auto && self.active_turn.lock().await.is_some() {
            return Err(AgentError::Config("Wait for the current turn before compacting.".into()));
        }
        let (source, messages_snapshot) = {
            let threads = self.conversations.lock().await;
            (threads.active, self.messages.read().await.clone())
        };
        let before_messages = messages_snapshot.len();
        let before_tokens = estimate_messages_tokens(&messages_snapshot);

        if before_messages < 4 {
            let ev = AgentEvent::ContextCompacted {
                before_messages,
                after_messages: before_messages,
                before_tokens,
                after_tokens: before_tokens,
                auto,
                summary: "Context is already compact (fewer than 4 messages).".to_string(),
            };
            let _ = self.events.send(ev.clone());
            return Ok(ev);
        }

        // Preserve recent tail starting cleanly at a User turn boundary so tool calls stay intact.
        let keep_from = find_compaction_split(&messages_snapshot);
        if keep_from == 0 {
            let ev = AgentEvent::ContextCompacted {
                before_messages,
                after_messages: before_messages,
                before_tokens,
                after_tokens: before_tokens,
                auto,
                summary: "No older turns available to compact yet.".to_string(),
            };
            let _ = self.events.send(ev.clone());
            return Ok(ev);
        }

        let older = &messages_snapshot[..keep_from];
        let tail = messages_snapshot[keep_from..].to_vec();
        let plan_snapshot = self.plan.read().await.clone();

        // Preserve file read/modification tracking across compaction (Pi-inspired).
        let (read_files, modified_files) = extract_file_ops(older);
        let file_ops_section = format_file_ops(&read_files, &modified_files);

        // Try provider-assisted summary first; fall back deterministically if offline.
        let mut summary_text = match self.summarize_with_provider(older, &plan_snapshot, focus).await {
            Ok(text) if !text.trim().is_empty() => text.trim().to_string(),
            _ => build_local_compaction_summary(older, &plan_snapshot, focus),
        };
        if !file_ops_section.is_empty()
            && !summary_text.contains("<modified-files>")
            && !summary_text.contains("<read-files>")
        {
            summary_text.push_str(&file_ops_section);
        }

        let mut compacted = Vec::with_capacity(1 + tail.len());
        compacted.push(AgentMessage::user(format!(
            "{COMPACTION_HEADER}{summary_text}"
        )));
        compacted.extend(tail);

        // A newly forked conversation may have identical messages.
        let (after_messages, after_tokens, changed) = {
            let threads = self.conversations.lock().await;
            let mut live = self.messages.write().await;
            if threads.active != source || *live != messages_snapshot {
                return Err(AgentError::Config("Conversation changed while compacting. Retry after the turn finishes.".into()));
            }
            if estimate_messages_tokens(&compacted) < before_tokens {
                *live = compacted;
                let mut cps = self.checkpoints.write().await;
                cps.retain(|cp| cp.message_index >= keep_from);
                for cp in cps.iter_mut() {
                    cp.message_index = cp.message_index - keep_from + 1;
                }
                (live.len(), estimate_messages_tokens(&live), true)
            } else {
                (before_messages, before_tokens, false)
            }
        };
        if changed {
            self.persist_sessions().await;
            let _ = self.events.send(AgentEvent::Checkpoints {
                items: self.checkpoint_infos().await,
            });
        }

        let ev = AgentEvent::ContextCompacted {
            before_messages,
            after_messages,
            before_tokens,
            after_tokens,
            auto,
            summary: summary_text,
        };
        let _ = self.events.send(ev.clone());
        Ok(ev)
    }

    async fn summarize_with_provider(
        &self,
        older: &[AgentMessage],
        plan: &[PlanStep],
        focus: Option<&str>,
    ) -> Result<String, AgentError> {
        let transcript = build_local_compaction_summary(older, plan, focus);
        let config = self.config.read().await;
        let model = config.active_model.clone();
        drop(config);

        let focus_hint = focus
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|f| format!(" Extra focus requested by user: {f}."))
            .unwrap_or_default();

        let req = CompletionRequest {
            model,
            max_output_tokens: 1024,
            system: Some(format!(
                "Summarize this coding session history into a crisp engineering handover (Goal, Completed Changes, Key Files/Commands, Pending Work). Be concise and factual.{focus_hint}"
            )),
            messages: vec![AgentMessage::user(transcript)],
            tools: Vec::new(),
            effort: ThinkingLevel::Off,
            temperature: Some(0.2),
        };

        let provider = self.provider.read().await.clone();
        let (sink, _rx) = tokio::sync::mpsc::unbounded_channel();
        let reply = tokio::time::timeout(
            std::time::Duration::from_secs(25),
            provider.stream(&req, sink),
        )
        .await
        .map_err(|_| AgentError::Provider("compaction timed out".into()))??;
        Ok(reply.content)
    }

    pub async fn conversation_list(&self, restore: bool) -> AgentEvent {
        let threads = self.conversations.lock().await;
        let messages = self.messages.read().await;
        let checkpoints = self.checkpoints.read().await.iter().map(TurnCheckpoint::to_info).collect();
        AgentEvent::Conversations {
            active: threads.active,
            titles: threads.items.iter().map(|item| item.title.clone()).collect(),
            transcript: restore.then(|| to_chat_messages(&messages)),
            plan: self.plan.read().await.clone(),
            estimated_tokens: estimate_messages_tokens(&messages),
            checkpoints,
        }
    }

    pub async fn switch_conversation(&self, target: Option<usize>) -> Result<(), AgentError> {
        self.open_chat(target.map_or(ChatTarget::New, ChatTarget::Existing)).await
    }

    /// Fork through N retained user turns (all when omitted), without replaying tools.
    pub async fn fork_conversation(&self, turns: Option<usize>) -> Result<(), AgentError> {
        self.open_chat(ChatTarget::Fork(turns)).await
    }

    /// Rewind the active conversation to before `turn_index` (1-based; 0 = latest turn),
    /// optionally restoring workspace files from pre-turn snapshots.
    pub async fn rewind_turn(
        &self,
        turn_index: usize,
        restore_files: bool,
    ) -> Result<AgentEvent, AgentError> {
        let running = self.active_turn.lock().await;
        if running.is_some() {
            return Err(AgentError::Config(
                "Finish or stop the active turn before rewinding.".into(),
            ));
        }

        let (target_turn, restored_prompt, restored_files, transcript, plan, estimated_tokens, checkpoints) = {
            let mut threads = self.conversations.lock().await;
            let current = threads.active;
            let mut messages = self.messages.write().await;
            let mut plan = self.plan.write().await;
            let mut cps = self.checkpoints.write().await;

            let pos = if turn_index == 0 {
                cps.len().checked_sub(1)
            } else {
                cps.iter().position(|cp| cp.turn_index == turn_index)
            }
            .ok_or_else(|| {
                if cps.is_empty() {
                    AgentError::Config("No turn checkpoints available to rewind.".into())
                } else {
                    AgentError::Config(format!("Unknown checkpoint turn {turn_index}."))
                }
            })?;

            let target_turn = cps[pos].turn_index;
            let cut_idx = cps[pos].message_index.min(messages.len());
            let restored_prompt = messages
                .get(cut_idx)
                .filter(|m| m.role == MessageRole::User)
                .map(|m| m.content.clone())
                .unwrap_or_else(|| cps[pos].prompt.clone());

            let mut restored_files = Vec::new();
            let mut seen = BTreeSet::new();
            if restore_files {
                for cp in cps[pos..].iter().rev() {
                    for snap in cp.snapshots.iter().rev() {
                        let abs = resolve_workspace_path(&self.workspace, &snap.rel_path)?;
                        match &snap.before {
                            FileBackup::Absent => {
                                if abs.exists() {
                                    std::fs::remove_file(&abs)?;
                                }
                            }
                            FileBackup::Text(s) => {
                                if let Some(parent) = abs.parent() {
                                    std::fs::create_dir_all(parent)?;
                                }
                                std::fs::write(&abs, s.as_bytes())?;
                            }
                            FileBackup::Bytes(b) => {
                                if let Some(parent) = abs.parent() {
                                    std::fs::create_dir_all(parent)?;
                                }
                                std::fs::write(&abs, b)?;
                            }
                        }
                        if seen.insert(snap.rel_path.clone()) {
                            restored_files.push(snap.rel_path.clone());
                        }
                    }
                }
                restored_files.sort();
            }

            messages.truncate(cut_idx);
            cps.truncate(pos);
            *plan = reconstruct_plan(&messages);
            if messages.is_empty() {
                threads.items[current].title.clear();
            }

            let transcript = to_chat_messages(&messages);
            let estimated_tokens = estimate_messages_tokens(&messages);
            let checkpoints: Vec<TurnCheckpointInfo> =
                cps.iter().map(TurnCheckpoint::to_info).collect();
            (
                target_turn,
                restored_prompt,
                restored_files,
                transcript,
                plan.clone(),
                estimated_tokens,
                checkpoints,
            )
        };
        drop(running);

        self.persist_sessions().await;
        let ev = AgentEvent::TurnRewound {
            turn_index: target_turn,
            restored_prompt,
            restored_files,
            transcript,
            plan: plan.clone(),
            estimated_tokens,
            checkpoints,
        };
        let _ = self.events.send(ev.clone());
        let _ = self.events.send(AgentEvent::PlanUpdated { steps: plan });
        let _ = self.events.send(self.conversation_list(false).await);
        Ok(ev)
    }

    async fn open_chat(&self, target: ChatTarget) -> Result<(), AgentError> {
        let running = self.active_turn.lock().await;
        if running.is_some() {
            return Err(AgentError::Config("Finish or stop the active turn before switching chats.".into()));
        }
        {
            let mut threads = self.conversations.lock().await;
            let current = threads.active;
            let mut messages = self.messages.write().await;
            let mut plan = self.plan.write().await;
            let mut checkpoints = self.checkpoints.write().await;
            let next = match target {
                ChatTarget::Existing(id) if id < threads.items.len() => id,
                ChatTarget::Existing(_) => return Err(AgentError::Config("Unknown conversation".into())),
                ChatTarget::New if messages.is_empty() => current,
                ChatTarget::New => {
                    threads.items.push(Conversation::default());
                    threads.items.len() - 1
                }
                ChatTarget::Fork(turns) => {
                    let id = threads.items.len();
                    let base_title = if threads.items[current].title.is_empty() {
                        "Sohbet".to_string()
                    } else {
                        threads.items[current].title.clone()
                    };
                    let title = format!("Dal {} · {base_title}", id + 1);
                    threads.items.push(Conversation::fork(title, &messages, &plan, &checkpoints, turns)?);
                    id
                }
            };
            if next != current {
                threads.items[current].messages = std::mem::take(&mut *messages);
                threads.items[current].plan = std::mem::take(&mut *plan);
                threads.items[current].checkpoints = std::mem::take(&mut *checkpoints);
                *messages = std::mem::take(&mut threads.items[next].messages);
                *plan = std::mem::take(&mut threads.items[next].plan);
                *checkpoints = std::mem::take(&mut threads.items[next].checkpoints);
                threads.active = next;
            }
        }
        drop(running);
        self.persist_sessions().await;
        let _ = self.events.send(self.conversation_list(true).await);
        Ok(())
    }

    /// Drop the transcript, checkpoints, and execution plan (used by "clear conversation").
    pub async fn clear_messages(&self) {
        let running = self.active_turn.lock().await;
        if running.is_some() {
            self.emit_error("Stop the running turn before clearing this chat.");
            return;
        }
        {
            let mut threads = self.conversations.lock().await;
            let current = threads.active;
            threads.items[current].title.clear();
            self.messages.write().await.clear();
            self.plan.write().await.clear();
            self.checkpoints.write().await.clear();
        }
        drop(running);
        self.persist_sessions().await;
        let _ = self.events.send(self.conversation_list(true).await);
        let _ = self.events.send(AgentEvent::PlanUpdated { steps: Vec::new() });
    }

    /// Signal cancellation of the in-flight turn, if any.
    // -----------------------------------------------------------------------
    // Sub-agents (see `subagents.rs` and `rooms.rs`)
    // -----------------------------------------------------------------------

    /// Everything in long-term memory (for `/memory` and the web panel).
    pub fn memories(&self) -> Vec<crate::memory::Memory> {
        self.memory.all()
    }

    /// Memory as a client event.
    pub fn memory_event(&self) -> AgentEvent {
        AgentEvent::Memories {
            items: self
                .memory
                .all()
                .into_iter()
                .map(|m| shared::MemoryItem {
                    id: m.id,
                    kind: serde_json::to_value(m.kind).ok().and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default(),
                    text: m.text,
                    updated: m.updated,
                })
                .collect(),
        }
    }

    /// Delete one memory (user action).
    pub fn forget_memory(&self, id: u32) -> Result<String, String> {
        self.memory.forget(id)
    }

    /// Drop the focus contract (the user stops or changes the task).
    pub async fn clear_focus(&self) {
        self.focus.lock().unwrap_or_else(|e| e.into_inner()).contract = None;
        self.plan.write().await.clear();
        let _ = self.events.send(AgentEvent::PlanUpdated { steps: Vec::new() });
    }

    /// Sub-agents, rooms and recent inter-agent messages, for clients.
    pub fn subagent_snapshot(&self) -> AgentEvent {
        self.subagents.snapshot()
    }

    /// Saved sub-agent defaults, for clients.
    pub fn subagent_settings(&self) -> AgentEvent {
        self.subagents.settings_event(None)
    }

    /// Validate (ranges and model support), save and apply new defaults.
    /// The returned event carries the settings actually stored, plus the
    /// reason if the update was rejected, so clients never show a false success.
    pub async fn update_subagent_settings(&self, settings: shared::SubagentSettings) -> AgentEvent {
        let checked = match settings.model.as_deref() {
            Some(model) => self.check_model_values(model, settings.effort, settings.context_window).await.map_err(|e| e.to_string()),
            None => Ok(()),
        };
        let error = checked.and_then(|()| self.subagents.update_settings(settings)).err();
        self.broadcast_settings(error)
    }

    fn broadcast_settings(&self, error: Option<String>) -> AgentEvent {
        let event = self.subagents.settings_event(error);
        let _ = self.events.send(event.clone());
        event
    }

    /// Restore factory defaults.
    pub fn reset_subagent_settings(&self) -> AgentEvent {
        let error = self.subagents.update_settings(shared::SubagentSettings::default()).err();
        self.broadcast_settings(error)
    }

    /// Stop a sub-agent and its descendants (user action).
    pub async fn stop_subagent(&self, id: &str) -> usize {
        self.subagents.stop(id).await
    }

    /// Change a sub-agent's limits, live if it is running (user action).
    pub fn adjust_subagent(&self, id: &str, token_budget: Option<u64>, timeout_secs: Option<u64>) -> Result<shared::SubagentInfo, AgentError> {
        self.subagents.adjust(id, token_budget, timeout_secs)
    }

    /// Resume a finished or paused sub-agent (user action).
    pub async fn rerun_subagent(&self, id: &str, task: Option<&str>, timeout_secs: Option<u64>, token_budget: Option<u64>) -> Result<(), AgentError> {
        let resume = crate::subagents::Resume { task: task.map(str::to_string), timeout_secs, token_budget, ..Default::default() };
        let info = self.subagents.prepare_rerun(id, resume)?;
        self.subagents.log("user", &info.id, "task", &info.task);
        let message = info.task.clone();
        self.launch_child(&info, message, None).await
    }

    /// Instruction from the user to an agent or a room.
    pub fn message_subagent(&self, to: &str, text: &str) -> Result<usize, AgentError> {
        self.subagents.send("user", to, text)
    }

    /// Tokens spent by this engine across all of its turns.
    pub fn tokens_used(&self) -> u64 {
        self.tokens_used.load(Ordering::Relaxed)
    }

    /// Token budget of this engine (0 = unlimited).
    pub(crate) fn token_budget(&self) -> u64 {
        self.token_budget.load(Ordering::Relaxed)
    }

    pub(crate) fn set_token_budget(&self, budget: u64) {
        self.token_budget.store(budget, Ordering::Relaxed);
        self.budget_warned.store(false, Ordering::Relaxed);
    }

    /// Set the wall-clock ceiling of a sub-agent run (the hub enforces it;
    /// the engine uses it for the wrap-up warning).
    pub(crate) fn with_deadline(self, allowance: std::time::Duration) -> Self {
        self.set_deadline(allowance, allowance);
        self
    }

    pub(crate) fn set_deadline(&self, left: std::time::Duration, allowance: std::time::Duration) {
        *self.deadline.lock().unwrap_or_else(|e| e.into_inner()) = Some((Instant::now() + left, allowance));
        self.time_warned.store(false, Ordering::Relaxed);
    }

    fn deadline(&self) -> Option<(Instant, std::time::Duration)> {
        *self.deadline.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) async fn restore_messages(&self, messages: Vec<AgentMessage>) {
        *self.messages.write().await = messages;
    }

    pub(crate) async fn snapshot_messages(&self) -> Vec<AgentMessage> {
        self.messages.read().await.clone()
    }

    /// Fresh engine for one sub-agent run, sharing provider, tools,
    /// permissions and the hub with this engine.
    async fn child_engine(&self, info: &shared::SubagentInfo) -> Result<AgentEngine, AgentError> {
        let settings = self.subagents.settings();
        let mut config = self.config.read().await.clone();
        let provider = if info.model == config.active_model {
            self.provider.read().await.clone()
        } else {
            let model = config
                .find_model(&info.model)
                .ok_or_else(|| AgentError::Tool(format!("unknown model `{}`", info.model)))?;
            let template = config
                .find_provider(&model.provider)
                .ok_or_else(|| AgentError::Tool(format!("provider `{}` is not configured", model.provider)))?;
            let provider = crate::provider::create_provider(template, config.resolve_api_key(&model.provider))?;
            config.active_provider = model.provider.clone();
            provider
        };
        config.active_model = info.model.clone();
        config.effort = info.effort;
        // The child's context window drives its own auto-compaction.
        let provider_name = config.active_provider.clone();
        if let Some(model) = config
            .models
            .iter_mut()
            .find(|m| m.id == info.model && m.provider == provider_name)
            .filter(|_| info.context_window > 0)
        {
            model.context_window = info.context_window;
        }
        let mut tools = self.tools.read().await.clone();
        if info.depth >= settings.max_depth {
            tools.unregister(crate::subagents::RUN_TOOL);
        }
        // Only the main agent talks to the user: it alone writes memory and
        // searches past chats. Sub-agents still see the always-on memory.
        tools.unregister(crate::memory::TOOL);
        tools.unregister(crate::history::TOOL);
        // Markdown tanımlı ajan: araç izin listesi ve talimatları uygulanır.
        let def = crate::agents_md::find(&self.workspace, &info.name);
        if let Some(allowed) = def.as_ref().and_then(|d| d.tools.clone()) {
            tools.retain(|name| allowed.iter().any(|a| a == name) || name == "update_plan");
        }
        let mut child = AgentEngine::new(self.workspace.clone(), config, provider, tools);
        if let Some(def) = def {
            *child.extra_instructions.lock().unwrap_or_else(|e| e.into_inner()) = def.instructions;
        }
        child.permissions = Arc::clone(&self.permissions);
        child.subagents = Arc::clone(&self.subagents);
        child.agent_id = Some(info.id.clone());
        child.depth = info.depth;
        child.token_budget = AtomicU64::new(info.token_budget);
        child.max_rounds = settings.max_rounds as usize;
        child.profile = Some(info.clone());
        child.memory = Arc::clone(&self.memory);
        Ok(child)
    }

    /// Start a prepared agent. If its engine cannot be built (for example the
    /// model's provider is unreachable or misconfigured) the agent is marked
    /// stopped and any tokens reserved for it go back to this engine.
    async fn launch_child(&self, info: &shared::SubagentInfo, first_message: String, reserved: Option<u64>) -> Result<(), AgentError> {
        match self.child_engine(info).await {
            Ok(engine) => {
                self.subagents.start(info.id.clone(), engine, first_message);
                Ok(())
            }
            Err(err) => {
                self.refund_child(reserved);
                self.subagents.stop(&info.id).await;
                Err(err)
            }
        }
    }

    /// Reject explicit values a model cannot take: unknown model, a thinking
    /// level on a model without thinking, or a context window out of range.
    async fn check_model_values(&self, model: &str, effort: Option<ThinkingLevel>, window: Option<u64>) -> Result<(), AgentError> {
        let config = self.config.read().await;
        let Some(info) = config.find_model(model) else {
            if model == config.active_model {
                return Ok(()); // The current model, without catalog metadata.
            }
            let known: Vec<&str> = config.models.iter().map(|m| m.id.as_str()).collect();
            return Err(AgentError::Tool(format!("unknown model `{model}`; available: {}", known.join(", "))));
        };
        if effort.is_some_and(|e| e != ThinkingLevel::Off) && !info.supports_thinking {
            return Err(AgentError::Tool(format!("model `{model}` does not support thinking levels; omit `effort` or use \"off\"")));
        }
        if let Some(w) = window.filter(|w| *w < crate::subagents::MIN_CONTEXT_WINDOW || *w > info.context_window) {
            return Err(AgentError::Tool(format!(
                "context_window must be between {} and {} for `{model}` (got {w})",
                crate::subagents::MIN_CONTEXT_WINDOW,
                info.context_window
            )));
        }
        Ok(())
    }

    /// Model, thinking level and context window for a new child. Precedence:
    /// explicit values (strictly checked) > saved settings > this agent's own
    /// settings. Saved and inherited values are fitted to the model quietly.
    async fn resolve_child_settings(
        &self,
        model: Option<&str>,
        effort: Option<ThinkingLevel>,
        window: Option<u64>,
    ) -> Result<(String, ThinkingLevel, u64), AgentError> {
        let saved = self.subagents.settings();
        let (model, own_effort, own_window, info) = {
            let config = self.config.read().await;
            let model = model.map(str::to_string).or(saved.model.clone()).unwrap_or_else(|| config.active_model.clone());
            let info = config.find_model(&model).cloned();
            (model, config.effort, config.active_context_window(), info)
        };
        self.check_model_values(&model, effort, window).await?;
        let thinking = info.as_ref().map_or(true, |m| m.supports_thinking);
        let effort = match effort.or(saved.effort).unwrap_or(own_effort) {
            _ if !thinking => ThinkingLevel::Off,
            level => level,
        };
        let max = info.as_ref().map_or(u64::MAX, |m| m.context_window);
        let window = window.or(saved.context_window).unwrap_or(own_window).min(max);
        Ok((model, effort, window))
    }

    /// Limits for a child started by this engine. The main agent hands out
    /// the user's numbers (or the saved defaults). A sub-agent may only give
    /// away what it still has (remaining tokens and time), and the tokens are
    /// taken off its own budget in the same atomic step, so parallel
    /// delegations cannot overcommit. [`Self::refund_child`] undoes it.
    fn allocate_for_child(&self, budget: Option<u64>, timeout: Option<u64>) -> Result<(Option<u64>, Option<u64>), AgentError> {
        if self.agent_id.is_none() {
            return Ok((budget, timeout));
        }
        use crate::subagents::{REPORT_RESERVE_SECS, REPORT_RESERVE_TOKENS};
        let saved = self.subagents.settings();
        let secs_left = self
            .deadline()
            .map(|(d, _)| d.saturating_duration_since(Instant::now()).as_secs().saturating_sub(REPORT_RESERVE_SECS))
            .unwrap_or(u64::MAX);
        let timeout = match timeout {
            Some(t) if t > secs_left => {
                return Err(AgentError::Tool(format!("timeout_secs {t} exceeds the {secs_left}s you have left")));
            }
            Some(t) => t,
            None => saved.timeout_secs.min(secs_left),
        };
        let mut total = self.token_budget.load(Ordering::Relaxed);
        loop {
            let left = total.saturating_sub(self.tokens_used()).saturating_sub(REPORT_RESERVE_TOKENS);
            let give = match budget {
                Some(b) if b > left => {
                    return Err(AgentError::Tool(format!("token_budget {b} exceeds the {left} tokens you have left to give")));
                }
                Some(b) => b,
                None => saved.token_budget.min(left),
            };
            match self.token_budget.compare_exchange(total, total - give, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return Ok((Some(give), Some(timeout))),
                Err(now) => total = now,
            }
        }
    }

    /// Give back tokens reserved by [`Self::allocate_for_child`].
    fn refund_child(&self, budget: Option<u64>) {
        if let (Some(_), Some(b)) = (&self.agent_id, budget) {
            self.token_budget.fetch_add(b, Ordering::Relaxed);
        }
    }

    /// Address of this engine in inter-agent messages.
    fn agent_address(&self) -> &str {
        self.agent_id.as_deref().unwrap_or(crate::subagents::MAIN)
    }

    async fn run_agent_tool(&self, name: &str, args: &serde_json::Value, cancel: &mut watch::Receiver<bool>) -> Result<String, AgentError> {
        let hub = &self.subagents;
        let str_arg = |key: &str| args.get(key).and_then(serde_json::Value::as_str).map(str::trim).filter(|s| !s.is_empty());
        let u64_arg = |key: &str| args.get(key).and_then(serde_json::Value::as_u64);
        let ids_arg = |key: &str| -> Vec<String> {
            args.get(key)
                .and_then(serde_json::Value::as_array)
                .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
                .unwrap_or_default()
        };
        if name == crate::subagents::CONTROL_TOOL {
            let action = str_arg("action").unwrap_or("list");
            return match action {
                "list" => Ok(hub.summary()),
                "stop" => {
                    let mut stopped = 0;
                    for id in ids_arg("agent_ids") {
                        stopped += hub.stop(&id).await;
                    }
                    Ok(format!("Stopped {stopped} agent(s). Their progress is kept; resume with agent_run agent_id."))
                }
                "send" => {
                    let to = str_arg("to").ok_or_else(|| AgentError::Tool("send requires `to`".into()))?;
                    let n = hub.send(self.agent_address(), to, str_arg("text").unwrap_or_default())?;
                    Ok(format!("Delivered to {n} recipient(s)."))
                }
                "wait" => {
                    let mut ids = ids_arg("agent_ids");
                    if ids.is_empty() {
                        ids = hub.active_children(self.agent_id.as_deref());
                    }
                    if ids.is_empty() {
                        return Ok("No active agents to wait for.".into());
                    }
                    let finished = hub.wait(self.agent_id.as_deref(), &ids, cancel).await?;
                    Ok(hub.report(&finished))
                }
                "status" => Ok(match &self.agent_id {
                    Some(id) => hub.status(id),
                    None => "You are the main agent; no time or token limit applies to you.".into(),
                }),
                "adjust" => {
                    // Only the main agent (acting for the user) may raise limits.
                    if self.agent_id.is_some() {
                        return Err(AgentError::Tool("only the main agent can change limits; ask it via agent_control send to main".into()));
                    }
                    let lines: Result<Vec<String>, AgentError> = ids_arg("agent_ids")
                        .iter()
                        .map(|id| {
                            hub.adjust(id, u64_arg("token_budget"), u64_arg("timeout_secs"))
                                .map(|i| format!("{} ({}): {} tokens, {}s", i.name, i.id, i.token_budget, i.timeout_secs))
                        })
                        .collect();
                    Ok(lines?.join("\n"))
                }
                "handoff" => {
                    let id = self.agent_id.as_deref().ok_or_else(|| AgentError::Tool("only sub-agents can hand off".into()))?;
                    let successor = hub.handoff(id, str_arg("name").unwrap_or("successor"), str_arg("text").unwrap_or_default())?;
                    let first_message = format!("{}\n{}", hub.brief(&successor), successor.task);
                    self.launch_child(&successor, first_message, None).await?;
                    Ok(format!(
                        "Handed off to `{}` ({}). Stop working now and give your final report: what you completed and that the rest continues in {}.",
                        successor.name, successor.id, successor.id
                    ))
                }
                "board" | "plan" | "claim" | "complete" | "release" | "share" => {
                    let task_id = u64_arg("task_id").and_then(|v| u32::try_from(v).ok());
                    hub.room_action(self.agent_id.as_deref(), action, str_arg("room"), task_id, &ids_arg("tasks"), str_arg("text").unwrap_or_default())
                }
                other => Err(AgentError::Tool(format!("unknown action `{other}`"))),
            };
        }

        // agent_run: create or resume, then run (in the background if asked).
        let effort = match str_arg("effort") {
            Some(level) => Some(
                serde_json::from_value::<ThinkingLevel>(serde_json::json!(level))
                    .map_err(|_| AgentError::Tool(format!("unknown effort `{level}`")))?,
            ),
            None => None,
        };
        let timeout = u64_arg("timeout_secs");
        let room = str_arg("room");
        if let (Some(room), Some(goal)) = (room, str_arg("room_goal")) {
            hub.set_goal(room, goal);
        }
        let mut task = str_arg("task").map(str::to_string);
        let context_ids = ids_arg("context_from");
        if !context_ids.is_empty() {
            let context = hub.report(&context_ids);
            task = task.map(|t| format!("{t}\n\nResults from other agents:\n{context}"));
        }
        let (info, first_message, reserved) = match str_arg("agent_id") {
            Some(id) => {
                let current = hub.get(id).ok_or_else(|| AgentError::Tool(format!("unknown sub-agent `{id}`")))?;
                let model = str_arg("model").map(str::to_string);
                let window = u64_arg("context_window");
                if model.is_some() || effort.is_some() || window.is_some() {
                    self.check_model_values(model.as_deref().unwrap_or(&current.model), effort, window).await?;
                }
                let budget = u64_arg("token_budget");
                // A sub-agent pays for reruns from its own remaining allocation too.
                let (reserved, _) = self.allocate_for_child(budget.or(Some(current.token_budget)), timeout.or(Some(current.timeout_secs)))?;
                let resume = crate::subagents::Resume { task: task.clone(), model, effort, context_window: window, token_budget: budget, timeout_secs: timeout };
                let info = hub.prepare_rerun(id, resume).inspect_err(|_| self.refund_child(reserved))?;
                let message = info.task.clone();
                (info, message, reserved)
            }
            None => {
                let task = match (task, room) {
                    (Some(task), _) => task,
                    (None, Some(_)) => crate::subagents::team_task().to_string(),
                    (None, None) => return Err(AgentError::Tool("agent_run requires `task` (or `room` with a room goal)".into())),
                };
                // Markdown tanımı varsa modeli ve effort'u (verilmediyse) oradan al.
                let def = str_arg("name").and_then(|n| crate::agents_md::find(&self.workspace, n));
                let def_model = def.as_ref().and_then(|d| d.model.clone());
                let effort = effort.or_else(|| {
                    def.as_ref().and_then(|d| d.effort.as_deref()).and_then(|e| serde_json::from_value(serde_json::json!(e)).ok())
                });
                let (model, effort, context_window) = self
                    .resolve_child_settings(str_arg("model").or(def_model.as_deref()), effort, u64_arg("context_window"))
                    .await?;
                let (token_budget, timeout) = self.allocate_for_child(u64_arg("token_budget"), timeout)?;
                let info = hub
                    .create(crate::subagents::LaunchSpec {
                        parent_id: self.agent_id.clone(),
                        depth: self.depth + 1,
                        name: str_arg("name").unwrap_or("agent").to_string(),
                        task,
                        room: room.map(str::to_string),
                        model,
                        effort,
                        context_window,
                        token_budget,
                        timeout_secs: timeout,
                    })
                    .inspect_err(|_| self.refund_child(token_budget))?;
                let message = format!("{}\n{}", hub.brief(&info), info.task);
                (info, message, token_budget)
            }
        };
        for source in &context_ids {
            hub.log(source, &info.id, "context", "results shared");
        }
        hub.log(self.agent_address(), &info.id, "task", &info.task);
        self.launch_child(&info, first_message, reserved).await?;
        if args.get("background").and_then(serde_json::Value::as_bool).unwrap_or(false) {
            return Ok(format!(
                "Started `{}` ({}) in the background. Collect its result with agent_control wait.",
                info.name, info.id
            ));
        }
        match hub.wait(self.agent_id.as_deref(), &[info.id.clone()], cancel).await {
            Ok(finished) => Ok(hub.report(&finished)),
            Err(err) => {
                hub.stop(&info.id).await;
                Err(err)
            }
        }
    }

    /// Returns `true` when a turn was running and got the cancel signal.
    pub async fn cancel_active_turn(&self) -> bool {
        let guard = self.active_turn.lock().await;
        match guard.as_ref() {
            Some(turn) => turn.cancel.send(true).is_ok(),
            None => false,
        }
    }

    /// Queue mid-turn steering guidance for the running turn (Pi-inspired).
    /// Pending unstarted tool calls in the current round are skipped and the
    /// guidance is injected directly into the next provider round.
    pub async fn steer(&self, turn_id: &str, text: String) -> Result<(), AgentError> {
        let trimmed = text.trim().to_string();
        if trimmed.is_empty() {
            return Err(AgentError::Config("Steering message cannot be empty.".into()));
        }
        let mut guard = self.active_turn.lock().await;
        if let Some(active) = guard.as_mut().filter(|t| turn_id.is_empty() || t.id == turn_id) {
            let active_id = active.id.clone();
            active.steering.push_back(trimmed.clone());
            drop(guard);
            let _ = self.events.send(AgentEvent::Steering {
                turn_id: active_id,
                text: trimmed,
                status: "queued".into(),
            });
            Ok(())
        } else {
            drop(guard);
            let _ = self.events.send(AgentEvent::Steering {
                turn_id: turn_id.to_string(),
                text: trimmed,
                status: "returned".into(),
            });
            Ok(())
        }
    }

    async fn has_pending_steering(&self, turn_id: &str) -> bool {
        let guard = self.active_turn.lock().await;
        guard
            .as_ref()
            .is_some_and(|t| t.id == turn_id && !t.steering.is_empty())
    }

    async fn take_pending_steering(&self, turn_id: &str) -> Vec<String> {
        let mut guard = self.active_turn.lock().await;
        match guard.as_mut().filter(|t| t.id == turn_id) {
            Some(turn) => turn.steering.drain(..).collect(),
            None => Vec::new(),
        }
    }

    pub async fn refresh_mcp(&self, connect: bool) -> Vec<McpServerInfo> {
        use crate::mcp::McpConfigFile;
        let mut manager = self.mcp.lock().await;
        let project_mcp = self.workspace.join(".codeagent").join("mcp.json");
        // Güvenilmeyen projenin (depoyla gelen) MCP sunucuları başlatılmaz.
        let use_project = crate::trust::is_trusted(&self.workspace) || !project_mcp.exists();
        let config = match (AppConfig::home_dir(), use_project) {
            (Ok(home), true) => McpConfigFile::merge_global_and_project(&home.join(".codeagent").join("mcp.json"), &project_mcp),
            (Ok(home), false) => McpConfigFile::load_from(&home.join(".codeagent").join("mcp.json")),
            (Err(_), true) => McpConfigFile::load_from(&project_mcp),
            (Err(_), false) => Ok(McpConfigFile { servers: Vec::new() }),
        };
        // Bağlı hesaplar elle eklenen sunuculara eklenir; aynı ad varsa kullanıcınınki kalır.
        let connectors = self.connectors.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let config = config.map(|mut file| {
            for c in connectors {
                if !file.servers.iter().any(|s| s.name == c.name) {
                    file.servers.push(c);
                }
            }
            file
        });
        manager.sync(config.unwrap_or_else(|err| {
            self.emit_error(format!("Cannot load MCP settings: {err}"));
            McpConfigFile { servers: Vec::new() }
        }));
        if connect {
            if let Err(err) = manager.connect_all().await {
                self.emit_error(format!("MCP connection failed: {err}"));
            }
        }
        let mut tools = self.tools.write().await;
        tools.clear_mcp();
        manager.register_all_tools(&mut tools);
        manager.list_info()
    }

    /// Discover global + project Markdown prompt templates (`/name [args]`).
    pub fn prompt_templates(&self) -> Vec<shared::PromptTemplateInfo> {
        let home = AppConfig::home_dir().unwrap_or_else(|_| self.workspace.clone());
        let global_dir = home.join(".codeagent").join("prompts");
        let project_dir = self.workspace.join(".codeagent").join("prompts");
        crate::skills::discover_prompt_templates(&global_dir, Some(&project_dir))
            .into_iter()
            .map(|t| t.info)
            .collect()
    }

    /// Expand a `/<template-name> [args...]` slash invocation if a matching
    /// Markdown prompt template exists in global or project prompts directories.
    pub fn expand_prompt_template(&self, input: &str) -> Option<(String, String)> {
        let home = AppConfig::home_dir().unwrap_or_else(|_| self.workspace.clone());
        let global_dir = home.join(".codeagent").join("prompts");
        let project_dir = self.workspace.join(".codeagent").join("prompts");
        crate::skills::try_expand_slash_template(&global_dir, Some(&project_dir), input)
            .or_else(|| crate::prompt::builtin_template(input))
    }

    /// Execute an inline user shell command (`!cmd` injects output into agent
    /// context; `!!cmd` runs cleanly without adding to LLM context).
    pub async fn run_inline_bash(
        &self,
        command: &str,
        include_in_context: bool,
    ) -> Result<AgentEvent, AgentError> {
        let trimmed = command.trim();
        if trimmed.is_empty() {
            return Err(AgentError::Config("Inline command cannot be empty.".into()));
        }
        if crate::permissions::is_catastrophic(trimmed) {
            return Err(AgentError::Tool("Blocked catastrophic command.".into()));
        }
        if include_in_context && self.active_turn.lock().await.is_some() {
            return Err(AgentError::Config(
                "Finish or stop the active turn before injecting !cmd output into context.".into(),
            ));
        }

        let (_cancel_tx, cancel_rx) = watch::channel(false);
        let ctx = ToolContext {
            workspace: self.workspace.clone(),
            turn_id: "inline".to_string(),
            call_id: format!("inline-{}", self.turn_counter.fetch_add(1, Ordering::Relaxed) + 1),
            events: self.events.clone(),
            cancel: cancel_rx,
        };
        use crate::tools::Tool as _;
        let outcome = crate::tools::shell::RunShell
            .execute(serde_json::json!({ "command": trimmed, "timeout_secs": 60 }), ctx)
            .await?;
        let exit_code = outcome
            .summary
            .strip_prefix("exit ")
            .and_then(|s| s.split_whitespace().next())
            .and_then(|s| s.parse::<i32>().ok())
            .or(if outcome.ok { Some(0) } else { None });

        if include_in_context {
            let status_tag = exit_code
                .map(|c| format!("exit {c}"))
                .unwrap_or_else(|| outcome.summary.clone());
            let injected = format!(
                "[inline shell] $ {trimmed} ({status_tag})\n```\n{}\n```",
                outcome.output.trim_end()
            );
            let mut msgs = self.messages.write().await;
            msgs.push(AgentMessage::user(injected));
            drop(msgs);
            self.persist_sessions().await;
        }

        let ev = AgentEvent::InlineBashResult {
            command: trimmed.to_string(),
            ok: outcome.ok,
            exit_code,
            output: outcome.output,
            included_in_context: include_in_context,
        };
        let _ = self.events.send(ev.clone());
        Ok(ev)
    }

    /// Compute and broadcast a detailed breakdown of the active context window.
    pub async fn inspect_context(&self) -> AgentEvent {
        let recent_chats = self.recent_chats_text().await;
        let config = self.config.read().await;
        let messages = self.messages.read().await;
        let tools = self.tools.read().await;
        let context_window = config.active_context_window();
        let threshold_tokens = (context_window.max(8_192) * 80) / 100;

        let system_tokens = (self.system_prompt(&config, &tools, &recent_chats).len() / 4) as u64;

        let specs = tools.specs();
        let tools_chars: usize = specs
            .iter()
            .map(|s| s.name.len() + s.description.len() + s.parameters.to_string().len() + 24)
            .sum();
        let tools_tokens = (tools_chars / 4) as u64;

        let mut user_tokens = 0u64;
        let mut assistant_tokens = 0u64;
        let mut tool_result_tokens = 0u64;
        for m in messages.iter() {
            let mut chars = m.content.len() + 16;
            for tc in &m.tool_calls {
                chars += tc.name.len() + tc.arguments.len() + 16;
            }
            let tok = (chars / 4) as u64;
            match m.role {
                MessageRole::User => user_tokens += tok,
                MessageRole::Assistant => assistant_tokens += tok,
                MessageRole::Tool => tool_result_tokens += tok,
                MessageRole::System => {}
            }
        }
        let total_tokens = system_tokens + tools_tokens + user_tokens + assistant_tokens + tool_result_tokens;
        let ev = AgentEvent::ContextBreakdown {
            context_window,
            total_tokens,
            system_tokens,
            tools_tokens,
            user_tokens,
            assistant_tokens,
            tool_result_tokens,
            message_count: messages.len(),
            auto_compact: config.auto_compact,
            threshold_tokens,
        };
        let _ = self.events.send(ev.clone());
        ev
    }

    /// Export the active conversation to clean Markdown (optionally writing to a
    /// workspace-relative file path when `save_rel_path` is provided).
    pub async fn export_session(
        &self,
        save_rel_path: Option<&str>,
    ) -> Result<AgentEvent, AgentError> {
        let config = self.config.read().await;
        let threads = self.conversations.lock().await;
        let title = threads
            .items
            .get(threads.active)
            .map(|c| c.title.clone())
            .filter(|t| !t.trim().is_empty())
            .unwrap_or_else(|| "CodeAgent Session".to_string());
        drop(threads);
        let messages = self.messages.read().await.clone();
        let plan = self.plan.read().await.clone();
        let estimated = estimate_messages_tokens(&messages);

        let mut md = String::new();
        md.push_str(&format!("# {title}\n\n"));
        md.push_str(&format!("- **Workspace**: `{}`\n", self.workspace.display()));
        md.push_str(&format!(
            "- **Model**: `{}` ({}, effort: `{:?}`)\n",
            config.active_model, config.active_provider, config.effort
        ));
        md.push_str(&format!(
            "- **Messages**: {} · **Estimated Context**: ~{} tokens\n\n",
            messages.len(),
            estimated
        ));
        drop(config);

        if !plan.is_empty() {
            md.push_str("## Execution Plan\n\n");
            for step in &plan {
                let mark = match step.status {
                    shared::PlanStepStatus::Done => "x",
                    shared::PlanStepStatus::InProgress => "-",
                    shared::PlanStepStatus::Blocked => "!",
                    shared::PlanStepStatus::Pending => " ",
                };
                md.push_str(&format!("- [{mark}] {}\n", step.title));
            }
            md.push('\n');
        }

        md.push_str("## Transcript\n\n");
        let chat = to_chat_messages(&messages);
        for m in &chat {
            if m.role == MessageRole::Assistant && m.content.trim().is_empty() {
                continue;
            }
            match m.role {
                MessageRole::User if m.is_steering => {
                    md.push_str(&format!("> **Steering**: {}\n\n", m.content.trim()));
                }
                MessageRole::User => {
                    md.push_str(&format!("### User\n\n{}\n\n", crate::memory::visible(&m.content).trim()));
                }
                MessageRole::Assistant => {
                    md.push_str(&format!("### Assistant\n\n{}\n\n", m.content.trim()));
                }
                MessageRole::Tool => {
                    let label = m.tool_name.as_deref().unwrap_or("tool");
                    let snippet: String = m.content.chars().take(1500).collect();
                    let fence = code_fence(&snippet);
                    md.push_str(&format!(
                        "<details><summary>Tool: <code>{label}</code></summary>\n\n{fence}\n{}\n{fence}\n\n</details>\n\n",
                        snippet.trim_end()
                    ));
                }
                MessageRole::System => {}
            }
        }

        let saved_path = if let Some(rel) = save_rel_path.map(str::trim).filter(|s| !s.is_empty()) {
            let abs = resolve_workspace_path(&self.workspace, rel)?;
            if let Some(parent) = abs.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let is_html = rel.to_ascii_lowercase().ends_with(".html") || rel.to_ascii_lowercase().ends_with(".htm");
            let body = if is_html { export_html(&title, &chat) } else { md.clone() };
            std::fs::write(&abs, body.as_bytes())?;
            Some(rel.to_string())
        } else {
            None
        };

        let ev = AgentEvent::SessionExported {
            title,
            markdown: md,
            saved_path,
        };
        let _ = self.events.send(ev.clone());
        Ok(ev)
    }

    /// Run one user prompt through the provider/tool loop.
    pub async fn run_turn(
        &self,
        session_id: &str,
        user_text: &str,
    ) -> Result<String, AgentError> {
        if crate::account::expired() {
            return Err(AgentError::Config("Aumory session expired".into()));
        }
        let turn_id = format!("turn-{}", self.turn_counter.fetch_add(1, Ordering::SeqCst) + 1);

        let (cancel_tx, cancel_rx) = watch::channel(false);
        {
            let mut active = self.active_turn.lock().await;
            if active.is_some() {
                let message = "A turn is already running. Cancel it before sending another prompt.";
                self.emit_error(message);
                return Err(AgentError::Config(message.into()));
            }
            *active = Some(ActiveTurn {
                id: turn_id.clone(),
                cancel: cancel_tx,
                steering: VecDeque::new(),
            });
        }
        let result = self
            .run_turn_inner(session_id, &turn_id, user_text, cancel_rx)
            .await;
        let leftover_steers: Vec<String> = {
            let mut active = self.active_turn.lock().await;
            active
                .take()
                .map(|t| t.steering.into_iter().collect())
                .unwrap_or_default()
        };
        for text in leftover_steers {
            let _ = self.events.send(AgentEvent::Steering {
                turn_id: turn_id.clone(),
                text,
                status: "returned".into(),
            });
        }
        self.refresh_chat_summary().await;
        self.persist_sessions().await;
        let _ = self.events.send(AgentEvent::Checkpoints {
            items: self.checkpoint_infos().await,
        });
        if let Err(ref e) = result {
            let _ = self.events.send(AgentEvent::StatusUpdate {
                turn_id: turn_id.clone(),
                phase: "stopped".into(),
                detail: if matches!(e, AgentError::Cancelled) { "Cancelled" } else { "Failed" }.into(),
            });
            if !matches!(e, AgentError::MaxRounds | AgentError::Cancelled) {
                let _ = self.events.send(AgentEvent::ErrorEvent {
                    message: e.to_string(),
                });
            }
        }
        result
    }

    async fn run_turn_inner(
        &self,
        session_id: &str,
        turn_id: &str,
        user_text: &str,
        mut cancel_rx: watch::Receiver<bool>,
    ) -> Result<String, AgentError> {
        {
            let mut messages = self.messages.write().await;
            let message_index = messages.len();
            let turn_index = count_user_turns(&messages) + 1;
            // `@path` mentions attach file contents and relevant long-term
            // memory is recalled, both for the model only (display strips them).
            let mut content = crate::mentions::expand(&self.workspace, user_text);
            let hooks = crate::hooks::Hooks::load(&self.workspace);
            if !hooks.is_empty() {
                let hook = hooks.run(&self.workspace, "UserPromptSubmit", None, serde_json::json!({ "prompt": user_text })).await;
                self.report_hook_warnings(&hook);
                if let Some(reason) = hook.blocked {
                    return Err(AgentError::Config(format!("prompt blocked by hook: {reason}")));
                }
                for ctx in hook.context {
                    content.push_str(&format!("\n\n<hook_context>\n{ctx}\n</hook_context>"));
                }
            }
            if self.agent_id.is_none() {
                if let Some(recalled) = self.memory.recall(user_text) {
                    content.push_str(&recalled);
                }
            }
            // `[Image: yol]` işaretleri (yapıştırılan ekran görüntüsü, -i, @resim) eke dönüşür.
            let (images, problems) = crate::tools::media::attachments_from_text(&self.workspace, user_text);
            for problem in problems {
                content.push_str(&format!("\n[image could not be attached: {problem}]"));
            }
            messages.push(AgentMessage::user_with_images(content, images));
            self.focus.lock().unwrap_or_else(|e| e.into_inner()).new_turn();
            let prompt_preview: String = user_text
                .lines()
                .next()
                .unwrap_or_default()
                .chars()
                .take(120)
                .collect();
            self.checkpoints.write().await.push(TurnCheckpoint {
                turn_index,
                message_index,
                prompt: prompt_preview,
                snapshots: Vec::new(),
            });
        }
        let _ = self.events.send(AgentEvent::TurnStarted {
            session_id: session_id.to_string(),
            turn_id: turn_id.to_string(),
        });

        let new_title = {
            let mut threads = self.conversations.lock().await;
            let current = threads.active;
            let title = &mut threads.items[current].title;
            let empty = title.is_empty();
            if empty { *title = user_text.lines().next().unwrap_or_default().chars().take(80).collect(); }
            empty
        };
        if new_title { let _ = self.events.send(self.conversation_list(false).await); }
        let started = Instant::now();
        // Sub-agents reuse the main agent's MCP connections.
        if self.agent_id.is_none() {
            tokio::select! {
                _ = self.refresh_mcp(true) => {},
                _ = wait_for_cancel(&mut cancel_rx) => return Err(AgentError::Cancelled),
            }
        }
        let mut used_tools = false;
        let mut stop_hook_rounds = 0u8;
        let mut plan_reminded = false;
        for _round in 0..self.max_rounds {
            if *cancel_rx.borrow() {
                return Err(AgentError::Cancelled);
            }

            // Automatic context compaction when approaching ~80% of context window.
            let should_auto_compact = {
                let cfg = self.config.read().await;
                let msgs = self.messages.read().await;
                let threshold = (cfg.active_context_window().max(8_192) * 80) / 100;
                let prompt = estimate_messages_tokens(&msgs) + self.prompt_overhead.load(Ordering::Relaxed);
                cfg.auto_compact && msgs.len() >= 6 && prompt >= threshold
            };
            if should_auto_compact {
                let _ = self.compact_session(None, true).await;
            }

            self.deliver_inbox_and_check_budget(turn_id).await?;
            let (reply, first_token_at) = self
                .run_round(turn_id, &mut cancel_rx)
                .await?;
            if reply.usage.input_tokens > 0 {
                let sent = estimate_messages_tokens(&self.messages.read().await);
                self.prompt_overhead.store(reply.usage.input_tokens.saturating_sub(sent), Ordering::Relaxed);
            }
            let spent = reply.usage.input_tokens + reply.usage.output_tokens;
            let spent = if spent > 0 { spent } else { ((reply.content.len() + reply.thinking.len()) / 4) as u64 };
            self.tokens_used.fetch_add(spent, Ordering::Relaxed);
            self.messages.write().await.push(AgentMessage::assistant(
                reply.content.clone(),
                reply.tool_calls.clone(),
            ));

            if reply.tool_calls.is_empty() {
                // If user sent mid-turn steering while the model was streaming text,
                // apply it immediately and continue into another round.
                let steers = self.take_pending_steering(turn_id).await;
                if !steers.is_empty() {
                    for text in steers {
                        self.messages.write().await.push(AgentMessage::steering(&text));
                        let _ = self.events.send(AgentEvent::Steering {
                            turn_id: turn_id.to_string(),
                            text,
                            status: "applied".into(),
                        });
                    }
                    continue;
                }

                // Hook: tur bitmeden "devam et" diyebilir (sonsuz döngüye karşı en fazla 3 kez).
                if stop_hook_rounds < 3 {
                    let hooks = crate::hooks::Hooks::load(&self.workspace);
                    if !hooks.is_empty() {
                        let event = if self.agent_id.is_some() { "SubagentStop" } else { "Stop" };
                        let payload = serde_json::json!({ "last_assistant_message": reply.content, "stop_hook_active": stop_hook_rounds > 0 });
                        let hook = hooks.run(&self.workspace, event, None, payload).await;
                        self.report_hook_warnings(&hook);
                        if let Some(reason) = hook.blocked {
                            stop_hook_rounds += 1;
                            self.messages.write().await.push(AgentMessage::steering(format!("[Stop hook] {reason}")));
                            continue;
                        }
                    }
                }

                // Focus mode: the task contract decides when the turn may end.
                let focus_mode = self.config.read().await.agent_mode == AgentMode::Focus;
                if focus_mode {
                    let reminder = self.focus.lock().unwrap_or_else(|e| e.into_inner()).completion_gate();
                    if let Some(reminder) = reminder {
                        self.messages.write().await.push(AgentMessage::steering(reminder));
                        let _ = self.events.send(AgentEvent::StatusUpdate {
                            turn_id: turn_id.to_string(),
                            phase: "plan_check".into(),
                            detail: "focus criteria open — continuing".into(),
                        });
                        continue;
                    }
                }
                // Like Pi's plan executor: a working turn may not end silently
                // while approved steps are still open. Remind the model once.
                if !focus_mode && used_tools && !plan_reminded {
                    if let Some(reminder) = self.open_plan_reminder().await {
                        plan_reminded = true;
                        self.messages.write().await.push(AgentMessage::steering(reminder));
                        let _ = self.events.send(AgentEvent::StatusUpdate {
                            turn_id: turn_id.to_string(),
                            phase: "plan_check".into(),
                            detail: "open plan steps — continuing".into(),
                        });
                        continue;
                    }
                }

                let gen_elapsed = first_token_at
                    .unwrap_or(started)
                    .elapsed()
                    .as_secs_f64()
                    .max(0.05);
                let est_out = (((reply.thinking.len() + reply.content.len()) / 4) as u64).max(1);
                let effective_out = if reply.usage.output_tokens > 0 {
                    reply.usage.output_tokens
                } else {
                    est_out
                };
                let tokens_per_sec = effective_out as f64 / gen_elapsed;
                {
                    let mut stats = self.stats.write().await;
                    stats.prompt_tokens = stats.prompt_tokens.saturating_add(reply.usage.input_tokens);
                    stats.completion_tokens =
                        stats.completion_tokens.saturating_add(effective_out);
                    stats.tokens_per_sec = tokens_per_sec;
                    stats.turns += 1;
                }
                let _ = self.events.send(AgentEvent::TurnFinished {
                    turn_id: turn_id.to_string(),
                    prompt_tokens: reply.usage.input_tokens,
                    completion_tokens: effective_out,
                    tokens_per_sec,
                });
                self.notify_turn_complete(turn_id, &reply.content).await;
                return Ok(reply.content);
            }

            if reply.truncated && !reply.tool_calls.is_empty() {
                for call in &reply.tool_calls {
                    let _ = self.events.send(AgentEvent::ToolStarted {
                        turn_id: turn_id.to_string(),
                        call_id: call.id.clone(),
                        name: call.name.clone(),
                        args_preview: preview_tool_args(&call.arguments),
                    });
                    let outcome = ToolOutcome {
                        ok: false,
                        summary: "truncated tool call (max_tokens)".to_string(),
                        output: "Tool call arguments were truncated because the model hit max_tokens. Re-issue the tool call with smaller or split edits.".to_string(),
                        diff: None,
                    };
                    self.broadcast_tool_finished(turn_id, call, &outcome).await;
                    self.messages
                        .write()
                        .await
                        .push(AgentMessage::tool_result(&call.id, &outcome.output));
                }
                continue;
            }

            used_tools = true;
            let mut idx = 0usize;
            while idx < reply.tool_calls.len() {
                if *cancel_rx.borrow() {
                    return Err(AgentError::Cancelled);
                }
                if self.has_pending_steering(turn_id).await {
                    for call in &reply.tool_calls[idx..] {
                        let _ = self.events.send(AgentEvent::ToolStarted {
                            turn_id: turn_id.to_string(),
                            call_id: call.id.clone(),
                            name: call.name.clone(),
                            args_preview: preview_tool_args(&call.arguments),
                        });
                        let outcome = ToolOutcome {
                            ok: false,
                            summary: "skipped (user steering)".to_string(),
                            output: "Skipped due to user steering.".to_string(),
                            diff: None,
                        };
                        self.broadcast_tool_finished(turn_id, call, &outcome).await;
                        self.messages
                            .write()
                            .await
                            .push(AgentMessage::tool_result(&call.id, &outcome.output));
                    }
                    break;
                }

                // Batch contiguous read-only tool calls concurrently while preserving result order.
                let batch_len = {
                    let tools = self.tools.read().await;
                    let mut count = 0usize;
                    for call in &reply.tool_calls[idx..] {
                        if tools.get(&call.name).is_some_and(|t| !t.is_mutating()) {
                            count += 1;
                        } else {
                            break;
                        }
                    }
                    count
                };

                if batch_len >= 2 {
                    let slice = &reply.tool_calls[idx..idx + batch_len];
                    let futs = slice.iter().map(|call| {
                        let mut local_cancel = cancel_rx.clone();
                        async move { self.execute_tool_call(turn_id, call, &mut local_cancel).await }
                    });
                    let results = futures_util::future::join_all(futs).await;
                    for (call, res) in slice.iter().zip(results) {
                        let outcome = res?;
                        let msg = self.tool_message(call, &outcome);
                        self.messages.write().await.push(msg);
                    }
                    idx += batch_len;
                } else {
                    let call = &reply.tool_calls[idx];
                    let outcome = self.execute_tool_call(turn_id, call, &mut cancel_rx).await?;
                    let msg = self.tool_message(call, &outcome);
                    self.messages.write().await.push(msg);
                    idx += 1;
                }
            }

            let steers = self.take_pending_steering(turn_id).await;
            for text in steers {
                self.messages.write().await.push(AgentMessage::steering(&text));
                let _ = self.events.send(AgentEvent::Steering {
                    turn_id: turn_id.to_string(),
                    text,
                    status: "applied".into(),
                });
            }
        }

        let message = format!("max tool rounds exceeded ({})", self.max_rounds);
        let _ = self.events.send(AgentEvent::ErrorEvent {
            message: message.clone(),
        });
        Err(AgentError::MaxRounds)
    }

    /// Full system prompt for the current workspace, model, mode, skills and MCP tools.
    /// Other chats of the main agent, for the system prompt. Only dates are
    /// shown, so the text stays the same between rounds.
    async fn recent_chats_text(&self) -> String {
        if self.agent_id.is_some() {
            return String::new();
        }
        let threads = self.conversations.lock().await;
        let chats: Vec<crate::history::ChatRef<'_>> = threads
            .items
            .iter()
            .enumerate()
            .filter(|(i, c)| *i != threads.active && !c.messages.is_empty())
            .map(|(i, c)| crate::history::ChatRef { number: i + 1, title: &c.title, created: c.created, updated: c.updated, summary: &c.summary, messages: &c.messages })
            .collect();
        crate::history::recent_list(&chats)
    }

    fn system_prompt(&self, config: &AppConfig, tools: &ToolRegistry, recent_chats: &str) -> String {
        let specs = tools.specs();
        let mcp_servers = crate::prompt::mcp_servers(specs.iter().map(|s| s.name.as_str()));
        let extra = self.extra_instructions.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let base = crate::prompt::build(&crate::prompt::PromptContext {
            workspace: &self.workspace,
            model: &config.active_model,
            mode: config.agent_mode,
            skills: &self.enabled_skills_summary(),
            mcp_servers: &mcp_servers,
            subagent: self.profile.as_ref(),
            can_delegate: self.depth < self.subagents.settings().max_depth,
            memory: &self.memory.always_on(),
            recent_chats,
            focus: self.focus.lock().unwrap_or_else(|e| e.into_inner()).kind(),
        });
        let agents = if self.agent_id.is_none() { crate::agents_md::prompt_section(&self.workspace) } else { String::new() };
        let base = if agents.is_empty() { base } else { format!("{base}\n\n{agents}") };
        if extra.trim().is_empty() {
            base
        } else {
            format!("{base}\n\n<additional_instructions>\n{}\n</additional_instructions>", extra.trim())
        }
    }

    fn enabled_skills_summary(&self) -> String {
        let home = AppConfig::home_dir().unwrap_or_else(|_| self.workspace.clone());
        crate::skills::SkillManager::discover(
            &home.join(".codeagent").join("skills"),
            Some(&self.workspace.join(".codeagent").join("skills")),
        )
        .map(|m| m.system_prompt_summary())
        .unwrap_or_default()
    }

    /// One provider round: stream chunks, fan them out as events, return the
    /// assembled reply plus first-token timestamp for accurate tok/s telemetry.
    async fn run_round(
        &self,
        turn_id: &str,
        cancel_rx: &mut watch::Receiver<bool>,
    ) -> Result<(crate::types::AssistantReply, Option<Instant>), AgentError> {
        let recent_chats = self.recent_chats_text().await;
        let config = self.config.read().await;
        let messages = self.messages.read().await;
        let tools = self.tools.read().await;
        let provider = self.provider.read().await.clone();

        let max_output_tokens = config
            .find_model(&config.active_model)
            .map(|m| u32::try_from(m.max_output_tokens).unwrap_or(u32::MAX))
            .unwrap_or(4096);
        let hidden = crate::tools::hidden_edit_tools(&config.active_model, &config.tools.edit_tool);
        let vision = crate::tools::media::model_supports_vision(&config.active_model);
        let plan_mode = config.agent_mode == AgentMode::Plan;
        let specs: Vec<_> = tools
            .specs()
            .into_iter()
            .filter(|s| !hidden.contains(&s.name.as_str()))
            .filter(|s| vision || s.name != "view_image")
            .filter(|s| config.tools.web_search != "off" || s.name != "web_search")
            .filter(|s| !plan_mode || tools.get(&s.name).is_some_and(|t| !t.is_mutating()))
            .collect();
        let system = self.system_prompt(&config, &tools, &recent_chats);
        let mut sanitized_messages = sanitize_messages_for_provider(&messages, provider.kind());
        if !vision {
            // Görsel göremeyen modele görsel yerine kısa bir not gider.
            for m in sanitized_messages.iter_mut().filter(|m| !m.images.is_empty()) {
                let names: Vec<String> = m.images.drain(..).map(|i| i.name).collect();
                m.content.push_str(&format!("\n[{} image(s) omitted: the current model cannot see images: {}]", names.len(), names.join(", ")));
            }
        }
        let req = CompletionRequest {
            model: config.active_model.clone(),
            max_output_tokens,
            system: Some(system),
            messages: sanitized_messages,
            tools: specs,
            effort: config.effort,
            temperature: None,
        };
        drop(config);
        drop(messages);
        drop(tools);

        let mut attempt = 0usize;
        loop {
            if *cancel_rx.borrow() {
                return Err(AgentError::Cancelled);
            }
            let (sink, mut forward) = tokio::sync::mpsc::unbounded_channel();
            let events = self.events.clone();
            let turn_id_owned = turn_id.to_string();
            let forward_task = tokio::spawn(async move {
                let mut first_token_at: Option<Instant> = None;
                let mut drafts = std::collections::HashMap::<usize, (String, String, usize)>::new();
                let mut last_status_emit = Instant::now();
                while let Some(chunk) = forward.recv().await {
                    match chunk {
                        StreamChunk::ThinkingDelta(text) => {
                            if first_token_at.is_none() {
                                first_token_at = Some(Instant::now());
                            }
                            let _ = events.send(AgentEvent::ThinkingDelta {
                                turn_id: turn_id_owned.clone(),
                                text,
                            });
                        }
                        StreamChunk::TextDelta(text) => {
                            if first_token_at.is_none() {
                                first_token_at = Some(Instant::now());
                            }
                            let _ = events.send(AgentEvent::ContentDelta {
                                turn_id: turn_id_owned.clone(),
                                text,
                            });
                        }
                        StreamChunk::ToolCallDelta(delta) => {
                            if first_token_at.is_none() {
                                first_token_at = Some(Instant::now());
                            }
                            let (name, args, size) = drafts.entry(delta.index).or_default();
                            let first = name.is_empty();
                            if let Some(n) = delta.name.filter(|s| !s.is_empty()) { *name = n; }
                            if let Some(a) = delta.arguments {
                                *size += a.len();
                                if *size <= 256 * 1024 && crate::tools::is_edit_tool(name) {
                                    args.push_str(&a);
                                }
                            }
                            if first || last_status_emit.elapsed().as_millis() >= 150 {
                                last_status_emit = Instant::now();
                                let draft = file_draft(name, args);
                                let phase = if draft.is_some() { "file_draft" } else { "preparing_tool" };
                                let detail = draft.unwrap_or_else(|| format!("{name} ({size} B)"));
                                let _ = events.send(AgentEvent::StatusUpdate {
                                    turn_id: turn_id_owned.clone(),
                                    phase: phase.into(),
                                    detail,
                                });
                            }
                        }
                        _ => {}
                    }
                }
                first_token_at
            });

            let result = tokio::select! {
                result = provider.stream(&req, sink) => result,
                _ = wait_for_cancel(cancel_rx) => Err(AgentError::Cancelled),
            };
            let first_token_at = forward_task.await.ok().flatten();
            match result {
                Ok(reply) => return Ok((reply, first_token_at)),
                Err(AgentError::Cancelled) => return Err(AgentError::Cancelled),
                Err(err) => {
                    if first_token_at.is_none() {
                        if let Some(hint) = classify_retryable_error(&err, attempt) {
                            let _ = self.events.send(AgentEvent::StatusUpdate {
                                turn_id: turn_id.to_string(),
                                phase: "retrying".into(),
                                detail: format!(
                                    "{} — retry {}/{} ({:.1}s)",
                                    hint.reason,
                                    attempt + 1,
                                    hint.max,
                                    hint.delay_ms as f64 / 1000.0
                                ),
                            });
                            tokio::select! {
                                _ = tokio::time::sleep(std::time::Duration::from_millis(hint.delay_ms)) => {}
                                _ = wait_for_cancel(cancel_rx) => return Err(AgentError::Cancelled),
                            }
                            attempt += 1;
                            continue;
                        }
                    }
                    return Err(err);
                }
            }
        }
    }

    /// Kullanıcının `tools.notify` komutunu (ör. masaüstü bildirimi) olay
    /// JSON'u son argüman olacak şekilde arka planda çalıştırır.
    async fn notify_turn_complete(&self, turn_id: &str, answer: &str) {
        if self.agent_id.is_some() {
            return;
        }
        let argv = self.config.read().await.tools.notify.clone();
        let Some((program, rest)) = argv.split_first() else { return };
        let payload = serde_json::json!({
            "type": "agent-turn-complete",
            "turn-id": turn_id,
            "cwd": self.workspace.display().to_string(),
            "last-assistant-message": answer.chars().take(1000).collect::<String>(),
        });
        let mut cmd = tokio::process::Command::new(program);
        cmd.args(rest).arg(payload.to_string()).stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null());
        if let Ok(mut child) = cmd.spawn() {
            tokio::spawn(async move {
                let _ = tokio::time::timeout(std::time::Duration::from_secs(30), child.wait()).await;
            });
        }
    }

    fn report_hook_warnings(&self, outcome: &crate::hooks::HookOutcome) {
        for warning in &outcome.warnings {
            self.emit_error(warning.clone());
        }
    }

    /// Araç sonucunun modele gidecek mesajı; view_image görselini ekler.
    fn tool_message(&self, call: &ToolCall, outcome: &ToolOutcome) -> AgentMessage {
        let mut msg = AgentMessage::tool_result(&call.id, &outcome.output);
        if outcome.ok {
            msg.images = crate::tools::media::result_images(&self.workspace, call);
        }
        msg
    }

    /// Permission-check and execute one tool call, broadcasting events.
    async fn execute_tool_call(
        &self,
        turn_id: &str,
        call: &ToolCall,
        cancel_rx: &mut watch::Receiver<bool>,
    ) -> Result<ToolOutcome, AgentError> {
        let args_preview = preview_tool_args(&call.arguments);
        let _ = self.events.send(AgentEvent::ToolStarted {
            turn_id: turn_id.to_string(),
            call_id: call.id.clone(),
            name: call.name.clone(),
            args_preview,
        });

        let tool = match self.tools.read().await.get(&call.name) {
            Some(tool) => tool,
            None => {
                let outcome = ToolOutcome {
                    ok: false,
                    summary: "unknown tool".to_string(),
                    output: format!("unknown tool: {}", call.name),
                    diff: None,
                };
                self.broadcast_tool_finished(turn_id, call, &outcome).await;
                return Ok(outcome);
            }
        };

        let is_plan_mode = self.config.read().await.agent_mode == AgentMode::Plan;
        if is_plan_mode && tool.is_mutating() {
            let outcome = ToolOutcome {
                ok: false,
                summary: "blocked in plan mode (read-only)".to_string(),
                output: "Plan mode is active. Switch to Build mode (/build or /plan) to edit files or execute shell commands.".to_string(),
                diff: None,
            };
            self.broadcast_tool_finished(turn_id, call, &outcome).await;
            return Ok(outcome);
        }
        let focus_mode = self.config.read().await.agent_mode == AgentMode::Focus;
        if focus_mode {
            let rejected = self.focus.lock().unwrap_or_else(|e| e.into_inner()).before_tool(&call.name, &call.arguments, tool.is_mutating());
            if let Some(reason) = rejected {
                let outcome = ToolOutcome { ok: false, summary: "focus guard".into(), output: reason, diff: None };
                self.broadcast_tool_finished(turn_id, call, &outcome).await;
                return Ok(outcome);
            }
        }

        // Hook: araç çalışmadan önce engelleyebilir veya izin sorusunu atlatabilir.
        let hooks = crate::hooks::Hooks::load(&self.workspace);
        let tool_input: serde_json::Value = serde_json::from_str(&call.arguments).unwrap_or_default();
        let pre = if hooks.is_empty() {
            crate::hooks::HookOutcome::default()
        } else {
            let payload = serde_json::json!({ "tool_name": call.name, "tool_input": tool_input });
            hooks.run(&self.workspace, "PreToolUse", Some(&call.name), payload).await
        };
        self.report_hook_warnings(&pre);
        if let Some(reason) = &pre.blocked {
            let outcome = ToolOutcome { ok: false, summary: "blocked by hook".into(), output: format!("Blocked by a PreToolUse hook: {reason}"), diff: None };
            self.broadcast_tool_finished(turn_id, call, &outcome).await;
            return Ok(outcome);
        }

        let is_file_edit = crate::tools::is_edit_tool(&call.name);
        let preview_diff = if is_file_edit && self.permissions.mode() == PermissionMode::Ask {
            self.preview_file_edit_diff(&call.name, &call.arguments)
        } else {
            None
        };
        let summary = format!("{} {}", call.name, call.arguments.chars().take(80).collect::<String>());
        let permission_res = if pre.allowed && !crate::permissions::is_catastrophic(&call.arguments) {
            Ok(true)
        } else { tokio::select! {
            res = self.permissions.check_or_request(
                &call.name,
                tool.is_mutating(),
                is_file_edit,
                &summary,
                &call.arguments,
                preview_diff,
                &self.events,
            ) => res,
            _ = wait_for_cancel(cancel_rx) => {
                self.permissions.cancel_all_pending("cancelled");
                return Err(AgentError::Cancelled);
            }
        } };
        let allowed = match permission_res {
            Ok(allowed) => allowed,
            Err(e) => {
                let outcome = ToolOutcome {
                    ok: false,
                    summary: "denied by user/policy".to_string(),
                    output: format!("{DENIED_NOTE} ({e})"),
                    diff: None,
                };
                self.broadcast_tool_finished(turn_id, call, &outcome).await;
                return Ok(outcome);
            }
        };

        let outcome = if !allowed {
            ToolOutcome {
                ok: false,
                summary: "denied by user/policy".to_string(),
                output: DENIED_NOTE.to_string(),
                diff: None,
            }
        } else {
            let args: serde_json::Value = serde_json::from_str(&call.arguments)
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));
            // Değişecek her dosyanın önceki hali (tur başına bir kez) /rewind için saklanır.
            let edit_paths = crate::tools::edit_paths(&call.name, &args);
            let pending_snapshots: Vec<FileSnapshot> =
                edit_paths.iter().filter_map(|p| self.capture_pre_edit_snapshot(p)).collect();
            let ctx = ToolContext {
                workspace: self.workspace.clone(),
                turn_id: turn_id.to_string(),
                call_id: call.id.clone(),
                events: self.events.clone(),
                cancel: cancel_rx.clone(),
            };
            // Ajan takımında her dosyayı aynı anda tek bir ajan düzenler.
            let claim = edit_paths
                .iter()
                .try_for_each(|p| self.subagents.claim_file(self.agent_id.as_deref(), p));
            let result = if let Err(conflict) = claim {
                Err(AgentError::Tool(conflict))
            } else if let Some(result) = self.run_engine_tool(&call.name, &args, &mut cancel_rx.clone()).await {
                result
            } else if call.name == crate::subagents::RUN_TOOL || call.name == crate::subagents::CONTROL_TOOL {
                let mut cancel = cancel_rx.clone();
                self.run_agent_tool(&call.name, &args, &mut cancel).await.map(|output| ToolOutcome {
                    ok: true,
                    summary: output.lines().next().unwrap_or_default().chars().take(120).collect(),
                    output,
                    diff: None,
                })
            } else {
                tool.execute(args.clone(), ctx).await
            };
            match result {
                Ok(outcome) => {
                    if outcome.ok && !pending_snapshots.is_empty() {
                        let mut cps = self.checkpoints.write().await;
                        if let Some(cp) = cps.last_mut() {
                            for snap in pending_snapshots {
                                if !cp.snapshots.iter().any(|s| s.rel_path == snap.rel_path) {
                                    cp.snapshots.push(snap);
                                }
                            }
                        }
                    }
                    if outcome.ok && call.name == "update_plan" {
                        self.apply_plan_update(&args, is_plan_mode).await.unwrap_or(outcome)
                    } else {
                        outcome
                    }
                }
                Err(e) => {
                    // The reason belongs in the summary the user sees, not just in
                    // the model-facing output.
                    let output = e.to_string();
                    let reason: String = output.lines().next().unwrap_or("tool error").chars().take(160).collect();
                    ToolOutcome { ok: false, summary: reason, output, diff: None }
                }
            }
        };
        let mut outcome = outcome;
        if !hooks.is_empty() {
            let payload = serde_json::json!({
                "tool_name": call.name, "tool_input": tool_input,
                "tool_response": { "ok": outcome.ok, "summary": outcome.summary, "output": crate::tools::truncate_middle(&outcome.output, 8000) },
            });
            let post = hooks.run(&self.workspace, "PostToolUse", Some(&call.name), payload).await;
            self.report_hook_warnings(&post);
            for ctx in &post.context {
                outcome.output.push_str(&format!("\n\n[hook] {ctx}"));
            }
            if let Some(reason) = post.blocked {
                outcome.output.push_str(&format!("\n\n[hook feedback] {reason}"));
            }
        }
        if focus_mode {
            let hint = self.focus.lock().unwrap_or_else(|e| e.into_inner()).after_tool(&call.name, tool.is_mutating(), outcome.ok);
            if let Some(hint) = hint {
                outcome.output.push_str("\n\n");
                outcome.output.push_str(&hint);
            }
        }

        self.broadcast_tool_finished(turn_id, call, &outcome).await;
        Ok(outcome)
    }

    /// Tools that live on the engine itself: memory, history and focus.
    /// `None` means the call is for another tool.
    async fn run_engine_tool(&self, name: &str, args: &serde_json::Value, _cancel: &mut watch::Receiver<bool>) -> Option<Result<ToolOutcome, AgentError>> {
        let reply = match name {
            crate::memory::TOOL if self.agent_id.is_none() => {
                let reply = crate::memory::run_tool(&self.memory, args);
                if reply.is_ok() && !matches!(args["action"].as_str(), Some("search" | "list")) {
                    let _ = self.events.send(self.memory_event());
                }
                reply
            }
            crate::memory::TOOL => Err("only the main agent can use memory".into()),
            crate::history::TOOL => self.run_history_tool(args).await,
            crate::focus::TOOL => {
                let (reply, plan) = {
                    let mut focus = self.focus.lock().unwrap_or_else(|e| e.into_inner());
                    let reply = focus.run_tool(args);
                    (reply, focus.contract.as_ref().map(crate::focus::Contract::as_plan))
                };
                // Criteria double as the live progress dock.
                if let (Ok(_), Some(steps)) = (&reply, plan) {
                    *self.plan.write().await = steps.clone();
                    let _ = self.events.send(AgentEvent::PlanUpdated { steps });
                }
                reply
            }
            crate::extensions::MCP_TOOL if self.agent_id.is_none() => self.run_mcp_tool(args).await,
            crate::extensions::SKILL_TOOL if self.agent_id.is_none() => self.run_skill_tool(args).await,
            crate::extensions::MCP_TOOL | crate::extensions::SKILL_TOOL => Err("only the main agent can install MCP servers and skills".into()),
            _ => return None,
        };
        Some(Ok(match reply {
            Ok(output) => ToolOutcome { ok: true, summary: output.lines().next().unwrap_or_default().chars().take(120).collect(), output, diff: None },
            Err(err) => ToolOutcome { ok: false, summary: "rejected".into(), output: err, diff: None },
        }))
    }

    /// `mcp`: add (connect first, save only on success), remove or list servers.
    async fn run_mcp_tool(&self, args: &serde_json::Value) -> Result<String, String> {
        use crate::extensions::{self as ext, Scope};
        use crate::mcp::McpClient;
        use shared::McpTransport;
        let home = AppConfig::home_dir().map_err(|e| e.to_string())?;
        let store = crate::config::AuthStore::auth_path().map_err(|e| e.to_string())?;
        let file = |scope: Scope| scope.dir(&home, &self.workspace).join("mcp.json");
        match args["action"].as_str().unwrap_or_default() {
            "list" => Ok(ext::describe_servers(&self.refresh_mcp(false).await)),
            "remove" => {
                let name = args["name"].as_str().unwrap_or_default().trim();
                let mut removed = false;
                for scope in [Scope::Project, Scope::Global] {
                    removed |= ext::remove_server(&file(scope), name)?;
                }
                if !removed {
                    return Err(format!("No MCP server named `{name}`."));
                }
                ext::set_secret_headers(&store, name, None)?;
                self.refresh_mcp(true).await;
                Ok(format!("Removed MCP server `{name}` and its stored token."))
            }
            "add" => {
                let add = ext::parse_mcp_add(args)?;
                let name = add.config.name.clone();
                let previous = ext::set_secret_headers(&store, &name, Some(&add.headers))?;
                let trial = match add.config.transport {
                    McpTransport::Stdio => McpClient::connect_stdio(&add.config).await,
                    _ => McpClient::connect_http(&add.config).await,
                };
                let tools = match trial {
                    Ok(client) => {
                        let names = client.tool_names();
                        client.shutdown().await;
                        names
                    }
                    Err(err) => {
                        ext::restore_secret(&store, &name, previous);
                        let text = err.to_string();
                        let hint = if text.contains("401") || text.contains("403") { "The server refused access: it needs a `token` (or auth `headers`)." } else { "Check the url, command or token." };
                        return Err(format!("Could not connect to `{name}`: {text}. Nothing was saved. {hint}"));
                    }
                };
                let path = file(add.scope);
                let replaced = ext::upsert_server(&path, add.config)?;
                self.refresh_mcp(true).await;
                let listed = if tools.is_empty() { "no tools".to_string() } else { tools.join(", ") };
                Ok(format!(
                    "{} MCP server `{name}` ({} scope, {}). {} tools, available now: {listed}",
                    if replaced { "Updated" } else { "Connected" },
                    add.scope.label(),
                    path.display(),
                    tools.len()
                ))
            }
            other => Err(format!("Unknown mcp action `{other}`; use add, remove or list.")),
        }
    }

    /// `skill`: install from a link (whole folder for GitHub), remove or list.
    async fn run_skill_tool(&self, args: &serde_json::Value) -> Result<String, String> {
        use crate::extensions::{self as ext, Scope};
        let home = AppConfig::home_dir().map_err(|e| e.to_string())?;
        let global = Scope::Global.dir(&home, &self.workspace).join("skills");
        let project = Scope::Project.dir(&home, &self.workspace).join("skills");
        let name = args["name"].as_str().map(str::trim).filter(|n| !n.is_empty());
        match args["action"].as_str().unwrap_or_default() {
            "list" => {
                let skills = crate::skills::SkillManager::discover(&global, Some(&project)).map_err(|e| e.to_string())?.list();
                if skills.is_empty() {
                    return Ok("No skills installed.".into());
                }
                Ok(skills.iter().map(|s| format!("- {}{}: {}", s.name, if s.enabled { "" } else { " (disabled)" }, s.description)).collect::<Vec<_>>().join("\n"))
            }
            "remove" => {
                let name = name.ok_or("give the skill `name`")?;
                let manager = crate::skills::SkillManager::discover(&global, Some(&project)).map_err(|e| e.to_string())?;
                match manager.remove(name).map_err(|e| e.to_string())? {
                    true => Ok(format!("Removed skill `{name}`.")),
                    false => Err(format!("No skill named `{name}`.")),
                }
            }
            "install" => {
                let source = args["source"].as_str().unwrap_or_default();
                let scope = match args["scope"].as_str() {
                    Some("project") => Scope::Project,
                    _ => Scope::Global,
                };
                let files = ext::fetch_skill(&ext::parse_skill_source(source)?).await?;
                let target = if scope == Scope::Project { &project } else { &global };
                let replace = args["replace"].as_bool().unwrap_or(false);
                let (dir, skill) = ext::write_skill(target, name, &files, replace)?;
                let extra: Vec<String> = files.iter().skip(1).map(|(p, _)| p.to_string_lossy().replace('\\', "/")).collect();
                Ok(format!(
                    "Installed skill `{}` ({} scope) to {}: {}{}. Load it with read_skill.",
                    skill.info.name,
                    scope.label(),
                    dir.display(),
                    skill.info.description,
                    if extra.is_empty() { String::new() } else { format!(" Files: {}", extra.join(", ")) }
                ))
            }
            other => Err(format!("Unknown skill action `{other}`; use install, remove or list.")),
        }
    }

    /// `history`: find earlier chats, read matching parts, or ask about one.
    /// Past chats are only read.
    async fn run_history_tool(&self, args: &serde_json::Value) -> Result<String, String> {
        let s = |k: &str| args.get(k).and_then(serde_json::Value::as_str).unwrap_or_default().trim().to_string();
        let f = |k: &str| args.get(k).and_then(serde_json::Value::as_f64);
        let now = unix_now();
        let action = s("action");
        let (text, ask) = {
            let threads = self.conversations.lock().await;
            let chats: Vec<crate::history::ChatRef<'_>> = threads
                .items
                .iter()
                .enumerate()
                .filter(|(i, c)| *i != threads.active && !c.messages.is_empty())
                .map(|(i, c)| crate::history::ChatRef {
                    number: i + 1,
                    title: &c.title,
                    created: c.created,
                    updated: c.updated,
                    summary: &c.summary,
                    messages: &c.messages,
                })
                .collect();
            let pick = || {
                let n = args.get("chat").and_then(serde_json::Value::as_u64).unwrap_or(0) as usize;
                chats.iter().find(|c| c.number == n).ok_or_else(|| format!("no earlier chat {n}; use action `find` first"))
            };
            match action.as_str() {
                "find" => (crate::history::find(&chats, &s("query"), f("from_hours_ago"), f("to_hours_ago"), now), false),
                "read" => (crate::history::read(pick()?, &s("query"), now), false),
                "ask" => (crate::history::ask_prompt(pick()?, &s("question"), now), true),
                other => return Err(format!("unknown history action `{other}`")),
            }
        };
        if !ask {
            return Ok(text);
        }
        // One small, tool-free call over the excerpt instead of loading the chat.
        let (model, provider) = (self.config.read().await.active_model.clone(), self.provider.read().await.clone());
        let req = CompletionRequest {
            model,
            max_output_tokens: 700,
            system: Some("You summarize earlier work for a coding agent. Reply in the language of the question.".into()),
            messages: vec![AgentMessage::user(text)],
            tools: Vec::new(),
            effort: ThinkingLevel::Off,
            temperature: None,
        };
        let (sink, mut drain) = tokio::sync::mpsc::unbounded_channel();
        let drainer = tokio::spawn(async move { while drain.recv().await.is_some() {} });
        let reply = provider.stream(&req, sink).await.map_err(|e| e.to_string());
        drainer.abort();
        let reply = reply?;
        self.tokens_used.fetch_add(reply.usage.input_tokens + reply.usage.output_tokens, Ordering::Relaxed);
        Ok(reply.content)
    }

    /// Refresh the active chat's summary and timestamps after a turn.
    async fn refresh_chat_summary(&self) {
        if self.agent_id.is_some() {
            return;
        }
        let summary = crate::history::summarize(&self.messages.read().await, &self.plan.read().await);
        let mut threads = self.conversations.lock().await;
        let active = threads.active;
        if let Some(chat) = threads.items.get_mut(active) {
            let now = unix_now();
            if chat.created == 0 {
                chat.created = now;
            }
            chat.updated = now;
            chat.summary = summary;
        }
    }

    /// Before each round: hand over messages from other agents (never in the
    /// middle of a tool batch) and enforce the token budget: a wrap-up
    /// warning at 90 %, a pause at 100 % (the transcript is kept for resume).
    async fn deliver_inbox_and_check_budget(&self, turn_id: &str) -> Result<(), AgentError> {
        let inbox = self.subagents.take_inbox(self.agent_id.as_deref());
        if !inbox.is_empty() {
            let mut messages = self.messages.write().await;
            for note in inbox {
                messages.push(AgentMessage::steering(note));
            }
        }
        let budget = self.token_budget.load(Ordering::Relaxed);
        let used = self.tokens_used();
        if budget > 0 && used >= budget {
            return Err(AgentError::Tool(crate::subagents::BUDGET_EXHAUSTED.into()));
        }
        let wrap_up = "Finish the current step, then give your final report (done, findings, files, what remains). \
            If substantial work remains, hand it off with agent_control handoff instead of rushing it.";
        let mut warning = None;
        if budget > 0 && used * 10 >= budget * 9 && !self.budget_warned.swap(true, Ordering::Relaxed) {
            warning = Some(format!("[budget] {used} of {budget} tokens used. {wrap_up}"));
        }
        if let Some((deadline, allowance)) = self.deadline() {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.as_secs_f64() <= allowance.as_secs_f64() * 0.15 && !self.time_warned.swap(true, Ordering::Relaxed) {
                warning = Some(format!("[time] About {}s left of your {}s limit. {wrap_up}", left.as_secs(), allowance.as_secs()));
            }
        }
        if let Some(text) = warning {
            self.messages.write().await.push(AgentMessage::steering(text));
            let _ = self.events.send(AgentEvent::StatusUpdate {
                turn_id: turn_id.to_string(),
                phase: "budget".into(),
                detail: "resources almost used".into(),
            });
        }
        Ok(())
    }

    /// Reminder for a Build-mode turn that tries to end with open plan steps.
    async fn open_plan_reminder(&self) -> Option<String> {
        if self.config.read().await.agent_mode != AgentMode::Build {
            return None;
        }
        let plan = self.plan.read().await;
        plan_has_open_steps(&plan).then(|| {
            format!(
                "[plan check] These plan steps are still open:\n{}\nContinue with the first unfinished step. If a step is already finished, mark it `done` with update_plan; if it cannot be done, mark it `blocked` and say why. Then give the final answer.",
                plan_checklist(&plan)
            )
        })
    }

    /// Store and broadcast a model plan update. A plan written in Plan mode is
    /// only a proposal, so every step starts as `pending` until it is executed.
    async fn apply_plan_update(&self, args: &serde_json::Value, proposal: bool) -> Option<ToolOutcome> {
        let mut steps = parse_plan_steps(args).ok()?;
        if proposal {
            for step in &mut steps {
                step.status = shared::PlanStepStatus::Pending;
            }
        }
        let summary = plan_summary(&steps);
        let next = if proposal {
            "Plan proposed. Wait for the user to approve it in Build mode."
        } else if plan_has_open_steps(&steps) {
            "Continue with the first unfinished step and update the plan as each step finishes."
        } else {
            "All steps are closed. Give the final answer."
        };
        let output = format!("{summary}\n{}\n{next}", plan_checklist(&steps));
        *self.plan.write().await = steps.clone();
        let _ = self.events.send(AgentEvent::PlanUpdated { steps });
        Some(ToolOutcome { ok: true, summary, output, diff: None })
    }

    async fn broadcast_tool_finished(&self, turn_id: &str, call: &ToolCall, outcome: &ToolOutcome) {
        let _ = self.events.send(AgentEvent::ToolFinished {
            turn_id: turn_id.to_string(),
            call_id: call.id.clone(),
            ok: outcome.ok,
            summary: outcome.summary.clone(),
            diff: outcome.diff.clone(),
        });
    }

    fn capture_pre_edit_snapshot(&self, raw_path: &str) -> Option<FileSnapshot> {
        let ws = self.workspace.canonicalize().ok()?;
        let abs = resolve_workspace_path(&ws, raw_path).ok()?;
        let rel_path = abs
            .strip_prefix(&ws)
            .ok()?
            .to_string_lossy()
            .replace('\\', "/");
        if rel_path.is_empty() {
            return None;
        }
        let before = match std::fs::read(&abs) {
            Ok(bytes) if bytes.len() <= MAX_CHECKPOINT_FILE_BYTES => {
                match String::from_utf8(bytes) {
                    Ok(text) => FileBackup::Text(text),
                    Err(err) => FileBackup::Bytes(err.into_bytes()),
                }
            }
            Ok(_) => return None, // Skip huge files to keep checkpoints lightweight.
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => FileBackup::Absent,
            Err(_) => return None,
        };
        Some(FileSnapshot { rel_path, before })
    }

    /// Onay penceresi için değişikliklerin diff önizlemesi (diske yazmadan).
    fn preview_file_edit_diff(&self, tool_name: &str, raw_args: &str) -> Option<String> {
        const MAX_DIFF_CHARS: usize = 12 * 1024;
        let args: serde_json::Value = serde_json::from_str(raw_args).ok()?;
        let edits = crate::tools::plan_file_edits(&self.workspace, tool_name, &args)?.ok()?;
        let diff: String = edits.iter().map(|e| e.diff()).collect();
        if diff.len() > MAX_DIFF_CHARS {
            let mut clipped: String = diff.chars().take(MAX_DIFF_CHARS).collect();
            clipped.push_str("\n... [diff preview truncated]\n");
            Some(clipped)
        } else {
            Some(diff)
        }
    }
}

fn to_chat_messages(messages: &[AgentMessage]) -> Vec<ChatMessage> {
    let mut call_names: std::collections::HashMap<&str, &str> = std::collections::HashMap::new();
    for m in messages {
        for tc in &m.tool_calls {
            call_names.insert(tc.id.as_str(), tc.name.as_str());
        }
    }
    messages
        .iter()
        .map(|m| ChatMessage {
            role: m.role,
            content: if m.role == MessageRole::User {
                crate::memory::visible(&m.content).to_string()
            } else {
                m.content.clone()
            },
            is_steering: m.is_steering,
            tool_name: m
                .tool_call_id
                .as_deref()
                .and_then(|id| call_names.get(id).copied())
                .map(str::to_string),
        })
        .collect()
}

/// Backend'in `/api/connectors/runtime` listesindeki bir bağlantı.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct RuntimeConnector {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub url: String,
}

/// Bağlantı kimliğini MCP sunucu adına çevirir (araç adları `mcp__<ad>__…` olur).
fn connector_server_name(id: &str) -> Option<String> {
    let clean: String = id.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_').collect();
    (!clean.is_empty() && clean.len() <= 48).then_some(clean)
}

/// Paylaşmadan önce sırları gizler (API anahtarları, erişim belirteçleri).
pub fn mask_secrets(text: &str) -> String {
    static RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let re = RE.get_or_init(|| {
        regex::Regex::new(r"(sk-[A-Za-z0-9_\-]{16,}|sk-ant-[A-Za-z0-9_\-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_\-]{30,}|xox[baprs]-[A-Za-z0-9-]{10,}|nvapi-[A-Za-z0-9_\-]{20,}|Bearer\s+[A-Za-z0-9._\-]{20,})")
            .expect("valid secret pattern")
    });
    re.replace_all(text, "[redacted]").into_owned()
}

/// Sohbeti tek dosyalık, dışa bağımlılığı olmayan bir HTML sayfasına çevirir.
fn export_html(title: &str, chat: &[shared::ChatMessage]) -> String {
    let esc = |s: &str| s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;");
    let mut body = String::new();
    for m in chat {
        let text = esc(&mask_secrets(crate::memory::visible(&m.content).trim()));
        if text.is_empty() {
            continue;
        }
        match m.role {
            MessageRole::User => body.push_str(&format!("<section class=\"user\"><div class=\"who\">You</div><div class=\"txt\">{text}</div></section>\n")),
            MessageRole::Assistant => body.push_str(&format!("<section class=\"ai\"><div class=\"who\">Aumory</div><div class=\"txt\">{text}</div></section>\n")),
            MessageRole::Tool => {
                let label = esc(m.tool_name.as_deref().unwrap_or("tool"));
                let clipped: String = text.chars().take(4000).collect();
                body.push_str(&format!("<details class=\"tool\"><summary>• {label}</summary><pre>{clipped}</pre></details>\n"));
            }
            MessageRole::System => {}
        }
    }
    format!(
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n<title>{t}</title>\n<style>\n\
         :root{{color-scheme:dark}}body{{margin:0;background:#111113;color:#e4e6ed;font:15px/1.6 system-ui,-apple-system,Segoe UI,sans-serif}}\n\
         main{{max-width:820px;margin:0 auto;padding:40px 20px 80px}}h1{{font-size:22px;margin:0 0 28px}}\n\
         section{{margin:0 0 22px}}.who{{font-size:12px;color:#8b90a0;margin-bottom:4px;text-transform:uppercase;letter-spacing:.06em}}\n\
         .txt{{white-space:pre-wrap;overflow-wrap:anywhere}}.user .txt{{background:#1b1c20;border:1px solid #2b2b30;border-radius:10px;padding:10px 14px}}\n\
         .tool{{margin:-10px 0 18px;color:#989dab;font-size:13px}}.tool summary{{cursor:pointer}}\n\
         pre{{background:#08090c;border:1px solid #2b2b30;border-radius:8px;padding:10px 12px;overflow:auto;font:12px/1.5 ui-monospace,Consolas,monospace;color:#c9ccd4;white-space:pre-wrap}}\n\
         footer{{color:#6b7080;font-size:12px;margin-top:40px}}\n</style></head>\n<body><main><h1>{t}</h1>\n{body}<footer>Exported from Aumory · secrets are redacted</footer></main></body></html>\n",
        t = esc(title)
    )
}

fn preview_tool_args(raw: &str) -> String {
    match serde_json::from_str::<serde_json::Value>(raw) {
        Ok(serde_json::Value::Object(mut args)) => {
            args.retain(|key, _| {
                matches!(
                    key.as_str(),
                    "command" | "cmd" | "path" | "cwd" | "workdir" | "pattern" | "glob" | "name" | "start_line" | "end_line"
                        | "session_id" | "url"
                        | "action" | "kind" | "id" | "query" | "source"
                )
            });
            serde_json::Value::Object(args).to_string()
        }
        _ => raw.chars().take(200).collect(),
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn atomic_write_file(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    std::fs::write(&tmp, bytes)?;
    if std::fs::rename(&tmp, path).is_err() {
        let _ = std::fs::remove_file(path);
        if std::fs::rename(&tmp, path).is_err() {
            std::fs::write(path, bytes)?;
            let _ = std::fs::remove_file(&tmp);
        }
    }
    Ok(())
}

/// Extract sorted `(read_only_files, modified_files)` from compacted messages (Pi-inspired).
fn extract_file_ops(messages: &[AgentMessage]) -> (Vec<String>, Vec<String>) {
    let mut read = BTreeSet::new();
    let mut modified = BTreeSet::new();
    for msg in messages {
        if msg.role != MessageRole::Assistant {
            continue;
        }
        for call in &msg.tool_calls {
            let Ok(args) = serde_json::from_str::<serde_json::Value>(&call.arguments) else {
                continue;
            };
            if crate::tools::is_edit_tool(&call.name) {
                modified.extend(crate::tools::edit_paths(&call.name, &args));
            } else if call.name == "read_file" {
                if let Some(path) = args.get("path").and_then(serde_json::Value::as_str) {
                    read.insert(path.to_string());
                }
            }
        }
    }
    let read_only: Vec<String> = read.into_iter().filter(|p| !modified.contains(p)).collect();
    let modified_vec: Vec<String> = modified.into_iter().collect();
    (read_only, modified_vec)
}

fn format_file_ops(read_files: &[String], modified_files: &[String]) -> String {
    let mut sections = Vec::new();
    if !read_files.is_empty() {
        sections.push(format!("<read-files>\n{}\n</read-files>", read_files.join("\n")));
    }
    if !modified_files.is_empty() {
        sections.push(format!(
            "<modified-files>\n{}\n</modified-files>",
            modified_files.join("\n")
        ));
    }
    if sections.is_empty() {
        String::new()
    } else {
        format!("\n\n{}", sections.join("\n\n"))
    }
}

/// Preview generated text only. Count committed changes separately from the diff.
fn file_draft(name: &str, args: &str) -> Option<String> {
    let field = match name { "write_file" => "content", "edit_file" => "new_text", "apply_patch" => "patch", _ => return None };
    if args.is_empty() { return None; }
    let value: serde_json::Value = serde_json::from_str(args)
        .or_else(|_| serde_json::from_str(&format!("{args}\"}}")))
        .or_else(|_| serde_json::from_str(&format!("{args}}}"))).ok()?;
    let text = value[field].as_str()?;
    let path = value["path"].as_str().unwrap_or("file");
    let n = text.lines().count();
    let tail = text.lines().skip(n.saturating_sub(14))
        .map(|line| line.chars().take(160).collect::<String>()).collect::<Vec<_>>().join("\n");
    Some(format!("Draft  {path}  ({n} lines)\n{tail}"))
}

/// Resolve when the cancel watch flips to `true`; never resolves otherwise.
async fn wait_for_cancel(cancel_rx: &mut watch::Receiver<bool>) {
    loop {
        if *cancel_rx.borrow() {
            return;
        }
        if cancel_rx.changed().await.is_err() {
            return;
        }
    }
}

/// Fast approximate token count (~4 chars/token) across session messages.
/// A Markdown code fence longer than any backtick run inside `text`, so tool
/// output that itself contains ``` cannot close the block early.
fn code_fence(text: &str) -> String {
    let longest = text.split(|c| c != '`').map(str::len).max().unwrap_or(0);
    "`".repeat(longest.max(2) + 1)
}

pub fn estimate_messages_tokens(messages: &[AgentMessage]) -> u64 {
    let mut chars: usize = 0;
    for m in messages {
        chars = chars.saturating_add(m.content.len() + 16);
        for tc in &m.tool_calls {
            chars = chars.saturating_add(tc.name.len() + tc.arguments.len() + 16);
        }
    }
    if chars == 0 {
        0
    } else {
        ((chars / 4) as u64).max(1)
    }
}

/// Find a clean `User`-message boundary so the most recent turns stay verbatim
/// while older messages are compacted without splitting tool-call pairs.
fn find_compaction_split(messages: &[AgentMessage]) -> usize {
    let min_keep = 2usize;
    if messages.len() <= min_keep + 1 {
        return 0;
    }
    let target = messages.len().saturating_sub(4).max(2);
    for idx in (2..=target).rev() {
        if starts_turn(idx, &messages[idx]) {
            return idx;
        }
    }
    for (idx, msg) in messages
        .iter()
        .enumerate()
        .take(messages.len().saturating_sub(1))
        .skip(target + 1)
    {
        if starts_turn(idx, msg) {
            return idx;
        }
    }
    0
}

fn build_local_compaction_summary(
    older: &[AgentMessage],
    plan: &[PlanStep],
    focus: Option<&str>,
) -> String {
    let mut out = String::new();
    if let Some(f) = focus.map(str::trim).filter(|s| !s.is_empty()) {
        out.push_str(&format!("Focus: {f}\n"));
    }
    if !plan.is_empty() {
        out.push_str("Active Plan:\n");
        for s in plan {
            out.push_str(&format!("- [{:?}] {}\n", s.status, s.title));
        }
    }
    out.push_str("Prior Session Highlights:\n");
    for msg in older {
        let snippet: String = msg
            .content
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .take(2)
            .collect::<Vec<_>>()
            .join(" ");
        let clipped: String = snippet.chars().take(180).collect();
        match msg.role {
            MessageRole::User if !clipped.is_empty() => {
                out.push_str(&format!("- User: {clipped}\n"));
            }
            MessageRole::Assistant => {
                if !msg.tool_calls.is_empty() {
                    let names: Vec<&str> = msg.tool_calls.iter().map(|c| c.name.as_str()).collect();
                    out.push_str(&format!("- Tools called: {}\n", names.join(", ")));
                }
                if !clipped.is_empty() {
                    out.push_str(&format!("- Assistant: {clipped}\n"));
                }
            }
            _ => {}
        }
    }
    let (read_files, modified_files) = extract_file_ops(older);
    let ops = format_file_ops(&read_files, &modified_files);
    if !ops.is_empty() {
        out.push_str(&ops);
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod export_tests {
    #[test]
    fn secrets_are_masked() {
        let out = super::mask_secrets("key sk-abcdefghijklmnopqrstuvwx and ghp_abcdefghijklmnopqrstuvwxyz123 ok");
        assert_eq!(out, "key [redacted] and [redacted] ok");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Usage;
    use std::future::Future;
    use std::pin::Pin;

    // -------------------------------------------------------------------------
    // Mock provider (no network)
    // -------------------------------------------------------------------------

    /// Scripted provider: each `stream` call pops one canned reply and emits
    /// its chunks before returning it.
    struct MockProvider {
        replies: RwLock<std::collections::VecDeque<crate::types::AssistantReply>>,
        seen_requests: RwLock<Vec<CompletionRequest>>,
    }

    impl MockProvider {
        fn new(replies: Vec<crate::types::AssistantReply>) -> Self {
            Self {
                replies: RwLock::new(replies.into()),
                seen_requests: RwLock::new(Vec::new()),
            }
        }
    }

    impl Provider for MockProvider {
        fn kind(&self) -> &'static str {
            "mock"
        }

        fn stream<'a>(
            &'a self,
            req: &'a CompletionRequest,
            sink: tokio::sync::mpsc::UnboundedSender<StreamChunk>,
        ) -> Pin<Box<dyn Future<Output = Result<crate::types::AssistantReply, AgentError>> + Send + 'a>> {
            Box::pin(async move {
                self.seen_requests.write().await.push(req.clone());
                let reply = self
                    .replies
                    .write()
                    .await
                    .pop_front()
                    .ok_or_else(|| AgentError::Provider("no canned reply left".into()))?;
                if !reply.thinking.is_empty() {
                    let _ = sink.send(StreamChunk::ThinkingDelta(reply.thinking.clone()));
                }
                if !reply.content.is_empty() {
                    let _ = sink.send(StreamChunk::TextDelta(reply.content.clone()));
                }
                let _ = sink.send(StreamChunk::Usage(reply.usage));
                let _ = sink.send(StreamChunk::Done);
                Ok(reply)
            })
        }
    }

    /// Provider that blocks until cancelled, for the cancel test.
    struct HangingProvider;

    impl Provider for HangingProvider {
        fn kind(&self) -> &'static str {
            "mock-hang"
        }

        fn stream<'a>(
            &'a self,
            _req: &'a CompletionRequest,
            _sink: tokio::sync::mpsc::UnboundedSender<StreamChunk>,
        ) -> Pin<Box<dyn Future<Output = Result<crate::types::AssistantReply, AgentError>> + Send + 'a>> {
            Box::pin(async {
                std::future::pending::<()>().await;
                Err(AgentError::Provider("unreachable".into()))
            })
        }
    }

    fn reply(content: &str, thinking: &str, tool_calls: Vec<ToolCall>, usage: Usage) -> crate::types::AssistantReply {
        crate::types::AssistantReply {
            content: content.to_string(),
            thinking: thinking.to_string(),
            tool_calls,
            usage,
            truncated: false,
        }
    }

    fn temp_workspace(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "codeagent-engine-test-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp workspace");
        dir
    }

    fn engine_with(provider: Arc<dyn Provider>, tools: ToolRegistry) -> AgentEngine {
        AgentEngine::new(
            std::env::temp_dir(),
            AppConfig::default(),
            provider,
            tools,
        )
    }

    // -------------------------------------------------------------------------
    // Tests
    // -------------------------------------------------------------------------

    #[tokio::test]
    async fn switches_chats_without_mixing_messages() {
        let engine = engine_with(Arc::new(MockProvider::new(vec![])), ToolRegistry::new());
        engine.messages.write().await.push(AgentMessage::user("first"));
        engine.switch_conversation(None).await.unwrap();
        assert!(engine.messages.read().await.is_empty());
        engine.messages.write().await.push(AgentMessage::user("second"));
        engine.switch_conversation(Some(0)).await.unwrap();
        assert_eq!(engine.messages.read().await[0].content, "first");
        assert!(engine.switch_conversation(Some(99)).await.is_err());
        engine.switch_conversation(Some(1)).await.unwrap();
        assert_eq!(engine.messages.read().await[0].content, "second");
    }

    #[test]
    fn streams_only_new_file_text_from_partial_tool_calls() {
        let preview = file_draft("edit_file", r#"{"path":"a.rs","old_text":"removed","new_text":"one\ntwo"#).unwrap();
        assert!(preview.contains("a.rs") && preview.ends_with("one\ntwo"));
        assert!(!preview.contains("removed"));
        assert!(file_draft("run_shell", "{}").is_none());
    }

    #[tokio::test]
    async fn single_turn_streams_thinking_and_content_and_updates_stats() {
        let provider = Arc::new(MockProvider::new(vec![reply(
            "Hello!",
            "hmm let me think",
            vec![],
            Usage {
                input_tokens: 10,
                output_tokens: 20,
            },
        )]));
        let engine = engine_with(provider.clone(), ToolRegistry::new());
        let mut rx = engine.subscribe();

        let answer = engine.run_turn("s1", "hi").await.expect("turn ok");
        assert_eq!(answer, "Hello!");

        // Streaming deltas were broadcast in real time.
        let mut saw_thinking = false;
        let mut saw_content = false;
        let mut saw_started = false;
        let mut saw_finished = false;
        while let Ok(event) = rx.try_recv() {
            match event {
                AgentEvent::TurnStarted { .. } => saw_started = true,
                AgentEvent::ThinkingDelta { text, .. } => {
                    assert_eq!(text, "hmm let me think");
                    saw_thinking = true;
                }
                AgentEvent::ContentDelta { text, .. } => {
                    assert_eq!(text, "Hello!");
                    saw_content = true;
                }
                AgentEvent::TurnFinished {
                    prompt_tokens,
                    completion_tokens,
                    ..
                } => {
                    assert_eq!(prompt_tokens, 10);
                    assert_eq!(completion_tokens, 20);
                    saw_finished = true;
                }
                _ => {}
            }
        }
        assert!(saw_started && saw_thinking && saw_content && saw_finished);

        // Stats reflect the single round.
        let stats = engine.stats.read().await;
        assert_eq!(stats.prompt_tokens, 10);
        assert_eq!(stats.completion_tokens, 20);
        assert_eq!(stats.turns, 1);
        assert!(stats.tokens_per_sec > 0.0);

        // Transcript holds user + assistant messages.
        let messages = engine.messages.read().await;
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].role, shared::MessageRole::User);
        assert_eq!(messages[1].role, shared::MessageRole::Assistant);
    }

    #[tokio::test]
    async fn tool_call_round_executes_read_file_and_returns_final_answer() {
        let ws = temp_workspace("tool-round");
        std::fs::write(ws.join("note.txt"), "file contents here").expect("seed file");

        let provider = Arc::new(MockProvider::new(vec![
            reply(
                "",
                "",
                vec![ToolCall {
                    id: "c1".into(),
                    name: "read_file".into(),
                    arguments: r#"{"path": "note.txt"}"#.into(),
                }],
                Usage {
                    input_tokens: 5,
                    output_tokens: 7,
                },
            ),
            reply(
                "The note says: file contents here",
                "",
                vec![],
                Usage {
                    input_tokens: 9,
                    output_tokens: 11,
                },
            ),
        ]));
        let mut tools = ToolRegistry::new();
        tools.register(Arc::new(crate::tools::fs::ReadFile));
        let engine = AgentEngine::new(ws.clone(), AppConfig::default(), provider.clone(), tools);
        let mut rx = engine.subscribe();

        let answer = engine.run_turn("s1", "read the note").await.expect("turn ok");
        assert_eq!(answer, "The note says: file contents here");

        // Tool lifecycle events were broadcast.
        let mut saw_tool_started = false;
        let mut saw_tool_finished_ok = false;
        while let Ok(event) = rx.try_recv() {
            match event {
                AgentEvent::ToolStarted { call_id, name, .. } => {
                    assert_eq!(call_id, "c1");
                    assert_eq!(name, "read_file");
                    saw_tool_started = true;
                }
                AgentEvent::ToolFinished { call_id, ok, .. } => {
                    assert_eq!(call_id, "c1");
                    assert!(ok);
                    saw_tool_finished_ok = true;
                }
                _ => {}
            }
        }
        assert!(saw_tool_started && saw_tool_finished_ok);

        // Transcript: user, assistant(tool_calls), tool_result, assistant.
        let messages = engine.messages.read().await;
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[2].role, shared::MessageRole::Tool);
        assert_eq!(messages[2].tool_call_id.as_deref(), Some("c1"));
        assert!(messages[2].content.contains("file contents here"));

        // Second round saw the tool result in its request.
        let seen = provider.seen_requests.read().await;
        assert_eq!(seen.len(), 2);
        assert!(seen[1]
            .messages
            .iter()
            .any(|m| m.role == shared::MessageRole::Tool));

        std::fs::remove_dir_all(&ws).ok();
    }

    #[tokio::test]
    async fn denied_mutating_tool_feeds_denial_back_to_model() {
        let ws = temp_workspace("denied-tool");
        let provider = Arc::new(MockProvider::new(vec![
            reply(
                "",
                "",
                vec![ToolCall {
                    id: "c1".into(),
                    name: "write_file".into(),
                    arguments: r#"{"path": "x.txt", "content": "boom"}"#.into(),
                }],
                Usage::default(),
            ),
            reply("understood, I will not write", "", vec![], Usage::default()),
        ]));
        let mut tools = ToolRegistry::new();
        tools.register(Arc::new(crate::tools::fs::WriteFile));
        let engine = Arc::new(AgentEngine::new(ws.clone(), AppConfig::default(), provider.clone(), tools));
        // Ask mode: write_file needs approval; nobody answers -> deny via
        // resolving the pending request as Deny.
        engine.update_settings(None, None, None, Some(PermissionMode::Ask)).await.expect("settings");

        let permissions = engine.permissions();
        let engine_for_task = Arc::clone(&engine);
        let handle = tokio::spawn(async move { engine_for_task.run_turn("s1", "write x.txt").await });

        // Wait for the approval request to register, then deny it.
        let request_id = loop {
            if let Some(first) = permissions.pending_list().first() {
                break first.request_id.clone();
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        };
        assert!(permissions.resolve(&request_id, shared::ApprovalDecision::Deny, "test"));

        let answer = handle.await.expect("join").expect("turn ok");
        assert_eq!(answer, "understood, I will not write");

        // The denial was fed back as a tool result.
        let messages = engine.messages.read().await;
        let tool_msg = messages
            .iter()
            .find(|m| m.role == shared::MessageRole::Tool)
            .expect("tool result message");
        assert!(tool_msg.content.contains("Permission denied"));

        std::fs::remove_dir_all(&ws).ok();
    }

    #[tokio::test]
    async fn cancel_active_turn_aborts_in_flight_turn() {
        let engine = Arc::new(engine_with(Arc::new(HangingProvider), ToolRegistry::new()));
        let engine_for_task = Arc::clone(&engine);
        let handle = tokio::spawn(async move { engine_for_task.run_turn("s1", "never end").await });

        // Give the turn time to reach the provider stream.
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert!(engine.cancel_active_turn().await, "cancel signal sent");

        let err = handle.await.expect("join").expect_err("must be cancelled");
        assert!(matches!(err, AgentError::Cancelled));

        // No turn is active afterwards.
        assert!(!engine.cancel_active_turn().await);
    }

    #[tokio::test]
    async fn update_settings_changes_effort_and_permission_mode() {
        let engine = engine_with(Arc::new(MockProvider::new(vec![])), ToolRegistry::new());

        engine
            .update_settings(
                None,
                None,
                Some(ThinkingLevel::Xhigh),
                Some(PermissionMode::FullAuto),
            )
            .await
            .expect("update settings");

        let config = engine.config.read().await;
        assert_eq!(config.effort, ThinkingLevel::Xhigh);
        assert_eq!(config.permission_mode, PermissionMode::FullAuto);
        drop(config);
        assert_eq!(engine.permissions().mode(), PermissionMode::FullAuto);

        // Unknown provider is rejected and leaves config untouched.
        let err = engine
            .update_settings(Some("nope".into()), None, None, None)
            .await
            .expect_err("unknown provider");
        assert!(matches!(err, AgentError::Config(_)));
        let config = engine.config.read().await;
        assert_eq!(config.active_provider, "strata");
    }

    #[tokio::test]
    async fn state_snapshot_reflects_config_and_transcript() {
        let engine = engine_with(Arc::new(MockProvider::new(vec![])), ToolRegistry::new());
        engine.run_turn("s1", "hello").await.expect_err("no canned reply");

        let event = engine
            .state_snapshot(
                vec![SkillInfo {
                    name: "demo".into(),
                    description: "d".into(),
                    enabled: true,
                    path: "p".into(),
                }],
                vec![],
            )
            .await;
        match event {
            AgentEvent::StateSnapshot {
                provider,
                model,
                messages,
                skills,
                ..
            } => {
                assert_eq!(provider, "strata");
                assert!(model.is_empty());
                assert_eq!(messages.len(), 1);
                assert_eq!(skills.len(), 1);
            }
            other => panic!("expected StateSnapshot, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn max_rounds_exhausted_returns_error() {
        // Provider always answers with a tool call; rounds run out.
        let provider = Arc::new(MockProvider::new(
            (0..DEFAULT_MAX_ROUNDS)
                .map(|i| {
                    reply(
                        "",
                        "",
                        vec![ToolCall {
                            id: format!("c{i}"),
                            name: "missing_tool".into(),
                            arguments: "{}".into(),
                        }],
                        Usage::default(),
                    )
                })
                .collect(),
        ));
        let engine = engine_with(provider, ToolRegistry::new());
        let mut rx = engine.subscribe();

        let err = engine.run_turn("s1", "loop forever").await.expect_err("max rounds");
        assert!(matches!(err, AgentError::MaxRounds));

        let mut saw_error_event = false;
        while let Ok(event) = rx.try_recv() {
            if matches!(event, AgentEvent::ErrorEvent { .. }) {
                saw_error_event = true;
            }
        }
        assert!(saw_error_event);
    }

    #[tokio::test]
    async fn plan_mode_blocks_mutating_tools_and_allows_update_plan() {
        let ws = temp_workspace("plan-mode");
        let provider = Arc::new(MockProvider::new(vec![
            reply(
                "",
                "",
                vec![
                    ToolCall {
                        id: "c1".into(),
                        name: "update_plan".into(),
                        arguments: r#"{"steps":[{"title":"Inspect","status":"done"},{"title":"Implement","status":"in_progress"}]}"#.into(),
                    },
                    ToolCall {
                        id: "c2".into(),
                        name: "write_file".into(),
                        arguments: r#"{"path":"blocked.txt","content":"nope"}"#.into(),
                    },
                ],
                Usage::default(),
            ),
            reply("Plan prepared.", "", vec![], Usage::default()),
        ]));

        let engine = AgentEngine::new(
            ws.clone(),
            AppConfig::default(),
            provider,
            ToolRegistry::with_builtins(),
        );
        engine.update_settings(None, None, None, Some(PermissionMode::FullAuto)).await.expect("perm");
        {
            let mut cfg = engine.config.write().await;
            cfg.agent_mode = AgentMode::Plan;
        }

        let answer = engine.run_turn("s1", "plan the feature").await.expect("turn ok");
        assert_eq!(answer, "Plan prepared.");
        assert!(!ws.join("blocked.txt").exists(), "Plan mode must block file writes");

        let plan = engine.current_plan().await;
        assert_eq!(plan.len(), 2);
        assert_eq!(plan[0].title, "Inspect");
        assert_eq!(plan[1].title, "Implement");
        assert!(
            plan.iter().all(|s| s.status == shared::PlanStepStatus::Pending),
            "a plan proposed in Plan mode must not report progress"
        );

        std::fs::remove_dir_all(&ws).ok();
    }

    #[tokio::test]
    async fn build_turn_cannot_end_silently_with_open_plan_steps() {
        let ws = temp_workspace("plan-guard");
        let plan_call = |id: &str, second: &str| ToolCall {
            id: id.into(),
            name: "update_plan".into(),
            arguments: format!(
                r#"{{"steps":[{{"title":"Create file","status":"done"}},{{"title":"Verify","status":"{second}"}}]}}"#
            ),
        };
        let provider = Arc::new(MockProvider::new(vec![
            reply("", "", vec![plan_call("c1", "in_progress")], Usage::default()),
            reply("Finished.", "", vec![], Usage::default()),
            reply("", "", vec![plan_call("c2", "done")], Usage::default()),
            reply("All steps verified.", "", vec![], Usage::default()),
        ]));
        let engine = AgentEngine::new(
            ws.clone(),
            AppConfig::default(),
            provider.clone(),
            ToolRegistry::with_builtins(),
        );

        let answer = engine.run_turn("s1", "execute the plan").await.expect("turn ok");
        assert_eq!(answer, "All steps verified.");
        assert!(!plan_has_open_steps(&engine.current_plan().await));

        let seen = provider.seen_requests.read().await;
        assert_eq!(seen.len(), 4, "exactly one plan reminder round");
        assert!(seen[2].messages.iter().any(|m| m.is_steering
            && m.content.starts_with("[plan check]")
            && m.content.contains("2. [in_progress] Verify")));

        std::fs::remove_dir_all(&ws).ok();
    }

    #[tokio::test]
    async fn agent_run_delegates_to_a_sub_agent_and_returns_its_report() {
        let ws = temp_workspace("subagent");
        let provider = Arc::new(MockProvider::new(vec![
            reply(
                "",
                "",
                vec![ToolCall {
                    id: "c1".into(),
                    name: "agent_run".into(),
                    arguments: r#"{"name":"scout","task":"count the files"}"#.into(),
                }],
                Usage::default(),
            ),
            reply("Found 3 files.", "", vec![], Usage::default()),
            reply("The scout found 3 files.", "", vec![], Usage::default()),
        ]));
        let mut tools = ToolRegistry::with_builtins();
        tools.register(Arc::new(crate::subagents::AgentRunTool));
        tools.register(Arc::new(crate::subagents::AgentControlTool));
        let engine = AgentEngine::new(ws.clone(), AppConfig::default(), provider.clone(), tools);

        let answer = engine.run_turn("s1", "delegate it").await.expect("turn ok");
        assert_eq!(answer, "The scout found 3 files.");

        let seen = provider.seen_requests.read().await;
        assert_eq!(seen.len(), 3);
        let child_prompt = &seen[1].messages.last().expect("child prompt").content;
        assert!(child_prompt.contains("You are sub-agent `scout`") && child_prompt.ends_with("count the files"));
        let report = seen[2].messages.iter().find(|m| m.role == MessageRole::Tool).expect("tool result");
        assert!(report.content.contains("name=\"scout\" status=\"done\"") && report.content.contains("Found 3 files."));
        let AgentEvent::Subagents { agents, messages, .. } = engine.subagent_snapshot() else { panic!("snapshot") };
        assert_eq!(agents.len(), 1);
        assert_eq!(agents[0].status, shared::SubagentStatus::Done);
        assert!(messages.iter().any(|m| m.kind == "task") && messages.iter().any(|m| m.kind == "result"));
        std::fs::remove_dir_all(&ws).ok();
    }

    fn team_engine(ws: PathBuf, provider: Arc<MockProvider>, config: AppConfig) -> AgentEngine {
        let mut tools = ToolRegistry::with_builtins();
        tools.register(Arc::new(crate::subagents::AgentRunTool));
        tools.register(Arc::new(crate::subagents::AgentControlTool));
        AgentEngine::new(ws, config, provider, tools)
    }

    #[tokio::test]
    async fn handoff_passes_remaining_budget_and_manager_waits_for_the_chain() {
        let ws = temp_workspace("handoff");
        let call = |id: &str, name: &str, args: &str| ToolCall { id: id.into(), name: name.into(), arguments: args.into() };
        let brief = "Done: parsed config and found the bug in loader.rs line 40. Remaining: write the fix and a test.";
        let provider = Arc::new(MockProvider::new(vec![
            reply("", "", vec![call("c1", "agent_run", r#"{"name":"worker","task":"fix the loader","token_budget":100000}"#)], Usage::default()),
            reply("", "", vec![call("c2", "agent_control", &format!(r#"{{"action":"handoff","name":"finisher","text":"{brief}"}}"#))], Usage::default()),
            reply("Part one done.", "", vec![], Usage::default()),
            reply("Part two done.", "", vec![], Usage::default()),
            reply("Both parts finished.", "", vec![], Usage::default()),
        ]));
        let engine = team_engine(ws.clone(), provider.clone(), AppConfig::default());
        let answer = engine.run_turn("s1", "fix it").await.expect("turn ok");
        assert_eq!(answer, "Both parts finished.");

        let AgentEvent::Subagents { agents, messages, .. } = engine.subagent_snapshot() else { panic!("snapshot") };
        assert_eq!(agents.len(), 2);
        let (worker, finisher) = (&agents[0], &agents[1]);
        assert_eq!(worker.handed_off_to.as_deref(), Some(finisher.id.as_str()));
        assert!(finisher.task.contains("Handoff from `worker`") && finisher.task.contains("loader.rs"));
        assert!(finisher.token_budget <= 100_000 - 5_000, "successor only gets what is left");
        assert!(finisher.timeout_secs < worker.timeout_secs);
        assert!(agents.iter().all(|a| a.status == shared::SubagentStatus::Done));
        assert!(messages.iter().any(|m| m.kind == "handoff"));

        let seen = provider.seen_requests.read().await;
        let report = seen[4].messages.iter().rev().find(|m| m.role == MessageRole::Tool).expect("report");
        assert_eq!(report.content.matches("<agent ").count(), 2, "manager gets the whole chain");
        std::fs::remove_dir_all(&ws).ok();
    }

    #[tokio::test]
    async fn focus_mode_needs_a_contract_and_criteria_before_finishing() {
        let ws = temp_workspace("focus");
        let call = |id: &str, name: &str, args: &str| ToolCall { id: id.into(), name: name.into(), arguments: args.into() };
        let provider = Arc::new(MockProvider::new(vec![
            reply("", "", vec![call("c1", "write_file", r#"{"path":"game.txt","content":"v1"}"#)], Usage::default()),
            reply("", "", vec![call("c2", "focus", r#"{"action":"start","goal":"Create game file","kind":"coding","criteria":["game.txt exists"]}"#)], Usage::default()),
            reply("", "", vec![call("c3", "write_file", r#"{"path":"game.txt","content":"v1"}"#)], Usage::default()),
            reply("Done.", "", vec![], Usage::default()),
            reply("", "", vec![call("c4", "focus", r#"{"action":"check","index":1,"evidence":"wrote game.txt, write_file ok"}"#)], Usage::default()),
            reply("Game file created and verified.", "", vec![], Usage::default()),
        ]));
        let mut tools = ToolRegistry::with_builtins();
        tools.register(Arc::new(crate::focus::FocusTool));
        let engine = AgentEngine::new(ws.clone(), AppConfig::default(), provider.clone(), tools);
        engine.update_settings(None, None, None, Some(PermissionMode::FullAuto)).await.expect("perm");
        engine.set_agent_mode(AgentMode::Focus).await;

        let answer = engine.run_turn("s1", "make the game file").await.expect("turn");
        assert_eq!(answer, "Game file created and verified.");
        let seen = provider.seen_requests.read().await;
        let first_result = seen[1].messages.iter().rev().find(|m| m.role == MessageRole::Tool).expect("result");
        assert!(first_result.content.contains("first call `focus`"), "edit before the contract is refused");
        assert!(seen[4].messages.iter().any(|m| m.is_steering && m.content.contains("Unmet criteria")), "early 'Done.' is not accepted");
        assert!(seen[2].system.as_deref().unwrap_or_default().contains("FOCUS mode"));
        assert_eq!(engine.current_plan().await[0].status, shared::PlanStepStatus::Done, "criteria drive the dock");
        std::fs::remove_dir_all(&ws).ok();
    }

    #[tokio::test]
    async fn memory_is_recalled_in_a_new_chat_and_history_finds_old_work() {
        let ws = temp_workspace("continuity");
        let call = |id: &str, name: &str, args: &str| ToolCall { id: id.into(), name: name.into(), arguments: args.into() };
        let provider = Arc::new(MockProvider::new(vec![
            reply("", "", vec![call("m1", "memory", r#"{"action":"save","kind":"project","text":"Snake oyunu: canvas ile tarayıcı oyunu, dosya game/snake.js","tags":["snake"]}"#)], Usage::default()),
            reply("Kaydettim.", "", vec![], Usage::default()),
            reply("", "", vec![call("h1", "history", r#"{"action":"find","query":"snake oyunu"}"#)], Usage::default()),
            reply("Önceki sohbette Snake oyununu konuştuk.", "", vec![], Usage::default()),
        ]));
        let mut tools = ToolRegistry::with_builtins();
        tools.register(Arc::new(crate::memory::MemoryTool));
        tools.register(Arc::new(crate::history::HistoryTool));
        tools.register(Arc::new(crate::extensions::McpTool));
        tools.register(Arc::new(crate::extensions::SkillTool));
        let mut engine = AgentEngine::new(ws.clone(), AppConfig::default(), provider.clone(), tools);
        let dir = ws.join("home");
        engine.memory = Arc::new(crate::memory::MemoryStore::open(Some(dir.join("memory.json"))));

        engine.run_turn("s1", "Snake oyunu projemi hatırla").await.expect("turn 1");
        engine.switch_conversation(None).await.expect("new chat");
        engine.run_turn("s1", "snake oyununa devam edelim, nerede kalmıştık?").await.expect("turn 2");

        let seen = provider.seen_requests.read().await;
        let new_chat_prompt = &seen[2].messages.last().expect("prompt").content;
        assert!(new_chat_prompt.contains("<recalled_memory>") && new_chat_prompt.contains("game/snake.js"), "relevant memory recalled");
        assert!(seen[2].system.as_deref().unwrap_or_default().contains("<recent_chats>"), "earlier chat is listed");
        let found = seen[3].messages.iter().rev().find(|m| m.role == MessageRole::Tool).expect("history result");
        assert!(found.content.starts_with("chat 1") && found.content.contains("Snake oyunu projemi hatırla"));
        let shown = to_chat_messages(&engine.snapshot_messages().await);
        assert!(!shown.iter().any(|m| m.content.contains("<recalled_memory>")), "recall is hidden from the user view");
        std::fs::remove_dir_all(&ws).ok();
    }

    #[tokio::test]
    async fn failed_launch_refunds_the_reserved_budget() {
        let ws = temp_workspace("launch-refund");
        let mut config = AppConfig::default();
        config.models.push(ModelInfo {
            id: "remote".into(),
            provider: "ghost-provider".into(), // not configured: the engine cannot be built
            base_url: String::new(),
            api_key_env: None,
            context_window: 64_000,
            max_output_tokens: 4096,
            supports_thinking: false,
            default_effort: ThinkingLevel::Off,
        });
        let mut engine = team_engine(ws.clone(), Arc::new(MockProvider::new(vec![])), config)
            .with_deadline(std::time::Duration::from_secs(600));
        engine.agent_id = Some("ag-parent".into());
        engine.token_budget = AtomicU64::new(200_000);
        let (_tx, mut cancel) = watch::channel(false);
        let args = serde_json::json!({"name": "helper", "task": "use the remote model", "model": "remote", "token_budget": 50_000});
        let err = engine.run_agent_tool("agent_run", &args, &mut cancel).await.expect_err("provider missing");
        assert!(err.to_string().contains("not configured"));
        assert_eq!(engine.token_budget(), 200_000, "reserved tokens are returned");
        let AgentEvent::Subagents { agents, .. } = engine.subagent_snapshot() else { panic!("snapshot") };
        assert_eq!(agents[0].status, shared::SubagentStatus::Stopped, "no agent is left pending");
        std::fs::remove_dir_all(&ws).ok();
    }

    #[test]
    fn sub_agents_only_delegate_what_they_have_left() {
        let ws = temp_workspace("delegate-budget");
        let mut engine = team_engine(ws.clone(), Arc::new(MockProvider::new(vec![])), AppConfig::default())
            .with_deadline(std::time::Duration::from_secs(300));
        engine.agent_id = Some("ag1".into());
        engine.token_budget = AtomicU64::new(50_000);
        engine.tokens_used = AtomicU64::new(10_000);

        assert!(engine.allocate_for_child(Some(40_000), None).is_err(), "more than is left");
        assert!(engine.allocate_for_child(None, Some(3_600)).is_err(), "longer than its own deadline");
        let (budget, timeout) = engine.allocate_for_child(None, None).expect("defaults fit");
        assert_eq!(budget, Some(35_000), "50k - 10k used - 5k report reserve");
        assert!(timeout.is_some_and(|t| t <= 280));
        assert_eq!(engine.token_budget.load(Ordering::Relaxed), 15_000, "given tokens leave the parent");
        engine.refund_child(budget);
        assert_eq!(engine.token_budget.load(Ordering::Relaxed), 50_000);

        engine.agent_id = None;
        assert_eq!(engine.allocate_for_child(Some(900_000), None).expect("main"), (Some(900_000), None), "main passes user values through");
        std::fs::remove_dir_all(&ws).ok();
    }

    #[tokio::test]
    async fn child_settings_inherit_by_default_and_reject_unsupported_values() {
        let ws = temp_workspace("child-settings");
        let mut config = AppConfig::default();
        config.active_provider = "local".into();
        config.active_model = "big".into();
        config.effort = ThinkingLevel::High;
        let model = |id: &str, window: u64, thinking: bool| ModelInfo {
            id: id.into(),
            provider: "local".into(),
            base_url: String::new(),
            api_key_env: None,
            context_window: window,
            max_output_tokens: 4096,
            supports_thinking: thinking,
            default_effort: ThinkingLevel::Medium,
        };
        config.models = vec![model("big", 100_000, true), model("small", 32_000, false)];
        let engine = team_engine(ws.clone(), Arc::new(MockProvider::new(vec![])), config);

        let inherited = engine.resolve_child_settings(None, None, None).await.expect("defaults");
        assert_eq!(inherited, ("big".to_string(), ThinkingLevel::High, 100_000));
        let small = engine.resolve_child_settings(Some("small"), None, None).await.expect("fits model");
        assert_eq!(small, ("small".to_string(), ThinkingLevel::Off, 32_000), "window capped, inherited thinking dropped");
        assert!(engine.resolve_child_settings(Some("small"), Some(ThinkingLevel::High), None).await.is_err());
        assert!(engine.resolve_child_settings(None, None, Some(200_000)).await.is_err());
        assert!(engine.resolve_child_settings(None, None, Some(1_000)).await.is_err());
        assert!(engine.resolve_child_settings(Some("nope"), None, None).await.is_err());
        assert_eq!(engine.resolve_child_settings(None, Some(ThinkingLevel::Low), Some(50_000)).await.expect("custom").2, 50_000);

        // Saved settings sit between explicit values and inherited ones.
        let mut saved = shared::SubagentSettings::default();
        saved.model = Some("small".into());
        saved.context_window = Some(16_000);
        let AgentEvent::SubagentSettingsState { error: None, .. } = engine.update_subagent_settings(saved).await else { panic!("saved") };
        assert_eq!(engine.resolve_child_settings(None, None, None).await.expect("saved"), ("small".to_string(), ThinkingLevel::Off, 16_000));
        assert_eq!(engine.resolve_child_settings(Some("big"), None, None).await.expect("explicit wins").0, "big");
        let mut bad = shared::SubagentSettings::default();
        bad.model = Some("nope".into());
        let AgentEvent::SubagentSettingsState { error: Some(_), settings } = engine.update_subagent_settings(bad).await else { panic!("rejected") };
        assert_eq!(settings.model.as_deref(), Some("small"), "rejected update leaves saved settings");
        std::fs::remove_dir_all(&ws).ok();
    }

    #[test]
    fn plan_parser_keeps_a_single_active_step() {
        let steps = parse_plan_steps(&serde_json::json!({"steps":[
            {"title":"A","status":"in_progress"},
            {"title":"B","status":"in_progress"}
        ]}))
        .expect("valid plan");
        assert_eq!(steps[0].status, shared::PlanStepStatus::InProgress);
        assert_eq!(steps[1].status, shared::PlanStepStatus::Pending);
        assert!(parse_plan_steps(&serde_json::json!({"steps":[]})).is_err());
    }

    #[test]
    fn export_fence_outlasts_backticks_in_tool_output() {
        assert_eq!(code_fence("plain"), "```");
        assert_eq!(code_fence("a ```rust\nfn x(){}\n``` b"), "````");
        assert_eq!(code_fence("`````"), "``````");
    }

    #[tokio::test]
    async fn auto_compaction_counts_system_prompt_and_tools_reported_by_provider() {
        // Messages alone are tiny; the provider reports a prompt near the window
        // (system prompt + tool schemas), so the next turn must compact first.
        let big = Usage { input_tokens: 170_000, output_tokens: 10 };
        let provider = Arc::new(MockProvider::new(vec![
            reply("first answer", "", vec![], big),
            reply("Goal: keep going. Done: first answer.", "", vec![], Usage::default()),
            reply("second answer", "", vec![], Usage::default()),
        ]));
        let engine = engine_with(provider, ToolRegistry::new());
        {
            let mut msgs = engine.messages.write().await;
            for i in 0..3 {
                msgs.push(AgentMessage::user(format!("question {i}")));
                msgs.push(AgentMessage::assistant(format!("answer {i}"), vec![]));
            }
        }
        let mut rx = engine.subscribe();
        engine.run_turn("local", "one").await.expect("turn 1");
        engine.run_turn("local", "two").await.expect("turn 2");
        let mut auto = false;
        while let Ok(e) = rx.try_recv() {
            auto |= matches!(e, AgentEvent::ContextCompacted { auto: true, .. });
        }
        assert!(auto, "turn 2 must auto-compact using the provider-reported prompt size");
    }

    #[tokio::test]
    async fn compact_session_reduces_history_and_emits_event() {
        let provider = Arc::new(MockProvider::new(vec![reply(
            "Goal: build parser. Completed: lexer. Next: tests.",
            "",
            vec![],
            Usage::default(),
        )]));
        let engine = engine_with(provider, ToolRegistry::new());
        {
            let mut msgs = engine.messages.write().await;
            for i in 0..5 {
                msgs.push(AgentMessage::user(format!("user turn {i} with details about module {i}")));
                msgs.push(AgentMessage::assistant(
                    format!("assistant reply {i} explaining changes in detail"),
                    vec![],
                ));
            }
        }
        let mut rx = engine.subscribe();
        let ev = engine.compact_session(Some("keep parser state"), false).await.expect("compact");
        match ev {
            AgentEvent::ContextCompacted {
                before_messages,
                after_messages,
                auto,
                summary,
                ..
            } => {
                assert_eq!(before_messages, 10);
                assert!(after_messages < before_messages);
                assert!(!auto);
                assert!(summary.contains("parser"));
            }
            other => panic!("expected ContextCompacted, got {other:?}"),
        }
        let mut saw_compact = false;
        while let Ok(e) = rx.try_recv() {
            if matches!(e, AgentEvent::ContextCompacted { .. }) {
                saw_compact = true;
            }
        }
        assert!(saw_compact);
    }

    #[tokio::test]
    async fn mid_turn_steering_skips_unstarted_tools_and_redirects_next_round() {
        let ws = temp_workspace("steer");
        std::fs::write(ws.join("a.txt"), "hello").expect("seed a");
        std::fs::write(ws.join("b.txt"), "should-skip").expect("seed b");

        // Slow tool to give steering time to arrive between tool 1 and tool 2.
        struct SlowTool;
        impl crate::tools::Tool for SlowTool {
            fn name(&self) -> &str { "slow_step" }
            fn description(&self) -> &str { "pause briefly" }
            fn parameters_schema(&self) -> serde_json::Value { serde_json::json!({"type":"object"}) }
            fn is_mutating(&self) -> bool { false }
            fn execute<'a>(
                &'a self,
                _args: serde_json::Value,
                _ctx: ToolContext,
            ) -> Pin<Box<dyn Future<Output = Result<ToolOutcome, AgentError>> + Send + 'a>> {
                Box::pin(async {
                    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
                    Ok(ToolOutcome {
                        ok: true,
                        summary: "slow done".into(),
                        output: "step1-ok".into(),
                        diff: None,
                    })
                })
            }
        }

        let provider = Arc::new(MockProvider::new(vec![
            reply(
                "",
                "",
                vec![
                    ToolCall { id: "c1".into(), name: "slow_step".into(), arguments: "{}".into() },
                    ToolCall { id: "c2".into(), name: "write_file".into(), arguments: r#"{"path":"skipped.txt","content":"no"}"#.into() },
                ],
                Usage::default(),
            ),
            reply("redirected cleanly", "", vec![], Usage::default()),
        ]));
        let mut tools = ToolRegistry::with_builtins();
        tools.register(Arc::new(SlowTool));
        let engine = Arc::new(AgentEngine::new(ws.clone(), AppConfig::default(), provider.clone(), tools));
        engine.update_settings(None, None, None, Some(PermissionMode::FullAuto)).await.unwrap();
        let mut rx = engine.subscribe();

        let eng_bg = Arc::clone(&engine);
        let handle = tokio::spawn(async move { eng_bg.run_turn("s1", "do two steps").await });

        // Wait until slow_step starts, then steer mid-turn.
        let mut turn_id = String::new();
        let deadline = Instant::now() + std::time::Duration::from_secs(3);
        while Instant::now() < deadline {
            if let Ok(Ok(AgentEvent::ToolStarted { turn_id: tid, name, .. })) =
                tokio::time::timeout(std::time::Duration::from_millis(100), rx.recv()).await
            {
                if name == "slow_step" {
                    turn_id = tid;
                    break;
                }
            }
        }
        assert!(!turn_id.is_empty(), "slow_step should have started");
        engine.steer(&turn_id, "stop writing, just summarize".into()).await.expect("steer ok");

        let answer = handle.await.expect("join").expect("turn ok");
        assert_eq!(answer, "redirected cleanly");
        assert!(!ws.join("skipped.txt").exists(), "second tool call must have been skipped");

        // Second provider round saw both tool results (c1 ok, c2 skipped) + steering message!
        let seen = provider.seen_requests.read().await;
        assert_eq!(seen.len(), 2);
        let round2 = &seen[1].messages;
        assert!(round2.iter().any(|m| m.tool_call_id.as_deref() == Some("c2") && m.content.contains("Skipped due to user steering")));
        assert!(round2.iter().any(|m| m.role == MessageRole::User && m.is_steering && m.content == "stop writing, just summarize"));

        std::fs::remove_dir_all(&ws).ok();
    }

    #[tokio::test]
    async fn turn_checkpoints_rewind_restores_and_removes_files_and_persists_across_restarts() {
        let ws = temp_workspace("rewind-persist");
        let store_path = ws.join(".test-sessions.json");
        std::fs::write(ws.join("app.txt"), "original-v1\n").expect("seed");

        let provider = Arc::new(MockProvider::new(vec![
            // Turn 1: create brand new file `created.txt`
            reply(
                "",
                "",
                vec![ToolCall {
                    id: "c1".into(),
                    name: "write_file".into(),
                    arguments: r#"{"path":"created.txt","content":"fresh\n"}"#.into(),
                }],
                Usage::default(),
            ),
            reply("created file", "", vec![], Usage::default()),
            // Turn 2: edit `app.txt`
            reply(
                "",
                "",
                vec![ToolCall {
                    id: "c2".into(),
                    name: "edit_file".into(),
                    arguments: r#"{"path":"app.txt","old_text":"original-v1","new_text":"mutated-v2"}"#.into(),
                }],
                Usage::default(),
            ),
            reply("edited app", "", vec![], Usage::default()),
        ]));

        let engine = AgentEngine::new(
            ws.clone(),
            AppConfig::default(),
            provider,
            ToolRegistry::with_builtins(),
        )
        .with_session_store(store_path.clone());
        engine.update_settings(None, None, None, Some(PermissionMode::FullAuto)).await.unwrap();

        engine.run_turn("s1", "create created.txt").await.expect("turn 1");
        engine.run_turn("s1", "update app.txt").await.expect("turn 2");

        assert_eq!(std::fs::read_to_string(ws.join("app.txt")).unwrap(), "mutated-v2\n");
        assert!(ws.join("created.txt").exists());
        assert!(store_path.exists(), "session store must be written to disk");

        // Fork through turn 1 before rewinding, verifying branch isolation.
        engine.fork_conversation(Some(1)).await.expect("fork turn 1");
        assert_eq!(engine.checkpoint_infos().await.len(), 1);
        engine.switch_conversation(Some(0)).await.expect("back to chat 0");
        assert_eq!(engine.checkpoint_infos().await.len(), 2);

        // Simulate full agent restart by building a brand-new engine pointing to the same store!
        let restored_engine = AgentEngine::new(
            ws.clone(),
            AppConfig::default(),
            Arc::new(MockProvider::new(vec![])),
            ToolRegistry::with_builtins(),
        )
        .with_session_store(store_path.clone());
        assert!(restored_engine.checkpoint_infos().await.is_empty(), "a restart opens a fresh chat");
        restored_engine.switch_conversation(Some(0)).await.expect("earlier chats stay available");
        assert_eq!(restored_engine.checkpoint_infos().await.len(), 2);

        // Rewind Turn 2 -> app.txt reverts to original-v1, created.txt still exists!
        let ev2 = restored_engine.rewind_turn(2, true).await.expect("rewind turn 2");
        match ev2 {
            AgentEvent::TurnRewound { turn_index, restored_prompt, restored_files, checkpoints, .. } => {
                assert_eq!(turn_index, 2);
                assert_eq!(restored_prompt, "update app.txt");
                assert_eq!(restored_files, vec!["app.txt"]);
                assert_eq!(checkpoints.len(), 1);
            }
            other => panic!("expected TurnRewound, got {other:?}"),
        }
        assert_eq!(std::fs::read_to_string(ws.join("app.txt")).unwrap(), "original-v1\n");
        assert!(ws.join("created.txt").exists());

        // Rewind Turn 1 -> created.txt (which did not exist before Turn 1) is cleanly removed!
        let ev1 = restored_engine.rewind_turn(1, true).await.expect("rewind turn 1");
        match ev1 {
            AgentEvent::TurnRewound { restored_files, transcript, .. } => {
                assert_eq!(restored_files, vec!["created.txt"]);
                assert!(transcript.is_empty());
            }
            other => panic!("expected TurnRewound, got {other:?}"),
        }
        assert!(!ws.join("created.txt").exists());

        std::fs::remove_dir_all(&ws).ok();
    }

    #[test]
    fn extract_file_ops_separates_read_only_and_modified_files() {
        let msgs = vec![
            AgentMessage::assistant(
                "",
                vec![
                    ToolCall { id: "1".into(), name: "read_file".into(), arguments: r#"{"path":"a.rs"}"#.into() },
                    ToolCall { id: "2".into(), name: "read_file".into(), arguments: r#"{"path":"b.rs"}"#.into() },
                    ToolCall { id: "3".into(), name: "edit_file".into(), arguments: r#"{"path":"b.rs","old_text":"x","new_text":"y"}"#.into() },
                    ToolCall { id: "4".into(), name: "write_file".into(), arguments: r#"{"path":"c.rs","content":"hi"}"#.into() },
                ],
            ),
        ];
        let (read_only, modified) = extract_file_ops(&msgs);
        assert_eq!(read_only, vec!["a.rs"]);
        assert_eq!(modified, vec!["b.rs", "c.rs"]);
    }

    #[tokio::test]
    async fn retries_transient_429_before_tokens_and_succeeds() {
        use std::sync::atomic::AtomicUsize;

        struct FlakyProvider {
            calls: AtomicUsize,
        }
        impl Provider for FlakyProvider {
            fn kind(&self) -> &'static str {
                "openai_compat"
            }
            fn stream<'a>(
                &'a self,
                _req: &'a CompletionRequest,
                sink: tokio::sync::mpsc::UnboundedSender<StreamChunk>,
            ) -> Pin<Box<dyn Future<Output = Result<crate::types::AssistantReply, AgentError>> + Send + 'a>> {
                Box::pin(async move {
                    let n = self.calls.fetch_add(1, Ordering::SeqCst);
                    if n == 0 {
                        return Err(AgentError::Provider(
                            "HTTP 429 Too Many Requests [retry-after: 0]: rate limited".into(),
                        ));
                    }
                    let _ = sink.send(StreamChunk::TextDelta("recovered".into()));
                    Ok(reply("recovered", "", vec![], Usage::default()))
                })
            }
        }

        let provider = Arc::new(FlakyProvider { calls: AtomicUsize::new(0) });
        let engine = engine_with(provider.clone(), ToolRegistry::with_builtins());
        let mut rx = engine.subscribe();
        let answer = engine.run_turn("s1", "hello").await.expect("retry should recover");
        assert_eq!(answer, "recovered");
        assert_eq!(provider.calls.load(Ordering::SeqCst), 2);
        let mut saw_retry_status = false;
        while let Ok(ev) = rx.try_recv() {
            if matches!(ev, AgentEvent::StatusUpdate { ref phase, .. } if phase == "retrying") {
                saw_retry_status = true;
            }
        }
        assert!(saw_retry_status, "expected StatusUpdate phase=retrying");
    }

    #[tokio::test]
    async fn truncated_tool_call_is_refused_safely_and_recovers() {
        let ws = temp_workspace("truncated-tool");
        let mut truncated_reply = reply(
            "",
            "",
            vec![ToolCall {
                id: "tc-trunc".into(),
                name: "write_file".into(),
                arguments: r#"{"path":"broken.txt","content":"half"#.into(),
            }],
            Usage::default(),
        );
        truncated_reply.truncated = true;
        let provider = Arc::new(MockProvider::new(vec![
            truncated_reply,
            reply("reissued cleanly", "", vec![], Usage::default()),
        ]));
        let engine = AgentEngine::new(
            ws.clone(),
            AppConfig::default(),
            provider.clone(),
            ToolRegistry::with_builtins(),
        );
        engine.update_settings(None, None, None, Some(PermissionMode::FullAuto)).await.unwrap();
        let out = engine.run_turn("s1", "write file").await.expect("recovers on round 2");
        assert_eq!(out, "reissued cleanly");
        assert!(!ws.join("broken.txt").exists(), "truncated write_file must not execute");
        let seen = provider.seen_requests.read().await;
        assert_eq!(seen.len(), 2);
        let tool_msg = seen[1].messages.iter().find(|m| m.role == MessageRole::Tool).expect("tool error");
        assert!(tool_msg.content.contains("max_tokens"));
        std::fs::remove_dir_all(&ws).ok();
    }

    #[tokio::test]
    async fn parallel_read_only_tools_run_and_preserve_order() {
        let ws = temp_workspace("parallel-ro");
        std::fs::write(ws.join("a.txt"), "alpha\n").unwrap();
        std::fs::write(ws.join("b.txt"), "beta\n").unwrap();
        let provider = Arc::new(MockProvider::new(vec![
            reply(
                "",
                "",
                vec![
                    ToolCall { id: "r1".into(), name: "read_file".into(), arguments: r#"{"path":"a.txt"}"#.into() },
                    ToolCall { id: "r2".into(), name: "read_file".into(), arguments: r#"{"path":"b.txt"}"#.into() },
                ],
                Usage::default(),
            ),
            reply("read both", "", vec![], Usage::default()),
        ]));
        let engine = AgentEngine::new(
            ws.clone(),
            AppConfig::default(),
            provider.clone(),
            ToolRegistry::with_builtins(),
        );
        let out = engine.run_turn("s1", "read both").await.expect("parallel read succeeds");
        assert_eq!(out, "read both");
        let seen = provider.seen_requests.read().await;
        let tool_msgs: Vec<_> = seen[1].messages.iter().filter(|m| m.role == MessageRole::Tool).collect();
        assert_eq!(tool_msgs.len(), 2);
        assert_eq!(tool_msgs[0].tool_call_id.as_deref(), Some("r1"));
        assert!(tool_msgs[0].content.contains("alpha"));
        assert_eq!(tool_msgs[1].tool_call_id.as_deref(), Some("r2"));
        assert!(tool_msgs[1].content.contains("beta"));
        std::fs::remove_dir_all(&ws).ok();
    }

    #[tokio::test]
    async fn approval_request_includes_live_unified_diff_preview() {
        let ws = temp_workspace("approval-diff");
        std::fs::write(ws.join("demo.txt"), "line1\nold\nline3\n").unwrap();
        let provider = Arc::new(MockProvider::new(vec![
            reply(
                "",
                "",
                vec![ToolCall {
                    id: "e1".into(),
                    name: "edit_file".into(),
                    arguments: r#"{"path":"demo.txt","old_text":"old","new_text":"new"}"#.into(),
                }],
                Usage::default(),
            ),
            reply("edited", "", vec![], Usage::default()),
        ]));
        let engine = Arc::new(AgentEngine::new(
            ws.clone(),
            AppConfig::default(),
            provider,
            ToolRegistry::with_builtins(),
        ));
        // Default permission mode is Ask.
        let mut rx = engine.subscribe();
        let engine_bg = engine.clone();
        let approver = tokio::spawn(async move {
            while let Ok(ev) = rx.recv().await {
                if let AgentEvent::ApprovalRequest { request_id, diff, .. } = ev {
                    engine_bg.permissions().resolve(&request_id, shared::ApprovalDecision::ApproveOnce, "test");
                    return diff;
                }
            }
            None
        });
        let out = engine.run_turn("s1", "edit demo").await.expect("approved edit succeeds");
        assert_eq!(out, "edited");
        let preview_diff = approver.await.unwrap().expect("expected non-None diff preview");
        assert!(preview_diff.contains("-old"), "diff preview should show removed line");
        assert!(preview_diff.contains("+new"), "diff preview should show added line");
        std::fs::remove_dir_all(&ws).ok();
    }

    #[tokio::test]
    async fn inline_bash_context_inspector_and_markdown_export_work() {
        let ws = temp_workspace("inline-ctx-export");
        let engine = AgentEngine::new(
            ws.clone(),
            AppConfig::default(),
            Arc::new(MockProvider::new(vec![])),
            ToolRegistry::with_builtins(),
        );

        // `!!cmd` runs cleanly without adding to LLM transcript.
        let ev_local = engine
            .run_inline_bash("echo local-only-check", false)
            .await
            .expect("local inline bash");
        match ev_local {
            AgentEvent::InlineBashResult { ok, output, included_in_context, .. } => {
                assert!(ok);
                assert!(!included_in_context);
                assert!(output.contains("local-only-check"));
            }
            other => panic!("unexpected event: {other:?}"),
        }
        assert!(engine.messages.read().await.is_empty());

        // `!cmd` injects formatted output into transcript.
        let ev_ctx = engine
            .run_inline_bash("echo injected-check", true)
            .await
            .expect("context inline bash");
        match ev_ctx {
            AgentEvent::InlineBashResult { ok, included_in_context, .. } => {
                assert!(ok);
                assert!(included_in_context);
            }
            other => panic!("unexpected event: {other:?}"),
        }
        assert_eq!(engine.messages.read().await.len(), 1);

        // Inspect context reports non-zero breakdown.
        match engine.inspect_context().await {
            AgentEvent::ContextBreakdown {
                total_tokens,
                system_tokens,
                tools_tokens,
                user_tokens,
                message_count,
                ..
            } => {
                assert_eq!(message_count, 1);
                assert!(system_tokens > 0 && tools_tokens > 0 && user_tokens > 0);
                assert_eq!(total_tokens, system_tokens + tools_tokens + user_tokens);
            }
            other => panic!("expected ContextBreakdown, got {other:?}"),
        }

        // Export session writes Markdown file cleanly inside workspace.
        match engine.export_session(Some("exports/chat.md")).await.expect("export") {
            AgentEvent::SessionExported { markdown, saved_path, .. } => {
                assert_eq!(saved_path.as_deref(), Some("exports/chat.md"));
                assert!(markdown.contains("injected-check"));
            }
            other => panic!("expected SessionExported, got {other:?}"),
        }
        assert!(ws.join("exports").join("chat.md").is_file());
        std::fs::remove_dir_all(&ws).ok();
    }
}