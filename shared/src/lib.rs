//! Shared protocol types for the remote-controlled Rust coding agent.
//!
//! Every WebSocket and REST frame is plain JSON. The two wire enums
//! ([`ClientMessage`] and [`AgentEvent`]) are internally tagged with a
//! `"type"` field and snake_case variant names, so a frame on the wire
//! looks like `{"type": "send_prompt", "session_id": "s1", "text": "hi"}`.
//!
//! This crate is the single source of truth for the protocol: the local
//! agent, the relay server, the web dashboard and the Android app all
//! speak exactly these types.

use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Core enums
// ---------------------------------------------------------------------------

/// Explicit reasoning effort, mapped per provider by the agent's provider
/// layer (Anthropic thinking budget or OpenAI-compatible reasoning_effort).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingLevel {
    Off,
    Low,
    Medium,
    High,
    Xhigh,
}

/// Permission gate modes for tool execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionMode {
    /// Only read/search/list tools; writes and shell denied.
    ReadOnly,
    /// Reads auto-approved; writes, shell and mutating MCP ask. Default.
    Ask,
    /// Workspace file edits auto-approved; shell and external paths ask.
    AutoEdit,
    /// All workspace tools auto-approved (subject to a hard denylist).
    FullAuto,
}

/// A client's decision on a pending tool approval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalDecision {
    ApproveOnce,
    ApproveForSession,
    Deny,
}

/// Streaming channel produced by a running tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputStream {
    Stdout,
    Stderr,
}

/// Live/offline presence of a paired machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceStatus {
    Online,
    Offline,
}

/// Role of a chat message in a session transcript.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MessageRole {
    System,
    User,
    Assistant,
    Tool,
}

/// Transport of an MCP server.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpTransport {
    /// Newline-delimited JSON-RPC 2.0 over a child process.
    Stdio,
    /// Streamable HTTP MCP endpoint.
    Http,
    /// Server-Sent Events MCP endpoint.
    Sse,
}

/// Management action for an MCP server.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpActionKind {
    Add,
    Remove,
    Enable,
    Disable,
    Test,
}

/// Management action for a skill.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkillActionKind {
    Install,
    Remove,
    Enable,
    Disable,
}

// ---------------------------------------------------------------------------
// Session state DTOs
// ---------------------------------------------------------------------------

/// Operational workflow mode: Build (full edits) vs Plan (read-only planning).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentMode {
    #[default]
    Build,
    Plan,
    /// Locked onto one task until its completion criteria are met.
    Focus,
}

/// Status of one step in the agent's live execution plan.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanStepStatus {
    #[default]
    Pending,
    InProgress,
    Done,
    Blocked,
}

/// One step in the agent's live step-by-step execution checklist.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanStep {
    pub title: String,
    pub status: PlanStepStatus,
}

/// Lifecycle of a sub-agent.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubagentStatus {
    /// Created and waiting for a free run slot.
    #[default]
    Pending,
    Running,
    Done,
    Stopped,
    Failed,
}

/// One node of the sub-agent tree. `parent_id` is `None` for agents started
/// by the main agent or the user.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubagentInfo {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_id: Option<String>,
    pub name: String,
    pub task: String,
    /// Shared work room; agents in the same room can message each other.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub room: Option<String>,
    pub model: String,
    pub effort: ThinkingLevel,
    pub status: SubagentStatus,
    pub depth: u8,
    pub tokens_used: u64,
    pub token_budget: u64,
    pub timeout_secs: u64,
    /// Context window this agent works with (at most the model's).
    #[serde(default)]
    pub context_window: u64,
    /// Successor that took over the remaining work, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handed_off_to: Option<String>,
    /// Latest tool or phase, e.g. `read_file src/main.rs`.
    #[serde(default)]
    pub activity: String,
    /// First part of the latest result or error.
    #[serde(default)]
    pub result: String,
    /// Unix milliseconds of the latest run start / end.
    pub started_at: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<u64>,
    pub runs: u32,
    /// Files this agent currently holds for editing.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<String>,
}

/// Saved sub-agent defaults (`~/.codeagent/subagents.json`). Precedence:
/// values in a task request > these settings > factory defaults
/// (`SubagentSettings::default()`). `None` means "inherit from the caller".
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SubagentSettings {
    pub model: Option<String>,
    pub effort: Option<ThinkingLevel>,
    pub context_window: Option<u64>,
    pub token_budget: u64,
    pub timeout_secs: u64,
    /// Sub-agents running at once across the whole tree.
    pub max_running: u32,
    /// How deep agents may delegate (1 = only the main agent starts agents).
    pub max_depth: u8,
    /// Active agents allowed in one work room.
    pub room_max_agents: u32,
    pub max_messages_per_run: u32,
    pub max_handoffs: u32,
    /// Provider/tool rounds per sub-agent run.
    pub max_rounds: u32,
}

impl Default for SubagentSettings {
    fn default() -> Self {
        Self {
            model: None,
            effort: None,
            context_window: None,
            token_budget: 300_000,
            timeout_secs: 600,
            max_running: 4,
            max_depth: 2,
            room_max_agents: 3,
            max_messages_per_run: 25,
            max_handoffs: 3,
            max_rounds: 30,
        }
    }
}

/// One long-term memory about the user (read-only view for clients).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryItem {
    pub id: u32,
    pub kind: String,
    pub text: String,
    pub updated: u64,
}

/// One item on a work room's shared task board.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoomTask {
    pub id: u32,
    pub title: String,
    /// `open`, `claimed` or `done`.
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner: Option<String>,
    #[serde(default)]
    pub result: String,
}

/// Shared state of a work room: goal, task board and shared notes.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoomInfo {
    pub name: String,
    #[serde(default)]
    pub goal: String,
    #[serde(default)]
    pub tasks: Vec<RoomTask>,
    /// Findings, code pointers and results shared with the room.
    #[serde(default)]
    pub notes: Vec<SubagentMessage>,
}

/// Task, context, message or result handed between agents. `from`/`to` are
/// agent ids, `main`, `user` or `room:<name>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubagentMessage {
    pub from: String,
    pub to: String,
    pub kind: String,
    pub text: String,
    pub at: u64,
}

fn default_true() -> bool {
    true
}

fn is_false(value: &bool) -> bool {
    !*value
}

/// Per-model metadata used by model pickers and the provider layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    pub provider: String,
    pub base_url: String,
    /// Name of the environment variable holding the API key, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    pub context_window: u64,
    pub max_output_tokens: u64,
    pub supports_thinking: bool,
    pub default_effort: ThinkingLevel,
}

/// Safe public summary of a configured LLM provider (never carries raw secret keys).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProviderInfo {
    pub name: String,
    pub display_name: String,
    pub kind: String,
    pub base_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    pub requires_key: bool,
    pub configured: bool,
    pub active: bool,
    pub models: Vec<ModelInfo>,
}

/// One installed skill (global or project).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkillInfo {
    pub name: String,
    pub description: String,
    pub enabled: bool,
    /// Filesystem path of the skill's SKILL.md.
    pub path: String,
}

/// One Markdown prompt template (`~/.codeagent/prompts/*.md` or `<workspace>/.codeagent/prompts/*.md`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptTemplateInfo {
    /// Slash command name without leading `/` (file stem).
    pub name: String,
    /// Short description from frontmatter or first non-empty line.
    pub description: String,
    /// Origin scope (`"global"` or `"project"`).
    pub source: String,
}

/// One configured MCP server.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McpServerInfo {
    pub name: String,
    pub transport: McpTransport,
    /// Command line for stdio, endpoint URL for http/sse.
    pub target: String,
    pub enabled: bool,
    pub description: String,
    pub tool_count: u32,
}

/// A tool execution waiting for a user decision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PendingApproval {
    pub request_id: String,
    pub tool_name: String,
    pub summary: String,
    pub details: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diff: Option<String>,
}

/// One message in the session transcript.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: MessageRole,
    pub content: String,
    #[serde(default, skip_serializing_if = "is_false")]
    pub is_steering: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
}

/// Aggregate token and speed telemetry for the active session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionStats {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub tokens_per_sec: f64,
    pub turns: u64,
}

/// Management action for local/remote model files and selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelActionKind {
    List,
    Download,
    Delete,
    Activate,
}

/// One local model file on the agent machine (e.g. GGUF / pack).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelFileInfo {
    pub name: String,
    pub path: String,
    pub size_bytes: u64,
    pub active: bool,
}

/// Summary of a rewindable turn checkpoint (prompt + files mutated during that turn).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnCheckpointInfo {
    /// 1-based user turn number within the active conversation.
    pub turn_index: usize,
    /// First-line preview of the user prompt that started this turn.
    pub prompt: String,
    /// Workspace-relative paths created or edited during this turn.
    #[serde(default)]
    pub files: Vec<String>,
}

// ---------------------------------------------------------------------------
// WebSocket wire protocol
// ---------------------------------------------------------------------------

/// Client -> Agent messages (Web dashboard, Android app, TUI bridge).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientMessage {
    /// Start an agent turn with a user prompt.
    SendPrompt { session_id: String, text: String },
    /// Ajanın araç ayarlarını, proje güvenini ve hook listesini iste.
    AgentSettingsRequest,
    /// Web sitesinde bağlı hesaplar değişti: ajan listeyi sunucudan yeniden çeksin.
    RefreshConnectors,
    /// Araç ayarlarını (`[tools]`) kısmen güncelle; yalnızca verilen alanlar değişir.
    UpdateToolSettings { settings: serde_json::Value },
    /// Çalışma klasörünü güvenilir / güvenilmez işaretle.
    SetProjectTrust { trusted: bool },
    /// Cancel the currently running turn.
    CancelTurn { session_id: String },
    /// Resolve a pending approval request.
    ApprovalDecision { request_id: String, decision: ApprovalDecision },
    /// Live-switch provider / model / effort / permission mode / agent mode / auto-compact.
    UpdateSettings {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        provider: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        effort: Option<ThinkingLevel>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        permission_mode: Option<PermissionMode>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        agent_mode: Option<AgentMode>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        auto_compact: Option<bool>,
    },
    /// Manage MCP servers.
    McpAction {
        action: McpActionKind,
        name: String,
        /// Server config for `add`; omitted otherwise.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        config: Option<serde_json::Value>,
    },
    /// Manage skills.
    SkillAction {
        action: SkillActionKind,
        name: String,
        /// Install source (URL or git repo) for `install`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source: Option<String>,
    },
    /// Manage local model files (list, download from URL/HF, delete, activate).
    ModelAction {
        action: ModelActionKind,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        url: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        filename: Option<String>,
    },
    /// Execute a shell command directly from Web/Android remote terminal.
    TerminalExec {
        command: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cwd: Option<String>,
    },
    /// Configure a provider's API key, base URL, active model, or effort level.
    ConfigureProvider {
        provider: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        api_key: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        base_url: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        effort: Option<ThinkingLevel>,
    },
    /// Request the full provider catalog and key configuration status.
    ListProviders,
    /// Live-fetch available models directly from a provider's API (verifying API key if given).
    FetchProviderModels {
        provider: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        api_key: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        base_url: Option<String>,
    },
    /// Remove saved credentials for a provider.
    DisconnectProvider { provider: String },
    /// Compact older conversation turns into a concise context summary.
    CompactSession {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        focus: Option<String>,
    },
    /// An omitted ID starts a new conversation on this agent.
    SwitchConversation { id: Option<usize> },
    /// Branch the active conversation through N turns (all when omitted).
    ForkConversation {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        turns: Option<usize>,
    },
    /// Inject mid-turn user steering into the active turn, skipping unstarted tools.
    SteerTurn { turn_id: String, text: String },
    /// Rewind the active conversation to before `turn_index` (1-based), optionally restoring edited files.
    RewindTurn {
        turn_index: usize,
        #[serde(default = "default_true")]
        restore_files: bool,
    },
    /// Fuzzy-list workspace files for `@file` mention autocomplete.
    ListWorkspaceFiles {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        query: Option<String>,
    },
    /// Execute an inline shell command (`!cmd` injects output into context, `!!cmd` does not).
    RunInlineBash {
        command: String,
        #[serde(default = "default_true")]
        include_in_context: bool,
    },
    /// Request a detailed token breakdown of the active context window.
    InspectContext,
    /// Export the active conversation to Markdown.
    ExportSession,
    /// Clear active session conversation history.
    ClearSession,
    /// Request a full state snapshot resync.
    SyncState,
    /// List every known sub-agent.
    ListSubagents,
    /// Stop a running or pending sub-agent and its descendants.
    StopSubagent { id: String },
    /// Resume a finished or paused sub-agent, optionally with a new task and time limit.
    RerunSubagent {
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        task: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        timeout_secs: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        token_budget: Option<u64>,
    },
    /// Send an instruction to a sub-agent (`id`) or a whole room (`room:<name>`).
    MessageSubagent { to: String, text: String },
    /// Change a sub-agent's limits; applies at once if it is running.
    AdjustSubagent {
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        token_budget: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        timeout_secs: Option<u64>,
    },
    /// Read, replace or reset the saved sub-agent defaults.
    GetSubagentSettings,
    /// List long-term memory, or delete one item (the user's own data).
    ListMemories,
    ForgetMemory { id: u32 },
    UpdateSubagentSettings { settings: SubagentSettings },
    ResetSubagentSettings,
}

/// Agent -> Clients broadcast events (local TUI, Web dashboard, Android).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    /// Full session state; sent on connect and on `sync_state`.
    StateSnapshot {
        workspace: String,
        provider: String,
        model: String,
        effort: ThinkingLevel,
        permission_mode: PermissionMode,
        #[serde(default)]
        agent_mode: AgentMode,
        #[serde(default = "default_true")]
        auto_compact: bool,
        #[serde(default)]
        context_window: u64,
        #[serde(default)]
        estimated_context_tokens: u64,
        #[serde(default)]
        plan: Vec<PlanStep>,
        skills: Vec<SkillInfo>,
        mcp_servers: Vec<McpServerInfo>,
        pending_approvals: Vec<PendingApproval>,
        messages: Vec<ChatMessage>,
        stats: SessionStats,
    },
    Conversations {
        active: usize,
        titles: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        transcript: Option<Vec<ChatMessage>>,
        plan: Vec<PlanStep>,
        estimated_tokens: u64,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        checkpoints: Vec<TurnCheckpointInfo>,
    },
    /// Lifecycle event for mid-turn steering (`status`: `"queued"`, `"applied"`, `"returned"`).
    Steering {
        turn_id: String,
        text: String,
        status: String,
    },
    /// Rewindable turn checkpoints for the active conversation.
    Checkpoints { items: Vec<TurnCheckpointInfo> },
    /// Emitted after rewinding a conversation (and optionally restoring workspace files).
    TurnRewound {
        turn_index: usize,
        restored_prompt: String,
        #[serde(default)]
        restored_files: Vec<String>,
        transcript: Vec<ChatMessage>,
        plan: Vec<PlanStep>,
        estimated_tokens: u64,
        #[serde(default)]
        checkpoints: Vec<TurnCheckpointInfo>,
    },
    /// Workspace file matches for `@file` fuzzy mention autocomplete.
    WorkspaceFiles { query: String, files: Vec<String> },
    /// Available Markdown prompt templates (`/name [args]`).
    PromptTemplates { items: Vec<PromptTemplateInfo> },
    /// Result of an inline `!cmd` or `!!cmd` user shell command.
    InlineBashResult {
        command: String,
        ok: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        exit_code: Option<i32>,
        output: String,
        included_in_context: bool,
    },
    /// Token breakdown of the active session context window (`/context`).
    ContextBreakdown {
        context_window: u64,
        total_tokens: u64,
        system_tokens: u64,
        tools_tokens: u64,
        user_tokens: u64,
        assistant_tokens: u64,
        tool_result_tokens: u64,
        message_count: usize,
        auto_compact: bool,
        threshold_tokens: u64,
    },
    /// Markdown export of the active conversation (`/export`).
    SessionExported {
        title: String,
        markdown: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        saved_path: Option<String>,
    },
    TurnStarted { session_id: String, turn_id: String },
    ThinkingDelta { turn_id: String, text: String },
    ContentDelta { turn_id: String, text: String },
    ToolStarted { turn_id: String, call_id: String, name: String, args_preview: String },
    ToolOutput { turn_id: String, call_id: String, stream: OutputStream, chunk: String },
    ToolFinished {
        turn_id: String,
        call_id: String,
        ok: bool,
        summary: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        diff: Option<String>,
    },
    ApprovalRequest {
        request_id: String,
        tool_name: String,
        summary: String,
        details: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        diff: Option<String>,
    },
    ApprovalResolved { request_id: String, decision: ApprovalDecision, decided_by: String },
    TurnFinished {
        turn_id: String,
        prompt_tokens: u64,
        completion_tokens: u64,
        tokens_per_sec: f64,
    },
    /// Snapshot of local model files and configured models on the agent host.
    ModelFilesList {
        models_dir: String,
        files: Vec<ModelFileInfo>,
        available_models: Vec<ModelInfo>,
    },
    /// Streaming download progress for a model file fetched onto the agent host.
    ModelDownloadProgress {
        filename: String,
        downloaded_bytes: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        total_bytes: Option<u64>,
        done: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    },
    /// Safe catalog of providers, models, and key configuration state.
    ProvidersList {
        providers: Vec<ProviderInfo>,
        active_provider: String,
        active_model: String,
        effort: ThinkingLevel,
    },
    /// Result of live-fetching models from a provider's remote or local API.
    ProviderModelsFetched {
        provider: String,
        models: Vec<ModelInfo>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    },
    /// Live update to the agent's step-by-step execution checklist.
    PlanUpdated { steps: Vec<PlanStep> },
    /// A sub-agent was created or changed state, tokens or activity.
    SubagentUpdated { agent: SubagentInfo },
    /// Live message between agents, the main agent, the user or a room.
    SubagentTransfer { message: SubagentMessage },
    /// Full sub-agent list, rooms and recent messages (answer to `list_subagents`).
    Subagents {
        agents: Vec<SubagentInfo>,
        messages: Vec<SubagentMessage>,
        #[serde(default)]
        rooms: Vec<RoomInfo>,
    },
    /// Long-term memory as stored on the computer.
    Memories { items: Vec<MemoryItem> },
    /// A work room's goal, board or notes changed.
    RoomUpdated { room: RoomInfo },
    /// Saved sub-agent defaults as stored on disk. `error` is set when an
    /// update was rejected (the settings shown are then the unchanged ones).
    SubagentSettingsState {
        settings: SubagentSettings,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    },
    /// Notification emitted after automatic or manual context compaction.
    ContextCompacted {
        before_messages: usize,
        after_messages: usize,
        before_tokens: u64,
        after_tokens: u64,
        auto: bool,
        summary: String,
    },
    /// Live progress update for phases that emit no text tokens (e.g. streaming
    /// large tool call JSON arguments or connecting to a provider).
    StatusUpdate {
        turn_id: String,
        phase: String,
        detail: String,
    },
    ErrorEvent { message: String },
    /// Ajan ayarları: araç ayarları, proje güveni, hook'lar ve talimat dosyaları.
    AgentSettings {
        tools: serde_json::Value,
        trusted: bool,
        has_project_automation: bool,
        hooks: Vec<String>,
        instruction_files: Vec<String>,
        version: String,
    },
    Notification { id: String, title: String, body: String },
}

// ---------------------------------------------------------------------------
// REST DTOs (auth, pairing, devices)
// ---------------------------------------------------------------------------

/// Body of POST /api/auth/register and POST /api/auth/login.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Credentials {
    pub username: String,
    pub password: String,
}

/// Successful login/register response carrying a signed JWT.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuthResponse {
    pub token: String,
    pub username: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub email: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avatar_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_provider: Option<String>,
}

/// Body of POST /api/pair/init sent by the local agent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairInitRequest {
    pub hostname: String,
    pub os: String,
    pub workspace_path: String,
    pub agent_version: String,
}

/// Response of POST /api/pair/init: QR payload, clickable web link, and short code.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairInitResponse {
    pub pair_id: String,
    pub short_code: String,
    pub qr_payload: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pair_url: Option<String>,
    /// Lifetime of the pairing session in seconds.
    pub expires_in: u64,
}

/// Body of POST /api/pair/claim sent by an authenticated user client.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairClaimRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pair_id: Option<String>,
    pub short_code: String,
}

/// Device binding result pushed to the waiting agent after a claim.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairClaimResult {
    pub device_id: String,
    pub device_token: String,
}

/// One entry of GET /api/devices.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceInfo {
    pub device_id: String,
    pub hostname: String,
    pub os: String,
    pub workspace_path: String,
    pub status: DeviceStatus,
    pub active_model: String,
    pub effort: ThinkingLevel,
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use serde::de::DeserializeOwned;
    use serde_json::json;

    /// Serialize then deserialize; assert the value survives unchanged.
    fn roundtrip<T>(value: &T) -> T
    where
        T: Serialize + DeserializeOwned + PartialEq + std::fmt::Debug,
    {
        let text = serde_json::to_string(value).expect("serialize must succeed");
        let back: T = serde_json::from_str(&text).expect("deserialize must succeed");
        assert_eq!(*value, back, "roundtrip changed value: {text}");
        back
    }

    /// Assert the exact wire JSON (field order follows declaration order).
    fn assert_wire<T: Serialize>(value: &T, expected: &str) {
        let text = serde_json::to_string(value).expect("serialize must succeed");
        assert_eq!(text, expected);
    }

    #[test]
    fn thinking_level_wire_format() {
        let cases = [
            (ThinkingLevel::Off, "\"off\""),
            (ThinkingLevel::Low, "\"low\""),
            (ThinkingLevel::Medium, "\"medium\""),
            (ThinkingLevel::High, "\"high\""),
            (ThinkingLevel::Xhigh, "\"xhigh\""),
        ];
        for (level, wire) in cases {
            assert_eq!(serde_json::to_string(&level).expect("serialize"), wire);
            let back: ThinkingLevel = serde_json::from_str(wire).expect("deserialize");
            assert_eq!(back, level);
        }
    }

    #[test]
    fn permission_mode_wire_format() {
        let cases = [
            (PermissionMode::ReadOnly, "\"read_only\""),
            (PermissionMode::Ask, "\"ask\""),
            (PermissionMode::AutoEdit, "\"auto_edit\""),
            (PermissionMode::FullAuto, "\"full_auto\""),
        ];
        for (mode, wire) in cases {
            assert_eq!(serde_json::to_string(&mode).expect("serialize"), wire);
            let back: PermissionMode = serde_json::from_str(wire).expect("deserialize");
            assert_eq!(back, mode);
        }
    }

    #[test]
    fn approval_decision_wire_format() {
        let cases = [
            (ApprovalDecision::ApproveOnce, "\"approve_once\""),
            (ApprovalDecision::ApproveForSession, "\"approve_for_session\""),
            (ApprovalDecision::Deny, "\"deny\""),
        ];
        for (decision, wire) in cases {
            assert_eq!(serde_json::to_string(&decision).expect("serialize"), wire);
            let back: ApprovalDecision = serde_json::from_str(wire).expect("deserialize");
            assert_eq!(back, decision);
        }
    }

    #[test]
    fn simple_enum_wire_formats() {
        let streams = [
            (OutputStream::Stdout, "\"stdout\""),
            (OutputStream::Stderr, "\"stderr\""),
        ];
        for (stream, wire) in streams {
            assert_eq!(serde_json::to_string(&stream).expect("serialize"), wire);
            assert_eq!(
                serde_json::from_str::<OutputStream>(wire).expect("deserialize"),
                stream
            );
        }

        let statuses = [
            (DeviceStatus::Online, "\"online\""),
            (DeviceStatus::Offline, "\"offline\""),
        ];
        for (status, wire) in statuses {
            assert_eq!(serde_json::to_string(&status).expect("serialize"), wire);
            assert_eq!(
                serde_json::from_str::<DeviceStatus>(wire).expect("deserialize"),
                status
            );
        }

        let roles = [
            (MessageRole::System, "\"system\""),
            (MessageRole::User, "\"user\""),
            (MessageRole::Assistant, "\"assistant\""),
            (MessageRole::Tool, "\"tool\""),
        ];
        for (role, wire) in roles {
            assert_eq!(serde_json::to_string(&role).expect("serialize"), wire);
            assert_eq!(
                serde_json::from_str::<MessageRole>(wire).expect("deserialize"),
                role
            );
        }

        let transports = [
            (McpTransport::Stdio, "\"stdio\""),
            (McpTransport::Http, "\"http\""),
            (McpTransport::Sse, "\"sse\""),
        ];
        for (transport, wire) in transports {
            assert_eq!(serde_json::to_string(&transport).expect("serialize"), wire);
            assert_eq!(
                serde_json::from_str::<McpTransport>(wire).expect("deserialize"),
                transport
            );
        }

        let mcp_actions = [
            (McpActionKind::Add, "\"add\""),
            (McpActionKind::Remove, "\"remove\""),
            (McpActionKind::Enable, "\"enable\""),
            (McpActionKind::Disable, "\"disable\""),
            (McpActionKind::Test, "\"test\""),
        ];
        for (action, wire) in mcp_actions {
            assert_eq!(serde_json::to_string(&action).expect("serialize"), wire);
            assert_eq!(
                serde_json::from_str::<McpActionKind>(wire).expect("deserialize"),
                action
            );
        }

        let skill_actions = [
            (SkillActionKind::Install, "\"install\""),
            (SkillActionKind::Remove, "\"remove\""),
            (SkillActionKind::Enable, "\"enable\""),
            (SkillActionKind::Disable, "\"disable\""),
        ];
        for (action, wire) in skill_actions {
            assert_eq!(serde_json::to_string(&action).expect("serialize"), wire);
            assert_eq!(
                serde_json::from_str::<SkillActionKind>(wire).expect("deserialize"),
                action
            );
        }
    }

    #[test]
    fn client_message_roundtrip() {
        let messages = vec![
            ClientMessage::SendPrompt {
                session_id: "s1".into(),
                text: "fix the bug".into(),
            },
            ClientMessage::CancelTurn {
                session_id: "s1".into(),
            },
            ClientMessage::ApprovalDecision {
                request_id: "r1".into(),
                decision: ApprovalDecision::ApproveOnce,
            },
            ClientMessage::UpdateSettings {
                provider: Some("strata".into()),
                model: Some("qwen4-35b-a3b-ud-iq4_xs".into()),
                effort: Some(ThinkingLevel::Xhigh),
                permission_mode: Some(PermissionMode::FullAuto),
                agent_mode: Some(AgentMode::Plan),
                auto_compact: Some(false),
            },
            ClientMessage::UpdateSettings {
                provider: None,
                model: None,
                effort: None,
                permission_mode: None,
                agent_mode: None,
                auto_compact: None,
            },
            ClientMessage::McpAction {
                action: McpActionKind::Add,
                name: "context7".into(),
                config: Some(json!({"command": "node", "args": ["server.js"]})),
            },
            ClientMessage::McpAction {
                action: McpActionKind::Test,
                name: "context7".into(),
                config: None,
            },
            ClientMessage::SkillAction {
                action: SkillActionKind::Install,
                name: "my-skill".into(),
                source: Some("https://example.com/skill".into()),
            },
            ClientMessage::SkillAction {
                action: SkillActionKind::Enable,
                name: "my-skill".into(),
                source: None,
            },
            ClientMessage::ConfigureProvider {
                provider: "anthropic".into(),
                api_key: Some("sk-ant-test".into()),
                base_url: None,
                model: Some("claude-sonnet-4-5".into()),
                effort: Some(ThinkingLevel::High),
            },
            ClientMessage::ListProviders,
            ClientMessage::FetchProviderModels {
                provider: "openai".into(),
                api_key: Some("sk-test".into()),
                base_url: None,
            },
            ClientMessage::DisconnectProvider {
                provider: "openai".into(),
            },
            ClientMessage::CompactSession {
                focus: Some("keep file paths".into()),
            },
            ClientMessage::SwitchConversation { id: Some(1) },
            ClientMessage::ForkConversation { turns: Some(2) },
            ClientMessage::SteerTurn {
                turn_id: "turn-1".into(),
                text: "use tests instead".into(),
            },
            ClientMessage::RewindTurn {
                turn_index: 2,
                restore_files: true,
            },
            ClientMessage::ListWorkspaceFiles {
                query: Some("engine".into()),
            },
            ClientMessage::SyncState,
        ];
        for message in &messages {
            roundtrip(message);
        }
    }

    #[test]
    fn agent_event_roundtrip() {
        let events = vec![
            AgentEvent::TurnStarted {
                session_id: "s1".into(),
                turn_id: "t1".into(),
            },
            AgentEvent::ThinkingDelta {
                turn_id: "t1".into(),
                text: "hmm".into(),
            },
            AgentEvent::ContentDelta {
                turn_id: "t1".into(),
                text: "here is the fix".into(),
            },
            AgentEvent::ToolStarted {
                turn_id: "t1".into(),
                call_id: "c1".into(),
                name: "read_file".into(),
                args_preview: "{\"path\": \"src/main.rs\"}".into(),
            },
            AgentEvent::ToolOutput {
                turn_id: "t1".into(),
                call_id: "c1".into(),
                stream: OutputStream::Stdout,
                chunk: "line one\n".into(),
            },
            AgentEvent::ToolOutput {
                turn_id: "t1".into(),
                call_id: "c1".into(),
                stream: OutputStream::Stderr,
                chunk: "warning: unused".into(),
            },
            AgentEvent::ToolFinished {
                turn_id: "t1".into(),
                call_id: "c1".into(),
                ok: true,
                summary: "read 42 lines".into(),
                diff: None,
            },
            AgentEvent::ToolFinished {
                turn_id: "t1".into(),
                call_id: "c1".into(),
                ok: false,
                summary: "file not found".into(),
                diff: Some("--- a\n+++ b\n@@ -1 +1 @@\n-old\n+new".into()),
            },
            AgentEvent::ApprovalRequest {
                request_id: "r1".into(),
                tool_name: "write_file".into(),
                summary: "write src/main.rs".into(),
                details: "overwrite existing file".into(),
                diff: Some("--- a\n+++ b".into()),
            },
            AgentEvent::ApprovalResolved {
                request_id: "r1".into(),
                decision: ApprovalDecision::ApproveForSession,
                decided_by: "web".into(),
            },
            AgentEvent::TurnFinished {
                turn_id: "t1".into(),
                prompt_tokens: 120,
                completion_tokens: 340,
                tokens_per_sec: 42.5,
            },
            AgentEvent::Steering {
                turn_id: "t1".into(),
                text: "skip formatting".into(),
                status: "applied".into(),
            },
            AgentEvent::Checkpoints {
                items: vec![TurnCheckpointInfo {
                    turn_index: 1,
                    prompt: "fix parser".into(),
                    files: vec!["src/lib.rs".into()],
                }],
            },
            AgentEvent::TurnRewound {
                turn_index: 1,
                restored_prompt: "fix parser".into(),
                restored_files: vec!["src/lib.rs".into()],
                transcript: vec![],
                plan: vec![],
                estimated_tokens: 0,
                checkpoints: vec![],
            },
            AgentEvent::WorkspaceFiles {
                query: "eng".into(),
                files: vec!["agent/src/engine.rs".into()],
            },
            AgentEvent::ErrorEvent {
                message: "provider unreachable".into(),
            },
        ];
        for event in &events {
            roundtrip(event);
        }
    }

    #[test]
    fn client_message_wire_pins() {
        assert_wire(
            &ClientMessage::SendPrompt {
                session_id: "s1".into(),
                text: "hi".into(),
            },
            r#"{"type":"send_prompt","session_id":"s1","text":"hi"}"#,
        );
        assert_wire(&ClientMessage::SyncState, r#"{"type":"sync_state"}"#);
        assert_wire(
            &ClientMessage::UpdateSettings {
                provider: None,
                model: None,
                effort: Some(ThinkingLevel::High),
                permission_mode: None,
                agent_mode: None,
                auto_compact: None,
            },
            r#"{"type":"update_settings","effort":"high"}"#,
        );
        assert_wire(
            &ClientMessage::ApprovalDecision {
                request_id: "r1".into(),
                decision: ApprovalDecision::ApproveForSession,
            },
            r#"{"type":"approval_decision","request_id":"r1","decision":"approve_for_session"}"#,
        );
        assert_wire(
            &ClientMessage::McpAction {
                action: McpActionKind::Add,
                name: "context7".into(),
                config: Some(json!({"command": "node"})),
            },
            r#"{"type":"mcp_action","action":"add","name":"context7","config":{"command":"node"}}"#,
        );
        assert_wire(
            &ClientMessage::SteerTurn {
                turn_id: "t1".into(),
                text: "focus on tests".into(),
            },
            r#"{"type":"steer_turn","turn_id":"t1","text":"focus on tests"}"#,
        );
        assert_wire(
            &ClientMessage::ForkConversation { turns: None },
            r#"{"type":"fork_conversation"}"#,
        );
        assert_wire(
            &ClientMessage::RewindTurn {
                turn_index: 2,
                restore_files: true,
            },
            r#"{"type":"rewind_turn","turn_index":2,"restore_files":true}"#,
        );
        assert_wire(
            &ClientMessage::ListWorkspaceFiles {
                query: Some("main".into()),
            },
            r#"{"type":"list_workspace_files","query":"main"}"#,
        );
    }

    #[test]
    fn agent_event_wire_pins() {
        assert_wire(
            &AgentEvent::ThinkingDelta {
                turn_id: "t1".into(),
                text: "hmm".into(),
            },
            r#"{"type":"thinking_delta","turn_id":"t1","text":"hmm"}"#,
        );
        assert_wire(
            &AgentEvent::ToolOutput {
                turn_id: "t1".into(),
                call_id: "c1".into(),
                stream: OutputStream::Stdout,
                chunk: "ok\n".into(),
            },
            r#"{"type":"tool_output","turn_id":"t1","call_id":"c1","stream":"stdout","chunk":"ok\n"}"#,
        );
        assert_wire(
            &AgentEvent::ApprovalRequest {
                request_id: "r1".into(),
                tool_name: "run_shell".into(),
                summary: "rm build".into(),
                details: "delete build dir".into(),
                diff: None,
            },
            r#"{"type":"approval_request","request_id":"r1","tool_name":"run_shell","summary":"rm build","details":"delete build dir"}"#,
        );
        assert_wire(
            &AgentEvent::TurnFinished {
                turn_id: "t1".into(),
                prompt_tokens: 10,
                completion_tokens: 20,
                tokens_per_sec: 33.5,
            },
            r#"{"type":"turn_finished","turn_id":"t1","prompt_tokens":10,"completion_tokens":20,"tokens_per_sec":33.5}"#,
        );
        assert_wire(
            &AgentEvent::ProvidersList {
                providers: vec![ProviderInfo {
                    name: "strata".into(),
                    display_name: "Strata (Local)".into(),
                    kind: "openai_compat".into(),
                    base_url: "http://127.0.0.1:8080/v1".into(),
                    api_key_env: None,
                    requires_key: false,
                    configured: true,
                    active: true,
                    models: vec![],
                }],
                active_provider: "strata".into(),
                active_model: "qwen4-35b-a3b-ud-iq4_xs".into(),
                effort: ThinkingLevel::High,
            },
            r#"{"type":"providers_list","providers":[{"name":"strata","display_name":"Strata (Local)","kind":"openai_compat","base_url":"http://127.0.0.1:8080/v1","requires_key":false,"configured":true,"active":true,"models":[]}],"active_provider":"strata","active_model":"qwen4-35b-a3b-ud-iq4_xs","effort":"high"}"#,
        );
        assert_wire(
            &AgentEvent::PlanUpdated {
                steps: vec![PlanStep {
                    title: "Inspect repo".into(),
                    status: PlanStepStatus::InProgress,
                }],
            },
            r#"{"type":"plan_updated","steps":[{"title":"Inspect repo","status":"in_progress"}]}"#,
        );
        assert_wire(
            &AgentEvent::ProviderModelsFetched {
                provider: "openai".into(),
                models: vec![],
                error: Some("invalid api key".into()),
            },
            r#"{"type":"provider_models_fetched","provider":"openai","models":[],"error":"invalid api key"}"#,
        );
        assert_wire(
            &AgentEvent::StatusUpdate {
                turn_id: "t1".into(),
                phase: "preparing_tool".into(),
                detail: "write_file (512 B)".into(),
            },
            r#"{"type":"status_update","turn_id":"t1","phase":"preparing_tool","detail":"write_file (512 B)"}"#,
        );
    }

    #[test]
    fn state_snapshot_roundtrip() {
        let event = AgentEvent::StateSnapshot {
            workspace: "C:/dev/demo".into(),
            provider: "strata".into(),
            model: "qwen4-35b-a3b-ud-iq4_xs".into(),
            effort: ThinkingLevel::High,
            permission_mode: PermissionMode::Ask,
            agent_mode: AgentMode::Build,
            auto_compact: true,
            context_window: 204800,
            estimated_context_tokens: 1024,
            plan: vec![PlanStep {
                title: "Build core".into(),
                status: PlanStepStatus::Done,
            }],
            skills: vec![SkillInfo {
                name: "gold-paper".into(),
                description: "MT5 trading helpers".into(),
                enabled: true,
                path: "C:/Users/demo/.codeagent/skills/gold-paper/SKILL.md".into(),
            }],
            mcp_servers: vec![McpServerInfo {
                name: "context7".into(),
                transport: McpTransport::Stdio,
                target: "node server.js".into(),
                enabled: true,
                description: "Live docs".into(),
                tool_count: 2,
            }],
            pending_approvals: vec![PendingApproval {
                request_id: "r1".into(),
                tool_name: "write_file".into(),
                summary: "write src/main.rs".into(),
                details: "overwrite existing file".into(),
                diff: Some("--- a\n+++ b".into()),
            }],
            messages: vec![ChatMessage {
                role: MessageRole::User,
                content: "hello".into(),
                is_steering: false,
                tool_name: None,
            }],
            stats: SessionStats {
                prompt_tokens: 120,
                completion_tokens: 340,
                tokens_per_sec: 42.0,
                turns: 3,
            },
        };
        let back = roundtrip(&event);
        let text = serde_json::to_string(&back).expect("serialize must succeed");
        assert!(
            text.starts_with(r#"{"type":"state_snapshot","workspace":"C:/dev/demo""#),
            "unexpected snapshot wire prefix: {text}"
        );
    }

    #[test]
    fn rest_dto_roundtrips() {
        roundtrip(&Credentials {
            username: "dev".into(),
            password: "s3cret".into(),
        });
        roundtrip(&AuthResponse {
            token: "jwt.token.here".into(),
            username: "dev".into(),
            email: Some("dev@example.com".into()),
            avatar_url: None,
            auth_provider: Some("google".into()),
        });
        roundtrip(&PairInitRequest {
            hostname: "workbox".into(),
            os: "windows".into(),
            workspace_path: "C:/dev/demo".into(),
            agent_version: "0.1.0".into(),
        });
        roundtrip(&PairInitResponse {
            pair_id: "p1".into(),
            short_code: "ABC-123".into(),
            qr_payload: "https://agent.example.com/?pair_code=ABC-123".into(),
            pair_url: Some("https://agent.example.com/?pair_code=ABC-123".into()),
            expires_in: 300,
        });
        roundtrip(&PairClaimResult {
            device_id: "d1".into(),
            device_token: "device-token".into(),
        });
        roundtrip(&DeviceInfo {
            device_id: "d1".into(),
            hostname: "workbox".into(),
            os: "windows".into(),
            workspace_path: "C:/dev/demo".into(),
            status: DeviceStatus::Online,
            active_model: "qwen4-35b-a3b-ud-iq4_xs".into(),
            effort: ThinkingLevel::Medium,
        });
        roundtrip(&ModelInfo {
            id: "qwen4-35b-a3b-ud-iq4_xs".into(),
            provider: "strata".into(),
            base_url: "http://127.0.0.1:8080/v1".into(),
            api_key_env: Some("STRATA_API_KEY".into()),
            context_window: 204800,
            max_output_tokens: 32768,
            supports_thinking: true,
            default_effort: ThinkingLevel::High,
        });
    }

    #[test]
    fn unknown_fields_and_defaults() {
        // Forward compatibility: unknown fields are ignored.
        let msg: ClientMessage = serde_json::from_str(
            r#"{"type":"send_prompt","session_id":"s1","text":"hi","future":42}"#,
        )
        .expect("deserialize");
        assert_eq!(
            msg,
            ClientMessage::SendPrompt {
                session_id: "s1".into(),
                text: "hi".into(),
            }
        );

        let msg: ClientMessage =
            serde_json::from_str(r#"{"type":"sync_state","future":true}"#).expect("deserialize");
        assert_eq!(msg, ClientMessage::SyncState);

        // Missing optional fields deserialize to None.
        let msg: ClientMessage =
            serde_json::from_str(r#"{"type":"update_settings"}"#).expect("deserialize");
        assert_eq!(
            msg,
            ClientMessage::UpdateSettings {
                provider: None,
                model: None,
                effort: None,
                permission_mode: None,
                agent_mode: None,
                auto_compact: None,
            }
        );

        let info: ModelInfo = serde_json::from_str(
            r#"{"id":"qwen4","provider":"strata","base_url":"http://127.0.0.1:8080/v1","context_window":204800,"max_output_tokens":32768,"supports_thinking":true,"default_effort":"high"}"#,
        )
        .expect("deserialize");
        assert_eq!(info.api_key_env, None);
        assert_eq!(info.default_effort, ThinkingLevel::High);

        let event: AgentEvent = serde_json::from_str(
            r#"{"type":"tool_finished","turn_id":"t1","call_id":"c1","ok":true,"summary":"done"}"#,
        )
        .expect("deserialize");
        assert_eq!(
            event,
            AgentEvent::ToolFinished {
                turn_id: "t1".into(),
                call_id: "c1".into(),
                ok: true,
                summary: "done".into(),
                diff: None,
            }
        );

        // New Phase 4/5 protocol variants roundtrip cleanly.
        roundtrip(&ClientMessage::RunInlineBash {
            command: "git status".into(),
            include_in_context: false,
        });
        roundtrip(&ClientMessage::InspectContext);
        roundtrip(&ClientMessage::ExportSession);
        roundtrip(&AgentEvent::PromptTemplates {
            items: vec![PromptTemplateInfo {
                name: "review".into(),
                description: "Review git diff".into(),
                source: "project".into(),
            }],
        });
        roundtrip(&AgentEvent::InlineBashResult {
            command: "git status".into(),
            ok: true,
            exit_code: Some(0),
            output: "clean".into(),
            included_in_context: true,
        });
        roundtrip(&AgentEvent::ContextBreakdown {
            context_window: 204800,
            total_tokens: 12000,
            system_tokens: 400,
            tools_tokens: 1100,
            user_tokens: 2500,
            assistant_tokens: 5000,
            tool_result_tokens: 3000,
            message_count: 14,
            auto_compact: true,
            threshold_tokens: 163840,
        });
        roundtrip(&AgentEvent::SessionExported {
            title: "demo".into(),
            markdown: "# demo\n".into(),
            saved_path: Some("demo.md".into()),
        });
    }
}