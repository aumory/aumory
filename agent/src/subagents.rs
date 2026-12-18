//! Sub-agents and agent teams.
//!
//! The main agent (or the user) can start independent child agents, group
//! them in work rooms ([`crate::rooms`]), let them message each other, hand
//! work over, and stop, adjust or resume them later, in this chat or a new one.
//!
//! Sources: Pi's subagent extension (isolated context per agent, model and
//! thinking inherited unless overridden, capped parallelism and result size)
//! and OpenCode's `task` tool (child sessions linked to a parent). Unlike
//! OpenCode, agents may delegate further, bounded by the depth setting.
//!
//! Every limit below is enforced here or in the engine, never only by prompt:
//! - spawning: depth, per-parent, per-room and global concurrency caps;
//! - duplicated work: identical active tasks and board tasks are refused;
//! - conflicting edits: the first agent to edit a file holds it until done;
//! - deadlocks: agents only wait for their own descendants and give their run
//!   slot back while waiting;
//! - resources: token budget and wall-clock ceiling per run; handoffs and
//!   delegation only pass on what is left, never more;
//! - chatter: short messages, a per-run send cap, delivery only between rounds.
//!
//! Settings precedence: values in the request > saved settings
//! (`~/.codeagent/subagents.json`) > factory defaults.

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use shared::{AgentEvent, RoomInfo, SubagentInfo, SubagentMessage, SubagentSettings, SubagentStatus, ThinkingLevel};
use tokio::sync::{broadcast, watch, Notify};

use crate::engine::AgentEngine;
use crate::rooms::Rooms;
use crate::tools::{Tool, ToolContext};
use crate::types::{AgentError, AgentMessage, ToolOutcome};

// Hard ranges for settings and requests; anything outside is rejected.
const TOKEN_RANGE: (u64, u64) = (10_000, 5_000_000);
const TIMEOUT_RANGE: (u64, u64) = (30, 4 * 3600);
const RUNNING_RANGE: (u32, u32) = (1, 16);
const DEPTH_RANGE: (u8, u8) = (1, 4);
const ROOM_RANGE: (u32, u32) = (1, 12);
const MESSAGES_RANGE: (u32, u32) = (0, 200);
const HANDOFFS_RANGE: (u32, u32) = (0, 10);
const ROUNDS_RANGE: (u32, u32) = (5, 200);
/// Smallest context window a sub-agent may be given.
pub const MIN_CONTEXT_WINDOW: u64 = 8_192;
/// Pending + running children one agent may have at once.
const MAX_ACTIVE_CHILDREN: usize = 6;
/// Kept back from an agent that hands off or delegates, for its report.
pub const REPORT_RESERVE_TOKENS: u64 = 5_000;
pub const REPORT_RESERVE_SECS: u64 = 20;
/// A successor needs at least this much to be worth starting.
const MIN_HANDOFF_TOKENS: u64 = 20_000;
const MIN_HANDOFF_SECS: u64 = 60;
const RESULT_LIMIT: usize = 24 * 1024;
const PREVIEW_LIMIT: usize = 600;
const MESSAGE_LIMIT: usize = 2000;
const KEEP_AGENTS: usize = 50;
const KEEP_LOG: usize = 300;
const ACTIVITY_THROTTLE: Duration = Duration::from_millis(300);
/// How often a running agent's transcript is saved, so a crash or power
/// loss costs at most this much work.
const CHECKPOINT_EVERY: Duration = Duration::from_secs(30);

/// Address of the main agent.
pub const MAIN: &str = "main";
/// Error text the engine returns when a token budget is used up.
pub const BUDGET_EXHAUSTED: &str = "token budget exhausted";
const RESUME_TASK: &str = "Continue the task from where you left off. Do not redo finished work.";
const TEAM_TASK: &str = "Work toward the room goal with your team. Read the board, split the goal into tasks if nobody has, \
claim unowned tasks, and complete them.";

// ---------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------

/// Reject saved settings outside the supported ranges.
pub fn validate_settings(s: &SubagentSettings) -> Result<(), String> {
    let check = |name: &str, v: u64, (lo, hi): (u64, u64)| {
        if (lo..=hi).contains(&v) { Ok(()) } else { Err(format!("{name} must be between {lo} and {hi} (got {v})")) }
    };
    check("token_budget", s.token_budget, TOKEN_RANGE)?;
    check("timeout_secs", s.timeout_secs, TIMEOUT_RANGE)?;
    check("max_running", s.max_running.into(), (RUNNING_RANGE.0.into(), RUNNING_RANGE.1.into()))?;
    check("max_depth", s.max_depth.into(), (DEPTH_RANGE.0.into(), DEPTH_RANGE.1.into()))?;
    check("room_max_agents", s.room_max_agents.into(), (ROOM_RANGE.0.into(), ROOM_RANGE.1.into()))?;
    check("max_messages_per_run", s.max_messages_per_run.into(), (MESSAGES_RANGE.0.into(), MESSAGES_RANGE.1.into()))?;
    check("max_handoffs", s.max_handoffs.into(), (HANDOFFS_RANGE.0.into(), HANDOFFS_RANGE.1.into()))?;
    check("max_rounds", s.max_rounds.into(), (ROUNDS_RANGE.0.into(), ROUNDS_RANGE.1.into()))?;
    if let Some(w) = s.context_window {
        check("context_window", w, (MIN_CONTEXT_WINDOW, 10_000_000))?;
    }
    if s.model.as_deref().is_some_and(|m| m.trim().is_empty()) {
        return Err("model must be a model id or empty to inherit".into());
    }
    Ok(())
}

/// Reject per-request limits outside the supported ranges.
fn check_limits(token_budget: u64, timeout_secs: u64) -> Result<(), AgentError> {
    let mut s = SubagentSettings::default();
    s.token_budget = token_budget;
    s.timeout_secs = timeout_secs;
    validate_settings(&s).map_err(AgentError::Tool)
}

fn load_settings(path: Option<&PathBuf>) -> SubagentSettings {
    path.and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|raw| serde_json::from_str::<SubagentSettings>(&raw).ok())
        .filter(|s| validate_settings(s).is_ok())
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------
// Run slots: a counting gate whose size follows the live settings.
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Slots {
    used: AtomicUsize,
    freed: Notify,
}

/// One held run slot; dropping it frees the slot.
pub struct Slot(Arc<Slots>);

impl Drop for Slot {
    fn drop(&mut self) {
        self.0.used.fetch_sub(1, Ordering::AcqRel);
        self.0.freed.notify_waiters();
    }
}

impl Slots {
    async fn acquire(self: &Arc<Self>, max: impl Fn() -> usize) -> Slot {
        loop {
            let freed = self.freed.notified();
            tokio::pin!(freed);
            freed.as_mut().enable();
            let used = self.used.load(Ordering::Acquire);
            if used < max() {
                if self.used.compare_exchange(used, used + 1, Ordering::AcqRel, Ordering::Acquire).is_ok() {
                    return Slot(Arc::clone(self));
                }
                continue;
            }
            freed.await;
        }
    }
}

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

/// Everything a new child needs. Values are already resolved and checked
/// against the model by the engine; `None` limits take the saved defaults.
pub struct LaunchSpec {
    pub parent_id: Option<String>,
    pub depth: u8,
    pub name: String,
    pub task: String,
    pub room: Option<String>,
    pub model: String,
    pub effort: ThinkingLevel,
    pub context_window: u64,
    pub token_budget: Option<u64>,
    pub timeout_secs: Option<u64>,
}

/// New settings for resuming an idle agent; `None` keeps the current value.
#[derive(Default)]
pub struct Resume {
    pub task: Option<String>,
    pub model: Option<String>,
    pub effort: Option<ThinkingLevel>,
    pub context_window: Option<u64>,
    pub token_budget: Option<u64>,
    pub timeout_secs: Option<u64>,
}

#[derive(Serialize, Deserialize)]
struct Stored {
    info: SubagentInfo,
    #[serde(default)]
    messages: Vec<AgentMessage>,
    #[serde(default)]
    inbox: Vec<String>,
    #[serde(default)]
    result: String,
}

#[derive(Serialize, Deserialize, Default)]
struct StoreFile {
    agents: Vec<Stored>,
    #[serde(default)]
    rooms: Rooms,
}

/// Borrowing twin of [`StoreFile`] used for writing.
#[derive(Serialize)]
struct StoreRef<'a> {
    agents: Vec<Stored>,
    rooms: &'a Rooms,
}

struct Entry {
    info: SubagentInfo,
    /// Transcript, kept between runs so an agent can resume.
    messages: Vec<AgentMessage>,
    /// Full result of the latest run.
    result: String,
    engine: Option<Arc<AgentEngine>>,
    status: watch::Sender<SubagentStatus>,
    /// Run slot; given back while the agent waits for its children.
    slot: Option<Slot>,
    /// Wall-clock deadline (unix ms) of the current run; adjustable live.
    deadline_ms: Arc<AtomicU64>,
    sent: u32,
    last_emit: Instant,
}

impl Entry {
    fn new(info: SubagentInfo, messages: Vec<AgentMessage>, result: String) -> Self {
        Self {
            status: watch::channel(info.status).0,
            info,
            messages,
            result,
            engine: None,
            slot: None,
            deadline_ms: Arc::new(AtomicU64::new(0)),
            sent: 0,
            last_emit: Instant::now(),
        }
    }
}

#[derive(Default)]
struct State {
    entries: Vec<Entry>,
    /// Undelivered messages keyed by agent id or [`MAIN`].
    inboxes: HashMap<String, Vec<String>>,
    /// Normalized file path -> agent id currently editing it.
    claims: HashMap<String, String>,
    rooms: Rooms,
    log: VecDeque<SubagentMessage>,
}

/// Registry, scheduler and post office shared by the whole agent tree.
pub struct SubagentHub {
    events: broadcast::Sender<AgentEvent>,
    store: Option<PathBuf>,
    settings_path: Option<PathBuf>,
    settings: Mutex<SubagentSettings>,
    slots: Arc<Slots>,
    state: Mutex<State>,
    seq: AtomicU64,
}

impl SubagentHub {
    /// `store` keeps agents and rooms of one workspace; `settings_path`
    /// keeps the user's defaults for all workspaces.
    pub fn new(events: broadcast::Sender<AgentEvent>, store: Option<PathBuf>, settings_path: Option<PathBuf>) -> Self {
        let mut state = State::default();
        let file = store
            .as_ref()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .map(|raw| {
                serde_json::from_str::<StoreFile>(&raw)
                    // Older stores were a bare array of agents.
                    .or_else(|_| serde_json::from_str::<Vec<Stored>>(&raw).map(|agents| StoreFile { agents, ..Default::default() }))
                    .unwrap_or_default()
            })
            .unwrap_or_default();
        for stored in file.agents {
            let mut info = stored.info;
            if is_active(info.status) {
                // A run cannot survive a restart; its transcript can.
                info.status = SubagentStatus::Stopped;
                info.activity.clear();
                info.files.clear();
            }
            if !stored.inbox.is_empty() {
                state.inboxes.insert(info.id.clone(), stored.inbox);
            }
            state.entries.push(Entry::new(info, stored.messages, stored.result));
        }
        state.rooms = file.rooms;
        let stale: Vec<String> = state.entries.iter().map(|e| e.info.id.clone()).collect();
        for id in stale {
            state.rooms.release_all(&id);
        }
        Self {
            events,
            settings: Mutex::new(load_settings(settings_path.as_ref())),
            store,
            settings_path,
            slots: Arc::new(Slots::default()),
            state: Mutex::new(state),
            seq: AtomicU64::new(1),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn settings(&self) -> SubagentSettings {
        self.settings.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Validate, save and apply new defaults. Only returns once the file is
    /// written, so callers can report success truthfully.
    pub fn update_settings(&self, new: SubagentSettings) -> Result<SubagentSettings, String> {
        validate_settings(&new)?;
        if let Some(path) = &self.settings_path {
            let json = serde_json::to_string_pretty(&new).map_err(|e| e.to_string())?;
            if let Some(dir) = path.parent() {
                std::fs::create_dir_all(dir).map_err(|e| format!("cannot save settings: {e}"))?;
            }
            // Write then rename, so a crash never leaves a half-written file.
            let tmp = path.with_extension("json.tmp");
            std::fs::write(&tmp, json).and_then(|()| std::fs::rename(&tmp, path)).map_err(|e| format!("cannot save settings: {e}"))?;
        }
        *self.settings.lock().unwrap_or_else(|e| e.into_inner()) = new.clone();
        // A larger run limit lets queued agents start now.
        self.slots.freed.notify_waiters();
        Ok(new)
    }

    /// Settings event for clients, optionally carrying a rejection.
    pub fn settings_event(&self, error: Option<String>) -> AgentEvent {
        AgentEvent::SubagentSettingsState { settings: self.settings(), error }
    }

    /// Snapshot for clients: every agent, room and recent message.
    pub fn snapshot(&self) -> AgentEvent {
        let state = self.lock();
        AgentEvent::Subagents {
            agents: state.entries.iter().map(|e| e.info.clone()).collect(),
            messages: state.log.iter().cloned().collect(),
            rooms: state.rooms.all(),
        }
    }

    pub fn get(&self, id: &str) -> Option<SubagentInfo> {
        self.lock().entries.iter().find(|e| e.info.id == id).map(|e| e.info.clone())
    }

    /// Register a new agent. Fails when a limit would be exceeded or an
    /// active agent already has the same task.
    pub fn create(&self, spec: LaunchSpec) -> Result<SubagentInfo, AgentError> {
        let settings = self.settings();
        if spec.depth > settings.max_depth {
            return Err(tool_err(format!(
                "sub-agents can be nested at most {} levels deep; do this task yourself",
                settings.max_depth
            )));
        }
        let token_budget = spec.token_budget.unwrap_or(settings.token_budget);
        let timeout_secs = spec.timeout_secs.unwrap_or(settings.timeout_secs);
        check_limits(token_budget, timeout_secs)?;
        let room = spec.room.map(|r| clean_name(&r));
        let task_key = normalize(&spec.task);
        let mut state = self.lock();
        if task_key != normalize(TEAM_TASK) {
            if let Some(dup) = state.entries.iter().find(|e| is_active(e.info.status) && normalize(&e.info.task) == task_key) {
                return Err(tool_err(format!(
                    "agent `{}` ({}) is already working on this task; wait for it instead of starting a duplicate",
                    dup.info.name, dup.info.id
                )));
            }
        }
        let children = state.entries.iter().filter(|e| e.info.parent_id == spec.parent_id && is_active(e.info.status)).count();
        if children >= MAX_ACTIVE_CHILDREN {
            return Err(tool_err(format!(
                "at most {MAX_ACTIVE_CHILDREN} sub-agents may be active at once; wait for or stop some first"
            )));
        }
        if let Some(room) = &room {
            let members = state.entries.iter().filter(|e| e.info.room.as_ref() == Some(room) && is_active(e.info.status)).count();
            if members >= settings.room_max_agents as usize {
                return Err(tool_err(format!(
                    "room `{room}` already has {members} active agents (limit {}); wait for one to finish or use another room",
                    settings.room_max_agents
                )));
            }
        }
        let seq = self.seq.fetch_add(1, Ordering::Relaxed);
        let info = SubagentInfo {
            id: format!("ag{:x}{seq}", now_ms() % 0xff_ffff),
            parent_id: spec.parent_id,
            name: clean_name(&spec.name),
            task: spec.task,
            room,
            model: spec.model,
            effort: spec.effort,
            status: SubagentStatus::Pending,
            depth: spec.depth,
            tokens_used: 0,
            token_budget,
            timeout_secs,
            context_window: spec.context_window,
            handed_off_to: None,
            activity: String::new(),
            result: String::new(),
            started_at: now_ms(),
            finished_at: None,
            runs: 0,
            files: Vec::new(),
        };
        state.entries.push(Entry::new(info.clone(), Vec::new(), String::new()));
        drop(state);
        self.emit(&info);
        Ok(info)
    }

    /// Prepare an idle agent for another run with optional new settings. Its
    /// transcript is kept, so it resumes with full memory of earlier work.
    pub fn prepare_rerun(&self, id: &str, resume: Resume) -> Result<SubagentInfo, AgentError> {
        let mut state = self.lock();
        let entry = state
            .entries
            .iter_mut()
            .find(|e| e.info.id == id)
            .ok_or_else(|| tool_err(format!("unknown sub-agent `{id}`; use agent_control list")))?;
        if is_active(entry.info.status) {
            return Err(tool_err(format!(
                "sub-agent `{}` is still running; message it or adjust its limits instead",
                entry.info.name
            )));
        }
        let budget = resume.token_budget.unwrap_or(entry.info.token_budget);
        let timeout = resume.timeout_secs.unwrap_or(entry.info.timeout_secs);
        check_limits(budget, timeout)?;
        let info = &mut entry.info;
        info.task = resume.task.as_deref().map(str::trim).filter(|t| !t.is_empty()).unwrap_or(RESUME_TASK).to_string();
        info.token_budget = budget;
        info.timeout_secs = timeout;
        if let Some(model) = resume.model {
            info.model = model;
        }
        if let Some(effort) = resume.effort {
            info.effort = effort;
        }
        if let Some(window) = resume.context_window {
            info.context_window = window;
        }
        info.handed_off_to = None;
        info.status = SubagentStatus::Pending;
        info.activity.clear();
        info.finished_at = None;
        info.started_at = now_ms();
        entry.status.send_replace(SubagentStatus::Pending);
        let info = entry.info.clone();
        drop(state);
        self.emit(&info);
        Ok(info)
    }

    /// Change limits of an agent. A running agent gets them at once: the
    /// budget applies from its next round, the deadline immediately.
    pub fn adjust(&self, id: &str, token_budget: Option<u64>, timeout_secs: Option<u64>) -> Result<SubagentInfo, AgentError> {
        let (info, engine) = self
            .with_entry(id, |e| (e.info.clone(), e.engine.clone()))
            .ok_or_else(|| tool_err(format!("unknown sub-agent `{id}`")))?;
        let budget = token_budget.unwrap_or(info.token_budget);
        let timeout = timeout_secs.unwrap_or(info.timeout_secs);
        check_limits(budget, timeout)?;
        if let Some(engine) = &engine {
            if budget <= engine.tokens_used() {
                return Err(tool_err(format!("token_budget must be above the {} tokens already used", engine.tokens_used())));
            }
            let elapsed = now_ms().saturating_sub(info.started_at) / 1000;
            if timeout <= elapsed {
                return Err(tool_err(format!("timeout_secs must be above the {elapsed}s already used")));
            }
            engine.set_token_budget(budget);
            engine.set_deadline(Duration::from_secs(timeout - elapsed), Duration::from_secs(timeout));
        }
        let info = self
            .update(id, true, |e| {
                e.info.token_budget = budget;
                e.info.timeout_secs = timeout;
                e.deadline_ms.store(e.info.started_at + timeout * 1000, Ordering::Release);
                e.info.clone()
            })
            .ok_or_else(|| tool_err(format!("unknown sub-agent `{id}`")))?;
        self.save();
        Ok(info)
    }

    /// First message of a run: identity, team and how to coordinate.
    pub fn brief(&self, info: &SubagentInfo) -> String {
        let state = self.lock();
        let parent = info.parent_id.as_deref().unwrap_or(MAIN);
        let mut out = format!("You are sub-agent `{}` (id {}), reporting to `{parent}`.\n", info.name, info.id);
        if let Some(room) = &info.room {
            let mates = room_members(&state.entries, room, Some(&info.id));
            let goal = state.rooms.get(room).map(|r| r.goal.clone()).unwrap_or_default();
            out.push_str(&format!(
                "\nTeam room `{room}`.{}\nTeammates:\n{}\n",
                if goal.is_empty() { String::new() } else { format!(" Shared goal: {goal}") },
                if mates.is_empty() { "(none yet)".to_string() } else { mates.join("\n") }
            ));
        }
        out
    }

    /// Run a prepared agent in the background on `engine`.
    pub fn start(self: &Arc<Self>, id: String, engine: AgentEngine, first_message: String) {
        let hub = Arc::clone(self);
        tokio::spawn(async move { hub.run(id, engine, first_message).await });
    }

    async fn run(self: Arc<Self>, id: String, engine: AgentEngine, first_message: String) {
        let Some(mut status_rx) = self.with_entry(&id, |e| e.status.subscribe()) else { return };
        // Queue for a free slot unless stopped first.
        let slot = tokio::select! {
            slot = self.slots.acquire(|| self.settings().max_running as usize) => Some(slot),
            _ = status_rx.wait_for(|s| *s == SubagentStatus::Stopped) => None,
        };
        let Some(slot) = slot else { return };

        let Some((messages, timeout, deadline)) =
            self.with_entry(&id, |e| (e.messages.clone(), e.info.timeout_secs, Arc::clone(&e.deadline_ms)))
        else {
            return;
        };
        let allowance = Duration::from_secs(timeout);
        let engine = Arc::new(engine.with_deadline(allowance));
        engine.restore_messages(messages).await;
        let watcher = self.watch_activity(&id, &engine);
        let started = now_ms();
        deadline.store(started + timeout * 1000, Ordering::Release);
        self.update(&id, true, |e| {
            e.engine = Some(Arc::clone(&engine));
            e.slot = Some(slot);
            e.sent = 0;
            e.info.status = SubagentStatus::Running;
            e.info.runs += 1;
            e.info.tokens_used = 0;
            e.info.started_at = started;
            e.status.send_replace(SubagentStatus::Running);
        });

        // The deadline is a ceiling, not a target: a finished task ends the
        // run at once. It is re-read on expiry because `adjust` may move it.
        let turn = engine.run_turn(&id, &first_message);
        tokio::pin!(turn);
        let mut checkpoint = tokio::time::interval(CHECKPOINT_EVERY);
        checkpoint.tick().await;
        let outcome = loop {
            let left = deadline.load(Ordering::Acquire).saturating_sub(now_ms());
            tokio::select! {
                res = &mut turn => break Some(res),
                _ = checkpoint.tick() => {
                    let messages = engine.snapshot_messages().await;
                    self.with_entry(&id, |e| e.messages = messages);
                    self.save();
                }
                _ = tokio::time::sleep(Duration::from_millis(left.max(1))) => {
                    if deadline.load(Ordering::Acquire) <= now_ms() {
                        engine.cancel_active_turn().await;
                        let _ = (&mut turn).await;
                        break None;
                    }
                }
            }
        };
        watcher.abort();
        let limit = deadline.load(Ordering::Acquire).saturating_sub(started) / 1000;
        let (status, result) = match outcome {
            Some(Ok(answer)) => (SubagentStatus::Done, answer),
            Some(Err(AgentError::Cancelled)) => (SubagentStatus::Stopped, "Stopped. Progress is saved; it can be resumed.".to_string()),
            Some(Err(AgentError::Tool(msg))) if msg == BUDGET_EXHAUSTED => (
                SubagentStatus::Stopped,
                format!("Paused: token budget used up. Progress is saved; resume with agent_run agent_id={id} and a larger token_budget."),
            ),
            Some(Err(err)) => (SubagentStatus::Failed, format!("Error: {err}")),
            None => (
                SubagentStatus::Stopped,
                format!("Paused: time limit of {limit}s reached. Progress is saved; resume with agent_run agent_id={id} and a longer timeout_secs."),
            ),
        };
        let messages = engine.snapshot_messages().await;
        let tokens = engine.tokens_used();
        let (parent, handed_off) = self
            .update(&id, true, |e| {
                // An explicit stop wins over whatever the run returned.
                let status = if e.info.status == SubagentStatus::Stopped { SubagentStatus::Stopped } else { status };
                e.engine = None;
                e.slot = None;
                e.messages = messages;
                e.result = result.clone();
                e.info.status = status;
                e.info.tokens_used = tokens;
                e.info.activity.clear();
                e.info.files.clear();
                e.info.result = preview(&result, PREVIEW_LIMIT);
                e.info.finished_at = Some(now_ms());
                e.status.send_replace(status);
                (e.info.parent_id.clone().unwrap_or_else(|| MAIN.into()), e.info.handed_off_to.is_some())
            })
            .unwrap_or_else(|| (MAIN.into(), false));
        let rooms = {
            let mut state = self.lock();
            state.claims.retain(|_, owner| owner != &id);
            // Unfinished board tasks go back to the team unless handed off.
            if handed_off { Vec::new() } else { state.rooms.release_all(&id) }
        };
        self.emit_rooms(&rooms);
        self.log(&id, &parent, "result", &result);
        self.save();
    }

    /// Wait until every agent in `ids` (and any successor it handed off to)
    /// has finished, or `cancel` fires. Returns the ids to report.
    ///
    /// Deadlock rules: a sub-agent may only wait for its own descendants
    /// (never a sibling or ancestor, so no wait cycle can form), and it gives
    /// its run slot back while waiting, so children can always get one.
    pub async fn wait(&self, caller: Option<&str>, ids: &[String], cancel: &mut watch::Receiver<bool>) -> Result<Vec<String>, AgentError> {
        if let Some(caller) = caller {
            let state = self.lock();
            let allowed = descendants(&state.entries, caller);
            if let Some(bad) = ids.iter().find(|id| !allowed.contains(id)) {
                return Err(tool_err(format!(
                    "you can only wait for agents you started; `{bad}` is not one of them. Message it instead."
                )));
            }
        }
        let held = caller.and_then(|c| self.with_entry(c, |e| e.slot.take())).flatten();
        let had_slot = held.is_some();
        drop(held);

        let mut reported = Vec::new();
        let mut outcome = Ok(());
        'ids: for id in ids {
            let mut current = id.clone();
            loop {
                let Some(mut rx) = self.with_entry(&current, |e| e.status.subscribe()) else { break };
                tokio::select! {
                    _ = rx.wait_for(|s| !is_active(*s)) => {}
                    _ = cancel.wait_for(|c| *c) => { outcome = Err(AgentError::Cancelled); break 'ids; }
                }
                reported.push(current.clone());
                match self.get(&current).and_then(|i| i.handed_off_to) {
                    Some(next) if !reported.contains(&next) => current = next,
                    _ => break,
                }
            }
        }
        if let (true, Some(caller)) = (had_slot, caller) {
            let slot = self.slots.acquire(|| self.settings().max_running as usize).await;
            self.with_entry(caller, |e| e.slot = Some(slot));
        }
        outcome.map(|()| reported)
    }

    /// Live resources of a running agent, for its own `status` check.
    pub fn status(&self, id: &str) -> String {
        let Some((info, used, deadline)) = self.with_entry(id, |e| {
            let used = e.engine.as_ref().map_or(e.info.tokens_used, |eng| eng.tokens_used());
            (e.info.clone(), used, e.deadline_ms.load(Ordering::Acquire))
        }) else {
            return "unknown agent".into();
        };
        let elapsed = now_ms().saturating_sub(info.started_at) / 1000;
        let left = deadline.saturating_sub(now_ms()) / 1000;
        let teammates = info.room.as_ref().map_or(0, |room| room_members(&self.lock().entries, room, Some(id)).len());
        format!(
            "time: {elapsed}s used, {left}s left (limit {}s)\ntokens: {used} used of {} ({} left)\ncontext window: {}\nroom: {} ({teammates} teammates)\nhandoffs in this chain: {} of {}",
            info.timeout_secs,
            info.token_budget,
            info.token_budget.saturating_sub(used),
            info.context_window,
            info.room.as_deref().unwrap_or("none"),
            self.chain_len(id),
            self.settings().max_handoffs,
        )
    }

    /// Start a successor for the rest of `from`'s task. The successor gets
    /// only what `from` has left (minus a small reserve for its report), so a
    /// handoff can never extend the limits the user set.
    pub fn handoff(&self, from: &str, name: &str, brief: &str) -> Result<SubagentInfo, AgentError> {
        if brief.trim().len() < 40 {
            return Err(tool_err("handoff needs a real brief: work done, key findings, files touched, and the remaining steps".into()));
        }
        let (info, engine, deadline) = self
            .with_entry(from, |e| (e.info.clone(), e.engine.clone(), e.deadline_ms.load(Ordering::Acquire)))
            .ok_or_else(|| tool_err("only sub-agents can hand off".into()))?;
        let engine = engine.ok_or_else(|| tool_err("only a running agent can hand off".into()))?;
        if info.handed_off_to.is_some() {
            return Err(tool_err("you already handed off; give your final report now".into()));
        }
        let max = self.settings().max_handoffs as usize;
        if self.chain_len(from) >= max {
            return Err(tool_err(format!("handoff limit ({max}) reached for this task; report what is done and what remains")));
        }
        let used = engine.tokens_used();
        let tokens_left = engine.token_budget().saturating_sub(used).saturating_sub(REPORT_RESERVE_TOKENS);
        let secs_left = (deadline.saturating_sub(now_ms()) / 1000).saturating_sub(REPORT_RESERVE_SECS);
        if tokens_left < MIN_HANDOFF_TOKENS || secs_left < MIN_HANDOFF_SECS {
            return Err(tool_err(format!(
                "not enough resources left to hand off ({tokens_left} tokens, {secs_left}s); report what is done and what remains instead"
            )));
        }
        // The successor takes the departing agent's room seat.
        let room = info.room.clone();
        let successor = self.create_replacing(
            from,
            LaunchSpec {
                parent_id: info.parent_id.clone(),
                depth: info.depth,
                name: name.to_string(),
                task: format!("Handoff from `{}` ({from}). Continue this work; do not redo finished parts.\n\n{}", info.name, brief.trim()),
                room,
                model: info.model.clone(),
                effort: info.effort,
                context_window: info.context_window,
                token_budget: Some(tokens_left),
                timeout_secs: Some(secs_left),
            },
        )?;
        // The handing-off agent keeps only enough to write its report.
        engine.set_token_budget(used + REPORT_RESERVE_TOKENS);
        let rooms = {
            let mut state = self.lock();
            for owner in state.claims.values_mut().filter(|o| o.as_str() == from) {
                *owner = successor.id.clone();
            }
            let files = state.entries.iter_mut().find(|e| e.info.id == from).map(|e| std::mem::take(&mut e.info.files)).unwrap_or_default();
            if let Some(next) = state.entries.iter_mut().find(|e| e.info.id == successor.id) {
                next.info.files = files;
            }
            state.rooms.reassign(from, Some(&successor.id))
        };
        self.emit_rooms(&rooms);
        self.update(from, true, |e| e.info.handed_off_to = Some(successor.id.clone()));
        self.log(from, &successor.id, "handoff", brief);
        Ok(successor)
    }

    /// `create`, with `seat_holder` not counted against the room limit.
    fn create_replacing(&self, seat_holder: &str, spec: LaunchSpec) -> Result<SubagentInfo, AgentError> {
        let was = self.with_entry(seat_holder, |e| e.info.room.take()).flatten();
        let created = self.create(spec);
        self.with_entry(seat_holder, |e| e.info.room = was);
        created
    }

    /// Number of handoffs that led to `id`.
    fn chain_len(&self, id: &str) -> usize {
        let state = self.lock();
        let mut count = 0;
        let mut current = id.to_string();
        while let Some(prev) = state.entries.iter().find(|e| e.info.handed_off_to.as_deref() == Some(current.as_str())) {
            count += 1;
            current = prev.info.id.clone();
            if count > HANDOFFS_RANGE.1 as usize {
                break;
            }
        }
        count
    }

    /// Model-facing results of the given agents.
    pub fn report(&self, ids: &[String]) -> String {
        let state = self.lock();
        ids.iter()
            .filter_map(|id| state.entries.iter().find(|e| &e.info.id == id))
            .map(|e| {
                format!(
                    "<agent id=\"{}\" name=\"{}\" status=\"{}\" tokens=\"{}\">\n{}\n</agent>",
                    e.info.id,
                    e.info.name,
                    status_name(e.info.status),
                    e.info.tokens_used,
                    preview(if e.result.is_empty() { &e.info.result } else { &e.result }, RESULT_LIMIT)
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Compact model-facing list of all agents.
    pub fn summary(&self) -> String {
        let state = self.lock();
        if state.entries.is_empty() {
            return "No sub-agents yet.".into();
        }
        state
            .entries
            .iter()
            .map(|e| {
                format!(
                    "{} {} [{}]{} parent={} model={} tokens={}/{} limit={}s task: {}",
                    e.info.id,
                    e.info.name,
                    status_name(e.info.status),
                    e.info.room.as_ref().map(|r| format!(" room={r}")).unwrap_or_default(),
                    e.info.parent_id.as_deref().unwrap_or(MAIN),
                    e.info.model,
                    e.info.tokens_used,
                    e.info.token_budget,
                    e.info.timeout_secs,
                    preview(&e.info.task, 140)
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Stop an agent and all of its descendants. Returns how many stopped.
    pub async fn stop(&self, id: &str) -> usize {
        let targets: Vec<(String, Option<Arc<AgentEngine>>)> = {
            let mut state = self.lock();
            let ids = descendants(&state.entries, id);
            state
                .entries
                .iter_mut()
                .filter(|e| ids.contains(&e.info.id) && is_active(e.info.status))
                .map(|e| {
                    e.info.status = SubagentStatus::Stopped;
                    e.status.send_replace(SubagentStatus::Stopped);
                    (e.info.id.clone(), e.engine.clone())
                })
                .collect()
        };
        for (id, engine) in &targets {
            match engine {
                Some(engine) => {
                    engine.cancel_active_turn().await;
                }
                // Never started: finish it here so waiters and the UI see it.
                None => {
                    self.update(id, true, |e| e.info.finished_at = Some(now_ms()));
                    let rooms = self.lock().rooms.release_all(id);
                    self.emit_rooms(&rooms);
                }
            }
        }
        targets.len()
    }

    /// Active children of `parent` (used by `wait` without ids).
    pub fn active_children(&self, parent: Option<&str>) -> Vec<String> {
        self.lock()
            .entries
            .iter()
            .filter(|e| e.info.parent_id.as_deref() == parent && is_active(e.info.status))
            .map(|e| e.info.id.clone())
            .collect()
    }

    /// Deliver a message. `from` is an agent id, [`MAIN`] or `user`; `to` is
    /// an agent id, [`MAIN`] or `room:<name>`. Messages reach running agents
    /// at their next round and idle agents at their next run.
    pub fn send(&self, from: &str, to: &str, text: &str) -> Result<usize, AgentError> {
        let text = text.trim();
        if text.is_empty() {
            return Err(tool_err("message is empty".to_string()));
        }
        let text = preview(text, MESSAGE_LIMIT);
        let limit = self.settings().max_messages_per_run;
        let mut state = self.lock();
        let sender_name = match state.entries.iter_mut().find(|e| e.info.id == from) {
            Some(sender) => {
                if sender.sent >= limit {
                    return Err(tool_err(format!(
                        "message limit reached ({limit} per run); use the room board or finish and report instead"
                    )));
                }
                sender.sent += 1;
                format!("{} ({from})", sender.info.name)
            }
            None => from.to_string(),
        };
        let recipients: Vec<String> = if let Some(room) = to.strip_prefix("room:") {
            let room = clean_name(room);
            state
                .entries
                .iter()
                .filter(|e| e.info.room.as_deref() == Some(room.as_str()) && e.info.id != from && is_active(e.info.status))
                .map(|e| e.info.id.clone())
                .collect()
        } else if to == MAIN || state.entries.iter().any(|e| e.info.id == to) {
            vec![to.to_string()]
        } else {
            return Err(tool_err(format!("unknown recipient `{to}`; use an agent id, `main` or `room:<name>`")));
        };
        let note = format!("[message from {sender_name}] {text}");
        for id in &recipients {
            state.inboxes.entry(id.clone()).or_default().push(note.clone());
        }
        drop(state);
        self.log(from, to, "message", &text);
        Ok(recipients.len())
    }

    /// Messages waiting for `owner` (`None` = main agent), oldest first.
    pub fn take_inbox(&self, owner: Option<&str>) -> Vec<String> {
        self.lock().inboxes.remove(owner.unwrap_or(MAIN)).unwrap_or_default()
    }

    /// Reserve `path` for editing. Sub-agents hold their files until they
    /// finish; the main agent only checks, so it never blocks its own team.
    pub fn claim_file(&self, owner: Option<&str>, path: &str) -> Result<(), String> {
        let key = path.trim_start_matches("./").replace('\\', "/");
        let key = if cfg!(windows) { key.to_lowercase() } else { key };
        let mut state = self.lock();
        let holder = state.claims.get(&key).cloned();
        if let Some(holder) = holder.filter(|h| Some(h.as_str()) != owner) {
            if let Some(e) = state.entries.iter().find(|e| e.info.id == holder && is_active(e.info.status)) {
                return Err(format!(
                    "`{path}` is being edited by agent `{}` ({holder}). Do not edit it now: message that agent \
                     with agent_control send, or work on something else.",
                    e.info.name
                ));
            }
        }
        let Some(owner) = owner else { return Ok(()) };
        state.claims.insert(key, owner.to_string());
        let info = state.entries.iter_mut().find(|e| e.info.id == owner).map(|e| {
            if !e.info.files.iter().any(|f| f == path) {
                e.info.files.push(path.to_string());
            }
            e.info.clone()
        });
        drop(state);
        if let Some(info) = info {
            self.emit(&info);
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Room board
    // -----------------------------------------------------------------------

    /// Room an agent may act on: its own room, or any named room for the
    /// main agent (which sets rooms up).
    fn room_for(&self, caller: Option<&str>, named: Option<&str>) -> Result<String, AgentError> {
        match caller {
            Some(id) => self
                .get(id)
                .and_then(|i| i.room)
                .ok_or_else(|| tool_err("you are not in a work room".into())),
            None => named.map(clean_name).ok_or_else(|| tool_err("name the `room`".into())),
        }
    }

    pub fn set_goal(&self, room: &str, goal: &str) {
        let room = clean_name(room);
        self.lock().rooms.set_goal(&room, goal);
        self.emit_rooms(&[room]);
    }

    /// Board actions for agents: `board`, `plan`, `claim`, `complete`,
    /// `release`, `share`. Every change is atomic under the hub lock.
    pub fn room_action(&self, caller: Option<&str>, action: &str, room: Option<&str>, task_id: Option<u32>, tasks: &[String], text: &str) -> Result<String, AgentError> {
        let room = self.room_for(caller, room)?;
        let who = caller.unwrap_or(MAIN).to_string();
        let need_task = || task_id.ok_or_else(|| tool_err(format!("`{action}` needs `task_id`")));
        let mut state = self.lock();
        let out = match action {
            "board" => {
                let members = room_members(&state.entries, &room, None);
                return Ok(state.rooms.board_text(&room, &members));
            }
            "plan" => {
                let ids = state.rooms.plan(&room, tasks).map_err(tool_err)?;
                format!("Added {} task(s): {:?}. Claim one before working on it.", ids.len(), ids)
            }
            "claim" => {
                let id = need_task()?;
                let title = state.rooms.claim(&room, id, &who).map_err(tool_err)?;
                format!("Task #{id} is yours: {title}")
            }
            "complete" => {
                let id = need_task()?;
                let title = state.rooms.complete(&room, id, &who, text).map_err(tool_err)?;
                format!("Task #{id} done: {title}")
            }
            "release" => {
                let id = need_task()?;
                state.rooms.release(&room, id, &who).map_err(tool_err)?;
                format!("Task #{id} is open again for the team.")
            }
            "share" => {
                if text.trim().is_empty() {
                    return Err(tool_err("`share` needs `text`".into()));
                }
                let note = SubagentMessage { from: who.clone(), to: format!("room:{room}"), kind: "note".into(), text: text.into(), at: now_ms() };
                state.rooms.share(&room, note);
                "Shared with the room board.".into()
            }
            other => return Err(tool_err(format!("unknown room action `{other}`"))),
        };
        drop(state);
        self.emit_rooms(&[room.clone()]);
        if action != "board" {
            let detail = match action {
                "plan" => tasks.join("; "),
                "share" | "complete" => text.to_string(),
                _ => out.clone(),
            };
            self.log(&who, &format!("room:{room}"), action, &detail);
        }
        Ok(out)
    }

    fn emit_rooms(&self, names: &[String]) {
        let rooms: Vec<RoomInfo> = {
            let state = self.lock();
            names.iter().filter_map(|n| state.rooms.get(n).cloned()).collect()
        };
        for room in rooms {
            let _ = self.events.send(AgentEvent::RoomUpdated { room });
        }
    }

    // -----------------------------------------------------------------------

    /// Record and broadcast a message between agents.
    pub fn log(&self, from: &str, to: &str, kind: &str, text: &str) {
        let message = SubagentMessage { from: from.into(), to: to.into(), kind: kind.into(), text: preview(text, PREVIEW_LIMIT), at: now_ms() };
        {
            let mut state = self.lock();
            state.log.push_back(message.clone());
            while state.log.len() > KEEP_LOG {
                state.log.pop_front();
            }
        }
        let _ = self.events.send(AgentEvent::SubagentTransfer { message });
    }

    fn watch_activity(self: &Arc<Self>, id: &str, engine: &Arc<AgentEngine>) -> tokio::task::JoinHandle<()> {
        let hub = Arc::clone(self);
        let id = id.to_string();
        let weak = Arc::downgrade(engine);
        let mut rx = engine.subscribe();
        tokio::spawn(async move {
            loop {
                let ev = match rx.recv().await {
                    Ok(ev) => ev,
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(_) => break,
                };
                let activity = match ev {
                    AgentEvent::ToolStarted { name, args_preview, .. } => preview(&format!("{name} {args_preview}"), 120),
                    AgentEvent::ContentDelta { .. } => "writing answer".into(),
                    AgentEvent::ThinkingDelta { .. } => "thinking".into(),
                    _ => continue,
                };
                let tokens = weak.upgrade().map(|e| e.tokens_used()).unwrap_or(0);
                hub.update(&id, false, |e| {
                    e.info.activity = activity;
                    e.info.tokens_used = tokens;
                });
            }
        })
    }

    fn with_entry<T>(&self, id: &str, f: impl FnOnce(&mut Entry) -> T) -> Option<T> {
        self.lock().entries.iter_mut().find(|e| e.info.id == id).map(f)
    }

    /// Apply a change and broadcast it now (`force`) or at most every 300 ms.
    fn update<T>(&self, id: &str, force: bool, f: impl FnOnce(&mut Entry) -> T) -> Option<T> {
        let (out, info) = {
            let mut state = self.lock();
            let entry = state.entries.iter_mut().find(|e| e.info.id == id)?;
            let out = f(entry);
            let due = force || entry.last_emit.elapsed() >= ACTIVITY_THROTTLE;
            if due {
                entry.last_emit = Instant::now();
            }
            (out, due.then(|| entry.info.clone()))
        };
        if let Some(info) = info {
            self.emit(&info);
        }
        Some(out)
    }

    fn emit(&self, info: &SubagentInfo) {
        let _ = self.events.send(AgentEvent::SubagentUpdated { agent: info.clone() });
    }

    /// Persist agents and rooms (write-then-rename, so a crash mid-save keeps
    /// the previous file intact).
    fn save(&self) {
        let Some(path) = &self.store else { return };
        let json = {
            let mut state = self.lock();
            while state.entries.len() > KEEP_AGENTS {
                match state.entries.iter().position(|e| !is_active(e.info.status)) {
                    Some(i) => {
                        state.entries.remove(i);
                    }
                    None => break,
                }
            }
            let agents = state
                .entries
                .iter()
                .map(|e| Stored {
                    info: e.info.clone(),
                    messages: e.messages.clone(),
                    inbox: state.inboxes.get(&e.info.id).cloned().unwrap_or_default(),
                    result: e.result.clone(),
                })
                .collect();
            serde_json::to_string(&StoreRef { agents, rooms: &state.rooms })
        };
        if let Ok(json) = json {
            if let Some(dir) = path.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            let tmp = path.with_extension("json.tmp");
            if std::fs::write(&tmp, json).is_ok() {
                let _ = std::fs::rename(&tmp, path);
            }
        }
    }
}

fn room_members(entries: &[Entry], room: &str, except: Option<&str>) -> Vec<String> {
    entries
        .iter()
        .filter(|e| e.info.room.as_deref() == Some(room) && Some(e.info.id.as_str()) != except && is_active(e.info.status))
        .map(|e| format!("- {} ({}) [{}]: {}", e.info.name, e.info.id, status_name(e.info.status), preview(&e.info.task, 160)))
        .collect()
}

fn descendants(entries: &[Entry], root: &str) -> Vec<String> {
    let mut ids = vec![root.to_string()];
    let mut i = 0;
    while i < ids.len() {
        let parent = ids[i].clone();
        ids.extend(entries.iter().filter(|e| e.info.parent_id.as_deref() == Some(parent.as_str())).map(|e| e.info.id.clone()));
        i += 1;
    }
    ids
}

fn is_active(status: SubagentStatus) -> bool {
    matches!(status, SubagentStatus::Pending | SubagentStatus::Running)
}

pub fn status_name(status: SubagentStatus) -> &'static str {
    match status {
        SubagentStatus::Pending => "pending",
        SubagentStatus::Running => "running",
        SubagentStatus::Done => "done",
        SubagentStatus::Stopped => "stopped",
        SubagentStatus::Failed => "failed",
    }
}

/// Task used when an agent joins a room with only the shared goal.
pub fn team_task() -> &'static str {
    TEAM_TASK
}

fn normalize(task: &str) -> String {
    task.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

fn clean_name(raw: &str) -> String {
    let name: String = raw.trim().chars().map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '-' }).take(40).collect();
    let name = name.trim_matches('-');
    if name.is_empty() { "agent".into() } else { name.to_string() }
}

fn preview(text: &str, limit: usize) -> String {
    let text = text.trim();
    if text.len() <= limit {
        return text.to_string();
    }
    let mut end = limit;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…", &text[..end])
}

fn tool_err(msg: String) -> AgentError {
    AgentError::Tool(msg)
}

fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

// ---------------------------------------------------------------------------
// Model-facing tools. The engine executes them because it owns the parent
// context; these types only publish names, descriptions and schemas.
// ---------------------------------------------------------------------------

pub const RUN_TOOL: &str = "agent_run";
pub const CONTROL_TOOL: &str = "agent_control";

pub struct AgentRunTool;
pub struct AgentControlTool;

type ToolFuture<'a> = std::pin::Pin<Box<dyn std::future::Future<Output = Result<ToolOutcome, AgentError>> + Send + 'a>>;

impl Tool for AgentRunTool {
    fn name(&self) -> &str {
        RUN_TOOL
    }

    fn description(&self) -> &str {
        "Start a sub-agent with its own context window, or resume one with `agent_id` (it keeps its history; works \
         across chats). Delegate only sizeable, separable work; do small tasks yourself. Write a complete brief in \
         `task`: goal, relevant paths, constraints, and the output you need. Several calls in one reply run in parallel.\n\
         Teams: give agents the same `room`. Managed team: each agent gets its own `task`. Independent team: set \
         `room_goal` and omit `task`; the agents split the goal on the room board. Mixed: combine both.\n\
         Limits: anything not set uses the user's saved sub-agent settings, then your own model, thinking level \
         and context window. Set limits only when the user asks or the task clearly needs it, and map their words \
         exactly (\"5 minutes and 200k tokens\" -> timeout_secs 300, token_budget 200000). To resume a paused agent \
         with more resources, pass `agent_id` with the new limits."
    }

    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "name": { "type": "string", "description": "Short role name, e.g. api-scout or test-writer" },
                "task": { "type": "string", "description": "Complete, self-contained brief. Optional when resuming or joining a room goal." },
                "agent_id": { "type": "string", "description": "Resume or reuse an existing agent" },
                "room": { "type": "string", "description": "Work room; agents in a room share a board and can message each other" },
                "room_goal": { "type": "string", "description": "Shared goal of the room (independent or mixed teams)" },
                "context_from": { "type": "array", "items": { "type": "string" }, "description": "Agent ids whose latest results are appended to the task" },
                "model": { "type": "string", "description": "Model id" },
                "effort": { "type": "string", "enum": ["off", "low", "medium", "high", "xhigh"], "description": "Thinking level" },
                "context_window": { "type": "integer", "description": "Context window in tokens, at most the model's" },
                "token_budget": { "type": "integer", "description": "Total token cap, 10000-5000000" },
                "timeout_secs": { "type": "integer", "description": "Upper time limit, 30-14400 s (300 = 5 min, 1800 = 30 min, 3600 = 1 h)" },
                "background": { "type": "boolean", "description": "Return immediately; collect results with agent_control wait" }
            }
        })
    }

    fn is_mutating(&self) -> bool {
        false
    }

    fn execute<'a>(&'a self, _args: serde_json::Value, _ctx: ToolContext) -> ToolFuture<'a> {
        Box::pin(async { Err(tool_err("agent_run is executed by the engine".into())) })
    }
}

impl Tool for AgentControlTool {
    fn name(&self) -> &str {
        CONTROL_TOOL
    }

    fn description(&self) -> &str {
        "Manage sub-agents, teams and the room board.\n\
         Agents: `list` (all agents, also from earlier chats), `wait` (block until `agent_ids` or your active agents \
         finish; only agents you started), `stop`, `status` (your time and tokens left), `adjust` (main agent only: \
         new `token_budget`/`timeout_secs` for `agent_ids`, applied live), `handoff` (sub-agents: pass the rest of \
         your task to a new agent `name` with `text` = work done, findings, files touched, remaining steps; it gets \
         only what you have left).\n\
         Messages: `send` `text` to an agent id, `room:<name>` or `main`; short, and only what changes their work.\n\
         Room board (your room; the main agent names `room`): `board` (goal, members, tasks, shared notes), `plan` \
         (add `tasks`), `claim` / `complete` (with `text` result) / `release` a `task_id`, `share` (`text`: findings, \
         file paths, commands and results for the team)."
    }

    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "action": { "type": "string", "enum": ["list", "wait", "stop", "status", "adjust", "handoff", "send", "board", "plan", "claim", "complete", "release", "share"] },
                "agent_ids": { "type": "array", "items": { "type": "string" } },
                "to": { "type": "string", "description": "send: agent id, room:<name> or main" },
                "name": { "type": "string", "description": "handoff: role name of the successor" },
                "text": { "type": "string", "description": "send/share/complete/handoff text (max 2000 chars)" },
                "room": { "type": "string", "description": "board actions by the main agent" },
                "task_id": { "type": "integer" },
                "tasks": { "type": "array", "items": { "type": "string" }, "description": "plan: task titles" },
                "token_budget": { "type": "integer" },
                "timeout_secs": { "type": "integer" }
            },
            "required": ["action"]
        })
    }

    fn is_mutating(&self) -> bool {
        false
    }

    fn execute<'a>(&'a self, _args: serde_json::Value, _ctx: ToolContext) -> ToolFuture<'a> {
        Box::pin(async { Err(tool_err("agent_control is executed by the engine".into())) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hub() -> SubagentHub {
        SubagentHub::new(broadcast::channel(256).0, None, None)
    }

    fn spec(parent: Option<&str>, depth: u8, task: &str, room: Option<&str>) -> LaunchSpec {
        LaunchSpec {
            parent_id: parent.map(str::to_string),
            depth,
            name: "API scout!".into(),
            task: task.into(),
            room: room.map(str::to_string),
            model: "m".into(),
            effort: ThinkingLevel::Medium,
            context_window: 32_768,
            token_budget: None,
            timeout_secs: None,
        }
    }

    #[test]
    fn create_enforces_depth_duplicates_and_child_caps() {
        let hub = hub();
        let defaults = SubagentSettings::default();
        let info = hub.create(spec(None, 1, "find routes", None)).expect("created");
        assert_eq!(info.name, "API-scout");
        assert_eq!((info.token_budget, info.timeout_secs), (defaults.token_budget, defaults.timeout_secs));
        let mut bad = spec(None, 1, "tiny budget", None);
        bad.token_budget = Some(5);
        assert!(hub.create(bad).is_err(), "unsupported budget is rejected, not clamped");
        assert!(hub.create(spec(None, defaults.max_depth + 1, "deep", None)).is_err());
        assert!(hub.create(spec(None, 1, "  Find   ROUTES ", None)).is_err(), "duplicate task");
        for i in 1..MAX_ACTIVE_CHILDREN {
            hub.create(spec(None, 1, &format!("task {i}"), None)).expect("within limit");
        }
        assert!(hub.create(spec(None, 1, "one more", None)).is_err(), "child cap reached");
        assert!(hub.create(spec(Some(&info.id), 2, "nested", None)).is_ok(), "cap is per parent");
    }

    #[test]
    fn rooms_hold_three_by_default_and_follow_saved_settings() {
        let dir = std::env::temp_dir().join(format!("codeagent-subsettings-{}", std::process::id()));
        let path = dir.join("subagents.json");
        let _ = std::fs::remove_dir_all(&dir);
        let hub = SubagentHub::new(broadcast::channel(16).0, None, Some(path.clone()));
        for i in 0..3 {
            hub.create(spec(None, 1, &format!("member {i}"), Some("team"))).expect("fits");
        }
        assert!(hub.create(spec(None, 1, "fourth", Some("team"))).is_err(), "default room limit is 3");
        assert!(hub.create(spec(Some("x"), 2, "elsewhere", Some("other"))).is_ok());

        let mut custom = hub.settings();
        custom.room_max_agents = 5;
        custom.token_budget = 120_000;
        hub.update_settings(custom.clone()).expect("saved");
        assert!(hub.create(spec(None, 1, "fourth", Some("team"))).is_ok(), "new limit applies at once");
        let reloaded = SubagentHub::new(broadcast::channel(16).0, None, Some(path.clone()));
        assert_eq!(reloaded.settings(), custom, "settings survive a restart");
        let mut bad = custom.clone();
        bad.max_running = 0;
        assert!(hub.update_settings(bad).is_err());
        assert_eq!(hub.settings(), custom, "a rejected update changes nothing");
        hub.update_settings(SubagentSettings::default()).expect("factory reset");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn stop_cascades_and_resume_applies_new_limits() {
        let hub = hub();
        let parent = hub.create(spec(None, 1, "a", None)).expect("parent");
        let child = hub.create(spec(Some(&parent.id), 2, "b", None)).expect("child");
        let other = hub.create(spec(None, 1, "c", None)).expect("other");
        assert_eq!(hub.stop(&parent.id).await, 2);
        assert_eq!(hub.get(&child.id).map(|i| i.status), Some(SubagentStatus::Stopped));
        assert_eq!(hub.get(&other.id).map(|i| i.status), Some(SubagentStatus::Pending));
        let (_tx, mut cancel) = watch::channel(false);
        hub.wait(None, &[parent.id.clone(), child.id.clone()], &mut cancel).await.expect("finished");
        assert!(hub.wait(Some(&other.id), &[child.id], &mut cancel).await.is_err(), "only own descendants");

        let resumed = hub
            .prepare_rerun(&parent.id, Resume { token_budget: Some(800_000), timeout_secs: Some(3600), effort: Some(ThinkingLevel::High), ..Default::default() })
            .expect("resume");
        assert_eq!(resumed.task, RESUME_TASK);
        assert_eq!((resumed.token_budget, resumed.timeout_secs, resumed.effort), (800_000, 3600, ThinkingLevel::High));
        assert!(hub.prepare_rerun(&parent.id, Resume::default()).is_err(), "already pending");
        assert!(hub.adjust(&parent.id, Some(1), None).is_err(), "invalid adjust rejected");
        assert_eq!(hub.adjust(&parent.id, Some(900_000), None).expect("adjust").token_budget, 900_000);
    }

    #[tokio::test]
    async fn run_slots_follow_the_live_limit() {
        let slots = Arc::new(Slots::default());
        let limit = Arc::new(AtomicUsize::new(1));
        let max = { let l = Arc::clone(&limit); move || l.load(Ordering::Relaxed) };
        let first = slots.acquire(max.clone()).await;
        let waiting = { let s = Arc::clone(&slots); let m = max.clone(); tokio::spawn(async move { s.acquire(m).await }) };
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(!waiting.is_finished(), "second agent queues at limit 1");
        drop(first); // e.g. the first agent starts waiting for its children
        let second = tokio::time::timeout(Duration::from_secs(1), waiting).await.expect("slot freed").expect("task");
        limit.store(2, Ordering::Relaxed);
        slots.freed.notify_waiters();
        let third = tokio::time::timeout(Duration::from_secs(1), slots.acquire(max)).await.expect("raised limit applies");
        assert_eq!(slots.used.load(Ordering::Relaxed), 2);
        drop((second, third));
        assert_eq!(slots.used.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn messages_board_and_file_locks() {
        let hub = hub();
        let a = hub.create(spec(None, 1, "backend", Some("api team"))).expect("a");
        let b = hub.create(spec(None, 1, "frontend", Some("api team"))).expect("b");
        let solo = hub.create(spec(None, 1, "docs", None)).expect("solo");
        assert!(hub.brief(&b).contains(&a.id), "brief lists teammates");

        assert_eq!(hub.send(&a.id, "room:api team", "endpoint is /v2/users").expect("sent"), 1);
        assert_eq!(hub.take_inbox(Some(&b.id)).len(), 1);
        assert!(hub.take_inbox(Some(&solo.id)).is_empty());
        assert_eq!(hub.send(&b.id, MAIN, "need a decision").expect("to main"), 1);
        assert_eq!(hub.take_inbox(None).len(), 1);

        hub.set_goal("api team", "ship users API");
        hub.room_action(Some(&a.id), "plan", None, None, &["handler".into(), "tests".into()], "").expect("plan");
        hub.room_action(Some(&a.id), "claim", None, Some(1), &[], "").expect("claim");
        assert!(hub.room_action(Some(&b.id), "claim", None, Some(1), &[], "").is_err(), "one owner per task");
        assert!(hub.room_action(Some(&solo.id), "board", None, None, &[], "").is_err(), "not in a room");
        let board = hub.room_action(None, "board", Some("api team"), None, &[], "").expect("main reads");
        assert!(board.contains("ship users API") && board.contains("[claimed by"));

        hub.claim_file(Some(&a.id), "src/api.rs").expect("first claim");
        assert!(hub.claim_file(Some(&b.id), "./src/api.rs").is_err(), "locked to a");
        assert!(hub.claim_file(None, "src/api.rs").is_err(), "main is warned too");
    }
}
