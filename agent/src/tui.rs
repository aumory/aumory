//! Graphite and off-white TUI:
//! - Live provider model discovery (zero hardcoded cloud models)
//! - Centered full-width searchable Connect -> Live Models -> Thinking modals
//! - Concise, high-signal `/` command menu
//! - Live thinking status bar in input border + collapsible italic rose thinking
//! - Bracketed multi-line paste, distinct tool execution cards, live plan & compaction

use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use crossterm::event::{
    self, DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture,
    Event, KeyCode, KeyEventKind, KeyModifiers, MouseButton, MouseEventKind,
};
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use crossterm::ExecutableCommand;
use qrcode::QrCode;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Alignment, Constraint, Direction, Layout, Position, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Paragraph, Wrap};
use ratatui::Terminal;
use shared::{
    AgentEvent, AgentMode, ApprovalDecision, McpServerInfo, ModelInfo, PendingApproval,
    PermissionMode, PlanStep, PlanStepStatus, ProviderInfo, SkillInfo, ThinkingLevel,
    TurnCheckpointInfo,
};
use tokio::sync::watch;

use crate::account;
use crate::config::AppConfig;
use crate::engine::AgentEngine;
use crate::mcp::{McpConfigFile, McpManager};
use crate::models_mgr;
use crate::remote::{
    pair_init_and_poll, DeviceCredentials,
};
use crate::skills::SkillManager;
use crate::types::AgentError;

/// Thinking block header; a click on a row showing it folds/unfolds thinking.
const THINKING_LABEL: &str = "Düşünme";
// Palette: graphite black, anthracite, cool grey and off-white.
const BG_MAIN: Color = Color::Rgb(0x11, 0x11, 0x13);
const BG_TOOL: Color = Color::Rgb(0x16, 0x16, 0x18);
const BG_MODAL_INPUT: Color = Color::Rgb(0x1C, 0x1D, 0x20);
const BG_MODAL: Color = Color::Rgb(0x1D, 0x1E, 0x21);
const BG_SELECT: Color = Color::Rgb(0x37, 0x38, 0x3D);
const BORDER: Color = Color::Rgb(0x37, 0x38, 0x3D);
const RAIL: Color = Color::Rgb(0x37, 0x38, 0x3D);
const TOOL_RAIL: Color = Color::Rgb(0x5A, 0x5C, 0x63);
const TEXT_MAIN: Color = Color::Rgb(0xED, 0xEE, 0xF2);
const TEXT_SUB: Color = Color::Rgb(0xB2, 0xB2, 0xBB);
const TEXT_DIM: Color = Color::Rgb(0x70, 0x72, 0x7B);
const THINK: Color = Color::Rgb(0xA6, 0xAA, 0xB3);
const CMD_TEXT: Color = Color::Rgb(0xC4, 0xC7, 0xCE);
const ACCENT: Color = Color::Rgb(0xD4, 0xDB, 0xE6);
const OK_SAGE: Color = Color::Rgb(0x8E, 0xAC, 0x9A);
const ERROR_RED: Color = Color::Rgb(0xFF, 0x97, 0x9F);
const WARN_AMBER: Color = Color::Rgb(208, 156, 78);

// Smooth, clean pure-ASCII pulse frames for live status indicator.
const PULSE_FRAMES: &[&str] = &["\u{280b}", "\u{2819}", "\u{2839}", "\u{2838}", "\u{283c}", "\u{2834}", "\u{2826}", "\u{2827}", "\u{2807}", "\u{280f}"];

const EFFORT_LEVELS: &[(ThinkingLevel, &str, &str)] = &[
    (ThinkingLevel::Off, "off", "No reasoning"),
    (ThinkingLevel::Low, "low", "Light reasoning (~2k tokens)"),
    (ThinkingLevel::Medium, "medium", "Moderate reasoning (~8k tokens)"),
    (ThinkingLevel::High, "high", "Deep reasoning (~16k tokens)"),
    (ThinkingLevel::Xhigh, "xhigh", "Extra-high reasoning (~32k tokens)"),
];

const PERM_MODES: &[(PermissionMode, &str, &str)] = &[
    (PermissionMode::ReadOnly, "read_only", "Read & search only; block edits/shell"),
    (PermissionMode::Ask, "ask", "Ask approval before edits and shell"),
    (PermissionMode::AutoEdit, "auto_edit", "Auto-approve edits; ask before shell"),
    (PermissionMode::FullAuto, "full_auto", "Auto-approve all workspace tools"),
];

/// Runtime options passed from `main` into `run_tui`.
pub struct TuiLaunchConfig {
    pub initial_pair: Option<(String, String)>,
    pub relay_url: String,
    pub local_portal_url: Option<String>,
    pub remote_status_rx: Option<watch::Receiver<bool>>,
    pub creds_tx: Option<watch::Sender<Option<DeviceCredentials>>>,
}

impl Default for TuiLaunchConfig {
    fn default() -> Self {
        Self {
            initial_pair: None,
            relay_url: "http://127.0.0.1:3000".to_string(),
            local_portal_url: None,
            remote_status_rx: None,
            creds_tx: None,
        }
    }
}

/// Two modules per cell, with a light quiet zone on dark terminals.
pub fn render_qr_ascii(payload: &str) -> Result<String, AgentError> {
    let code = QrCode::new(payload).map_err(|e| AgentError::Config(format!("QR error: {e}")))?;
    use qrcode::render::unicode::Dense1x2;
    Ok(code.render::<Dense1x2>().dark_color(Dense1x2::Light)
        .light_color(Dense1x2::Dark).quiet_zone(true).build())
}

#[derive(Debug, Clone, PartialEq)]
pub enum SlashCommand {
    Connect,
    Model(Option<String>),
    Models,
    Effort(Option<ThinkingLevel>),
    Mode(Option<PermissionMode>),
    PlanToggle(Option<AgentMode>),
    Compact(Option<String>),
    AutoCompact(bool),
    McpList,
    McpToggle(String),
    SkillsList,
    SkillToggle(String),
    Notifications,
    ReadNotification(String),
    DeviceLink,
    Pair,
    Chat(Option<usize>),
    NewChat,
    Fork(Option<usize>),
    Steer(String),
    Rewind(Option<usize>, bool),
    Context,
    Agents(Vec<String>),
    SubagentSettings,
    FocusClear,
    /// `/memory` lists; `/memory forget <id>` deletes one.
    Memory(Option<u32>),
    Export(Option<String>),
    /// Çalışma ağacının git diff'i.
    Diff,
    /// Oturum, model, izin ve bağlam özeti.
    Status,
    /// Arka plan süreçleri; `/stop` hepsini kapatır.
    Ps,
    Stop,
    /// Projeye güven (`/trust off` güveni kaldırır).
    Trust(bool),
    Hooks,
    Doctor,
    /// Son cevabı (veya `code` ile son kod bloğunu) panoya kopyala.
    Copy(bool),
    /// Yeni git worktree + dal aç.
    Worktree(String),
    Usage(&'static str),
    Clear,
    Help,
    Quit,
}

/// Bir metindeki son ``` kod bloğunun içeriği.
fn last_code_block(text: &str) -> Option<String> {
    let last = text.split("```").skip(1).step_by(2).last()?;
    let body = last.split_once('\n').map_or(last, |(_, b)| b);
    Some(body.trim_end().to_string())
}

/// `/status` çıktısı.
async fn status_report(engine: &Arc<AgentEngine>) -> String {
    let cfg = engine.config_snapshot().await;
    let ws = engine.workspace();
    let files: Vec<String> = crate::prompt::instruction_files(ws)
        .iter()
        .map(|p| p.strip_prefix(ws).unwrap_or(p).display().to_string().replace('\\', "/"))
        .collect();
    let procs = crate::tools::process::list_sessions().iter().filter(|p| p.2).count();
    let hooks = crate::hooks::Hooks::load(ws);
    [
        format!("• Aumory {}", env!("CARGO_PKG_VERSION")),
        format!("  └ workspace   {}", ws.display()),
        format!("    model       {} / {} (effort {:?})", cfg.active_provider, cfg.active_model, cfg.effort),
        format!("    mode        {:?} · permissions {:?}", cfg.agent_mode, cfg.permission_mode),
        format!("    vision      {}", if crate::tools::media::model_supports_vision(&cfg.active_model) { "yes" } else { "no" }),
        format!("    edit tool   {}", if crate::tools::hidden_edit_tools(&cfg.active_model, &cfg.tools.edit_tool).contains(&"apply_patch") { "edit_file / multi_edit" } else { "apply_patch" }),
        format!("    web search  {}", cfg.tools.web_search),
        format!("    AGENTS.md   {}", if files.is_empty() { "none (run /init)".into() } else { files.join(", ") }),
        format!("    trust       {}", if crate::trust::is_trusted(ws) { "trusted" } else { "untrusted" }),
        format!("    hooks       {}", if hooks.is_empty() { "none".to_string() } else { "configured (/hooks)".into() }),
        format!("    processes   {procs} running"),
        "  Use /context for the live token breakdown.".to_string(),
    ]
    .join("\n")
}

pub fn parse_slash_command(input: &str) -> Option<SlashCommand> {
    parse_for_edition(input, account::required())
}

fn parse_for_edition(input: &str, google_only: bool) -> Option<SlashCommand> {
    let input = input.trim();
    if !input.starts_with('/') {
        return None;
    }
    let parts: Vec<&str> = input.split_whitespace().collect();
    match parts[0] {
        "/connect" | "/provider" | "/providers" => Some(SlashCommand::Connect),
        "/model" => Some(SlashCommand::Model(parts.get(1).map(|s| (*s).to_string()))),
        "/models" => Some(SlashCommand::Models),
        "/effort" => {
            let level = parts.get(1).and_then(|s| parse_effort(s));
            Some(SlashCommand::Effort(level))
        }
        "/mode" => {
            let mode = parts.get(1).and_then(|s| parse_mode(s));
            Some(SlashCommand::Mode(mode))
        }
        "/plan" => Some(SlashCommand::PlanToggle(None)),
        "/build" => Some(SlashCommand::PlanToggle(Some(AgentMode::Build))),
        "/focus" if parts.get(1) == Some(&"clear") => Some(SlashCommand::FocusClear),
        "/focus" => Some(SlashCommand::PlanToggle(Some(AgentMode::Focus))),
        "/memory" => Some(SlashCommand::Memory(parts.get(1).filter(|a| **a == "forget").and(parts.get(2)).and_then(|id| id.parse().ok()))),
        "/compact" => match parts.get(1).copied() {
            Some("auto") | Some("on") => Some(SlashCommand::AutoCompact(true)),
            Some("manual") | Some("off") => Some(SlashCommand::AutoCompact(false)),
            Some(_) => {
                let focus = input.trim_start_matches("/compact").trim().to_string();
                Some(SlashCommand::Compact(if focus.is_empty() {
                    None
                } else {
                    Some(focus)
                }))
            }
            None => Some(SlashCommand::Compact(None)),
        },
        "/mcp" => {
            if parts.get(1) == Some(&"toggle") {
                parts
                    .get(2)
                    .map(|n| SlashCommand::McpToggle((*n).to_string()))
            } else {
                Some(SlashCommand::McpList)
            }
        }
        "/skills" | "/skill" => {
            if parts.get(1) == Some(&"toggle") {
                parts
                    .get(2)
                    .map(|n| SlashCommand::SkillToggle((*n).to_string()))
            } else {
                Some(SlashCommand::SkillsList)
            }
        }
        "/notifications" if google_only => Some(SlashCommand::Notifications),
        "/read" if google_only => Some(match parts.as_slice() {
            [_, id] if id.len() <= 64 && id.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-') => {
                SlashCommand::ReadNotification(id.to_string())
            }
            _ => SlashCommand::Usage("Kullanım: /read <bildirim kimliği>"),
        }),
        "/pair" if google_only && parts.len() == 1 => Some(SlashCommand::DeviceLink),
        "/login" | "/pair" if google_only => Some(SlashCommand::Usage(
            "Google oturumunuz açık. Cihaz bağlantısı için /pair yazın.",
        )),
        "/login" | "/pair" if parts.len()==1 => Some(SlashCommand::Pair),
        "/login" | "/pair" => Some(SlashCommand::Usage("Google: /login · QR: /pair")),
        "/new" => Some(SlashCommand::NewChat),
        "/fork" => Some(match parts.as_slice() {
            [_] => SlashCommand::Fork(None),
            [_, n] if n.parse::<usize>().is_ok_and(|v| v > 0) => SlashCommand::Fork(n.parse().ok()),
            _ => SlashCommand::Usage("Usage: /fork [positive turn number]"),
        }),
        "/steer" => Some(SlashCommand::Steer(input["/steer".len()..].trim().to_owned())),
        "/rewind" | "/undo" => {
            let mut turn: Option<usize> = None;
            let mut restore_files = true;
            let mut bad = false;
            for arg in parts.iter().skip(1) {
                match *arg {
                    "--keep-files" | "--chat-only" | "chat" => restore_files = false,
                    n => match n.parse::<usize>() {
                        Ok(v) if v > 0 && turn.is_none() => turn = Some(v),
                        _ => bad = true,
                    },
                }
            }
            if bad {
                Some(SlashCommand::Usage("Usage: /rewind [turn_number] [--keep-files]"))
            } else {
                Some(SlashCommand::Rewind(turn, restore_files))
            }
        }
        "/context" | "/ctx" => Some(SlashCommand::Context),
        "/diff" => Some(SlashCommand::Diff),
        "/status" => Some(SlashCommand::Status),
        "/ps" => Some(SlashCommand::Ps),
        "/stop" => Some(SlashCommand::Stop),
        "/trust" => Some(SlashCommand::Trust(!matches!(parts.get(1).copied(), Some("off" | "revoke" | "no")))),
        "/hooks" => Some(SlashCommand::Hooks),
        "/doctor" => Some(SlashCommand::Doctor),
        "/copy" => Some(SlashCommand::Copy(parts.get(1) == Some(&"code"))),
        "/worktree" => Some(match parts.get(1) {
            Some(name) => SlashCommand::Worktree((*name).to_string()),
            None => SlashCommand::Usage("Usage: /worktree <name>"),
        }),
        "/agents" => Some(SlashCommand::Agents(parts[1..].iter().map(|s| (*s).to_string()).collect())),
        "/subagents" | "/team" => Some(SlashCommand::SubagentSettings),
        "/export" => Some(SlashCommand::Export(parts.get(1).map(|s| (*s).to_string()))),
        "/chat" | "/resume" => Some(SlashCommand::Chat(parts.get(1).and_then(|n| n.parse().ok()))),
        "/clear" => Some(SlashCommand::Clear),
        "/help" => Some(SlashCommand::Help),
        "/quit" | "/exit" => Some(SlashCommand::Quit),
        _ => None,
    }
}

fn parse_effort(s: &str) -> Option<ThinkingLevel> {
    match s.to_ascii_lowercase().as_str() {
        "off" => Some(ThinkingLevel::Off),
        "low" => Some(ThinkingLevel::Low),
        "medium" => Some(ThinkingLevel::Medium),
        "high" => Some(ThinkingLevel::High),
        "xhigh" => Some(ThinkingLevel::Xhigh),
        _ => None,
    }
}

fn parse_mode(s: &str) -> Option<PermissionMode> {
    match s.to_ascii_lowercase().as_str() {
        "read_only" => Some(PermissionMode::ReadOnly),
        "ask" => Some(PermissionMode::Ask),
        "auto_edit" => Some(PermissionMode::AutoEdit),
        "full_auto" => Some(PermissionMode::FullAuto),
        _ => None,
    }
}

fn next_effort(level: ThinkingLevel) -> ThinkingLevel {
    match level {
        ThinkingLevel::Off => ThinkingLevel::Low,
        ThinkingLevel::Low => ThinkingLevel::Medium,
        ThinkingLevel::Medium => ThinkingLevel::High,
        ThinkingLevel::High => ThinkingLevel::Xhigh,
        ThinkingLevel::Xhigh => ThinkingLevel::Off,
    }
}

fn effort_index(level: ThinkingLevel) -> usize {
    EFFORT_LEVELS
        .iter()
        .position(|(l, _, _)| *l == level)
        .unwrap_or(3)
}

fn mode_index(mode: PermissionMode) -> usize {
    PERM_MODES
        .iter()
        .position(|(m, _, _)| *m == mode)
        .unwrap_or(1)
}

/// Format raw tool JSON args into a crisp human-readable command or target line.
pub fn format_tool_label(name: &str, args_preview: &str) -> (String, String) {
    let parsed: Option<serde_json::Value> = serde_json::from_str(args_preview).ok();
    match name {
        "run_shell" => {
            let cmd = parsed
                .as_ref()
                .and_then(|v| v.get("command").and_then(|s| s.as_str()))
                .unwrap_or(args_preview);
            let cwd = parsed
                .as_ref()
                .and_then(|v| v.get("cwd").and_then(|s| s.as_str()));
            let target = match cwd {
                Some(d) if !d.is_empty() => format!("$ {cmd}  (in {d})"),
                _ => format!("$ {cmd}"),
            };
            ("shell".to_string(), target)
        }
        "read_file" => {
            let path = parsed
                .as_ref()
                .and_then(|v| v.get("path").and_then(|s| s.as_str()))
                .unwrap_or(args_preview);
            let range = match (
                parsed.as_ref().and_then(|v| v.get("start_line").and_then(|n| n.as_u64())),
                parsed.as_ref().and_then(|v| v.get("end_line").and_then(|n| n.as_u64())),
            ) {
                (Some(s), Some(e)) => format!(":{s}-{e}"),
                (Some(s), None) => format!(":{s}+"),
                _ => String::new(),
            };
            ("read".to_string(), format!("{path}{range}"))
        }
        "edit_file" => {
            let path = parsed
                .as_ref()
                .and_then(|v| v.get("path").and_then(|s| s.as_str()))
                .unwrap_or(args_preview);
            ("edit".to_string(), path.to_string())
        }
        "write_file" => {
            let path = parsed
                .as_ref()
                .and_then(|v| v.get("path").and_then(|s| s.as_str()))
                .unwrap_or(args_preview);
            ("write".to_string(), path.to_string())
        }
        "list_dir" => {
            let path = parsed
                .as_ref()
                .and_then(|v| v.get("path").and_then(|s| s.as_str()))
                .filter(|p| !p.trim().is_empty())
                .unwrap_or(".");
            ("list".to_string(), path.to_string())
        }
        "search_files" => {
            let pat = parsed
                .as_ref()
                .and_then(|v| v.get("pattern").and_then(|s| s.as_str()))
                .unwrap_or(args_preview);
            let path = parsed
                .as_ref()
                .and_then(|v| v.get("path").and_then(|s| s.as_str()))
                .unwrap_or(".");
            ("search".to_string(), format!("\"{pat}\" in {path}"))
        }
        "grep" => {
            let field = |k: &str| parsed.as_ref().and_then(|v| v.get(k).and_then(|s| s.as_str())).map(str::to_string);
            let pat = field("pattern").unwrap_or_default();
            let scope = field("glob").or_else(|| field("path")).unwrap_or_else(|| ".".into());
            ("search".to_string(), format!("\"{pat}\" in {scope}"))
        }
        "glob" => ("find".into(), parsed.as_ref().and_then(|v| v["pattern"].as_str()).unwrap_or(args_preview).into()),
        "multi_edit" | "apply_patch" => {
            let path = parsed.as_ref().and_then(|v| v["path"].as_str()).unwrap_or("files");
            ("edit".to_string(), path.to_string())
        }
        "exec_command" => {
            let cmd = parsed.as_ref().and_then(|v| v["cmd"].as_str().or(v["command"].as_str())).unwrap_or(args_preview);
            ("shell".to_string(), format!("$ {cmd}"))
        }
        "write_stdin" => ("stdin".into(), format!("session {}", parsed.as_ref().map(|v| v["session_id"].to_string()).unwrap_or_default())),
        "web_fetch" => ("fetch".into(), parsed.as_ref().and_then(|v| v["url"].as_str()).unwrap_or(args_preview).into()),
        "web_search" => ("websearch".into(), format!("\"{}\"", parsed.as_ref().and_then(|v| v["query"].as_str()).unwrap_or(args_preview))),
        "view_image" => ("view".into(), parsed.as_ref().and_then(|v| v["path"].as_str()).unwrap_or(args_preview).into()),
        "read_skill" => ("skill".into(), parsed.as_ref().and_then(|a| a["name"].as_str()).unwrap_or_default().into()),
        n if n.starts_with("mcp__") => ("mcp".into(), n[5..].replace("__", " / ")),
        "update_plan" => ("plan".to_string(), "updating execution checklist".to_string()),
        "memory" | "agent_run" | "agent_control" | "focus" | "mcp" | "skill" => {
            let field = |k: &str| parsed.as_ref().and_then(|v| v.get(k)).map(|v| v.as_str().map_or(v.to_string(), str::to_string));
            let verb = if name.starts_with("agent_") { "agent" } else { name };
            let parts: Vec<String> = ["action", "name", "kind", "query", "id", "source"].iter().filter_map(|k| field(k)).collect();
            (verb.to_string(), if parts.is_empty() { "run".into() } else { parts.join(" · ") })
        }
        other => (other.to_string(), args_preview.to_string()),
    }
}

/// Onay sorusunun başlığı.
fn approval_question(tool: &str) -> &'static str {
    match tool {
        "run_shell" | "exec_command" | "write_stdin" => "Run this command?",
        t if crate::tools::is_edit_tool(t) => "Make these edits?",
        _ => "Allow this action?",
    }
}

/// Numaralı onay seçenekleri ve kısayolları.
fn approval_options(pending: &PendingApproval) -> [(String, &'static str); 3] {
    let session = match crate::permissions::command_of(&pending.details) {
        Some(cmd) if crate::permissions::SHELL_TOOLS.contains(&pending.tool_name.as_str()) => {
            let prefixes: Vec<String> = crate::permissions::split_commands(&cmd)
                .iter()
                .map(|seg| crate::permissions::prefix_for(seg).join(" "))
                .collect();
            format!("Yes, and don't ask again for `{}` this session", prefixes.join("`, `"))
        }
        _ => format!("Yes, and don't ask again for {} this session", pending.tool_name),
    };
    [
        ("Yes, proceed".to_string(), "y"),
        (session, "a"),
        ("No, tell the agent what to do differently".to_string(), "esc"),
    ]
}

/// Readable one-line target for the approval banner (`$ command`, a path, ...).
fn approval_target(tool: &str, summary: &str, details: &str) -> String {
    let known = matches!(
        tool,
        "run_shell" | "read_file" | "edit_file" | "write_file" | "list_dir" | "search_files" | "read_skill"
    );
    let text = if known {
        format_tool_label(tool, details).1
    } else {
        summary.strip_prefix(tool).unwrap_or(summary).trim().to_string()
    };
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Shorten `text` to at most `max` terminal columns, ending with `…` when cut.
fn fit_width(text: &str, max: usize) -> String {
    if Span::raw(text).width() <= max {
        return text.to_string();
    }
    let mut out = String::new();
    for ch in text.chars() {
        let mut next = out.clone();
        next.push(ch);
        if Span::raw(next.as_str()).width() + 1 > max {
            break;
        }
        out = next;
    }
    if max > 0 {
        out.push('…');
    }
    out
}

/// Tool output line as it should be shown: no trailing padding (PowerShell pads
/// table rows to the console width, which wrapped into blank rows) and no tabs.
fn clean_output_line(line: &str) -> String {
    line.trim_end().replace('\t', "    ")
}

/// One searchable item shown in the clean `/` command palette.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PaletteItem {
    pub command: String,
    pub description: String,
    pub hint: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolRunStatus {
    Running,
    Ok,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCard {
    pub call_id: String,
    pub verb: String,
    pub target: String,
    pub status: ToolRunStatus,
    pub output: String,
    pub changes: (usize, usize),
    pub summary: Option<String>,
    pub diff: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TranscriptEntry {
    User(String),
    Thinking { text: String, elapsed_secs: f64 },
    Assistant(String),
    Tool(ToolCard),
    System(String),
    Error(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TurnPhase {
    Idle,
    Connecting,
    Thinking,
    Responding,
    PreparingTool(String),
    Tool(String),
}

/// Centered modals with a provider-first flow:
/// Connect Company -> (API key if needed) -> Live-fetched Models -> Thinking Effort,
/// plus interactive Skills & MCP managers.
#[derive(Debug, Clone, PartialEq)]
pub enum ActiveModal {
    Providers {
        search: String,
        selected: usize,
    },
    ProviderConnect {
        provider: String,
        display_name: String,
        requires_key: bool,
        configured: bool,
        api_key: String,
        base_url: String,
        /// 0 = API Key, 1 = Base URL
        field: usize,
        verifying: bool,
        error: Option<String>,
    },
    ModelPicker {
        provider: String,
        display_name: String,
        search: String,
        selected: usize,
        loading: bool,
        models: Vec<ModelInfo>,
        error: Option<String>,
    },
    EffortPicker {
        provider: String,
        model: String,
        selected: usize,
    },
    ModePicker {
        selected: usize,
    },
    Skills {
        search: String,
        selected: usize,
        installing: bool,
        install_name: String,
        install_url: String,
        /// 0 = Name, 1 = URL
        install_field: usize,
        status: Option<String>,
    },
    Mcp {
        search: String,
        selected: usize,
        adding: bool,
        add_name: String,
        add_target: String,
        /// 0 = Name, 1 = Command or URL
        add_field: usize,
        status: Option<String>,
    },
    QrPair {
        code: String,
        payload: String,
    },
    Rewind {
        selected: usize,
        restore_files: bool,
    },
    /// Saved sub-agent and work-room defaults (see `SETTING_FIELDS`).
    SubagentSettings {
        selected: usize,
        draft: shared::SubagentSettings,
        /// Text being typed for the selected field.
        editing: Option<String>,
        status: Option<String>,
    },
}

pub struct TuiState {
    pub workspace: String,
    pub provider: String,
    pub model: String,
    pub effort: ThinkingLevel,
    pub mode: PermissionMode,
    pub agent_mode: AgentMode,
    pub auto_compact: bool,
    pub context_window: u64,
    pub estimated_context_tokens: u64,
    pub providers: Vec<ProviderInfo>,
    pub mcp_servers: Vec<McpServerInfo>,
    pub skills: Vec<SkillInfo>,
    pub prompt_templates: Vec<shared::PromptTemplateInfo>,
    pub plan: Vec<PlanStep>,
    pub checkpoints: Vec<TurnCheckpointInfo>,
    pub prompt_stash: Vec<String>,
    /// Full text behind each `[Yapıştırılan metin #N ...]` marker (id = index + 1).
    pub pastes: Vec<String>,
    pub show_plan_expanded: bool,
    pub entries: Vec<TranscriptEntry>,
    /// Mouse text selection (anchor, cursor) in screen cells.
    pub selection: Option<(Position, Position)>,
    /// Text of the last drawn frame, one string per row, for copying.
    pub screen_rows: Vec<String>,
    /// Short-lived footer notice, e.g. "Kopyalandı".
    pub toast: Option<(String, Instant)>,
    pub thinking_buf: String,
    pub content_buf: String,
    pub show_thinking: bool,
    pub expand_tools: bool,
    pub queued: std::collections::VecDeque<String>,
    active_turn: Option<String>,
    local_steers: Vec<String>,
    pub phase: TurnPhase,
    pub turn_started_at: Option<Instant>,
    pub thinking_started_at: Option<Instant>,
    pub thinking_elapsed_secs: f64,
    pub first_token_at: Option<Instant>,
    pub pending_approval: Option<PendingApproval>,
    /// Onay menüsünde seçili satır (0: evet, 1: oturumda sorma, 2: hayır).
    pub approval_choice: usize,
    pub modal: Option<ActiveModal>,
    pub remote_online: bool,
    pub local_portal_url: Option<String>,
    pub tokens_per_sec: f64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub busy: bool,
    pub tick: usize,
    pub input: String,
    pub cursor: usize,
    pub history: Vec<String>,
    pub history_idx: Option<usize>,
    pub palette_idx: usize,
    pub mention_idx: usize,
    pub mention_dismissed_at: Option<usize>,
    /// Last seen status per sub-agent, so only transitions are printed.
    pub subagents: std::collections::HashMap<String, shared::SubagentStatus>,
    pub scroll_offset: usize,
    pub auto_scroll: bool,
}

impl Default for TuiState {
    fn default() -> Self {
        Self::new()
    }
}

impl TuiState {
    pub fn new() -> Self {
        let defaults = AppConfig::default();
        Self {
            workspace: ".".to_string(),
            provider: defaults.active_provider.clone(),
            model: defaults.active_model.clone(),
            effort: defaults.effort,
            mode: defaults.permission_mode,
            agent_mode: defaults.agent_mode,
            auto_compact: defaults.auto_compact,
            context_window: defaults.active_context_window(),
            estimated_context_tokens: 0,
            providers: defaults.provider_infos(),
            mcp_servers: Vec::new(),
            skills: Vec::new(),
            prompt_templates: Vec::new(),
            plan: Vec::new(),
            checkpoints: Vec::new(),
            prompt_stash: Vec::new(),
            pastes: Vec::new(),
            show_plan_expanded: false,
            entries: Vec::new(),
            selection: None,
            screen_rows: Vec::new(),
            toast: None,
            thinking_buf: String::new(),
            content_buf: String::new(),
            show_thinking: true,
            expand_tools: false,
            queued: Default::default(),
            active_turn: None,
            local_steers: Vec::new(),
            phase: TurnPhase::Idle,
            turn_started_at: None,
            thinking_started_at: None,
            thinking_elapsed_secs: 0.0,
            first_token_at: None,
            pending_approval: None,
            approval_choice: 0,
            modal: None,
            remote_online: false,
            local_portal_url: None,
            tokens_per_sec: 0.0,
            prompt_tokens: 0,
            completion_tokens: 0,
            busy: false,
            tick: 0,
            input: String::new(),
            cursor: 0,
            history: Vec::new(),
            history_idx: None,
            palette_idx: 0,
            mention_idx: 0,
            mention_dismissed_at: None,
            subagents: std::collections::HashMap::new(),
            scroll_offset: 0,
            auto_scroll: true,
        }
    }

    pub fn push_system(&mut self, text: impl Into<String>) {
        self.entries.push(TranscriptEntry::System(text.into()));
    }

    pub fn push_error(&mut self, text: impl Into<String>) {
        self.entries.push(TranscriptEntry::Error(text.into()));
    }

    pub fn apply_event(&mut self, ev: &AgentEvent) {
        match ev {
            AgentEvent::StateSnapshot {
                workspace,
                provider,
                model,
                effort,
                permission_mode,
                agent_mode,
                auto_compact,
                context_window,
                estimated_context_tokens,
                plan,
                skills,
                mcp_servers,
                pending_approvals,
                stats,
                ..
            } => {
                self.workspace = workspace.clone();
                self.provider = provider.clone();
                self.model = model.clone();
                self.effort = *effort;
                self.mode = *permission_mode;
                self.agent_mode = *agent_mode;
                self.auto_compact = *auto_compact;
                if *context_window > 0 {
                    self.context_window = *context_window;
                }
                self.estimated_context_tokens = *estimated_context_tokens;
                self.plan = plan.clone();
                self.skills = skills.clone();
                self.mcp_servers = mcp_servers.clone();
                self.pending_approval = pending_approvals.first().cloned();
                self.tokens_per_sec = stats.tokens_per_sec;
                self.prompt_tokens = stats.prompt_tokens;
                self.completion_tokens = stats.completion_tokens;
            }
            AgentEvent::Conversations { active, titles, transcript, plan, estimated_tokens, checkpoints } => {
                self.checkpoints = checkpoints.clone();
                if let Some(messages) = transcript {
                    self.entries.clear();
                    self.thinking_buf.clear();
                    self.content_buf.clear();
                    self.queued.clear();
                    self.plan = plan.clone();
                    self.estimated_context_tokens = *estimated_tokens;
                    self.auto_scroll = true;
                    // An empty chat shows the welcome screen instead of a "Chat N" header.
                    if !messages.is_empty() {
                        self.push_system(format!("Chat {}  {}", active + 1, titles.get(*active).cloned().unwrap_or_default()));
                    }
                    for m in messages {
                        if m.content.is_empty() { continue; }
                        self.entries.push(match m.role {
                            shared::MessageRole::User => TranscriptEntry::User(m.content.clone()),
                            shared::MessageRole::Assistant => TranscriptEntry::Assistant(m.content.clone()),
                            _ => TranscriptEntry::System(m.content.chars().take(240).collect()),
                        });
                    }
                }
            }
            AgentEvent::Checkpoints { items } => {
                self.checkpoints = items.clone();
            }
            AgentEvent::TurnRewound {
                turn_index,
                restored_prompt,
                restored_files,
                transcript,
                plan,
                estimated_tokens,
                checkpoints,
            } => {
                self.entries.clear();
                self.thinking_buf.clear();
                self.content_buf.clear();
                self.queued.clear();
                self.plan = plan.clone();
                self.checkpoints = checkpoints.clone();
                self.estimated_context_tokens = *estimated_tokens;
                self.auto_scroll = true;
                for m in transcript {
                    if m.content.is_empty() {
                        continue;
                    }
                    self.entries.push(match m.role {
                        shared::MessageRole::User => TranscriptEntry::User(m.content.clone()),
                        shared::MessageRole::Assistant => TranscriptEntry::Assistant(m.content.clone()),
                        _ => TranscriptEntry::System(m.content.chars().take(240).collect()),
                    });
                }
                let summary = if restored_files.is_empty() {
                    format!("Rewound to before turn {turn_index} (prompt restored to editor).")
                } else {
                    format!(
                        "Rewound to before turn {turn_index}; restored {} file(s): {}",
                        restored_files.len(),
                        restored_files.join(", ")
                    )
                };
                self.push_system(summary);
                if !restored_prompt.is_empty() {
                    self.set_input(restored_prompt.clone());
                }
            }
            AgentEvent::WorkspaceFiles { .. } => {}
            AgentEvent::PromptTemplates { items } => {
                self.prompt_templates = items.clone();
            }
            AgentEvent::InlineBashResult {
                command,
                ok,
                exit_code,
                output,
                included_in_context,
            } => {
                let prefix = if *included_in_context { "!" } else { "!!" };
                let code = exit_code
                    .map(|c| format!("exit {c}"))
                    .unwrap_or_else(|| if *ok { "ok".into() } else { "err".into() });
                let scope = if *included_in_context {
                    "in context"
                } else {
                    "local only"
                };
                let preview: String = output.trim_end().chars().take(600).collect();
                if preview.is_empty() {
                    self.push_system(format!("{prefix}{command} ({code}, {scope})"));
                } else {
                    self.push_system(format!("{prefix}{command} ({code}, {scope})\n{preview}"));
                }
            }
            AgentEvent::ContextBreakdown {
                context_window,
                total_tokens,
                system_tokens,
                tools_tokens,
                user_tokens,
                assistant_tokens,
                tool_result_tokens,
                message_count,
                auto_compact,
                threshold_tokens,
            } => {
                let pct = ((*total_tokens as f64 / (*context_window).max(1) as f64) * 100.0).min(100.0);
                self.push_system(format!(
                    "Context {total_tokens}/{context_window} tok ({pct:.1}%) · {message_count} msgs · auto-compact {} (threshold {threshold_tokens})\n  system: {system_tokens} · tools: {tools_tokens} · user: {user_tokens} · assistant: {assistant_tokens} · tool results: {tool_result_tokens}",
                    if *auto_compact { "on" } else { "off" }
                ));
            }
            AgentEvent::SessionExported {
                title,
                markdown,
                saved_path,
            } => {
                if let Some(path) = saved_path {
                    self.push_system(format!("exported '{title}' -> {path} ({} chars)", markdown.len()));
                } else {
                    self.push_system(format!("exported '{title}' ({} chars)", markdown.len()));
                }
            }
            AgentEvent::ProvidersList {
                providers,
                active_provider,
                active_model,
                effort,
            } => {
                self.providers = providers.clone();
                self.provider = active_provider.clone();
                self.model = active_model.clone();
                self.effort = *effort;
                if let Some(m) = self
                    .providers
                    .iter()
                    .flat_map(|p| p.models.iter())
                    .find(|m| m.id == self.model && m.provider == self.provider)
                {
                    self.context_window = m.context_window;
                }
            }
            AgentEvent::ProviderModelsFetched {
                provider,
                models,
                error,
            } => {
                // Update whichever modal was waiting on this live fetch.
                match self.modal.take() {
                    Some(ActiveModal::ProviderConnect {
                        provider: p,
                        display_name,
                        requires_key,
                        configured,
                        api_key,
                        base_url,
                        field,
                        ..
                    }) if p == *provider => {
                        if let Some(err) = error {
                            self.modal = Some(ActiveModal::ProviderConnect {
                                provider: p,
                                display_name,
                                requires_key,
                                configured,
                                api_key,
                                base_url,
                                field,
                                verifying: false,
                                error: Some(err.clone()),
                            });
                        } else {
                            self.push_system(format!(
                                "Loaded {} models from {display_name}",
                                models.len()
                            ));
                            self.modal = Some(ActiveModal::ModelPicker {
                                provider: p,
                                display_name,
                                search: String::new(),
                                selected: 0,
                                loading: false,
                                models: models.clone(),
                                error: None,
                            });
                        }
                    }
                    Some(ActiveModal::ModelPicker {
                        provider: p,
                        display_name,
                        search,
                        ..
                    }) if p == *provider => {
                        let sel = models
                            .iter()
                            .position(|m| m.id == self.model)
                            .unwrap_or(0);
                        self.modal = Some(ActiveModal::ModelPicker {
                            provider: p,
                            display_name,
                            search,
                            selected: sel,
                            loading: false,
                            models: models.clone(),
                            error: error.clone(),
                        });
                    }
                    other => {
                        self.modal = other;
                    }
                }
            }
            AgentEvent::PlanUpdated { steps } => {
                self.plan = steps.clone();
            }
            AgentEvent::SubagentUpdated { agent } => {
                if self.subagents.insert(agent.id.clone(), agent.status) != Some(agent.status) {
                    let detail = match agent.status {
                        shared::SubagentStatus::Pending | shared::SubagentStatus::Running => agent.task.lines().next().unwrap_or_default().chars().take(90).collect(),
                        _ => format!("{} tok · {}", agent.tokens_used, agent.result.lines().next().unwrap_or_default().chars().take(80).collect::<String>()),
                    };
                    self.push_system(format!(
                        "agent {} ({}) {} · {detail}",
                        agent.name,
                        agent.id,
                        crate::subagents::status_name(agent.status)
                    ));
                }
            }
            AgentEvent::SubagentTransfer { message } if message.kind == "message" => {
                let text: String = message.text.chars().take(100).collect();
                self.push_system(format!("msg {} -> {}: {text}", message.from, message.to));
            }
            AgentEvent::SubagentTransfer { .. } | AgentEvent::RoomUpdated { .. } | AgentEvent::Memories { .. } => {}
            AgentEvent::SubagentSettingsState { settings, error } => {
                // Keep an open settings window in step with changes made on the web.
                if let Some(ActiveModal::SubagentSettings { draft, editing: None, status, .. }) = &mut self.modal {
                    *draft = settings.clone();
                    *status = Some(match error {
                        Some(err) => format!("Not saved: {err}"),
                        None => "Saved and applied.".into(),
                    });
                }
            }
            AgentEvent::Subagents { agents, .. } => {
                for agent in agents {
                    self.subagents.insert(agent.id.clone(), agent.status);
                }
            }
            AgentEvent::ContextCompacted {
                before_messages,
                after_messages,
                before_tokens,
                after_tokens,
                auto,
                ..
            } => {
                self.estimated_context_tokens = *after_tokens;
                if before_tokens == after_tokens {
                    self.push_system("Context unchanged. No smaller summary was available.");
                    return;
                }
                let tag = if *auto { "auto-compacted" } else { "compacted" };
                self.push_system(format!(
                    "{tag}: {before_messages} -> {after_messages} msgs (~{} -> ~{} tok)",
                    format_compact_num(*before_tokens),
                    format_compact_num(*after_tokens)
                ));
            }
            AgentEvent::Steering { text, status, .. } => {
                if status == "queued" {
                    self.push_system("Steering queued. Pending tools will be skipped.");
                    return;
                }
                // A remote client shares the event stream, but owns its own draft.
                let local = self.local_steers.iter().position(|s| s == text);
                if let Some(i) = local {
                    self.local_steers.remove(i);
                }
                match status.as_str() {
                    "applied" => {
                        self.flush_streaming_buffers();
                        self.entries.push(TranscriptEntry::User(format!("Steer · {text}")));
                    }
                    "returned" if local.is_some() => {
                        self.set_input(if self.input.is_empty() {
                            text.clone()
                        } else {
                            format!("{}\n\n{text}", self.input)
                        });
                        self.push_system("Steering not applied. Restored to editor.");
                    }
                    "returned" => self.push_system("Remote steering not applied."),
                    _ => {}
                }
            }
            AgentEvent::TurnStarted { turn_id, .. } => {
                self.active_turn = Some(turn_id.clone());
                self.busy = true;
                self.phase = TurnPhase::Connecting;
                self.turn_started_at = Some(Instant::now());
                self.thinking_started_at = None;
                self.thinking_elapsed_secs = 0.0;
                self.first_token_at = None;
                self.thinking_buf.clear();
                self.content_buf.clear();
            }
            AgentEvent::ThinkingDelta { text, .. } => {
                if self.first_token_at.is_none() {
                    self.first_token_at = Some(Instant::now());
                }
                if self.thinking_started_at.is_none() {
                    self.thinking_started_at = Some(Instant::now());
                }
                self.phase = TurnPhase::Thinking;
                self.thinking_buf.push_str(text);
                if let Some(t0) = self.thinking_started_at {
                    self.thinking_elapsed_secs = t0.elapsed().as_secs_f64();
                }
            }
            AgentEvent::ContentDelta { text, .. } => {
                if self.first_token_at.is_none() {
                    self.first_token_at = Some(Instant::now());
                }
                if !self.thinking_buf.is_empty() {
                    self.flush_thinking_buffer();
                }
                self.phase = TurnPhase::Responding;
                self.content_buf.push_str(text);
            }
            AgentEvent::ToolStarted {
                call_id,
                name,
                args_preview,
                ..
            } => {
                self.flush_streaming_buffers();
                let (verb, target) = format_tool_label(name, args_preview);
                self.phase = TurnPhase::Tool(verb.clone());
                self.entries.push(TranscriptEntry::Tool(ToolCard {
                    call_id: call_id.clone(),
                    verb,
                    target,
                    status: ToolRunStatus::Running,
                    output: String::new(),
                    changes: (0, 0),
                    summary: None,
                    diff: None,
                }));
            }
            AgentEvent::ToolOutput { call_id, chunk, .. } => {
                let cleaned = chunk.replace('\r', "");
                if let Some(TranscriptEntry::Tool(card)) = self
                    .entries
                    .iter_mut()
                    .rev()
                    .find(|e| matches!(e, TranscriptEntry::Tool(c) if c.call_id == *call_id))
                {
                    card.output.push_str(&cleaned);
                    if card.output.len() > 65536 {
                        let mut cut = card.output.len() - 49152;
                        while !card.output.is_char_boundary(cut) { cut += 1; }
                        card.output.drain(..cut);
                    }
                }
            }
            AgentEvent::ToolFinished {
                call_id,
                ok,
                summary,
                diff,
                ..
            } => {
                if let Some(TranscriptEntry::Tool(card)) = self
                    .entries
                    .iter_mut()
                    .rev()
                    .find(|e| matches!(e, TranscriptEntry::Tool(c) if c.call_id == *call_id))
                {
                    card.status = if *ok {
                        ToolRunStatus::Ok
                    } else {
                        ToolRunStatus::Failed
                    };
                    if !summary.is_empty() {
                        card.summary = Some(summary.clone());
                    }
                    if let Some(d) = diff {
                        if !d.is_empty() {
                            card.changes = diff_counts(d);
                            card.diff = Some(d.clone());
                        }
                    }
                }
                if self.busy {
                    self.phase = TurnPhase::Connecting;
                }
            }
            AgentEvent::TurnFinished {
                prompt_tokens,
                completion_tokens,
                tokens_per_sec,
                ..
            } => {
                self.flush_streaming_buffers();
                self.busy = false;
                self.active_turn = None;
                self.phase = TurnPhase::Idle;
                self.turn_started_at = None;
                self.thinking_started_at = None;
                self.first_token_at = None;
                self.prompt_tokens = self.prompt_tokens.saturating_add(*prompt_tokens);
                self.completion_tokens = self.completion_tokens.saturating_add(*completion_tokens);
                if *prompt_tokens > 0 {
                    self.estimated_context_tokens =
                        prompt_tokens.saturating_add(*completion_tokens);
                }
                self.tokens_per_sec = *tokens_per_sec;
            }
            AgentEvent::ApprovalRequest {
                request_id,
                tool_name,
                summary,
                details,
                diff,
            } => {
                self.pending_approval = Some(PendingApproval {
                    request_id: request_id.clone(),
                    tool_name: tool_name.clone(),
                    summary: summary.clone(),
                    details: details.clone(),
                    diff: diff.clone(),
                });
            }
            AgentEvent::ApprovalResolved {
                request_id,
                decision,
                decided_by,
            } => {
                if let Some(pending) = &self.pending_approval {
                    if pending.request_id == *request_id {
                        self.pending_approval = None;
                    }
                }
                self.push_system(format!(
                    "approval {request_id}: {:?} by {decided_by}",
                    decision
                ));
            }
            AgentEvent::ModelFilesList { .. } => {}
            AgentEvent::ModelDownloadProgress {
                filename,
                downloaded_bytes,
                total_bytes,
                done,
                error,
            } => {
                if let Some(err) = error {
                    self.push_error(format!("download failed ({filename}): {err}"));
                } else if *done {
                    self.push_system(format!("downloaded {filename} ({downloaded_bytes} bytes)"));
                } else if let Some(total) = total_bytes {
                    let pct = (*downloaded_bytes as f64 / (*total).max(1) as f64) * 100.0;
                    self.push_system(format!("downloading {filename}: {pct:.1}%"));
                }
            }
            AgentEvent::StatusUpdate { phase, detail, .. } => {
                if self.busy {
                    if phase == "stopped" {
                        self.flush_streaming_buffers();
                        self.busy = false;
                        self.active_turn = None;
                        self.phase = TurnPhase::Idle;
                        self.turn_started_at = None;
                        if detail == "Cancelled" { self.push_system(detail.clone()); }
                    } else if phase == "preparing_tool" || phase == "file_draft" || phase == "retrying" {
                        self.phase = TurnPhase::PreparingTool(detail.clone());
                    } else {
                        self.phase = TurnPhase::Connecting;
                    }
                }
            }
            AgentEvent::Notification { id, title, body } => {
                self.push_system(notification_text(id, title, body));
            }
            // Ayarlar olayı uzak istemciler içindir; terminalde /status kullanılır.
            AgentEvent::AgentSettings { .. } => {}
            AgentEvent::ErrorEvent { message } => {
                self.push_error(format!("error: {message}"));
            }
        }
    }

    fn flush_thinking_buffer(&mut self) {
        if !self.thinking_buf.is_empty() {
            let text = std::mem::take(&mut self.thinking_buf);
            let secs = self
                .thinking_started_at
                .take()
                .map(|t| t.elapsed().as_secs_f64())
                .unwrap_or(self.thinking_elapsed_secs);
            self.entries.push(TranscriptEntry::Thinking {
                text,
                elapsed_secs: secs,
            });
            self.thinking_elapsed_secs = 0.0;
        }
    }

    fn flush_streaming_buffers(&mut self) {
        self.flush_thinking_buffer();
        if !self.content_buf.is_empty() {
            let c = std::mem::take(&mut self.content_buf);
            self.entries.push(TranscriptEntry::Assistant(c));
        }
    }

    /// Filter AI companies (providers) by live modal search text.
    pub fn filtered_providers(&self, search: &str) -> Vec<&ProviderInfo> {
        let q = search.trim().to_ascii_lowercase();
        let mut results: Vec<_> = self.providers
            .iter()
            .filter(|p| {
                if q.is_empty() {
                    return true;
                }
                p.name.to_ascii_lowercase().contains(&q)
                    || p.display_name.to_ascii_lowercase().contains(&q)
                    || p.base_url.to_ascii_lowercase().contains(&q)
            })
            .collect();
        results.sort_by_key(|p| (!p.active, !p.configured, p.display_name.to_ascii_lowercase()));
        results
    }

    /// Concise, clean top-level `/` command menu (zero hardcoded model spam!).
    pub fn palette_items(&self) -> Vec<PaletteItem> {
        let mut items = vec![
            PaletteItem {
                command: "/connect".into(),
                description: "Connect AI provider (API key) & fetch live models".into(),
                hint: "Ctrl+P".into(),
            },
            PaletteItem {
                command: "/model".into(),
                description: "Select live model from connected provider".into(),
                hint: "Ctrl+M".into(),
            },
            PaletteItem {
                command: "/effort".into(),
                description: "Choose thinking / reasoning budget".into(),
                hint: "Shift+Tab".into(),
            },
            PaletteItem {
                command: "/mode".into(),
                description: "Set permission policy (read_only, ask, auto_edit, full_auto)".into(),
                hint: format!("{:?}", self.mode).to_lowercase(),
            },
            PaletteItem {
                command: "/plan".into(),
                description: match self.agent_mode {
                    AgentMode::Plan => "Switch back to Build mode (full file & shell tools)".into(),
                    _ => "Switch to read-only Plan mode (step checklist)".into(),
                },
                hint: "Alt+M".into(),
            },
            PaletteItem {
                command: "/focus".into(),
                description: "Focus mode: lock onto one task until its criteria are met (/focus clear)".into(),
                hint: "Alt+M".into(),
            },
            PaletteItem {
                command: "/memory".into(),
                description: "What the agent remembers about you; /memory forget <id>".into(),
                hint: "memory".into(),
            },
            PaletteItem {
                command: "/compact".into(),
                description: "Compact conversation context into a summary".into(),
                hint: if self.auto_compact { "auto" } else { "manual" }.into(),
            },
            PaletteItem {
                command: if self.auto_compact {
                    "/compact manual".into()
                } else {
                    "/compact auto".into()
                },
                description: if self.auto_compact {
                    "Switch context compaction to manual mode".into()
                } else {
                    "Enable automatic compaction at 80% window".into()
                },
                hint: "toggle".into(),
            },
            PaletteItem {
                command: "/models".into(),
                description: "List local GGUF model files on disk".into(),
                hint: "local".into(),
            },
            PaletteItem {
                command: "/mcp".into(),
                description: format!("Manage MCP servers ({} configured)", self.mcp_servers.len()),
                hint: "tools".into(),
            },
            PaletteItem {
                command: "/skills".into(),
                description: format!("Manage SKILL.md skills ({} found)", self.skills.len()),
                hint: "skills".into(),
            },
            PaletteItem {
                command: "/pair".into(),
                description: if account::required() {
                    "Tam erişim daveti oluştur · QR ve kısa kod".into()
                } else {
                    "Show QR code to link Web & Android".into()
                },
                hint: "remote".into(),
            },
            PaletteItem {
                command: "/chat".into(),
                description: "List chats or resume with /chat <number>".into(),
                hint: "/new".into(),
            },
            PaletteItem {
                command: "/fork".into(),
                description: "Branch this chat through turn N (default: all)".into(),
                hint: "/fork [N]".into(),
            },
            PaletteItem {
                command: "/rewind".into(),
                description: "Undo a turn & optionally restore modified files".into(),
                hint: "/undo".into(),
            },
            PaletteItem {
                command: "/steer".into(),
                description: "Guide the active turn and skip unstarted tools".into(),
                hint: "Alt+S".into(),
            },
            PaletteItem {
                command: "/subagents".into(),
                description: "Sub-agent & work room defaults (model, limits, team size)".into(),
                hint: "settings".into(),
            },
            PaletteItem {
                command: "/agents".into(),
                description: "List sub-agents; stop|resume|msg <id> ...".into(),
                hint: "team".into(),
            },
            PaletteItem {
                command: "/init".into(),
                description: "Analyze the project and write AGENTS.md instructions".into(),
                hint: "AGENTS.md".into(),
            },
            PaletteItem { command: "/review".into(), description: "Review uncommitted changes (or: base <branch> | commit <sha>)".into(), hint: "P0-P3".into() },
            PaletteItem { command: "/diff".into(), description: "Show git diff including untracked files".into(), hint: "git".into() },
            PaletteItem {
                command: "/context".into(),
                description: "Inspect live token breakdown across prompt, tools & turns".into(),
                hint: "ctx".into(),
            },
            PaletteItem {
                command: "/export".into(),
                description: "Export conversation & plan to Markdown file".into(),
                hint: ".md".into(),
            },
            PaletteItem {
                command: "/clear".into(),
                description: "Clear transcript, plan, and conversation memory".into(),
                hint: "session".into(),
            },
            PaletteItem {
                command: "/help".into(),
                description: "Show keyboard shortcuts and commands".into(),
                hint: "info".into(),
            },
            PaletteItem {
                command: "/quit".into(),
                description: "Exit codeagent".into(),
                hint: "Ctrl+C".into(),
            },
        ];

        if account::required() {
            items.push(PaletteItem {
                command: "/notifications".into(),
                description: "Okunmamış bildirimleri listele".into(),
                hint: "/read ID".into(),
            });
        } else {
            items.push(PaletteItem {
                command: "/login".into(),
                description: "Sign in with Google".into(),
                hint: "remote".into(),
            });
        }

        // Include discovered Markdown prompt templates (`.codeagent/prompts/*.md`).
        for tpl in &self.prompt_templates {
            items.push(PaletteItem {
                command: format!("/{}", tpl.name),
                description: tpl.description.clone(),
                hint: format!("tpl:{}", tpl.source),
            });
        }

        // Only expand individual MCP/skill toggles when user explicitly filters for them.
        let q = self.input.trim_start_matches('/').trim().to_ascii_lowercase();
        if q.starts_with("mcp ") {
            for s in &self.mcp_servers {
                items.push(PaletteItem {
                    command: format!("/mcp toggle {}", s.name),
                    description: s.target.clone(),
                    hint: if s.enabled { "on" } else { "off" }.into(),
                });
            }
        } else if q.starts_with("skill ") {
            for sk in &self.skills {
                items.push(PaletteItem {
                    command: format!("/skill toggle {}", sk.name),
                    description: sk.description.clone(),
                    hint: if sk.enabled { "on" } else { "off" }.into(),
                });
            }
        }

        items
    }

    /// Filter `/` command palette items using fast case-insensitive token matching.
    pub fn filtered_palette(&self) -> Vec<PaletteItem> {
        if self.modal.is_some() || !self.input.starts_with('/') || self.input.contains('\n') {
            return Vec::new();
        }
        let query = self.input.trim_start_matches('/').trim().to_ascii_lowercase();
        let all = self.palette_items();
        if query.is_empty() {
            return all;
        }
        let terms: Vec<&str> = query.split_whitespace().collect();
        let mut scored: Vec<(usize, PaletteItem)> = all
            .into_iter()
            .filter_map(|item| {
                let hay = format!(
                    "{} {} {}",
                    item.command.to_ascii_lowercase(),
                    item.description.to_ascii_lowercase(),
                    item.hint.to_ascii_lowercase()
                );
                if !terms.iter().all(|t| hay.contains(t)) {
                    return None;
                }
                let cmd_l = item.command.to_ascii_lowercase();
                let rank = if cmd_l.starts_with(&format!("/{query}")) {
                    0
                } else if cmd_l.contains(&query) {
                    1
                } else {
                    2
                };
                Some((rank, item))
            })
            .collect();
        scored.sort_by_key(|(rank, _)| *rank);
        scored.into_iter().map(|(_, it)| it).collect()
    }

    pub fn insert_char(&mut self, c: char) {
        self.input.insert(self.cursor, c);
        self.cursor += c.len_utf8();
        self.palette_idx = 0;
        self.mention_idx = 0;
        if c.is_whitespace() {
            self.mention_dismissed_at = None;
        }
    }

    /// Insert arbitrary (possibly multi-line) pasted text without submitting.
    /// Görsel eki işaretini imlecin olduğu yere ekler; motor gönderirken yükler.
    pub fn attach_image(&mut self, path: &std::path::Path) {
        let marker = format!("{}{}] ", crate::tools::media::IMAGE_MARKER, path.display());
        self.input.insert_str(self.cursor, &marker);
        self.cursor += marker.len();
    }

    /// Yapıştırılan metin tek bir görsel dosya yoluysa (sürükle-bırak) eke çevirir.
    fn pasted_image_path(raw: &str) -> Option<std::path::PathBuf> {
        let trimmed = raw.trim().trim_matches(|c| c == '"' || c == '\'');
        let path = std::path::PathBuf::from(trimmed);
        (!trimmed.contains('\n') && crate::tools::media::is_image_path(&path) && path.is_file()).then_some(path)
    }

    pub fn paste_text(&mut self, raw: &str) {
        let normalized: String = raw
            .replace("\r\n", "\n")
            .replace('\r', "\n")
            .replace('\t', "    ")
            .chars()
            .filter(|c| *c == '\n' || !c.is_control())
            .collect();
        if normalized.is_empty() {
            return;
        }
        // Large pastes become one compact marker (Pi-style); the full text is
        // restored when the prompt is sent.
        let inserted = if normalized.lines().count() > PASTE_INLINE_MAX_LINES
            || normalized.chars().count() > PASTE_INLINE_MAX_CHARS
        {
            let content = normalized.trim_end_matches('\n').to_string();
            self.pastes.push(content);
            paste_marker(self.pastes.len(), self.pastes.last().expect("just pushed"))
        } else {
            normalized
        };
        self.input.insert_str(self.cursor, &inserted);
        self.cursor += inserted.len();
        self.palette_idx = 0;
        self.mention_idx = 0;
        self.mention_dismissed_at = None;
    }

    pub fn backspace(&mut self) {
        if self.cursor == 0 {
            return;
        }
        // A paste marker is deleted as one unit.
        let before = &self.input[..self.cursor];
        if let Some(marker) = (1..=self.pastes.len())
            .map(|id| paste_marker(id, &self.pastes[id - 1]))
            .find(|m| before.ends_with(m.as_str()))
        {
            let start = self.cursor - marker.len();
            self.input.drain(start..self.cursor);
            self.cursor = start;
            self.palette_idx = 0;
            self.mention_idx = 0;
            return;
        }
        let prev = self.input[..self.cursor]
            .char_indices()
            .next_back()
            .map(|(i, _)| i)
            .unwrap_or(0);
        self.input.drain(prev..self.cursor);
        self.cursor = prev;
        self.palette_idx = 0;
        self.mention_idx = 0;
        if self.mention_dismissed_at.is_some_and(|at| at >= self.cursor) {
            self.mention_dismissed_at = None;
        }
    }

    pub fn delete_char(&mut self) {
        if self.cursor >= self.input.len() {
            return;
        }
        let next = self.input[self.cursor..]
            .chars()
            .next()
            .map(|c| self.cursor + c.len_utf8())
            .unwrap_or(self.input.len());
        self.input.drain(self.cursor..next);
        self.palette_idx = 0;
        self.mention_idx = 0;
    }

    pub fn move_left(&mut self) {
        if self.cursor > 0 {
            self.cursor = self.input[..self.cursor]
                .char_indices()
                .next_back()
                .map(|(i, _)| i)
                .unwrap_or(0);
        }
    }

    pub fn move_right(&mut self) {
        if self.cursor < self.input.len() {
            if let Some(c) = self.input[self.cursor..].chars().next() {
                self.cursor += c.len_utf8();
            }
        }
    }

    pub fn set_input(&mut self, text: String) {
        self.cursor = text.len();
        self.input = text;
        self.palette_idx = 0;
        self.mention_idx = 0;
        self.mention_dismissed_at = None;
    }

    /// Detect an active `@file` mention token ending at `self.cursor`.
    pub fn active_file_mention(&self) -> Option<(usize, usize, String)> {
        if self.modal.is_some() || (self.input.starts_with('/') && !self.input.contains('\n')) {
            return None;
        }
        let cur = self.cursor.min(self.input.len());
        let before = &self.input[..cur];
        let at_idx = before.rfind('@')?;
        if self.mention_dismissed_at == Some(at_idx) {
            return None;
        }
        if at_idx > 0 {
            let prev = before[..at_idx].chars().next_back()?;
            if !prev.is_whitespace() && !matches!(prev, '(' | '[' | '{' | '<' | '`' | '"' | '\'') {
                return None;
            }
        }
        let query = &before[at_idx + 1..];
        if query.chars().any(char::is_whitespace) {
            return None;
        }
        Some((at_idx, cur, query.to_string()))
    }

    /// Return fuzzy-matched workspace files for an active `@query` mention.
    pub fn filtered_file_mentions(&self) -> Vec<String> {
        let Some((_, _, query)) = self.active_file_mention() else {
            return Vec::new();
        };
        crate::mentions::suggest(std::path::Path::new(&self.workspace), &query, 10)
    }

    /// Replace the active `@query` mention with the chosen path. The `@` stays
    /// so the engine attaches the file on send; a folder keeps the popup open
    /// so the user can drill down.
    pub fn apply_file_mention(&mut self, path: &str) -> bool {
        let Some((at_idx, cur, _)) = self.active_file_mention() else {
            return false;
        };
        let replacement = if path.contains(' ') {
            format!("@\"{path}\" ")
        } else if path.ends_with('/') {
            format!("@{path}")
        } else {
            format!("@{path} ")
        };
        self.input.replace_range(at_idx..cur, &replacement);
        self.cursor = at_idx + replacement.len();
        self.mention_idx = 0;
        self.mention_dismissed_at = None;
        true
    }
}

/// Wrap multi-line user input into visual display rows and compute exact
/// visual `(cursor_row, cursor_col)` for accurate terminal caret placement.
pub fn wrap_input_with_cursor(
    input: &str,
    cursor_byte: usize,
    content_width: usize,
) -> (Vec<String>, usize, usize) {
    let width = content_width.max(1);
    let cursor_clamped = cursor_byte.min(input.len());
    let mut rows: Vec<String> = Vec::new();
    let mut cur_line = String::new();
    let mut cur_chars = 0usize;
    let mut cursor_row = 0usize;
    let mut cursor_col = 0usize;
    let mut cursor_found = false;

    for (byte_idx, ch) in input.char_indices() {
        if !cursor_found && byte_idx >= cursor_clamped {
            cursor_row = rows.len();
            cursor_col = cur_chars;
            cursor_found = true;
        }
        if ch == '\n' {
            rows.push(std::mem::take(&mut cur_line));
            cur_chars = 0;
        } else {
            if cur_chars >= width {
                rows.push(std::mem::take(&mut cur_line));
                cur_chars = 0;
            }
            cur_line.push(ch);
            cur_chars += 1;
        }
    }

    if !cursor_found {
        if cur_chars >= width && !cur_line.is_empty() {
            rows.push(std::mem::take(&mut cur_line));
            cur_chars = 0;
        }
        cursor_row = rows.len();
        cursor_col = cur_chars;
    }
    rows.push(cur_line);
    (rows, cursor_row, cursor_col)
}

fn format_compact_num(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        let k = n as f64 / 1_000.0;
        if (k - k.round()).abs() < 0.05 {
            format!("{}k", k.round() as u64)
        } else {
            format!("{k:.1}k")
        }
    } else {
        n.to_string()
    }
}

/// Build a full-width padded row with left spans + right-aligned tag so
/// selection backgrounds fill the entire dialog/menu row edge-to-edge.
fn full_width_row(
    left: Vec<Span<'static>>,
    right: Option<(String, Style)>,
    inner_w: usize,
    bg: Color,
) -> Line<'static> {
    let mut spans = Vec::with_capacity(left.len() + 3);
    let mut used = 0usize;
    for s in left {
        used += s.content.chars().count();
        spans.push(Span::styled(s.content.into_owned(), s.style.bg(bg)));
    }
    let right_len = right
        .as_ref()
        .map(|(t, _)| t.chars().count() + 1)
        .unwrap_or(0);
    let pad = inner_w.saturating_sub(used + right_len);
    if pad > 0 {
        spans.push(Span::styled(" ".repeat(pad), Style::default().bg(bg)));
    }
    if let Some((r_text, r_style)) = right {
        spans.push(Span::styled(r_text, r_style.bg(bg)));
        spans.push(Span::styled(" ", Style::default().bg(bg)));
    }
    Line::from(spans)
}

fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else if max > 3 {
        let head: String = s.chars().take(max - 3).collect();
        format!("{head}...")
    } else {
        s.chars().take(max).collect()
    }
}

fn truncate_left(s: &str, max: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max {
        s.to_string()
    } else if max > 3 {
        let tail: String = chars[chars.len() - (max - 3)..].iter().collect();
        format!("...{tail}")
    } else {
        chars[chars.len().saturating_sub(max)..].iter().collect()
    }
}

/// Lightweight inline markdown parser for assistant prose (`**bold**`, `` `code` ``).
fn parse_inline_md(line: &str, base: Style) -> Vec<Span<'static>> {
    let mut spans: Vec<Span<'static>> = Vec::new();
    let chars: Vec<char> = line.chars().collect();
    let mut i = 0usize;
    let mut buf = String::new();

    let flush = |b: &mut String, out: &mut Vec<Span<'static>>, st: Style| {
        if !b.is_empty() {
            out.push(Span::styled(std::mem::take(b), st));
        }
    };

    while i < chars.len() {
        if chars[i] == '`' {
            if let Some(end) = chars[i + 1..].iter().position(|&c| c == '`') {
                flush(&mut buf, &mut spans, base);
                let code: String = chars[i + 1..i + 1 + end].iter().collect();
                spans.push(Span::styled(
                    format!(" {code} "),
                    Style::default().fg(CMD_TEXT).bg(BG_TOOL),
                ));
                i += end + 2;
                continue;
            }
        }
        if i + 1 < chars.len() && chars[i] == '*' && chars[i + 1] == '*' {
            let mut end_idx = None;
            let mut j = i + 2;
            while j + 1 < chars.len() {
                if chars[j] == '*' && chars[j + 1] == '*' {
                    end_idx = Some(j);
                    break;
                }
                j += 1;
            }
            if let Some(end) = end_idx {
                flush(&mut buf, &mut spans, base);
                let bold_txt: String = chars[i + 2..end].iter().collect();
                spans.push(Span::styled(bold_txt, base.add_modifier(Modifier::BOLD)));
                i = end + 2;
                continue;
            }
        }
        buf.push(chars[i]);
        i += 1;
    }
    flush(&mut buf, &mut spans, base);
    spans
}

/// Render markdown assistant prose cleanly in the terminal (code fences, headings,
/// bullet lists, inline code, bold).
fn render_markdown_lines(text: &str, out: &mut Vec<Line<'static>>) {
    let mut in_code = false;
    let code_bg = Style::default().bg(BG_TOOL);

    for raw in text.lines() {
        let trimmed = raw.trim_start();
        if let Some(rest) = trimmed.strip_prefix("```") {
            if !in_code {
                in_code = true;
                let lang = rest.trim();
                let label = if lang.is_empty() { "code" } else { lang };
                out.push(Line::from(vec![
                    Span::styled("  | ", code_bg.fg(TOOL_RAIL)),
                    Span::styled(
                        format!("{label} "),
                        code_bg.fg(TEXT_DIM).add_modifier(Modifier::ITALIC),
                    ),
                ]));
            } else {
                in_code = false;
                out.push(Line::from(""));
            }
            continue;
        }

        if in_code {
            out.push(Line::from(vec![
                Span::styled("  | ", code_bg.fg(TOOL_RAIL)),
                Span::styled(format!(" {raw}"), code_bg.fg(TEXT_MAIN)),
            ]));
            continue;
        }

        if let Some(h) = trimmed
            .strip_prefix("### ")
            .or_else(|| trimmed.strip_prefix("## "))
            .or_else(|| trimmed.strip_prefix("# "))
        {
            out.push(Line::from(vec![
                Span::styled("  ", Style::default()),
                Span::styled(
                    h.to_string(),
                    Style::default().fg(TEXT_MAIN).add_modifier(Modifier::BOLD),
                ),
            ]));
            continue;
        }

        if let Some(item) = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
        {
            let indent = raw.len().saturating_sub(trimmed.len()).min(8);
            let mut spans = vec![
                Span::styled(format!("  {}", " ".repeat(indent)), Style::default()),
                Span::styled("- ", Style::default().fg(ACCENT)),
            ];
            spans.extend(parse_inline_md(item, Style::default().fg(TEXT_MAIN)));
            out.push(Line::from(spans));
            continue;
        }

        let mut spans = vec![Span::styled("  ", Style::default())];
        spans.extend(parse_inline_md(raw, Style::default().fg(TEXT_MAIN)));
        out.push(Line::from(spans));
    }
}

/// Restores the terminal cleanly on drop, even on panic or error.
/// Metni geçici dosyada kullanıcının editöründe açar, kaydedilen metni döner.
fn edit_in_external_editor(initial: &str) -> Result<String, String> {
    let path = std::env::temp_dir().join(format!("aumory-prompt-{}.md", std::process::id()));
    std::fs::write(&path, initial).map_err(|e| e.to_string())?;
    let editor = std::env::var("VISUAL")
        .or_else(|_| std::env::var("EDITOR"))
        .ok()
        .filter(|e| !e.trim().is_empty())
        .unwrap_or_else(|| if cfg!(windows) { "notepad".into() } else { "vi".into() });
    // Editör komutu argüman içerebilir ("code --wait").
    let mut parts = editor.split_whitespace();
    let program = parts.next().unwrap_or("vi");
    let status = std::process::Command::new(program)
        .args(parts)
        .arg(&path)
        .status()
        .map_err(|e| format!("cannot start editor `{editor}`: {e}"))?;
    let text = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
    let _ = std::fs::remove_file(&path);
    if !status.success() {
        return Err(format!("editor `{editor}` exited with {status}"));
    }
    Ok(text)
}

struct TerminalGuard;

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let mut stdout = io::stdout();
        let _ = stdout.execute(DisableBracketedPaste);
        let _ = stdout.execute(DisableMouseCapture);
        let _ = stdout.execute(LeaveAlternateScreen);
        let _ = stdout.flush();
    }
}

/// 5x7 pixel glyphs for the "aumory" wordmark (rows 5-6 hold the descender).
/// Same bitmap as the website hero.
const WORDMARK: [[&str; 7]; 6] = [
    [".###.", "....#", ".####", "#...#", ".####", ".....", "....."],
    ["#...#", "#...#", "#...#", "#..##", ".##.#", ".....", "....."],
    ["##.#.", "#.#.#", "#.#.#", "#.#.#", "#.#.#", ".....", "....."],
    [".###.", "#...#", "#...#", "#...#", ".###.", ".....", "....."],
    ["#.##.", "##..#", "#....", "#....", "#....", ".....", "....."],
    ["#...#", "#...#", "#...#", ".####", "....#", "#...#", ".###."],
];

/// Wordmark bitmap: 0 empty, 1 ink, 2 cursor block.
fn wordmark_bitmap() -> Vec<Vec<u8>> {
    (0..7)
        .map(|r| {
            let mut row: Vec<u8> = Vec::new();
            for glyph in &WORDMARK {
                row.extend(glyph[r].bytes().map(|b| u8::from(b == b'#')));
                row.push(0);
            }
            row.extend([if r < 5 { 2 } else { 0 }; 3]);
            row
        })
        .collect()
}

/// The logo mark: a pixel creature whose face is a prompt `>` and a cursor.
const LOGO_MARK: [&str; 14] = [
    "...########...",
    ".############.",
    "##############",
    "##############",
    "##..##########",
    "###..#####..##",
    "####..####..##",
    "#####..###..##",
    "####..####..##",
    "###..#####..##",
    "##..##########",
    "##############",
    ".############.",
    "..###....###..",
];

/// Unlit pixels of the dot-matrix wordmark.
const PIXEL_OFF: Color = Color::Rgb(0x27, 0x28, 0x2c);

/// A block of art: its width in cells and its rows.
type Art = (usize, Vec<Vec<Span<'static>>>);

fn pixel_color(v: u8) -> Color {
    match v {
        1 => TEXT_MAIN,
        2 => OK_SAGE,
        _ => PIXEL_OFF,
    }
}

/// Dot matrix like the website. Each pixel is `cols` cells of `▆` (the empty
/// top quarter is the gap between rows), followed by a gap column when `gap`.
/// Unlit pixels are drawn dim so the grid stays visible.
fn dot_matrix(bmp: &[Vec<u8>], cols: usize, gap: bool) -> Art {
    let w = bmp[0].len();
    let rows = bmp
        .iter()
        .map(|row| {
            let mut spans = Vec::with_capacity(w * 2);
            for (x, &v) in row.iter().enumerate() {
                if gap && x > 0 {
                    spans.push(Span::raw(" "));
                }
                spans.push(Span::styled("▆".repeat(cols), Style::default().fg(pixel_color(v))));
            }
            spans
        })
        .collect();
    (w * cols + if gap { w - 1 } else { 0 }, rows)
}
/// Solid pixels, two per cell vertically; 0 stays transparent.
fn half_blocks(bmp: &[Vec<u8>]) -> Art {
    let w = bmp[0].len();
    let color = |v: u8| if v == 2 { OK_SAGE } else { TEXT_MAIN };
    let rows = (0..bmp.len())
        .step_by(2)
        .map(|r| {
            (0..w)
                .map(|c| match (bmp[r][c], bmp.get(r + 1).map_or(0, |row| row[c])) {
                    (0, 0) => Span::raw(" "),
                    (t, 0) => Span::styled("▀", Style::default().fg(color(t))),
                    (0, b) => Span::styled("▄", Style::default().fg(color(b))),
                    (t, b) if t == b => Span::styled("█", Style::default().fg(color(t))),
                    (t, b) => Span::styled("▀", Style::default().fg(color(t)).bg(color(b))),
                })
                .collect()
        })
        .collect();
    (w, rows)
}

fn mark_bitmap() -> Vec<Vec<u8>> {
    LOGO_MARK.iter().map(|r| r.bytes().map(|b| u8::from(b == b'#')).collect()).collect()
}

/// Logo and wordmark sized to fit: side by side, stacked, wordmark only, or text.
fn welcome_art(width: u16, height: u16) -> Vec<Line<'static>> {
    let (w, h) = (usize::from(width), usize::from(height));
    let mark = half_blocks(&mark_bitmap());
    let bmp = wordmark_bitmap();
    // Largest dot matrix that fits, else solid half blocks.
    let word = if w >= 39 * 3 + 2 && h >= 10 {
        dot_matrix(&bmp, 2, true)
    } else if w >= 39 * 2 + 2 && h >= 10 {
        dot_matrix(&bmp, 2, false)
    } else {
        half_blocks(&bmp)
    };
    let (mh, wh) = (mark.1.len(), word.1.len());
    let gap = 5;
    let pad = |spans: &[Span<'static>], width: usize| -> Vec<Span<'static>> {
        let mut v = spans.to_vec();
        let used: usize = v.iter().map(|s| s.content.chars().count()).sum();
        v.push(Span::raw(" ".repeat(width.saturating_sub(used))));
        v
    };
    if w >= mark.0 + gap + word.0 + 2 && h >= mh.max(wh) + 3 {
        let rows = mh.max(wh);
        let (mo, wo) = ((rows - mh) / 2, (rows - wh) / 2);
        return (0..rows)
            .map(|y| {
                let mut spans = pad(y.checked_sub(mo).and_then(|i| mark.1.get(i)).map_or(&[][..], |r| r.as_slice()), mark.0);
                spans.push(Span::raw(" ".repeat(gap)));
                spans.extend(pad(y.checked_sub(wo).and_then(|i| word.1.get(i)).map_or(&[][..], |r| r.as_slice()), word.0));
                Line::from(spans)
            })
            .collect();
    }
    let rows = |art: &Art| art.1.iter().map(|r| Line::from(pad(r, art.0))).collect::<Vec<_>>();
    if w >= word.0 + 2 && h >= mh + 1 + wh + 3 {
        let mut lines = rows(&mark);
        lines.push(Line::from(""));
        lines.extend(rows(&word));
        return lines;
    }
    if w >= word.0 + 2 && h >= wh + 2 {
        return rows(&word);
    }
    vec![Line::from(Span::styled("aumory", Style::default().fg(TEXT_MAIN).add_modifier(Modifier::BOLD)))]
}

fn is_welcome(state: &TuiState) -> bool {
    !state.busy && state.entries.is_empty() && state.thinking_buf.is_empty() && state.content_buf.is_empty()
}

/// Centered splash shown until the first message: the logo and wordmark.
fn draw_welcome(frame: &mut ratatui::Frame, state: &TuiState, area: Rect) {
    let mut lines = welcome_art(area.width, area.height);
    if let Some(ref portal) = state.local_portal_url {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(portal.clone(), Style::default().fg(TEXT_DIM))));
    }
    let h = u16::try_from(lines.len()).unwrap_or(u16::MAX).min(area.height);
    let top = area.y + (area.height - h) / 2;
    let rect = Rect { y: top, height: h, ..area };
    frame.render_widget(Paragraph::new(lines).alignment(Alignment::Center), rect);
}

fn build_transcript_lines(state: &TuiState) -> Vec<Line<'static>> {
    let mut lines: Vec<Line<'static>> = Vec::new();

    let mut idx = 0usize;
    while idx < state.entries.len() {
        let entry = &state.entries[idx];
        idx += 1;
        if let TranscriptEntry::Tool(card) = entry {
            if is_exploration(card) && !state.expand_tools {
                let group: Vec<&ToolCard> = state.entries[idx - 1..]
                    .iter()
                    .map_while(|e| match e {
                        TranscriptEntry::Tool(c) if is_exploration(c) => Some(c),
                        _ => None,
                    })
                    .collect();
                render_explored(&group, &mut lines);
                idx += group.len() - 1;
                continue;
            }
        }
        match entry {
            TranscriptEntry::User(text) => {
                for l in text.lines() {
                    lines.push(Line::from(vec![
                        Span::styled("› ", Style::default().fg(ACCENT)),
                        Span::styled(
                            l.to_string(),
                            Style::default().fg(TEXT_MAIN).add_modifier(Modifier::BOLD),
                        ),
                    ]));
                }
                lines.push(Line::from(""));
            }
            TranscriptEntry::Thinking { text, elapsed_secs } => {
                let est_tok = (text.len() / 4).max(1);
                // Clicking this header row toggles the thinking text.
                let arrow = if state.show_thinking { "▾" } else { "▸" };
                let header = if *elapsed_secs >= 0.1 {
                    format!("{arrow} {THINKING_LABEL} · {:.1}s · ~{} tok", elapsed_secs, est_tok)
                } else {
                    format!("{arrow} {THINKING_LABEL} · ~{} tok", est_tok)
                };
                if state.show_thinking {
                    lines.push(Line::from(vec![
                        Span::styled("  | ", Style::default().fg(RAIL)),
                        Span::styled(
                            header,
                            Style::default()
                                .fg(THINK)
                                .add_modifier(Modifier::ITALIC),
                        ),
                    ]));
                    for l in text.lines() {
                        lines.push(Line::from(vec![
                            Span::styled("  | ", Style::default().fg(RAIL)),
                            Span::styled(
                                l.to_string(),
                                Style::default()
                                    .fg(THINK)
                                    .add_modifier(Modifier::ITALIC),
                            ),
                        ]));
                    }
                    lines.push(Line::from(""));
                } else {
                    lines.push(Line::from(vec![
                        Span::styled("  | ", Style::default().fg(RAIL)),
                        Span::styled(
                            header,
                            Style::default()
                                .fg(THINK)
                                .add_modifier(Modifier::ITALIC),
                        ),
                    ]));
                    lines.push(Line::from(""));
                }
            }
            TranscriptEntry::Assistant(text) => {
                render_markdown_lines(text, &mut lines);
                lines.push(Line::from(""));
            }
            TranscriptEntry::Tool(card) => {
                render_tool_card_lines(card, state.expand_tools, &mut lines);
            }
            TranscriptEntry::System(text) => {
                lines.push(Line::from(vec![
                    Span::styled("• ", Style::default().fg(TEXT_DIM)),
                    Span::styled(text.clone(), Style::default().fg(TEXT_SUB)),
                ]));
            }
            TranscriptEntry::Error(text) => {
                lines.push(Line::from(vec![
                    Span::styled(
                        "  ! ",
                        Style::default().fg(ERROR_RED).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(text.clone(), Style::default().fg(ERROR_RED)),
                ]));
                lines.push(Line::from(""));
            }
        }
    }

    // Live streaming thinking (calm italic rose-crimson with live elapsed timer & token count)
    if !state.thinking_buf.is_empty() {
        let elapsed = state
            .thinking_started_at
            .map(|t| t.elapsed().as_secs_f64())
            .unwrap_or(state.thinking_elapsed_secs);
        let est_tok = (state.thinking_buf.len() / 4).max(1);
        let label = format!("Thinking  {elapsed:.1}s (~{est_tok} tok)");
        lines.push(Line::from(vec![
            Span::styled("  | ", Style::default().fg(BORDER)),
            Span::styled(
                label,
                Style::default()
                    .fg(ACCENT)
                    .add_modifier(Modifier::ITALIC),
            ),
        ]));
        if state.show_thinking {
            for l in state.thinking_buf.lines() {
                lines.push(Line::from(vec![
                    Span::styled("  | ", Style::default().fg(RAIL)),
                    Span::styled(
                        l.to_string(),
                        Style::default()
                            .fg(THINK)
                            .add_modifier(Modifier::ITALIC),
                    ),
                ]));
            }
        }
    }

    // Live streaming assistant prose (styled markdown in real time)
    if !state.content_buf.is_empty() {
        render_markdown_lines(&state.content_buf, &mut lines);
    }

    // Live in-stream activity badge whenever waiting or preparing a tool call
    // so the user ALWAYS sees live progress right in the conversation stream.
    if state.busy {
        let pulse = PULSE_FRAMES[(state.tick / 2) % PULSE_FRAMES.len()];
        let elapsed = state
            .turn_started_at
            .map(|t| t.elapsed().as_secs_f64())
            .unwrap_or(0.0);
        match &state.phase {
            TurnPhase::Connecting if state.thinking_buf.is_empty() && state.content_buf.is_empty() => {
                lines.push(Line::from(vec![
                    Span::styled(format!("  {pulse} "), Style::default().fg(ACCENT)),
                    Span::styled(
                        format!("Waiting for {} ", state.model),
                        Style::default().fg(TEXT_SUB),
                    ),
                    Span::styled(format!("({elapsed:.1}s | Esc stop)"), Style::default().fg(TEXT_DIM)),
                ]));
            }
            TurnPhase::PreparingTool(detail) => {
                let head = detail.lines().next().unwrap_or_default();
                // Dosya taslağı: "Draft  yol  (N lines)" → "• Writing yol (N lines)".
                let label = head.strip_prefix("Draft").map(|r| format!("Writing {}", r.trim())).unwrap_or_else(|| head.to_string());
                lines.push(Line::from(vec![
                    Span::styled(format!("{pulse} "), Style::default().fg(WARN_AMBER)),
                    Span::styled(format!("{label} "), Style::default().fg(TEXT_MAIN).add_modifier(Modifier::BOLD)),
                    Span::styled(format!("({elapsed:.1}s)"), Style::default().fg(TEXT_DIM)),
                ]));
                let rows: Vec<&str> = detail.lines().skip(1).collect();
                for (i, row) in rows.iter().enumerate() {
                    let rail = if i + 1 == rows.len() { "  └ " } else { "  │ " };
                    lines.push(Line::from(vec![
                        Span::styled(rail, Style::default().fg(TEXT_DIM)),
                        Span::styled(row.to_string(), Style::default().fg(TEXT_SUB)),
                    ]));
                }
            }
            _ => {}
        }
    }

    lines
}

/// Render a visually distinct, elevated tool execution card separated cleanly
/// from assistant prose (command/file header, output preview, colorized diff).
fn diff_counts(diff: &str) -> (usize, usize) {
    let mut counts = (0, 0);
    for line in diff.lines().skip_while(|line| !line.starts_with("@@")) {
        if line.starts_with('+') { counts.0 += 1; }
        if line.starts_with('-') { counts.1 += 1; }
    }
    counts
}

/// Araç fiilinin transkriptte görünen hali (geçmiş zaman: iş bitti).
fn display_verb(verb: &str, running: bool) -> &'static str {
    match (verb, running) {
        ("shell", false) => "Ran",
        ("shell", true) => "Running",
        ("read", _) => "Read",
        ("search", _) => "Search",
        ("find", _) => "Find",
        ("list", _) => "List",
        ("edit" | "write", false) => "Edited",
        ("edit" | "write", true) => "Editing",
        ("fetch", false) => "Fetched",
        ("fetch", true) => "Fetching",
        ("websearch", false) => "Searched the web",
        ("websearch", true) => "Searching the web",
        ("view", _) => "Viewed",
        ("stdin", _) => "Wrote to",
        ("plan", _) => "Updated Plan",
        ("skill", _) => "Skill",
        ("mcp", _) => "Called",
        ("agent", _) => "Agent",
        ("memory", _) => "Memory",
        _ => "",
    }
}

/// Okuma/arama gibi keşif adımları tek bir "Explored" bloğunda toplanır.
fn is_exploration(card: &ToolCard) -> bool {
    matches!(card.verb.as_str(), "read" | "search" | "find" | "list" | "view") && card.status != ToolRunStatus::Failed
}

fn bullet(card_status: ToolRunStatus) -> Span<'static> {
    match card_status {
        ToolRunStatus::Running => Span::styled("• ", Style::default().fg(WARN_AMBER)),
        ToolRunStatus::Ok => Span::styled("• ", Style::default().fg(OK_SAGE)),
        ToolRunStatus::Failed => Span::styled("• ", Style::default().fg(ERROR_RED)),
    }
}

/// Ardışık keşif adımlarını `• Explored` altında listeler.
fn render_explored(cards: &[&ToolCard], lines: &mut Vec<Line<'static>>) {
    let running = cards.iter().any(|c| c.status == ToolRunStatus::Running);
    lines.push(Line::from(vec![
        bullet(if running { ToolRunStatus::Running } else { ToolRunStatus::Ok }),
        Span::styled(if running { "Exploring" } else { "Explored" }, Style::default().fg(TEXT_MAIN).add_modifier(Modifier::BOLD)),
    ]));
    for (i, card) in cards.iter().enumerate() {
        let rail = if i == 0 { "  └ " } else { "    " };
        lines.push(Line::from(vec![
            Span::styled(rail, Style::default().fg(TEXT_DIM)),
            Span::styled(format!("{} ", display_verb(&card.verb, false)), Style::default().fg(ACCENT)),
            Span::styled(card.target.clone(), Style::default().fg(TEXT_SUB)),
        ]));
    }
    lines.push(Line::from(""));
}

/// Unified diff'i satır numaralı, renkli satırlara çevirir.
fn render_numbered_diff(diff: &str, max_lines: usize, lines: &mut Vec<Line<'static>>) {
    let (mut old_no, mut new_no) = (0usize, 0usize);
    let mut shown = 0usize;
    let mut hidden = 0usize;
    let mut first_hunk = true;
    // Dosya başlıkları için satır sayıları önceden sayılır.
    let mut stats: Vec<(String, usize, usize)> = Vec::new();
    for l in diff.lines() {
        if let Some(path) = l.strip_prefix("+++ b/").or_else(|| l.strip_prefix("+++ ")) {
            stats.push((path.to_string(), 0, 0));
        } else if let Some(last) = stats.last_mut() {
            if l.starts_with('+') { last.1 += 1 } else if l.starts_with('-') && !l.starts_with("---") { last.2 += 1 }
        }
    }
    let multi = stats.len() > 1;
    let mut file_index = 0usize;
    for l in diff.lines() {
        if l.starts_with("--- ") {
            continue;
        }
        if l.starts_with("+++ ") {
            if multi {
                let (path, a, d) = &stats[file_index.min(stats.len() - 1)];
                lines.push(Line::from(vec![
                    Span::styled("  └ ", Style::default().fg(TEXT_DIM)),
                    Span::styled(path.clone(), Style::default().fg(TEXT_MAIN)),
                    Span::styled(format!(" (+{a} -{d})"), Style::default().fg(TEXT_DIM)),
                ]));
            }
            file_index += 1;
            first_hunk = true;
            continue;
        }
        if let Some(rest) = l.strip_prefix("@@") {
            // @@ -a,b +c,d @@
            let nums: Vec<usize> = rest
                .split(|c: char| !c.is_ascii_digit())
                .filter(|t| !t.is_empty())
                .filter_map(|t| t.parse().ok())
                .collect();
            let plus_at = rest.find('+').unwrap_or(0);
            old_no = nums.first().copied().unwrap_or(1);
            new_no = rest[plus_at..].split(|c: char| !c.is_ascii_digit()).find(|t| !t.is_empty()).and_then(|t| t.parse().ok()).unwrap_or(1);
            if !first_hunk && shown < max_lines {
                lines.push(Line::from(Span::styled("      ⋮", Style::default().fg(TEXT_DIM))));
            }
            first_hunk = false;
            continue;
        }
        let (no, sign, color) = match l.chars().next() {
            Some('+') => {
                new_no += 1;
                (new_no - 1, '+', OK_SAGE)
            }
            Some('-') => {
                old_no += 1;
                (old_no - 1, '-', ERROR_RED)
            }
            _ => {
                old_no += 1;
                new_no += 1;
                (new_no - 1, ' ', TEXT_DIM)
            }
        };
        if shown >= max_lines {
            hidden += 1;
            continue;
        }
        shown += 1;
        lines.push(Line::from(vec![
            Span::styled(format!("    {no:>4} "), Style::default().fg(TEXT_DIM)),
            Span::styled(format!("{sign}{}", l.get(1..).unwrap_or("")), Style::default().fg(color)),
        ]));
    }
    if hidden > 0 {
        lines.push(Line::from(Span::styled(format!("    … +{hidden} lines (Ctrl+O to expand)"), Style::default().fg(TEXT_DIM))));
    }
}

fn render_tool_card_lines(card: &ToolCard, expanded: bool, lines: &mut Vec<Line<'static>>) {
    let running = card.status == ToolRunStatus::Running;
    let verb = display_verb(&card.verb, running);
    let target = card.target.strip_prefix("$ ").unwrap_or(&card.target).to_string();
    let mut head = vec![bullet(card.status)];
    if verb.is_empty() {
        head.push(Span::styled(format!("{} ", card.verb), Style::default().fg(TEXT_MAIN).add_modifier(Modifier::BOLD)));
    } else {
        head.push(Span::styled(format!("{verb} "), Style::default().fg(TEXT_MAIN).add_modifier(Modifier::BOLD)));
    }
    // Çok dosyalı düzenlemede hedef yerine sonucun özeti daha anlamlı.
    let edit_summary = card.summary.as_deref().filter(|s| card.verb == "edit" && target == "files" && !s.is_empty());
    head.push(Span::styled(edit_summary.map_or(target.clone(), str::to_string), Style::default().fg(TEXT_SUB)));
    if card.changes != (0, 0) && edit_summary.is_none() {
        head.push(Span::styled(" (", Style::default().fg(TEXT_DIM)));
        head.push(Span::styled(format!("+{}", card.changes.0), Style::default().fg(OK_SAGE)));
        head.push(Span::styled(" ", Style::default()));
        head.push(Span::styled(format!("-{}", card.changes.1), Style::default().fg(ERROR_RED)));
        head.push(Span::styled(")", Style::default().fg(TEXT_DIM)));
    }
    lines.push(Line::from(head));

    if let Some(ref diff) = card.diff {
        render_numbered_diff(diff, if expanded { usize::MAX } else { 14 }, lines);
    } else if !card.output.is_empty() {
        let output: Vec<String> = card.output.lines().map(clean_output_line).filter(|l| !l.trim().is_empty()).collect();
        let max_show = if expanded { output.len() } else { 4 };
        let tail = output.len().saturating_sub(max_show);
        // Baştan bir satır, sonra kırpılan kısım, sonra son satırlar.
        let shown: Vec<(bool, String)> = if tail > 0 {
            let mut v = vec![(false, output[0].clone()), (false, format!("… +{} lines (Ctrl+O to expand)", tail))];
            v.extend(output[output.len() - (max_show - 1).max(1)..].iter().map(|l| (false, l.clone())));
            v
        } else {
            output.iter().map(|l| (false, l.clone())).collect()
        };
        let n = shown.len();
        for (i, (_, text)) in shown.into_iter().enumerate() {
            let rail = if i + 1 == n { "  └ " } else { "  │ " };
            let color = if card.status == ToolRunStatus::Failed && i + 1 == n { ERROR_RED } else { TEXT_SUB };
            lines.push(Line::from(vec![Span::styled(rail, Style::default().fg(TEXT_DIM)), Span::styled(text, Style::default().fg(color))]));
        }
    } else if let Some(sum) = card.summary.as_deref().filter(|s| !s.is_empty() && *s != card.target && card.status == ToolRunStatus::Failed) {
        lines.push(Line::from(vec![Span::styled("  └ ", Style::default().fg(TEXT_DIM)), Span::styled(sum.to_string(), Style::default().fg(ERROR_RED))]));
    }
    lines.push(Line::from(""));
}

fn centered_rect(area: Rect, max_w: u16, max_h: u16) -> Rect {
    let w = max_w.min(area.width.saturating_sub(4)).max(28.min(area.width));
    let h = max_h.min(area.height.saturating_sub(2)).max(9.min(area.height));
    Rect {
        x: area.x + (area.width.saturating_sub(w)) / 2,
        y: area.y + (area.height.saturating_sub(h)) / 2,
        width: w,
        height: h,
    }
}

fn build_live_status_title(state: &TuiState) -> Option<Line<'static>> {
    if !state.busy {
        return None;
    }
    let pulse = PULSE_FRAMES[(state.tick / 2) % PULSE_FRAMES.len()];
    let elapsed = state
        .turn_started_at
        .map(|t| t.elapsed().as_secs_f64())
        .unwrap_or(0.0);
    let (phase_label, detail, phase_color) = match &state.phase {
        TurnPhase::Thinking => {
            let est_tok = (state.thinking_buf.len() / 4).max(1);
            let gen_s = state
                .first_token_at
                .map(|t| t.elapsed().as_secs_f64())
                .unwrap_or(0.0)
                .max(0.1);
            let live_tps = est_tok as f64 / gen_s;
            (
                "Thinking",
                format!("{elapsed:.1}s | ~{est_tok} tok | {live_tps:.0} tok/s  · esc to interrupt"),
                THINK,
            )
        }
        TurnPhase::Responding => {
            let est_tok = ((state.thinking_buf.len() + state.content_buf.len()) / 4).max(1);
            let gen_s = state
                .first_token_at
                .map(|t| t.elapsed().as_secs_f64())
                .unwrap_or(0.0)
                .max(0.1);
            let live_tps = est_tok as f64 / gen_s;
            (
                "Responding",
                format!("{elapsed:.1}s | {live_tps:.0} tok/s  · esc to interrupt"),
                ACCENT,
            )
        }
        TurnPhase::PreparingTool(detail) => (
            "Preparing",
            format!("{} | {elapsed:.1}s  · esc to interrupt", detail.lines().next().unwrap_or_default()),
            WARN_AMBER,
        ),
        TurnPhase::Tool(verb) => (
            "Running tool",
            format!("{verb} | {elapsed:.1}s  · esc to interrupt"),
            WARN_AMBER,
        ),
        TurnPhase::Connecting | TurnPhase::Idle => (
            "Working",
            format!("{elapsed:.1}s  · esc to interrupt"),
            TEXT_SUB,
        ),
    };

    Some(Line::from(vec![
        Span::styled(format!(" {pulse} "), Style::default().fg(ACCENT)),
        Span::styled(
            format!("{phase_label} "),
            Style::default().fg(phase_color).add_modifier(Modifier::BOLD),
        ),
        Span::styled(format!("{detail} "), Style::default().fg(TEXT_DIM)),
    ]))
}

fn draw_ui<B: ratatui::backend::Backend>(
    terminal: &mut Terminal<B>,
    state: &mut TuiState,
) -> io::Result<()> {
    let palette = state.filtered_palette();
    let mentions = if palette.is_empty() {
        state.filtered_file_mentions()
    } else {
        Vec::new()
    };
    let approval_height: u16 = if state.pending_approval.is_some() { 6 } else { 0 };
    let plan_height: u16 = if state.plan.is_empty() {
        0
    } else if state.show_plan_expanded {
        (state.plan.len().min(6) as u16) + 2
    } else {
        1
    };

    terminal.draw(|frame| {
        let area = frame.area();
        frame.render_widget(Block::default().style(Style::default().bg(BG_MAIN)), area);
        // Responsive palette height so small terminal windows never crush the transcript!
        let max_palette_rows = ((area.height / 3) as usize).clamp(3, 8);
        let popup_count = if !palette.is_empty() { palette.len() } else { mentions.len() };
        let palette_height: u16 = if popup_count == 0 {
            0
        } else {
            (popup_count.min(max_palette_rows) as u16) + 2
        };

        let content_width = area.width.saturating_sub(6).max(10) as usize;
        let status_line = build_live_status_title(state);
        let status_height: u16 = u16::from(status_line.is_some() || !state.queued.is_empty());
        let (wrapped_input, cur_row, cur_col) =
            wrap_input_with_cursor(&state.input, state.cursor, content_width);
        let max_input_rows = if area.height < 18 { 4usize } else { 8usize };
        let visible_input_rows = wrapped_input.len().clamp(1, max_input_rows);
        // Text rows + blank + model line, with one row of padding above and below.
        let input_height = (visible_input_rows as u16) + 4;

        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Min(1),
                Constraint::Length(if area.height < 16 && !palette.is_empty() { 0 } else { plan_height }),
                Constraint::Length(approval_height),
                Constraint::Length(palette_height),
                Constraint::Length(status_height),
                Constraint::Length(input_height),
                Constraint::Length(1),
            ])
            .split(area);

        // 1. Open conversation viewport with accurate wrapped line scroll math
        if is_welcome(state) {
            draw_welcome(frame, state, chunks[0]);
        }
        let lines = build_transcript_lines(state);
        let transcript_para = Paragraph::new(lines).wrap(Wrap { trim: false });
        let total_wrapped = transcript_para.line_count(chunks[0].width);
        let view_h = chunks[0].height as usize;
        let max_scroll = total_wrapped.saturating_sub(view_h);
        if state.auto_scroll {
            state.scroll_offset = max_scroll;
        } else if state.scroll_offset >= max_scroll {
            state.scroll_offset = max_scroll;
            state.auto_scroll = true;
        }
        let scroll_y = u16::try_from(state.scroll_offset).unwrap_or(u16::MAX);
        frame.render_widget(transcript_para.scroll((scroll_y, 0)), chunks[0]);

        // 2. Live Plan / Mission progress strip
        if !state.plan.is_empty() && plan_height > 0 {
            let done = state
                .plan
                .iter()
                .filter(|s| s.status == PlanStepStatus::Done)
                .count();
            let total = state.plan.len();
            let active_title = state
                .plan
                .iter()
                .find(|s| s.status == PlanStepStatus::InProgress)
                .map(|s| s.title.as_str())
                .unwrap_or("completed");

            if state.show_plan_expanded {
                let mut plan_lines: Vec<Line<'static>> = Vec::new();
                for s in state.plan.iter().take(6) {
                    let (glyph, col) = match s.status {
                        PlanStepStatus::Done => ("[x] ", OK_SAGE),
                        PlanStepStatus::InProgress => ("[*] ", ACCENT),
                        PlanStepStatus::Blocked => ("(!) ", WARN_AMBER),
                        PlanStepStatus::Pending => ("[ ] ", TEXT_DIM),
                    };
                    plan_lines.push(Line::from(vec![
                        Span::styled(format!("  {glyph}"), Style::default().fg(col)),
                        Span::styled(
                            s.title.clone(),
                            Style::default().fg(if s.status == PlanStepStatus::Done {
                                TEXT_DIM
                            } else {
                                TEXT_MAIN
                            }),
                        ),
                    ]));
                }
                let widget = Paragraph::new(plan_lines).block(
                    Block::default()
                        .borders(Borders::TOP)
                        .border_style(Style::default().fg(TEXT_DIM))
                        .title(Span::styled(
                            format!(" Plan {done}/{total}  (Ctrl+L collapse) "),
                            Style::default().fg(TEXT_SUB),
                        )),
                );
                frame.render_widget(widget, chunks[1]);
            } else {
                let bar = Line::from(vec![
                    Span::styled(
                        format!("  Plan {done}/{total} "),
                        Style::default().fg(ACCENT),
                    ),
                    Span::styled("| ", Style::default().fg(TEXT_DIM)),
                    Span::styled(active_title.to_string(), Style::default().fg(TEXT_SUB)),
                    Span::styled("  (Ctrl+L steps)", Style::default().fg(TEXT_DIM)),
                ]);
                frame.render_widget(Paragraph::new(bar), chunks[1]);
            }
        }

        // 3. Inline Approval Banner (if active)
        if let Some(pending) = &state.pending_approval {
            let width = chunks[2].width as usize;
            let question = approval_question(&pending.tool_name);
            let what = fit_width(&approval_target(&pending.tool_name, &pending.summary, &pending.details), width.saturating_sub(question.len() + 4));
            let options = approval_options(pending);
            let mut rows = vec![Line::from(vec![
                Span::styled(format!(" {question} "), Style::default().fg(TEXT_MAIN).add_modifier(Modifier::BOLD)),
                Span::styled(what, Style::default().fg(WARN_AMBER)),
            ])];
            for (i, (label, key)) in options.iter().enumerate() {
                let selected = i == state.approval_choice.min(options.len() - 1);
                let style = if selected { Style::default().fg(ACCENT).add_modifier(Modifier::BOLD) } else { Style::default().fg(TEXT_SUB) };
                rows.push(Line::from(vec![
                    Span::styled(if selected { " › " } else { "   " }, Style::default().fg(ACCENT)),
                    Span::styled(format!("{}. {}", i + 1, fit_width(label, width.saturating_sub(12))), style),
                    Span::styled(format!(" ({key})"), Style::default().fg(TEXT_DIM)),
                ]));
            }
            rows.push(Line::from(Span::styled(" ↑/↓ choose · enter confirm · esc deny", Style::default().fg(TEXT_DIM))));
            let approval = Paragraph::new(rows).block(Block::default().borders(Borders::TOP).border_style(Style::default().fg(WARN_AMBER)));
            frame.render_widget(approval, chunks[2]);
        }

        // 4. Clean, Full-Width `/` Command Palette (zero model clutter!)
        if !palette.is_empty() && palette_height > 0 {
            let inner_w = chunks[3].width.saturating_sub(2) as usize;
            let max_visible = chunks[3].height.saturating_sub(2) as usize;
            let selected = state.palette_idx.min(palette.len().saturating_sub(1));
            let window_start = if selected >= max_visible {
                selected + 1 - max_visible
            } else {
                0
            };
            let mut menu_lines: Vec<Line<'static>> = Vec::new();
            for (idx, item) in palette
                .iter()
                .enumerate()
                .skip(window_start)
                .take(max_visible)
            {
                let is_sel = idx == selected;
                let bg = if is_sel { BG_SELECT } else { BG_MODAL };
                let desc_max = inner_w.saturating_sub(if inner_w < 62 { 22 } else { 24 + item.hint.len() });
                let left = vec![
                    Span::styled(
                        if is_sel { " > " } else { "   " },
                        Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!("{:<17} ", item.command),
                        Style::default()
                            .fg(if is_sel { ACCENT } else { TEXT_MAIN })
                            .add_modifier(if is_sel { Modifier::BOLD } else { Modifier::empty() }),
                    ),
                    Span::styled(
                        truncate_chars(&item.description, desc_max),
                        Style::default().fg(if is_sel { TEXT_MAIN } else { TEXT_SUB }),
                    ),
                ];
                let right = if inner_w < 62 || item.hint.is_empty() {
                    None
                } else {
                    Some((item.hint.clone(), Style::default().fg(TEXT_DIM)))
                };
                menu_lines.push(full_width_row(left, right, inner_w, bg));
            }
            let menu = Paragraph::new(menu_lines).block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(Span::styled(
                        format!(" Commands ({})  Up/Down | Tab | Enter ", palette.len()),
                        Style::default().fg(TEXT_SUB),
                    ))
                    .border_style(Style::default().fg(BORDER))
                    .style(Style::default().bg(BG_MODAL)),
            );
            frame.render_widget(Clear, chunks[3]);
            frame.render_widget(menu, chunks[3]);
        } else if !mentions.is_empty() && palette_height > 0 {
            let inner_w = chunks[3].width.saturating_sub(2) as usize;
            let max_visible = chunks[3].height.saturating_sub(2) as usize;
            let selected = state.mention_idx.min(mentions.len().saturating_sub(1));
            let window_start = if selected >= max_visible {
                selected + 1 - max_visible
            } else {
                0
            };
            let mut file_lines: Vec<Line<'static>> = Vec::new();
            for (idx, path) in mentions
                .iter()
                .enumerate()
                .skip(window_start)
                .take(max_visible)
            {
                let is_sel = idx == selected;
                let bg = if is_sel { BG_SELECT } else { BG_MODAL };
                let left = vec![
                    Span::styled(
                        if is_sel { " > " } else { "   " },
                        Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        truncate_left(path, inner_w.saturating_sub(12)),
                        Style::default()
                            .fg(if is_sel { ACCENT } else { TEXT_MAIN })
                            .add_modifier(if is_sel { Modifier::BOLD } else { Modifier::empty() }),
                    ),
                ];
                let right = Some(("file".to_string(), Style::default().fg(TEXT_DIM)));
                file_lines.push(full_width_row(left, right, inner_w, bg));
            }
            let menu = Paragraph::new(file_lines).block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(Span::styled(
                        format!(" @ Files ({})  Up/Down | Tab/Enter insert | Esc close ", mentions.len()),
                        Style::default().fg(TEXT_SUB),
                    ))
                    .border_style(Style::default().fg(BORDER))
                    .style(Style::default().bg(BG_MODAL)),
            );
            frame.render_widget(Clear, chunks[3]);
            frame.render_widget(menu, chunks[3]);
        }

        // 4. Live status line (phase, timers, queue) right above the input.
        if status_height > 0 {
            let mut spans: Vec<Span<'static>> = status_line.map(|l| l.spans).unwrap_or_default();
            if !state.queued.is_empty() {
                spans.push(Span::styled(format!("  {} sırada · Ctrl+U geri al", state.queued.len()), Style::default().fg(WARN_AMBER)));
            } else if state.active_turn.is_some() {
                spans.push(Span::styled("  Alt+S yönlendir", Style::default().fg(TEXT_DIM)));
            }
            frame.render_widget(Paragraph::new(Line::from(spans)), chunks[4]);
        }

        // 5. Input panel: accent bar in the mode colour, text, then the model line.
        let accent = match state.agent_mode {
            AgentMode::Build => ACCENT,
            AgentMode::Plan => WARN_AMBER,
            AgentMode::Focus => OK_SAGE,
        };
        let input_scroll_start = if cur_row >= visible_input_rows {
            cur_row + 1 - visible_input_rows
        } else {
            0
        };
        let mut input_lines: Vec<Line<'static>> = if state.input.is_empty() {
            vec![Line::from(Span::styled(
                "Bir şey sorun…  / komutlar · @ dosya · ! kabuk",
                Style::default().fg(TEXT_DIM),
            ))]
        } else {
            wrapped_input
                .iter()
                .skip(input_scroll_start)
                .take(visible_input_rows)
                .map(|row| Line::from(Span::styled(row.clone(), Style::default().fg(TEXT_MAIN))))
                .collect()
        };
        let mode_name = match state.agent_mode {
            AgentMode::Build => "Build",
            AgentMode::Plan => "Plan",
            AgentMode::Focus => "Focus",
        };
        let model_max = (area.width as usize).saturating_sub(30).clamp(12, 48);
        input_lines.push(Line::from(""));
        input_lines.push(Line::from(vec![
            Span::styled(mode_name, Style::default().fg(accent).add_modifier(Modifier::BOLD)),
            Span::styled("  ", Style::default()),
            Span::styled(
                truncate_chars(if state.model.is_empty() { "/connect ile model seçin" } else { &state.model }, model_max),
                Style::default().fg(TEXT_MAIN),
            ),
            Span::styled(format!("  {}", state.provider), Style::default().fg(TEXT_DIM)),
            Span::styled(format!("  {}", format!("{:?}", state.effort).to_lowercase()), Style::default().fg(THINK)),
        ]));
        let panel = Block::default()
            .borders(Borders::LEFT)
            .border_type(ratatui::widgets::BorderType::Thick)
            .border_style(Style::default().fg(accent))
            .padding(ratatui::widgets::Padding::new(2, 2, 1, 1))
            .style(Style::default().bg(BG_MODAL_INPUT));
        frame.render_widget(Paragraph::new(input_lines).block(panel), chunks[5]);

        if state.modal.is_none() {
            let cx = (chunks[5].x + 3 + cur_col as u16).min(chunks[5].x + chunks[5].width.saturating_sub(1));
            let cy = (chunks[5].y + 1 + (cur_row.saturating_sub(input_scroll_start)) as u16)
                .min(chunks[5].y + chunks[5].height.saturating_sub(4));
            frame.set_cursor_position(Position::new(cx, cy));
        }

        // 6. Footer: workspace and link on the left, context and keys on the right.
        let ctx_pct = if state.context_window > 0 {
            ((state.estimated_context_tokens as f64 / state.context_window as f64) * 100.0).min(100.0)
        } else {
            0.0
        };
        let mut right = format!(
            "{:.0}% / {}{}",
            ctx_pct,
            format_compact_num(state.context_window),
            if state.auto_compact { "" } else { " manual" }
        );
        if area.width >= 72 {
            right.push_str(&format!("  ·  {}", format!("{:?}", state.mode).to_lowercase()));
        }
        if area.width >= 96 {
            right.push_str("  ·  ctrl+p bağlan  ctrl+m model  / menü");
        }
        let ws_max = (area.width as usize).saturating_sub(right.chars().count() + 14).max(8);
        let link = if state.remote_online {
            Span::styled("● online", Style::default().fg(OK_SAGE))
        } else {
            Span::styled("○ local", Style::default().fg(TEXT_DIM))
        };
        let mut footer_spans = full_width_row(
            vec![
                Span::styled(format!(" {}  ", truncate_left(&state.workspace, ws_max)), Style::default().fg(TEXT_SUB)),
                link,
            ],
            Some((right, Style::default().fg(TEXT_DIM))),
            area.width as usize,
            Color::Reset,
        )
        .spans;
        if let Some((text, at)) = &state.toast {
            if at.elapsed() < std::time::Duration::from_millis(2500) {
                footer_spans = vec![Span::styled(format!(" ✓ {text} "), Style::default().fg(OK_SAGE).add_modifier(Modifier::BOLD))];
            }
        }
        frame.render_widget(Paragraph::new(Line::from(footer_spans)), chunks[6]);

        // 7. Centered Interactive Modal Overlay
        if let Some(modal) = state.modal.clone() {
            draw_modal(frame, area, state, &modal);
        }

        // 8. Mouse selection: remember the screen text, then highlight the range.
        let buf = frame.buffer_mut();
        state.screen_rows = (0..area.height)
            .map(|y| (0..area.width).map(|x| buf[(x, y)].symbol()).collect::<String>())
            .collect();
        if let Some((a, b)) = state.selection {
            for y in a.y.min(b.y)..=a.y.max(b.y).min(area.height.saturating_sub(1)) {
                let (from, to) = selection_cols(a, b, y, area.width);
                for x in from..to {
                    buf[(x, y)].set_bg(BG_SELECT).set_fg(TEXT_MAIN);
                }
            }
        }
    })?;
    Ok(())
}

/// Columns `[from, to)` selected on row `y` for a reading-order selection.
fn selection_cols(a: Position, b: Position, y: u16, width: u16) -> (u16, u16) {
    let (start, end) = if (a.y, a.x) <= (b.y, b.x) { (a, b) } else { (b, a) };
    let from = if y == start.y { start.x } else { 0 };
    let to = if y == end.y { (end.x + 1).min(width) } else { width };
    (from.min(to), to)
}

/// Text inside the selection, rows trimmed on the right like a terminal copy.
fn selected_text(rows: &[String], a: Position, b: Position) -> String {
    let (top, bottom) = (a.y.min(b.y), a.y.max(b.y));
    (top..=bottom)
        .filter_map(|y| rows.get(y as usize).map(|row| (y, row)))
        .map(|(y, row)| {
            let width = row.chars().count() as u16;
            let (from, to) = selection_cols(a, b, y, width);
            row.chars().skip(from as usize).take((to - from) as usize).collect::<String>().trim_end().to_string()
        })
        .collect::<Vec<_>>()
        .join("\n")
        .trim_matches('\n')
        .to_string()
}

fn draw_modal(
    frame: &mut ratatui::Frame<'_>,
    area: Rect,
    state: &TuiState,
    modal: &ActiveModal,
) {
    match modal {
        ActiveModal::Providers { search, selected } => {
            let popup = centered_rect(area, 68, 19);
            let inner_w = popup.width.saturating_sub(2) as usize;
            let filtered = state.filtered_providers(search);
            let sel = (*selected).min(filtered.len().saturating_sub(1));
            let list_cap = popup.height.saturating_sub(6).max(1) as usize;
            let start = if sel >= list_cap && list_cap > 0 {
                sel + 1 - list_cap
            } else {
                0
            };

            let mut lines: Vec<Line<'static>> = Vec::new();
            let search_spans = vec![
                Span::styled("  Search: ", Style::default().fg(ACCENT)),
                if search.is_empty() {
                    Span::styled(
                        "Search providers (NVIDIA, OpenAI, local...)",
                        Style::default().fg(TEXT_DIM),
                    )
                } else {
                    Span::styled(search.clone(), Style::default().fg(TEXT_MAIN))
                },
            ];
            lines.push(full_width_row(search_spans, None, inner_w, BG_MODAL_INPUT));
            lines.push(Line::from(""));

            if filtered.is_empty() {
                lines.push(Line::from(Span::styled(
                    "  No matching providers.",
                    Style::default().fg(TEXT_DIM),
                )));
            } else {
                for (i, p) in filtered.iter().enumerate().skip(start).take(list_cap) {
                    let is_sel = i == sel;
                    let bg = if is_sel { BG_SELECT } else { BG_MODAL };
                    let (badge, bcol) = if p.active && p.configured {
                        ("active", ACCENT)
                    } else if p.configured {
                        (if p.requires_key { "key set" } else { "local" }, OK_SAGE)
                    } else {
                        ("connect", TEXT_DIM)
                    };
                    let mut left = vec![
                        Span::styled(
                            if is_sel { "  > " } else { "    " },
                            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            format!(
                                "{:<width$} ",
                                truncate_chars(&p.display_name, 24),
                                width = if inner_w < 54 { 20 } else { 25 }
                            ),
                            Style::default()
                                .fg(if is_sel { TEXT_MAIN } else { TEXT_SUB })
                                .add_modifier(if is_sel { Modifier::BOLD } else { Modifier::empty() }),
                        ),
                    ];
                    if inner_w >= 56 {
                        left.push(Span::styled(
                            truncate_chars(&p.base_url, inner_w.saturating_sub(42)),
                            Style::default().fg(TEXT_DIM),
                        ));
                    }
                    lines.push(full_width_row(
                        left,
                        Some((format!("[{badge}]"), Style::default().fg(bcol))),
                        inner_w,
                        bg,
                    ));
                }
            }

            let widget = Paragraph::new(lines).block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(Span::styled(
                        " Connect Provider  (Enter open | Ctrl+E edit key | Esc close) ",
                        Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                    ))
                    .border_style(Style::default().fg(BORDER))
                    .style(Style::default().bg(BG_MODAL)),
            );
            frame.render_widget(Clear, popup);
            frame.render_widget(widget, popup);

            let cx = (popup.x + 11 + search.chars().count() as u16)
                .min(popup.x + popup.width.saturating_sub(2));
            frame.set_cursor_position(Position::new(cx, popup.y + 1));
        }
        ActiveModal::ProviderConnect {
            display_name,
            requires_key,
            configured,
            api_key,
            base_url,
            field,
            verifying,
            error,
            ..
        } => {
            let popup = centered_rect(area, 68, 14);
            let inner_w = popup.width.saturating_sub(2) as usize;
            let status_line = if *verifying {
                let pulse = PULSE_FRAMES[(state.tick / 2) % PULSE_FRAMES.len()];
                Line::from(Span::styled(
                    format!("  {pulse} Loading provider catalog..."),
                    Style::default().fg(WARN_AMBER),
                ))
            } else if let Some(ref err) = error {
                Line::from(Span::styled(
                    format!("  ! {}", truncate_chars(err, inner_w.saturating_sub(4))),
                    Style::default().fg(ACCENT),
                ))
            } else if !*requires_key {
                Line::from(Span::styled(
                    "  Local endpoint. Press Enter to fetch live models from this server.",
                    Style::default().fg(OK_SAGE),
                ))
            } else if *configured {
                Line::from(Span::styled(
                    "  Connected (key saved in ~/.codeagent/auth.json). Blank keeps key.",
                    Style::default().fg(OK_SAGE),
                ))
            } else {
                Line::from(Span::styled(
                    "  Paste API key to connect & fetch live models from this provider.",
                    Style::default().fg(TEXT_SUB),
                ))
            };

            let masked = if api_key.is_empty() {
                if *configured && *requires_key {
                    "(saved key kept if blank)".to_string()
                } else {
                    "(paste API key...)".to_string()
                }
            } else {
                let dots = "*".repeat(api_key.chars().count().min(34));
                format!("{dots} ({} chars)", api_key.chars().count())
            };

            let row0 = full_width_row(
                vec![
                    Span::styled(
                        if *field == 0 { "  > API Key  : " } else { "    API Key  : " },
                        Style::default().fg(if *field == 0 { ACCENT } else { TEXT_DIM }),
                    ),
                    Span::styled(
                        masked,
                        Style::default().fg(if api_key.is_empty() { TEXT_DIM } else { TEXT_MAIN }),
                    ),
                ],
                None,
                inner_w,
                if *field == 0 { BG_SELECT } else { BG_MODAL_INPUT },
            );
            let row1 = full_width_row(
                vec![
                    Span::styled(
                        if *field == 1 { "  > Base URL : " } else { "    Base URL : " },
                        Style::default().fg(if *field == 1 { ACCENT } else { TEXT_DIM }),
                    ),
                    Span::styled(base_url.clone(), Style::default().fg(TEXT_MAIN)),
                ],
                None,
                inner_w,
                if *field == 1 { BG_SELECT } else { BG_MODAL_INPUT },
            );

            let mut footer_hint = "  Tab switch field | Enter connect & fetch models | Esc back";
            if *configured && *requires_key {
                footer_hint = "  Tab field | Enter fetch | Ctrl+D disconnect | Esc back";
            }

            let lines = vec![
                status_line,
                Line::from(""),
                row0,
                Line::from(""),
                row1,
                Line::from(""),
                Line::from(Span::styled(footer_hint, Style::default().fg(TEXT_DIM))),
            ];

            let widget = Paragraph::new(lines).block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(Span::styled(
                        format!(" Connect {display_name} "),
                        Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                    ))
                    .border_style(Style::default().fg(BORDER))
                    .style(Style::default().bg(BG_MODAL)),
            );
            frame.render_widget(Clear, popup);
            frame.render_widget(widget, popup);
        }
        ActiveModal::ModelPicker {
            provider,
            display_name,
            search,
            selected,
            loading,
            models,
            error,
        } => {
            let popup = centered_rect(area, 72, 20);
            let inner_w = popup.width.saturating_sub(2) as usize;
            let q = search.trim().to_ascii_lowercase();
            let terms: Vec<&str> = q.split_whitespace().collect();
            let filtered: Vec<&ModelInfo> = models
                .iter()
                .filter(|m| {
                    if terms.is_empty() {
                        return true;
                    }
                    let id_l = m.id.to_ascii_lowercase();
                    terms.iter().all(|t| id_l.contains(t))
                })
                .collect();
            let has_custom = !*loading
                && !search.trim().is_empty()
                && !filtered.iter().any(|m| m.id.eq_ignore_ascii_case(search.trim()));
            let total_rows = filtered.len() + usize::from(has_custom);
            let sel = (*selected).min(total_rows.saturating_sub(1));
            let list_cap = popup.height.saturating_sub(6).max(1) as usize;
            let start = if sel >= list_cap && list_cap > 0 {
                sel + 1 - list_cap
            } else {
                0
            };

            let mut lines: Vec<Line<'static>> = Vec::new();
            let search_spans = vec![
                Span::styled("  Search: ", Style::default().fg(ACCENT)),
                if search.is_empty() {
                    Span::styled("Filter live models or type custom ID...", Style::default().fg(TEXT_DIM))
                } else {
                    Span::styled(search.clone(), Style::default().fg(TEXT_MAIN))
                },
            ];
            let count_tag = if *loading {
                "fetching...".to_string()
            } else {
                format!("{} live", filtered.len())
            };
            lines.push(full_width_row(
                search_spans,
                Some((count_tag, Style::default().fg(TEXT_DIM))),
                inner_w,
                BG_MODAL_INPUT,
            ));
            lines.push(Line::from(""));

            if *loading {
                let pulse = PULSE_FRAMES[(state.tick / 2) % PULSE_FRAMES.len()];
                lines.push(Line::from(Span::styled(
                    format!("  {pulse} Fetching live models from {display_name}..."),
                    Style::default().fg(WARN_AMBER),
                )));
            } else if let Some(ref err) = error {
                lines.push(Line::from(Span::styled(
                    format!("  ! {}", truncate_chars(err, inner_w.saturating_sub(4))),
                    Style::default().fg(ACCENT),
                )));
                lines.push(Line::from(""));
                lines.push(Line::from(Span::styled(
                    "  Press Ctrl+E to update API key / URL, Ctrl+R to retry, or Tab for providers.",
                    Style::default().fg(TEXT_DIM),
                )));
            } else if total_rows == 0 {
                lines.push(Line::from(Span::styled(
                    "  No matching models. Type a custom model ID or press Tab to switch provider.",
                    Style::default().fg(TEXT_DIM),
                )));
            } else {
                for idx in start..(start + list_cap).min(total_rows) {
                    let is_sel = idx == sel;
                    let bg = if is_sel { BG_SELECT } else { BG_MODAL };
                    if idx < filtered.len() {
                        let m = filtered[idx];
                        let is_active = m.id == state.model && *provider == state.provider;
                        let right_tag = if is_active {
                            ("[active]".to_string(), Style::default().fg(ACCENT))
                        } else if m.supports_thinking {
                            (
                                format!("{} | thinking", format_compact_num(m.context_window)),
                                Style::default().fg(THINK),
                            )
                        } else {
                            (
                                format_compact_num(m.context_window),
                                Style::default().fg(TEXT_DIM),
                            )
                        };
                        let left = vec![
                            Span::styled(
                                if is_sel { "  > " } else { "    " },
                                Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                            ),
                            Span::styled(
                                truncate_chars(&m.id, inner_w.saturating_sub(if inner_w < 54 { 5 } else { 24 })),
                                Style::default()
                                    .fg(if is_sel || is_active { ACCENT } else { TEXT_MAIN })
                                    .add_modifier(if is_sel { Modifier::BOLD } else { Modifier::empty() }),
                            ),
                        ];
                        lines.push(full_width_row(left, (inner_w >= 54).then_some(right_tag), inner_w, bg));
                    } else {
                        let left = vec![
                            Span::styled(
                                if is_sel { "  > " } else { "    " },
                                Style::default().fg(ACCENT),
                            ),
                            Span::styled(
                                format!("+ Use custom model \"{}\"", search.trim()),
                                Style::default().fg(OK_SAGE),
                            ),
                        ];
                        lines.push(full_width_row(left, None, inner_w, bg));
                    }
                }
            }

            let widget = Paragraph::new(lines).block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(Span::styled(
                        format!(" {display_name} Models  (Enter next: Effort | Tab providers | Ctrl+E key) "),
                        Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                    ))
                    .border_style(Style::default().fg(BORDER))
                    .style(Style::default().bg(BG_MODAL)),
            );
            frame.render_widget(Clear, popup);
            frame.render_widget(widget, popup);

            let cx = (popup.x + 11 + search.chars().count() as u16)
                .min(popup.x + popup.width.saturating_sub(2));
            frame.set_cursor_position(Position::new(cx, popup.y + 1));
        }
        ActiveModal::EffortPicker {
            provider,
            model,
            selected,
        } => {
            let popup = centered_rect(area, 60, 11);
            let inner_w = popup.width.saturating_sub(2) as usize;
            let sel = (*selected).min(EFFORT_LEVELS.len() - 1);
            let mut lines = vec![
                Line::from(vec![
                    Span::styled("  Model: ", Style::default().fg(TEXT_DIM)),
                    Span::styled(
                        model.clone(),
                        Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(format!(" ({provider})"), Style::default().fg(TEXT_DIM)),
                ]),
                Line::from(""),
            ];
            let visible = popup.height.saturating_sub(4).max(1) as usize;
            let start = (sel + 1).saturating_sub(visible);
            for (i, (lvl, name, desc)) in EFFORT_LEVELS.iter().enumerate().skip(start).take(visible) {
                let is_sel = i == sel;
                let bg = if is_sel { BG_SELECT } else { BG_MODAL };
                let right = if *lvl == state.effort {
                    Some(("[current]".to_string(), Style::default().fg(ACCENT)))
                } else {
                    None
                };
                let left = vec![
                    Span::styled(
                        if is_sel { "  > " } else { "    " },
                        Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!("{:<8} ", name),
                        Style::default()
                            .fg(if is_sel { ACCENT } else { TEXT_MAIN })
                            .add_modifier(if is_sel { Modifier::BOLD } else { Modifier::empty() }),
                    ),
                    Span::styled((*desc).to_string(), Style::default().fg(TEXT_SUB)),
                ];
                lines.push(full_width_row(left, right, inner_w, bg));
            }
            let widget = Paragraph::new(lines).block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(Span::styled(
                        " Thinking Effort  (Enter apply | Esc back) ",
                        Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                    ))
                    .border_style(Style::default().fg(BORDER))
                    .style(Style::default().bg(BG_MODAL)),
            );
            frame.render_widget(Clear, popup);
            frame.render_widget(widget, popup);
        }
        ActiveModal::SubagentSettings { selected, draft, editing, status } => {
            let popup = centered_rect(area, 76, (SETTING_FIELDS.len() + 8) as u16);
            let inner_w = popup.width.saturating_sub(2) as usize;
            let mut lines = Vec::new();
            let mut section = "";
            for (i, (group, label, _)) in SETTING_FIELDS.iter().enumerate() {
                if *group != section {
                    section = group;
                    lines.push(Line::from(Span::styled(format!("  {group}"), Style::default().fg(TEXT_SUB).add_modifier(Modifier::BOLD))));
                }
                let is_sel = i == *selected;
                let value = match (is_sel, editing) {
                    (true, Some(text)) => format!("{text}_"),
                    _ => setting_value(draft, i),
                };
                lines.push(full_width_row(
                    vec![
                        Span::styled(if is_sel { "  > " } else { "    " }, Style::default().fg(ACCENT)),
                        Span::styled(format!("{label:<26}"), Style::default().fg(if is_sel { ACCENT } else { TEXT_MAIN })),
                        Span::styled(value, Style::default().fg(if is_sel && editing.is_some() { TEXT_MAIN } else { TEXT_SUB })),
                    ],
                    None,
                    inner_w,
                    if is_sel { BG_SELECT } else { BG_MODAL },
                ));
            }
            lines.push(Line::from(""));
            for (offset, label) in ["Save as defaults", "Reset to factory defaults"].iter().enumerate() {
                let is_sel = *selected == SETTING_FIELDS.len() + offset;
                lines.push(full_width_row(
                    vec![Span::styled(format!("{}{label}", if is_sel { "  > " } else { "    " }), Style::default().fg(if is_sel { ACCENT } else { TEXT_MAIN }).add_modifier(Modifier::BOLD))],
                    None,
                    inner_w,
                    if is_sel { BG_SELECT } else { BG_MODAL },
                ));
            }
            lines.push(Line::from(Span::styled(
                format!("  {}", status.as_deref().unwrap_or("Enter edit/apply | empty = inherit | Esc close")),
                Style::default().fg(TEXT_DIM),
            )));
            let widget = Paragraph::new(lines).block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(Span::styled(" Sub-agents & Work rooms ", Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)))
                    .border_style(Style::default().fg(BORDER))
                    .style(Style::default().bg(BG_MODAL)),
            );
            frame.render_widget(Clear, popup);
            frame.render_widget(widget, popup);
        }
        ActiveModal::ModePicker { selected } => {
            let popup = centered_rect(area, 62, 10);
            let inner_w = popup.width.saturating_sub(2) as usize;
            let sel = (*selected).min(PERM_MODES.len() - 1);
            let mut lines = vec![Line::from("")];
            for (i, (pm, name, desc)) in PERM_MODES.iter().enumerate() {
                let is_sel = i == sel;
                let bg = if is_sel { BG_SELECT } else { BG_MODAL };
                let right = if *pm == state.mode {
                    Some(("[current]".to_string(), Style::default().fg(ACCENT)))
                } else {
                    None
                };
                let left = vec![
                    Span::styled(
                        if is_sel { "  > " } else { "    " },
                        Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!("{:<11} ", name),
                        Style::default()
                            .fg(if is_sel { ACCENT } else { TEXT_MAIN })
                            .add_modifier(if is_sel { Modifier::BOLD } else { Modifier::empty() }),
                    ),
                    Span::styled((*desc).to_string(), Style::default().fg(TEXT_SUB)),
                ];
                lines.push(full_width_row(left, right, inner_w, bg));
            }
            let widget = Paragraph::new(lines).block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(Span::styled(
                        " Permission Mode  (Enter apply | Esc close) ",
                        Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                    ))
                    .border_style(Style::default().fg(BORDER))
                    .style(Style::default().bg(BG_MODAL)),
            );
            frame.render_widget(Clear, popup);
            frame.render_widget(widget, popup);
        }
        ActiveModal::Skills {
            search,
            selected,
            installing,
            install_name,
            install_url,
            install_field,
            status,
        } => {
            let popup = centered_rect(area, 70, 18);
            let inner_w = popup.width.saturating_sub(2) as usize;
            let mut lines: Vec<Line<'static>> = Vec::new();
            if *installing {
                if let Some(ref msg) = status {
                    lines.push(Line::from(Span::styled(
                        format!("  {msg}"),
                        Style::default().fg(WARN_AMBER),
                    )));
                } else {
                    lines.push(Line::from(Span::styled(
                        "  Install SKILL.md from HTTPS URL into ~/.codeagent/skills/<name>/SKILL.md",
                        Style::default().fg(TEXT_SUB),
                    )));
                }
                lines.push(Line::from(""));
                lines.push(full_width_row(
                    vec![
                        Span::styled(
                            if *install_field == 0 { "  > Name : " } else { "    Name : " },
                            Style::default().fg(if *install_field == 0 { ACCENT } else { TEXT_DIM }),
                        ),
                        Span::styled(
                            if install_name.is_empty() { "(e.g. rust-review)".to_string() } else { install_name.clone() },
                            Style::default().fg(if install_name.is_empty() { TEXT_DIM } else { TEXT_MAIN }),
                        ),
                    ],
                    None,
                    inner_w,
                    if *install_field == 0 { BG_SELECT } else { BG_MODAL_INPUT },
                ));
                lines.push(Line::from(""));
                lines.push(full_width_row(
                    vec![
                        Span::styled(
                            if *install_field == 1 { "  > URL  : " } else { "    URL  : " },
                            Style::default().fg(if *install_field == 1 { ACCENT } else { TEXT_DIM }),
                        ),
                        Span::styled(
                            if install_url.is_empty() { "(paste SKILL.md URL...)".to_string() } else { truncate_left(install_url, inner_w.saturating_sub(14)) },
                            Style::default().fg(if install_url.is_empty() { TEXT_DIM } else { TEXT_MAIN }),
                        ),
                    ],
                    None,
                    inner_w,
                    if *install_field == 1 { BG_SELECT } else { BG_MODAL_INPUT },
                ));
                lines.push(Line::from(""));
                lines.push(Line::from(Span::styled(
                    "  Tab switch field | Enter download & install | Esc back",
                    Style::default().fg(TEXT_DIM),
                )));
            } else {
                let q = search.trim().to_ascii_lowercase();
                let filtered: Vec<&SkillInfo> = state
                    .skills
                    .iter()
                    .filter(|s| {
                        q.is_empty()
                            || s.name.to_ascii_lowercase().contains(&q)
                            || s.description.to_ascii_lowercase().contains(&q)
                    })
                    .collect();
                let sel = (*selected).min(filtered.len().saturating_sub(1));
                let cap = popup.height.saturating_sub(6) as usize;
                let start = if sel >= cap && cap > 0 { sel + 1 - cap } else { 0 };
                lines.push(full_width_row(
                    vec![
                        Span::styled("  Search: ", Style::default().fg(ACCENT)),
                        if search.is_empty() {
                            Span::styled("Filter skills...", Style::default().fg(TEXT_DIM))
                        } else {
                            Span::styled(search.clone(), Style::default().fg(TEXT_MAIN))
                        },
                    ],
                    Some((format!("{} skills", filtered.len()), Style::default().fg(TEXT_DIM))),
                    inner_w,
                    BG_MODAL_INPUT,
                ));
                lines.push(Line::from(""));
                if let Some(ref msg) = status {
                    lines.push(Line::from(Span::styled(format!("  * {msg}"), Style::default().fg(OK_SAGE))));
                }
                if filtered.is_empty() {
                    lines.push(Line::from(Span::styled(
                        "  No skills installed yet. Press Ctrl+N to install a SKILL.md from URL.",
                        Style::default().fg(TEXT_DIM),
                    )));
                } else {
                    for (i, sk) in filtered.iter().enumerate().skip(start).take(cap) {
                        let is_sel = i == sel;
                        let bg = if is_sel { BG_SELECT } else { BG_MODAL };
                        let tag = if sk.enabled {
                            ("[ON]".to_string(), Style::default().fg(OK_SAGE))
                        } else {
                            ("[OFF]".to_string(), Style::default().fg(TEXT_DIM))
                        };
                        let desc_w = inner_w.saturating_sub(28);
                        let left = vec![
                            Span::styled(
                                if is_sel { "  > " } else { "    " },
                                Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                            ),
                            Span::styled(
                                format!("{:<18} ", truncate_chars(&sk.name, 17)),
                                Style::default().fg(if is_sel { ACCENT } else { TEXT_MAIN }),
                            ),
                            Span::styled(truncate_chars(&sk.description, desc_w), Style::default().fg(TEXT_SUB)),
                        ];
                        lines.push(full_width_row(left, Some(tag), inner_w, bg));
                    }
                }
            }
            let widget = Paragraph::new(lines).block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(Span::styled(
                        " Skills  (Enter toggle | Ctrl+N install URL | Ctrl+D remove | Esc close) ",
                        Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                    ))
                    .border_style(Style::default().fg(BORDER))
                    .style(Style::default().bg(BG_MODAL)),
            );
            frame.render_widget(Clear, popup);
            frame.render_widget(widget, popup);
        }
        ActiveModal::Mcp {
            search,
            selected,
            adding,
            add_name,
            add_target,
            add_field,
            status,
        } => {
            let popup = centered_rect(area, 70, 18);
            let inner_w = popup.width.saturating_sub(2) as usize;
            let mut lines: Vec<Line<'static>> = Vec::new();
            if *adding {
                lines.push(Line::from(Span::styled(
                    "  Add stdio command (e.g. npx -y ...) or http(s):// MCP endpoint",
                    Style::default().fg(TEXT_SUB),
                )));
                lines.push(Line::from(""));
                lines.push(full_width_row(
                    vec![
                        Span::styled(
                            if *add_field == 0 { "  > Name   : " } else { "    Name   : " },
                            Style::default().fg(if *add_field == 0 { ACCENT } else { TEXT_DIM }),
                        ),
                        Span::styled(
                            if add_name.is_empty() { "(e.g. context7)".to_string() } else { add_name.clone() },
                            Style::default().fg(if add_name.is_empty() { TEXT_DIM } else { TEXT_MAIN }),
                        ),
                    ],
                    None,
                    inner_w,
                    if *add_field == 0 { BG_SELECT } else { BG_MODAL_INPUT },
                ));
                lines.push(Line::from(""));
                lines.push(full_width_row(
                    vec![
                        Span::styled(
                            if *add_field == 1 { "  > Target : " } else { "    Target : " },
                            Style::default().fg(if *add_field == 1 { ACCENT } else { TEXT_DIM }),
                        ),
                        Span::styled(
                            if add_target.is_empty() { "(command or https://...)".to_string() } else { truncate_left(add_target, inner_w.saturating_sub(15)) },
                            Style::default().fg(if add_target.is_empty() { TEXT_DIM } else { TEXT_MAIN }),
                        ),
                    ],
                    None,
                    inner_w,
                    if *add_field == 1 { BG_SELECT } else { BG_MODAL_INPUT },
                ));
                lines.push(Line::from(""));
                lines.push(Line::from(Span::styled(
                    "  Tab switch field | Enter save server | Esc back",
                    Style::default().fg(TEXT_DIM),
                )));
            } else {
                let q = search.trim().to_ascii_lowercase();
                let filtered: Vec<&McpServerInfo> = state
                    .mcp_servers
                    .iter()
                    .filter(|s| {
                        q.is_empty()
                            || s.name.to_ascii_lowercase().contains(&q)
                            || s.target.to_ascii_lowercase().contains(&q)
                    })
                    .collect();
                let sel = (*selected).min(filtered.len().saturating_sub(1));
                let cap = popup.height.saturating_sub(6) as usize;
                let start = if sel >= cap && cap > 0 { sel + 1 - cap } else { 0 };
                lines.push(full_width_row(
                    vec![
                        Span::styled("  Search: ", Style::default().fg(ACCENT)),
                        if search.is_empty() {
                            Span::styled("Filter MCP servers...", Style::default().fg(TEXT_DIM))
                        } else {
                            Span::styled(search.clone(), Style::default().fg(TEXT_MAIN))
                        },
                    ],
                    Some((format!("{} servers", filtered.len()), Style::default().fg(TEXT_DIM))),
                    inner_w,
                    BG_MODAL_INPUT,
                ));
                lines.push(Line::from(""));
                if let Some(ref msg) = status {
                    lines.push(Line::from(Span::styled(format!("  * {msg}"), Style::default().fg(OK_SAGE))));
                }
                if filtered.is_empty() {
                    lines.push(Line::from(Span::styled(
                        "  No MCP servers configured. Press Ctrl+N to add one.",
                        Style::default().fg(TEXT_DIM),
                    )));
                } else {
                    for (i, s) in filtered.iter().enumerate().skip(start).take(cap) {
                        let is_sel = i == sel;
                        let bg = if is_sel { BG_SELECT } else { BG_MODAL };
                        let tag = if s.enabled {
                            (if s.tool_count > 0 { format!("[{} tools]", s.tool_count) } else { "[ON]".into() }, Style::default().fg(OK_SAGE))
                        } else {
                            ("[OFF]".to_string(), Style::default().fg(TEXT_DIM))
                        };
                        let tgt_w = inner_w.saturating_sub(24 + tag.0.len());
                        let left = vec![
                            Span::styled(
                                if is_sel { "  > " } else { "    " },
                                Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                            ),
                            Span::styled(
                                format!("{:<16} ", truncate_chars(&s.name, 15)),
                                Style::default().fg(if is_sel { ACCENT } else { TEXT_MAIN }),
                            ),
                            Span::styled(truncate_chars(&s.target, tgt_w), Style::default().fg(TEXT_SUB)),
                        ];
                        lines.push(full_width_row(left, Some(tag), inner_w, bg));
                    }
                }
            }
            let widget = Paragraph::new(lines).block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(Span::styled(
                        " MCP Servers  (Enter toggle | Ctrl+N add | Ctrl+D remove | Esc close) ",
                        Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                    ))
                    .border_style(Style::default().fg(BORDER))
                    .style(Style::default().bg(BG_MODAL)),
            );
            frame.render_widget(Clear, popup);
            frame.render_widget(widget, popup);
        }
        ActiveModal::QrPair { code, payload } => {
            let qr = render_qr_ascii(payload).unwrap_or_default();
            let qr_rows: Vec<&str> = qr.lines().collect();
            let qr_w = qr_rows.iter().map(|r| r.chars().count()).max().unwrap_or(0) as u16;
            let fits = !qr_rows.is_empty() && qr_w + 4 <= area.width && qr_rows.len() as u16 + 7 <= area.height;
            let center = |text: String, style: Style| Line::from(Span::styled(text, style)).alignment(ratatui::layout::Alignment::Center);
            let mut lines = vec![
                center("Telefonla tarayın veya web'de kodu girin".into(), Style::default().fg(TEXT_SUB)),
                Line::from(""),
            ];
            if fits {
                // The QR keeps its own light quiet zone; never wrap or pad it.
                lines.extend(qr_rows.iter().map(|row| center((*row).to_string(), Style::default().fg(Color::White).bg(Color::Black))));
            } else {
                lines.push(center("Pencere QR için küçük — kodu kullanın".into(), Style::default().fg(WARN_AMBER)));
            }
            lines.push(Line::from(""));
            lines.push(Line::from(vec![
                Span::styled("Kod  ", Style::default().fg(TEXT_SUB)),
                Span::styled(code.clone(), Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)),
            ]).alignment(ratatui::layout::Alignment::Center));
            lines.push(center("Esc kapat".into(), Style::default().fg(TEXT_DIM)));
            let w = if fits { qr_w + 4 } else { 46 }.max(46).min(area.width);
            let h = (lines.len() as u16 + 2).min(area.height);
            let popup = Rect::new(area.x + (area.width - w) / 2, area.y + (area.height - h) / 2, w, h);
            let widget = Paragraph::new(lines).block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_type(ratatui::widgets::BorderType::Rounded)
                    .title(Span::styled(" Cihazı bağla ", Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)))
                    .title_alignment(ratatui::layout::Alignment::Center)
                    .border_style(Style::default().fg(BORDER))
                    .style(Style::default().bg(BG_MODAL)),
            );
            frame.render_widget(Clear, popup);
            frame.render_widget(widget, popup);
        }
        ActiveModal::Rewind { selected, restore_files } => {
            let popup = centered_rect(area, 76, 18);
            let inner_w = popup.width.saturating_sub(2) as usize;
            let mut lines: Vec<Line<'static>> = Vec::new();
            let toggle_text = if *restore_files {
                " [x] Restore modified workspace files on rewind  (Space toggle) "
            } else {
                " [ ] Chat-only rewind (keep workspace files as-is)  (Space toggle) "
            };
            lines.push(Line::from(Span::styled(
                toggle_text,
                Style::default().fg(if *restore_files { WARN_AMBER } else { TEXT_SUB }),
            )));
            lines.push(Line::from(""));
            if state.checkpoints.is_empty() {
                lines.push(Line::from(Span::styled(
                    "  No turn checkpoints recorded in this conversation yet.",
                    Style::default().fg(TEXT_DIM),
                )));
            } else {
                let ordered: Vec<&TurnCheckpointInfo> = state.checkpoints.iter().rev().collect();
                let sel = (*selected).min(ordered.len().saturating_sub(1));
                let cap = popup.height.saturating_sub(5) as usize;
                let start = if sel >= cap { sel + 1 - cap } else { 0 };
                for (i, cp) in ordered.iter().enumerate().skip(start).take(cap) {
                    let is_sel = i == sel;
                    let bg = if is_sel { BG_SELECT } else { BG_MODAL };
                    let tag = if cp.files.is_empty() {
                        "chat only".to_string()
                    } else if cp.files.len() == 1 {
                        cp.files[0].clone()
                    } else {
                        format!("{} files", cp.files.len())
                    };
                    let prompt_max = inner_w.saturating_sub(16 + tag.len().min(24));
                    let left = vec![
                        Span::styled(
                            if is_sel { "  > " } else { "    " },
                            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            format!("Turn {:<2} ", cp.turn_index),
                            Style::default()
                                .fg(if is_sel { ACCENT } else { TEXT_MAIN })
                                .add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            truncate_chars(&cp.prompt, prompt_max),
                            Style::default().fg(if is_sel { TEXT_MAIN } else { TEXT_SUB }),
                        ),
                    ];
                    let right = Some((truncate_left(&tag, 24), Style::default().fg(if cp.files.is_empty() { TEXT_DIM } else { WARN_AMBER })));
                    lines.push(full_width_row(left, right, inner_w, bg));
                }
            }
            let widget = Paragraph::new(lines).block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(Span::styled(
                        " Rewind / Fork Turn  (Enter rewind | F fork | Space files | Esc close) ",
                        Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                    ))
                    .border_style(Style::default().fg(BORDER))
                    .style(Style::default().bg(BG_MODAL)),
            );
            frame.render_widget(Clear, popup);
            frame.render_widget(widget, popup);
        }
    }
}

fn load_local_mcp_and_skills(
    workspace: &std::path::Path,
) -> (Vec<McpServerInfo>, Vec<SkillInfo>, PathBuf, PathBuf) {
    let home = AppConfig::home_dir().unwrap_or_else(|_| workspace.to_path_buf());
    let mcp_path = home.join(".codeagent").join("mcp.json");
    let skills_dir = home.join(".codeagent").join("skills");
    let mcp_list = McpConfigFile::load_from(&mcp_path)
        .map(|f| McpManager::from_config_file(f).list_info())
        .unwrap_or_default();
    let skills_list =
        SkillManager::discover(&skills_dir, Some(&workspace.join(".codeagent").join("skills")))
            .map(|m| m.list())
            .unwrap_or_default();
    (mcp_list, skills_list, mcp_path, skills_dir)
}

async fn refresh_providers_into_state(state: &mut TuiState, engine: &Arc<AgentEngine>) {
    let ev = engine.providers_snapshot().await;
    state.apply_event(&ev);
}

fn open_provider_connect_modal(state: &TuiState, provider_name: &str) -> ActiveModal {
    if let Some(p) = state.providers.iter().find(|p| p.name == provider_name) {
        ActiveModal::ProviderConnect {
            provider: p.name.clone(),
            display_name: p.display_name.clone(),
            requires_key: p.requires_key,
            configured: p.configured,
            api_key: String::new(),
            base_url: p.base_url.clone(),
            field: 0,
            verifying: false,
            error: None,
        }
    } else {
        ActiveModal::ProviderConnect {
            provider: provider_name.to_string(),
            display_name: provider_name.to_string(),
            requires_key: true,
            configured: false,
            api_key: String::new(),
            base_url: "http://127.0.0.1:8080/v1".to_string(),
            field: 0,
            verifying: false,
            error: None,
        }
    }
}

fn spawn_live_model_fetch(
    engine: &Arc<AgentEngine>,
    provider: String,
    api_key: Option<String>,
    base_url: Option<String>,
) {
    let eng = Arc::clone(engine);
    tokio::spawn(async move {
        let _ = eng
            .fetch_models_for_provider(&provider, api_key, base_url)
            .await;
    });
}

fn open_live_model_picker(state: &mut TuiState, engine: &Arc<AgentEngine>, provider_name: &str) {
    let display_name = state
        .providers
        .iter()
        .find(|p| p.name == provider_name)
        .map(|p| p.display_name.clone())
        .unwrap_or_else(|| provider_name.to_string());
    state.modal = Some(ActiveModal::ModelPicker {
        provider: provider_name.to_string(),
        display_name,
        search: String::new(),
        selected: 0,
        loading: true,
        models: Vec::new(),
        error: None,
    });
    spawn_live_model_fetch(engine, provider_name.to_string(), None, None);
}

async fn handle_modal_key(
    key: event::KeyEvent,
    state: &mut TuiState,
    engine: &Arc<AgentEngine>,
    mcp_path: &std::path::Path,
    skills_dir: &std::path::Path,
) {
    let Some(modal) = state.modal.take() else {
        return;
    };

    match modal {
        ActiveModal::SubagentSettings { selected, draft, editing, status } => {
            state.modal = subagent_settings_key(key, engine, selected, draft, editing, status).await;
        }
        ActiveModal::QrPair { code, payload } => {
            if key.code != KeyCode::Esc {
                state.modal = Some(ActiveModal::QrPair { code, payload });
            }
        }
        ActiveModal::ModePicker { mut selected } => match key.code {
            KeyCode::Esc => {}
            KeyCode::Up => {
                selected = selected.saturating_sub(1);
                state.modal = Some(ActiveModal::ModePicker { selected });
            }
            KeyCode::Down => {
                if selected + 1 < PERM_MODES.len() {
                    selected += 1;
                }
                state.modal = Some(ActiveModal::ModePicker { selected });
            }
            KeyCode::Enter => {
                let (pm, name, _) = PERM_MODES[selected.min(PERM_MODES.len() - 1)];
                if engine.update_settings(None, None, None, Some(pm)).await.is_ok() {
                    state.mode = pm;
                    state.push_system(format!("permission mode -> {name}"));
                }
            }
            _ => state.modal = Some(ActiveModal::ModePicker { selected }),
        },
        ActiveModal::Providers {
            mut search,
            mut selected,
        } => {
            let count = state.filtered_providers(&search).len();
            match key.code {
                KeyCode::Esc => {}
                KeyCode::Up => {
                    selected = selected.saturating_sub(1);
                    state.modal = Some(ActiveModal::Providers { search, selected });
                }
                KeyCode::Down => {
                    if selected + 1 < count {
                        selected += 1;
                    }
                    state.modal = Some(ActiveModal::Providers { search, selected });
                }
                KeyCode::Backspace => {
                    search.pop();
                    state.modal = Some(ActiveModal::Providers { search, selected: 0 });
                }
                KeyCode::Char('e') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    if let Some(p) = state.filtered_providers(&search).get(selected) {
                        let pname = p.name.clone();
                        state.modal = Some(open_provider_connect_modal(state, &pname));
                    } else {
                        state.modal = Some(ActiveModal::Providers { search, selected });
                    }
                }
                KeyCode::Enter => {
                    let picked = state
                        .filtered_providers(&search)
                        .get(selected)
                        .map(|p| (p.name.clone(), p.configured));
                    if let Some((pname, configured)) = picked {
                        if configured {
                            // Already connected (or local): fetch live models immediately!
                            open_live_model_picker(state, engine, &pname);
                        } else {
                            // Not connected yet: ask for API key first, then fetch live models.
                            state.modal = Some(open_provider_connect_modal(state, &pname));
                        }
                    } else {
                        state.modal = Some(ActiveModal::Providers { search, selected });
                    }
                }
                KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                    search.push(c);
                    state.modal = Some(ActiveModal::Providers { search, selected: 0 });
                }
                _ => {
                    state.modal = Some(ActiveModal::Providers { search, selected });
                }
            }
        }
        ActiveModal::ProviderConnect {
            provider,
            display_name,
            requires_key,
            configured,
            mut api_key,
            mut base_url,
            mut field,
            verifying,
            error,
        } => {
            if verifying {
                if key.code != KeyCode::Esc {
                    state.modal = Some(ActiveModal::ProviderConnect {
                        provider,
                        display_name,
                        requires_key,
                        configured,
                        api_key,
                        base_url,
                        field,
                        verifying: true,
                        error,
                    });
                }
                return;
            }
            match key.code {
                KeyCode::Esc => {
                    state.modal = Some(ActiveModal::Providers {
                        search: String::new(),
                        selected: 0,
                    });
                }
                KeyCode::Tab | KeyCode::Up | KeyCode::Down => {
                    field = 1 - field;
                    state.modal = Some(ActiveModal::ProviderConnect {
                        provider,
                        display_name,
                        requires_key,
                        configured,
                        api_key,
                        base_url,
                        field,
                        verifying: false,
                        error: None,
                    });
                }
                KeyCode::Char('d') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    if configured && requires_key {
                        let _ = engine.disconnect_provider(&provider).await;
                        refresh_providers_into_state(state, engine).await;
                        state.push_system(format!("disconnected {display_name}"));
                        state.modal = Some(ActiveModal::Providers {
                            search: String::new(),
                            selected: 0,
                        });
                    } else {
                        state.modal = Some(ActiveModal::ProviderConnect {
                            provider,
                            display_name,
                            requires_key,
                            configured,
                            api_key,
                            base_url,
                            field,
                            verifying: false,
                            error,
                        });
                    }
                }
                KeyCode::Backspace => {
                    if field == 0 {
                        api_key.pop();
                    } else {
                        base_url.pop();
                    }
                    state.modal = Some(ActiveModal::ProviderConnect {
                        provider,
                        display_name,
                        requires_key,
                        configured,
                        api_key,
                        base_url,
                        field,
                        verifying: false,
                        error: None,
                    });
                }
                KeyCode::Enter => {
                    let key_opt = if api_key.trim().is_empty() {
                        None
                    } else {
                        Some(api_key.trim().to_string())
                    };
                    if requires_key && !configured && key_opt.is_none() {
                        state.modal = Some(ActiveModal::ProviderConnect {
                            provider,
                            display_name,
                            requires_key,
                            configured,
                            api_key,
                            base_url,
                            field: 0,
                            verifying: false,
                            error: Some("API key is required to connect this provider.".into()),
                        });
                        return;
                    }
                    let url_opt = if base_url.trim().is_empty() {
                        None
                    } else {
                        Some(base_url.trim().to_string())
                    };
                    spawn_live_model_fetch(engine, provider.clone(), key_opt, url_opt);
                    state.modal = Some(ActiveModal::ProviderConnect {
                        provider,
                        display_name,
                        requires_key,
                        configured,
                        api_key,
                        base_url,
                        field,
                        verifying: true,
                        error: None,
                    });
                }
                KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                    if field == 0 {
                        api_key.push(c);
                    } else {
                        base_url.push(c);
                    }
                    state.modal = Some(ActiveModal::ProviderConnect {
                        provider,
                        display_name,
                        requires_key,
                        configured,
                        api_key,
                        base_url,
                        field,
                        verifying: false,
                        error: None,
                    });
                }
                _ => {
                    state.modal = Some(ActiveModal::ProviderConnect {
                        provider,
                        display_name,
                        requires_key,
                        configured,
                        api_key,
                        base_url,
                        field,
                        verifying: false,
                        error,
                    });
                }
            }
        }
        ActiveModal::ModelPicker {
            provider,
            display_name,
            mut search,
            mut selected,
            loading,
            models,
            error,
        } => {
            let q = search.trim().to_ascii_lowercase();
            let terms: Vec<&str> = q.split_whitespace().collect();
            let filtered: Vec<ModelInfo> = models
                .iter()
                .filter(|m| {
                    if terms.is_empty() {
                        return true;
                    }
                    let id_l = m.id.to_ascii_lowercase();
                    terms.iter().all(|t| id_l.contains(t))
                })
                .cloned()
                .collect();
            let has_custom = !loading
                && !search.trim().is_empty()
                && !filtered.iter().any(|m| m.id.eq_ignore_ascii_case(search.trim()));
            let total = filtered.len() + usize::from(has_custom);

            match key.code {
                KeyCode::Esc => {}
                KeyCode::Tab => {
                    refresh_providers_into_state(state, engine).await;
                    state.modal = Some(ActiveModal::Providers {
                        search: String::new(),
                        selected: 0,
                    });
                }
                KeyCode::Char('e') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    state.modal = Some(open_provider_connect_modal(state, &provider));
                }
                KeyCode::Char('r') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    open_live_model_picker(state, engine, &provider);
                }
                KeyCode::Up => {
                    selected = selected.saturating_sub(1);
                    state.modal = Some(ActiveModal::ModelPicker {
                        provider,
                        display_name,
                        search,
                        selected,
                        loading,
                        models,
                        error,
                    });
                }
                KeyCode::Down => {
                    if selected + 1 < total {
                        selected += 1;
                    }
                    state.modal = Some(ActiveModal::ModelPicker {
                        provider,
                        display_name,
                        search,
                        selected,
                        loading,
                        models,
                        error,
                    });
                }
                KeyCode::Backspace => {
                    search.pop();
                    state.modal = Some(ActiveModal::ModelPicker {
                        provider,
                        display_name,
                        search,
                        selected: 0,
                        loading,
                        models,
                        error,
                    });
                }
                KeyCode::Enter if !loading => {
                    let chosen = if selected < filtered.len() {
                        Some((filtered[selected].id.clone(), filtered[selected].default_effort))
                    } else if has_custom {
                        Some((search.trim().to_string(), state.effort))
                    } else {
                        None
                    };
                    if let Some((model_id, def_eff)) = chosen {
                        state.modal = Some(ActiveModal::EffortPicker {
                            provider,
                            model: model_id,
                            selected: effort_index(def_eff),
                        });
                    } else {
                        state.modal = Some(ActiveModal::ModelPicker {
                            provider,
                            display_name,
                            search,
                            selected,
                            loading,
                            models,
                            error,
                        });
                    }
                }
                KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                    search.push(c);
                    state.modal = Some(ActiveModal::ModelPicker {
                        provider,
                        display_name,
                        search,
                        selected: 0,
                        loading,
                        models,
                        error,
                    });
                }
                _ => {
                    state.modal = Some(ActiveModal::ModelPicker {
                        provider,
                        display_name,
                        search,
                        selected,
                        loading,
                        models,
                        error,
                    });
                }
            }
        }
        ActiveModal::EffortPicker {
            provider,
            model,
            mut selected,
        } => match key.code {
            KeyCode::Esc => {
                open_live_model_picker(state, engine, &provider);
            }
            KeyCode::Up => {
                selected = selected.saturating_sub(1);
                state.modal = Some(ActiveModal::EffortPicker {
                    provider,
                    model,
                    selected,
                });
            }
            KeyCode::Down => {
                if selected + 1 < EFFORT_LEVELS.len() {
                    selected += 1;
                }
                state.modal = Some(ActiveModal::EffortPicker {
                    provider,
                    model,
                    selected,
                });
            }
            KeyCode::Enter => {
                let (level, lvl_name, _) = EFFORT_LEVELS[selected.min(EFFORT_LEVELS.len() - 1)];
                match engine
                    .configure_provider(
                        provider.clone(),
                        None,
                        None,
                        Some(model.clone()),
                        Some(level),
                    )
                    .await
                {
                    Ok(()) => {
                        refresh_providers_into_state(state, engine).await;
                        state.push_system(format!(
                            "active -> {} ({}) | effort:{lvl_name}",
                            state.model, state.provider
                        ));
                    }
                    Err(e) => state.push_error(e.to_string()),
                }
            }
            _ => {
                state.modal = Some(ActiveModal::EffortPicker {
                    provider,
                    model,
                    selected,
                });
            }
        },
        ActiveModal::Skills {
            mut search,
            mut selected,
            installing,
            mut install_name,
            mut install_url,
            mut install_field,
            status,
        } => {
            if installing {
                match key.code {
                    KeyCode::Esc => {
                        state.modal = Some(ActiveModal::Skills {
                            search,
                            selected,
                            installing: false,
                            install_name: String::new(),
                            install_url: String::new(),
                            install_field: 0,
                            status: None,
                        });
                    }
                    KeyCode::Tab | KeyCode::Up | KeyCode::Down => {
                        install_field = 1 - install_field;
                        state.modal = Some(ActiveModal::Skills {
                            search,
                            selected,
                            installing: true,
                            install_name,
                            install_url,
                            install_field,
                            status: None,
                        });
                    }
                    KeyCode::Backspace => {
                        if install_field == 0 {
                            install_name.pop();
                        } else {
                            install_url.pop();
                        }
                        state.modal = Some(ActiveModal::Skills {
                            search,
                            selected,
                            installing: true,
                            install_name,
                            install_url,
                            install_field,
                            status: None,
                        });
                    }
                    KeyCode::Enter => {
                        let url = install_url.trim().to_string();
                        if url.is_empty() {
                            state.modal = Some(ActiveModal::Skills {
                                search,
                                selected,
                                installing: true,
                                install_name,
                                install_url,
                                install_field: 1,
                                status: Some("Paste a SKILL.md HTTPS URL first.".into()),
                            });
                            return;
                        }
                        let name = if install_name.trim().is_empty() {
                            url.split(['?', '#']).next().unwrap_or("").trim_end_matches('/').trim_end_matches("/SKILL.md")
                                .rsplit('/')
                                .next()
                                .unwrap_or("custom-skill")
                                .trim_end_matches(".md")
                                .to_string()
                        } else {
                            install_name.trim().to_string()
                        };
                        let res = if let Ok(mgr) = SkillManager::discover(
                            skills_dir,
                            Some(&engine.workspace().join(".codeagent").join("skills")),
                        ) {
                            mgr.install_from_url(skills_dir, &name, &url).await.map(|_| mgr.list())
                        } else {
                            Err(AgentError::Config("cannot open skills directory".into()))
                        };
                        match res {
                            Ok(list) => {
                                state.skills = list;
                                state.push_system(format!("installed skill '{name}' from {url}"));
                                state.modal = Some(ActiveModal::Skills {
                                    search: String::new(),
                                    selected: 0,
                                    installing: false,
                                    install_name: String::new(),
                                    install_url: String::new(),
                                    install_field: 0,
                                    status: Some(format!("Installed '{name}'")),
                                });
                            }
                            Err(e) => {
                                state.modal = Some(ActiveModal::Skills {
                                    search,
                                    selected,
                                    installing: true,
                                    install_name,
                                    install_url,
                                    install_field,
                                    status: Some(format!("Install failed: {e}")),
                                });
                            }
                        }
                    }
                    KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                        if install_field == 0 {
                            install_name.push(c);
                        } else {
                            install_url.push(c);
                        }
                        state.modal = Some(ActiveModal::Skills {
                            search,
                            selected,
                            installing: true,
                            install_name,
                            install_url,
                            install_field,
                            status: None,
                        });
                    }
                    _ => {
                        state.modal = Some(ActiveModal::Skills {
                            search,
                            selected,
                            installing: true,
                            install_name,
                            install_url,
                            install_field,
                            status,
                        });
                    }
                }
                return;
            }
            let q = search.trim().to_ascii_lowercase();
            let filtered: Vec<SkillInfo> = state
                .skills
                .iter()
                .filter(|s| {
                    q.is_empty()
                        || s.name.to_ascii_lowercase().contains(&q)
                        || s.description.to_ascii_lowercase().contains(&q)
                })
                .cloned()
                .collect();
            match key.code {
                KeyCode::Esc => {}
                KeyCode::Char('n') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    state.modal = Some(ActiveModal::Skills {
                        search,
                        selected,
                        installing: true,
                        install_name: String::new(),
                        install_url: String::new(),
                        install_field: 0,
                        status: None,
                    });
                }
                KeyCode::Char('d') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    if let Some(sk) = filtered.get(selected) {
                        if let Ok(mgr) = SkillManager::discover(
                            skills_dir,
                            Some(&engine.workspace().join(".codeagent").join("skills")),
                        ) {
                            let _ = mgr.remove(&sk.name);
                            state.skills = mgr.list();
                            state.modal = Some(ActiveModal::Skills {
                                search,
                                selected: 0,
                                installing: false,
                                install_name: String::new(),
                                install_url: String::new(),
                                install_field: 0,
                                status: Some(format!("Removed '{}'", sk.name)),
                            });
                            return;
                        }
                    }
                    state.modal = Some(ActiveModal::Skills {
                        search,
                        selected,
                        installing: false,
                        install_name,
                        install_url,
                        install_field,
                        status,
                    });
                }
                KeyCode::Up => {
                    selected = selected.saturating_sub(1);
                    state.modal = Some(ActiveModal::Skills {
                        search,
                        selected,
                        installing: false,
                        install_name,
                        install_url,
                        install_field,
                        status,
                    });
                }
                KeyCode::Down => {
                    if selected + 1 < filtered.len() {
                        selected += 1;
                    }
                    state.modal = Some(ActiveModal::Skills {
                        search,
                        selected,
                        installing: false,
                        install_name,
                        install_url,
                        install_field,
                        status,
                    });
                }
                KeyCode::Enter | KeyCode::Char(' ') => {
                    if let Some(sk) = filtered.get(selected) {
                        if let Ok(mgr) = SkillManager::discover(
                            skills_dir,
                            Some(&engine.workspace().join(".codeagent").join("skills")),
                        ) {
                            let next = !sk.enabled;
                            mgr.set_enabled(&sk.name, next);
                            state.skills = mgr.list();
                            state.modal = Some(ActiveModal::Skills {
                                search,
                                selected,
                                installing: false,
                                install_name,
                                install_url,
                                install_field,
                                status: Some(format!(
                                    "'{}' -> {}",
                                    sk.name,
                                    if next { "enabled" } else { "disabled" }
                                )),
                            });
                            return;
                        }
                    }
                    state.modal = Some(ActiveModal::Skills {
                        search,
                        selected,
                        installing: false,
                        install_name,
                        install_url,
                        install_field,
                        status,
                    });
                }
                KeyCode::Backspace => {
                    search.pop();
                    state.modal = Some(ActiveModal::Skills {
                        search,
                        selected: 0,
                        installing: false,
                        install_name,
                        install_url,
                        install_field,
                        status: None,
                    });
                }
                KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                    search.push(c);
                    state.modal = Some(ActiveModal::Skills {
                        search,
                        selected: 0,
                        installing: false,
                        install_name,
                        install_url,
                        install_field,
                        status: None,
                    });
                }
                _ => {
                    state.modal = Some(ActiveModal::Skills {
                        search,
                        selected,
                        installing: false,
                        install_name,
                        install_url,
                        install_field,
                        status,
                    });
                }
            }
        }
        ActiveModal::Mcp {
            mut search,
            mut selected,
            adding,
            mut add_name,
            mut add_target,
            mut add_field,
            status,
        } => {
            if adding {
                match key.code {
                    KeyCode::Esc => {
                        state.modal = Some(ActiveModal::Mcp {
                            search,
                            selected,
                            adding: false,
                            add_name: String::new(),
                            add_target: String::new(),
                            add_field: 0,
                            status: None,
                        });
                    }
                    KeyCode::Tab | KeyCode::Up | KeyCode::Down => {
                        add_field = 1 - add_field;
                        state.modal = Some(ActiveModal::Mcp {
                            search,
                            selected,
                            adding: true,
                            add_name,
                            add_target,
                            add_field,
                            status: None,
                        });
                    }
                    KeyCode::Backspace => {
                        if add_field == 0 {
                            add_name.pop();
                        } else {
                            add_target.pop();
                        }
                        state.modal = Some(ActiveModal::Mcp {
                            search,
                            selected,
                            adding: true,
                            add_name,
                            add_target,
                            add_field,
                            status: None,
                        });
                    }
                    KeyCode::Enter => {
                        let name = add_name.trim().to_string();
                        let target = add_target.trim().to_string();
                        if !name.is_empty() && !target.is_empty() {
                            if let Ok(mut cfg) = McpConfigFile::load_from(mcp_path) {
                                let transport = if target.starts_with("http://") || target.starts_with("https://") {
                                    "http"
                                } else {
                                    "stdio"
                                };
                                if let Ok(srv) = crate::remote::parse_mcp_server_config(
                                    &name,
                                    Some(serde_json::json!({ "transport": transport, "target": target })),
                                ) {
                                    cfg.servers.retain(|s| s.name != name);
                                    cfg.servers.push(srv);
                                    let _ = cfg.save_to(mcp_path);
                                    state.mcp_servers = McpManager::from_config_file(cfg).list_info();
                                    state.modal = Some(ActiveModal::Mcp {
                                        search: String::new(),
                                        selected: 0,
                                        adding: false,
                                        add_name: String::new(),
                                        add_target: String::new(),
                                        add_field: 0,
                                        status: Some(format!("Added MCP server '{name}'")),
                                    });
                                    return;
                                }
                            }
                        }
                        state.modal = Some(ActiveModal::Mcp {
                            search,
                            selected,
                            adding: true,
                            add_name,
                            add_target,
                            add_field,
                            status: Some("Enter both server name and command/URL.".into()),
                        });
                    }
                    KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                        if add_field == 0 {
                            add_name.push(c);
                        } else {
                            add_target.push(c);
                        }
                        state.modal = Some(ActiveModal::Mcp {
                            search,
                            selected,
                            adding: true,
                            add_name,
                            add_target,
                            add_field,
                            status: None,
                        });
                    }
                    _ => {
                        state.modal = Some(ActiveModal::Mcp {
                            search,
                            selected,
                            adding: true,
                            add_name,
                            add_target,
                            add_field,
                            status,
                        });
                    }
                }
                return;
            }
            let q = search.trim().to_ascii_lowercase();
            let filtered: Vec<McpServerInfo> = state
                .mcp_servers
                .iter()
                .filter(|s| {
                    q.is_empty()
                        || s.name.to_ascii_lowercase().contains(&q)
                        || s.target.to_ascii_lowercase().contains(&q)
                })
                .cloned()
                .collect();
            match key.code {
                KeyCode::Esc => {}
                KeyCode::Char('n') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    state.modal = Some(ActiveModal::Mcp {
                        search,
                        selected,
                        adding: true,
                        add_name: String::new(),
                        add_target: String::new(),
                        add_field: 0,
                        status: None,
                    });
                }
                KeyCode::Char('d') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    if let Some(srv) = filtered.get(selected) {
                        if let Ok(mut cfg) = McpConfigFile::load_from(mcp_path) {
                            cfg.servers.retain(|s| s.name != srv.name);
                            let _ = cfg.save_to(mcp_path);
                            state.mcp_servers = McpManager::from_config_file(cfg).list_info();
                            state.modal = Some(ActiveModal::Mcp {
                                search,
                                selected: 0,
                                adding: false,
                                add_name: String::new(),
                                add_target: String::new(),
                                add_field: 0,
                                status: Some(format!("Removed '{}'", srv.name)),
                            });
                            return;
                        }
                    }
                    state.modal = Some(ActiveModal::Mcp {
                        search,
                        selected,
                        adding: false,
                        add_name,
                        add_target,
                        add_field,
                        status,
                    });
                }
                KeyCode::Up => {
                    selected = selected.saturating_sub(1);
                    state.modal = Some(ActiveModal::Mcp {
                        search,
                        selected,
                        adding: false,
                        add_name,
                        add_target,
                        add_field,
                        status,
                    });
                }
                KeyCode::Down => {
                    if selected + 1 < filtered.len() {
                        selected += 1;
                    }
                    state.modal = Some(ActiveModal::Mcp {
                        search,
                        selected,
                        adding: false,
                        add_name,
                        add_target,
                        add_field,
                        status,
                    });
                }
                KeyCode::Enter | KeyCode::Char(' ') => {
                    if let Some(srv) = filtered.get(selected) {
                        if let Ok(mut cfg) = McpConfigFile::load_from(mcp_path) {
                            if let Some(s) = cfg.servers.iter_mut().find(|s| s.name == srv.name) {
                                s.enabled = !s.enabled;
                                let now = s.enabled;
                                let _ = cfg.save_to(mcp_path);
                                state.mcp_servers = McpManager::from_config_file(cfg).list_info();
                                state.modal = Some(ActiveModal::Mcp {
                                    search,
                                    selected,
                                    adding: false,
                                    add_name,
                                    add_target,
                                    add_field,
                                    status: Some(format!(
                                        "'{}' -> {}",
                                        srv.name,
                                        if now { "enabled" } else { "disabled" }
                                    )),
                                });
                                return;
                            }
                        }
                    }
                    state.modal = Some(ActiveModal::Mcp {
                        search,
                        selected,
                        adding: false,
                        add_name,
                        add_target,
                        add_field,
                        status,
                    });
                }
                KeyCode::Backspace => {
                    search.pop();
                    state.modal = Some(ActiveModal::Mcp {
                        search,
                        selected: 0,
                        adding: false,
                        add_name,
                        add_target,
                        add_field,
                        status: None,
                    });
                }
                KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                    search.push(c);
                    state.modal = Some(ActiveModal::Mcp {
                        search,
                        selected: 0,
                        adding: false,
                        add_name,
                        add_target,
                        add_field,
                        status: None,
                    });
                }
                _ => {
                    state.modal = Some(ActiveModal::Mcp {
                        search,
                        selected,
                        adding: false,
                        add_name,
                        add_target,
                        add_field,
                        status,
                    });
                }
            }
        }
        ActiveModal::Rewind {
            selected,
            restore_files,
        } => {
            let total = state.checkpoints.len();
            match key.code {
                KeyCode::Esc => {}
                KeyCode::Up => {
                    state.modal = Some(ActiveModal::Rewind {
                        selected: selected.saturating_sub(1),
                        restore_files,
                    });
                }
                KeyCode::Down => {
                    let next = if total == 0 {
                        0
                    } else {
                        (selected + 1).min(total - 1)
                    };
                    state.modal = Some(ActiveModal::Rewind {
                        selected: next,
                        restore_files,
                    });
                }
                KeyCode::Char(' ') => {
                    state.modal = Some(ActiveModal::Rewind {
                        selected,
                        restore_files: !restore_files,
                    });
                }
                KeyCode::Char('f') | KeyCode::Char('F') => {
                    if total > 0 {
                        let rev_idx = selected.min(total - 1);
                        let cp = &state.checkpoints[total - 1 - rev_idx];
                        let turn = cp.turn_index;
                        if let Err(err) = engine.fork_conversation(Some(turn)).await {
                            state.push_error(err.to_string());
                        }
                    }
                }
                KeyCode::Enter => {
                    if total > 0 {
                        let rev_idx = selected.min(total - 1);
                        let cp = &state.checkpoints[total - 1 - rev_idx];
                        let turn = cp.turn_index;
                        if let Err(err) = engine.rewind_turn(turn, restore_files).await {
                            state.push_error(err.to_string());
                        }
                    }
                }
                _ => {
                    state.modal = Some(ActiveModal::Rewind {
                        selected,
                        restore_files,
                    });
                }
            }
        }
    }
}

/// Windows reports AltGr as Ctrl+Alt. Text pasted or typed on layouts such as
/// Turkish Q (where `i` maps to AltGr+I and `@` to AltGr+Q) would otherwise look
/// like Ctrl shortcuts and be dropped, so treat AltGr characters as plain text.
fn normalize_altgr_char(mut key: event::KeyEvent) -> event::KeyEvent {
    let altgr = KeyModifiers::CONTROL | KeyModifiers::ALT;
    if matches!(key.code, KeyCode::Char(c) if !c.is_control()) && key.modifiers.contains(altgr) {
        key.modifiers.remove(altgr);
    }
    key
}

/// Read one input event. On Windows the console has no bracketed paste, so a
/// paste arrives as a burst of key presses and every newline looks like Enter
/// (each line was sent as its own message). Keys that are already queued
/// together are collected and, when they can only be a paste, returned as one
/// `Event::Paste`; anything else is replayed in order through `pending`.
fn read_input_event(pending: &mut std::collections::VecDeque<Event>) -> std::io::Result<Event> {
    let first = event::read()?;
    if !cfg!(windows) || !matches!(first, Event::Key(_)) {
        return Ok(first);
    }
    let mut batch = vec![first];
    // Typing never leaves keys waiting; a paste does. Once more input is waiting,
    // allow short gaps so a paste delivered in chunks is read whole.
    while event::poll(std::time::Duration::from_millis(if batch.len() > 1 { 15 } else { 0 }))? {
        batch.push(event::read()?);
    }
    if let Some(text) = paste_from_burst(&batch) {
        return Ok(Event::Paste(text));
    }
    let mut events = batch.into_iter();
    let first = events.next().expect("batch starts with the first event");
    pending.extend(events);
    Ok(first)
}

/// Text of a burst of plain key presses, if it can only be a paste: at least
/// three printable keys/newlines and nothing else (no Esc, arrows, shortcuts).
fn paste_from_burst(batch: &[Event]) -> Option<String> {
    let mut text = String::new();
    let mut presses = 0;
    let mut after_cr = false;
    for ev in batch {
        let Event::Key(key) = ev else { return None };
        if key.kind != KeyEventKind::Press {
            continue;
        }
        let key = normalize_altgr_char(*key);
        let plain = !key.modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT);
        let cr = matches!(key.code, KeyCode::Enter | KeyCode::Char('\r'));
        match key.code {
            // A CRLF line ending may arrive as Enter followed by LF: one newline.
            KeyCode::Char('\n') if after_cr => {}
            KeyCode::Char('\r' | '\n') | KeyCode::Enter => text.push('\n'),
            KeyCode::Char(c) if plain => text.push(c),
            KeyCode::Tab if plain => text.push('\t'),
            _ => return None,
        }
        after_cr = cr;
        presses += 1;
    }
    (presses >= 3).then_some(text)
}

const PASTE_INLINE_MAX_LINES: usize = 3;
const PASTE_INLINE_MAX_CHARS: usize = 200;

/// `[Yapıştırılan metin #N · C karakter]` marker shown in the input box.
fn paste_marker(id: usize, text: &str) -> String {
    format!("[Yapıştırılan metin #{id} · {} karakter]", text.chars().count())
}

/// Replace paste markers with the stored text, delivered to the model like an
/// attached text file so it stays clearly separated from the typed prompt.
fn expand_paste_markers(text: &str, pastes: &[String]) -> String {
    let mut out = text.to_string();
    for (index, content) in pastes.iter().enumerate().rev() {
        let marker = paste_marker(index + 1, content);
        if out.contains(&marker) {
            let lines = content.lines().count();
            let block = format!("\n<pasted_text id=\"{}\" lines=\"{lines}\">\n{content}\n</pasted_text>\n", index + 1);
            out = out.replace(&marker, &block);
        }
    }
    out.trim().to_string()
}

fn handle_modal_paste(state: &mut TuiState, raw: &str) -> bool {
    let single_line = raw.replace(['\r', '\n'], "");
    match &mut state.modal {
        Some(ActiveModal::Providers { search, selected }) => {
            search.push_str(single_line.trim());
            *selected = 0;
            true
        }
        Some(ActiveModal::ProviderConnect {
            api_key,
            base_url,
            field,
            error,
            ..
        }) => {
            if *field == 0 {
                api_key.push_str(single_line.trim());
            } else {
                base_url.push_str(single_line.trim());
            }
            *error = None;
            true
        }
        Some(ActiveModal::ModelPicker {
            search, selected, ..
        }) => {
            search.push_str(single_line.trim());
            *selected = 0;
            true
        }
        Some(ActiveModal::Skills {
            search,
            selected,
            installing,
            install_name,
            install_url,
            install_field,
            ..
        }) => {
            if *installing {
                if *install_field == 0 {
                    install_name.push_str(single_line.trim());
                } else {
                    install_url.push_str(single_line.trim());
                }
            } else {
                search.push_str(single_line.trim());
                *selected = 0;
            }
            true
        }
        Some(ActiveModal::Mcp {
            search,
            selected,
            adding,
            add_name,
            add_target,
            add_field,
            ..
        }) => {
            if *adding {
                if *add_field == 0 {
                    add_name.push_str(single_line.trim());
                } else {
                    add_target.push_str(single_line.trim());
                }
            } else {
                search.push_str(single_line.trim());
                *selected = 0;
            }
            true
        }
        Some(_) => true,
        None => false,
    }
}

/// Alt+M cycles Build -> Plan -> Focus -> Build.
fn next_mode(mode: AgentMode) -> AgentMode {
    match mode {
        AgentMode::Build => AgentMode::Plan,
        AgentMode::Plan => AgentMode::Focus,
        AgentMode::Focus => AgentMode::Build,
    }
}

/// Editable sub-agent settings: (section, label, hint).
const SETTING_FIELDS: [(&str, &str, &str); 11] = [
    ("Sub-agents", "Default model", "model id, empty = inherit"),
    ("Sub-agents", "Thinking level", "off|low|medium|high|xhigh, empty = inherit"),
    ("Sub-agents", "Context window (tokens)", "empty = inherit"),
    ("Sub-agents", "Token budget per agent", "10000-5000000"),
    ("Sub-agents", "Max run time (seconds)", "30-14400"),
    ("Sub-agents", "Parallel agents", "1-16"),
    ("Sub-agents", "Delegation depth", "1-4"),
    ("Sub-agents", "Step limit per run", "5-200"),
    ("Work rooms", "Agents per room", "1-12"),
    ("Work rooms", "Messages per agent run", "0-200"),
    ("Work rooms", "Handoffs per task chain", "0-10"),
];

fn setting_value(s: &shared::SubagentSettings, field: usize) -> String {
    let inherit = || "inherit".to_string();
    match field {
        0 => s.model.clone().unwrap_or_else(inherit),
        1 => s.effort.map(|e| format!("{e:?}").to_lowercase()).unwrap_or_else(inherit),
        2 => s.context_window.map(|w| w.to_string()).unwrap_or_else(inherit),
        3 => s.token_budget.to_string(),
        4 => s.timeout_secs.to_string(),
        5 => s.max_running.to_string(),
        6 => s.max_depth.to_string(),
        7 => s.max_rounds.to_string(),
        8 => s.room_max_agents.to_string(),
        9 => s.max_messages_per_run.to_string(),
        _ => s.max_handoffs.to_string(),
    }
}

/// Parse one field; range checks happen when the whole set is saved.
fn set_setting(s: &mut shared::SubagentSettings, field: usize, raw: &str) -> Result<(), String> {
    let raw = raw.trim();
    let num = || raw.parse::<u64>().map_err(|_| format!("`{raw}` is not a number ({})", SETTING_FIELDS[field].2));
    let small = |v: u64| u32::try_from(v).map_err(|_| "value too large".to_string());
    let empty = raw.is_empty() || raw.eq_ignore_ascii_case("inherit");
    match field {
        0 => s.model = (!empty).then(|| raw.to_string()),
        1 => s.effort = if empty { None } else { Some(parse_effort(raw).ok_or_else(|| format!("unknown level `{raw}`"))?) },
        2 => s.context_window = if empty { None } else { Some(num()?) },
        3 => s.token_budget = num()?,
        4 => s.timeout_secs = num()?,
        5 => s.max_running = small(num()?)?,
        6 => s.max_depth = u8::try_from(num()?).map_err(|_| "value too large".to_string())?,
        7 => s.max_rounds = small(num()?)?,
        8 => s.room_max_agents = small(num()?)?,
        9 => s.max_messages_per_run = small(num()?)?,
        _ => s.max_handoffs = small(num()?)?,
    }
    Ok(())
}

/// Keys for the settings window. Values are applied only after the engine
/// validated and saved them; the status line shows the real outcome.
async fn subagent_settings_key(
    key: event::KeyEvent,
    engine: &Arc<AgentEngine>,
    mut selected: usize,
    mut draft: shared::SubagentSettings,
    mut editing: Option<String>,
    mut status: Option<String>,
) -> Option<ActiveModal> {
    let rows = SETTING_FIELDS.len() + 2;
    if let Some(text) = editing.as_mut() {
        match key.code {
            KeyCode::Esc => editing = None,
            KeyCode::Backspace => {
                text.pop();
            }
            KeyCode::Char(c) => text.push(c),
            KeyCode::Enter => {
                status = Some(match set_setting(&mut draft, selected, text) {
                    Ok(()) => "Changed. Choose \"Save as defaults\" to apply.".into(),
                    Err(err) => err,
                });
                editing = None;
            }
            _ => {}
        }
        return Some(ActiveModal::SubagentSettings { selected, draft, editing, status });
    }
    match key.code {
        KeyCode::Esc => return None,
        KeyCode::Up => selected = selected.saturating_sub(1),
        KeyCode::Down => selected = (selected + 1).min(rows - 1),
        KeyCode::Enter if selected < SETTING_FIELDS.len() => {
            editing = Some(match setting_value(&draft, selected) {
                v if v == "inherit" => String::new(),
                v => v,
            });
            status = Some(format!("Editing: {}", SETTING_FIELDS[selected].2));
        }
        KeyCode::Enter => {
            let event = if selected == SETTING_FIELDS.len() {
                engine.update_subagent_settings(draft.clone()).await
            } else {
                engine.reset_subagent_settings()
            };
            if let AgentEvent::SubagentSettingsState { settings, error } = event {
                status = Some(match error {
                    Some(err) => format!("Not saved: {err}"),
                    None => "Saved and applied.".into(),
                });
                draft = settings;
            }
        }
        _ => {}
    }
    Some(ActiveModal::SubagentSettings { selected, draft, editing, status })
}

/// `/agents` · `/agents stop <id>` · `/agents resume <id> [task]` · `/agents msg <id|room:x> <text>`
async fn agents_command(state: &mut TuiState, engine: &Arc<AgentEngine>, args: &[String]) {
    let rest = |from: usize| args.get(from..).map(|a| a.join(" ")).unwrap_or_default();
    match (args.first().map(String::as_str), args.get(1)) {
        (Some("stop"), Some(id)) => {
            let n = engine.stop_subagent(id).await;
            state.push_system(format!("Stopped {n} agent(s)."));
        }
        (Some("resume"), Some(id)) => {
            let task = rest(2);
            if let Err(err) = engine.rerun_subagent(id, Some(task.as_str()).filter(|t| !t.is_empty()), None, None).await {
                state.push_error(err.to_string());
            }
        }
        (Some("msg"), Some(to)) => match engine.message_subagent(to, &rest(2)) {
            Ok(n) => state.push_system(format!("Delivered to {n} agent(s).")),
            Err(err) => state.push_error(err.to_string()),
        },
        _ => {
            if let AgentEvent::Subagents { agents, .. } = engine.subagent_snapshot() {
                if agents.is_empty() {
                    state.push_system("No sub-agents yet.");
                }
                for a in agents {
                    let indent = "  ".repeat(a.depth.saturating_sub(1) as usize);
                    let room = a.room.map(|r| format!(" room:{r}")).unwrap_or_default();
                    state.push_system(format!(
                        "{indent}{} {} [{}]{room} {} tok · {}",
                        a.id,
                        a.name,
                        crate::subagents::status_name(a.status),
                        a.tokens_used,
                        a.task.lines().next().unwrap_or_default().chars().take(70).collect::<String>()
                    ));
                }
            }
        }
    }
}

fn start_prompt(state: &mut TuiState, engine: &Arc<AgentEngine>, text: String) -> tokio::task::JoinHandle<bool> {
    state.entries.push(TranscriptEntry::User(text.clone()));
    let text = expand_paste_markers(&text, &state.pastes);
    state.busy = true;
    state.phase = TurnPhase::Connecting;
    state.turn_started_at = Some(Instant::now());
    let engine = Arc::clone(engine);
    tokio::spawn(async move { engine.run_turn("local", &text).await.is_ok() })
}

pub async fn run_tui(
    engine: Arc<AgentEngine>,
    launch: TuiLaunchConfig,
) -> Result<(), AgentError> {
    let cfg = engine.config_snapshot().await;
    let (mcp_servers, skills, mcp_path, skills_dir) = load_local_mcp_and_skills(engine.workspace());

    let mut state = TuiState::new();
    state.workspace = engine.workspace().to_string_lossy().into_owned();
    state.provider = cfg.active_provider.clone();
    state.model = cfg.active_model.clone();
    state.effort = cfg.effort;
    state.mode = cfg.permission_mode;
    state.agent_mode = cfg.agent_mode;
    state.auto_compact = cfg.auto_compact;
    state.context_window = cfg.active_context_window();
    state.providers = cfg.provider_infos();
    state.mcp_servers = mcp_servers;
    state.skills = skills;
    state.prompt_templates = engine.prompt_templates();
    if !account::required() {
        state.local_portal_url = launch.local_portal_url;
        if let Some((code, payload)) = launch.initial_pair {
            state.modal = Some(ActiveModal::QrPair { code, payload });
        }
    }

    // Hydrate persisted conversation history and checkpoints if restored from disk.
    let initial_conv = engine.conversation_list(true).await;
    if let AgentEvent::Conversations { ref transcript, ref checkpoints, .. } = initial_conv {
        if transcript.as_ref().is_some_and(|t| !t.is_empty()) || !checkpoints.is_empty() {
            state.apply_event(&initial_conv);
        }
    }

    // Fetch the catalog only when the user opens a provider.
    let mut rx = engine.subscribe();
    if account::required() {
        let count = account::notifications().len();
        if count > 0 {
            state.push_system(format!("{count} okunmamış bildirim · /notifications"));
        }
    }

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    stdout.execute(EnterAlternateScreen)?;
    stdout.execute(EnableMouseCapture)?;
    stdout.execute(EnableBracketedPaste)?;
    let _guard = TerminalGuard;
    let mut terminal = Terminal::new(CrosstermBackend::new(io::stdout()))?;

    let mut remote_status_rx = launch.remote_status_rx;
    let creds_tx = launch.creds_tx;
    let relay_url = launch.relay_url;
    let mut turn_handle: Option<tokio::task::JoinHandle<bool>> = None;
    let mut pending_events: std::collections::VecDeque<Event> = std::collections::VecDeque::new();

    loop {
        // Crossterm polls synchronously. Let the session monitor run even while idle.
        if account::required() {
            tokio::task::yield_now().await;
            if account::expired() {
                engine.cancel_active_turn().await;
                break;
            }
        }
        state.tick = state.tick.wrapping_add(1);

        if let Some(ref mut st_rx) = remote_status_rx {
            let was_online=state.remote_online;
            state.remote_online = *st_rx.borrow();
            if !was_online && state.remote_online && matches!(state.modal, Some(ActiveModal::QrPair { .. })) {
                state.modal = None;
                state.push_system("Remote control connected (ONLINE).");
            }
        }

        // Drain all queued engine events cleanly, never stalling on Lagged bursts.
        loop {
            match rx.try_recv() {
                Ok(ev) => state.apply_event(&ev),
                Err(tokio::sync::broadcast::error::TryRecvError::Lagged(_)) => continue,
                Err(_) => break,
            }
        }

        if turn_handle.as_ref().is_some_and(|h| h.is_finished()) {
            let ok = turn_handle.take().unwrap().await.unwrap_or(false);
            state.busy = false;
            state.active_turn = None;
            state.phase = TurnPhase::Idle;
            if !ok && !state.queued.is_empty() {
                let mut pending = state.queued.drain(..).collect::<Vec<_>>();
                if !state.input.is_empty() {
                    pending.push(state.input.clone());
                }
                state.set_input(pending.join("\n\n"));
                state.push_system("Queue paused. Pending messages restored to the editor.");
            } else if ok {
                if let Some(next) = state.queued.pop_front() {
                    turn_handle = Some(start_prompt(&mut state, &engine, next));
                }
            }
        }

        draw_ui(&mut terminal, &mut state)?;

        let next_event = if let Some(ev) = pending_events.pop_front() {
            Some(ev)
        } else if event::poll(std::time::Duration::from_millis(40))? {
            Some(read_input_event(&mut pending_events)?)
        } else {
            None
        };
        if let Some(next_event) = next_event {
            match next_event {
                Event::Paste(data) => {
                    if !handle_modal_paste(&mut state, &data) {
                        if let Some(path) = TuiState::pasted_image_path(&data) {
                            state.attach_image(&path);
                        } else if data.trim().is_empty() {
                            // Panoda yalnızca görsel varsa terminal boş metin yapıştırır.
                            if let Some(path) = crate::clipboard::paste_image() {
                                state.attach_image(&path);
                            }
                        } else {
                            state.paste_text(&data);
                        }
                    }
                }
                Event::Mouse(m) => match m.kind {
                    MouseEventKind::ScrollUp => {
                        state.selection = None;
                        state.auto_scroll = false;
                        state.scroll_offset = state.scroll_offset.saturating_sub(3);
                    }
                    MouseEventKind::ScrollDown => {
                        state.selection = None;
                        state.scroll_offset = state.scroll_offset.saturating_add(3);
                    }
                    // Select with the left button; releasing copies (like OpenCode).
                    MouseEventKind::Down(MouseButton::Left) => {
                        let at = Position::new(m.column, m.row);
                        state.selection = Some((at, at));
                    }
                    MouseEventKind::Drag(MouseButton::Left) => {
                        if let Some((_, end)) = state.selection.as_mut() {
                            *end = Position::new(m.column, m.row);
                        }
                    }
                    MouseEventKind::Up(MouseButton::Left) => {
                        if let Some((a, b)) = state.selection {
                            let text = selected_text(&state.screen_rows, a, b);
                            if a == b || text.trim().is_empty() {
                                state.selection = None;
                                let row = state.screen_rows.get(a.y as usize).map(String::as_str).unwrap_or("");
                                if a == b && row.contains(THINKING_LABEL) && (row.contains('▸') || row.contains('▾')) {
                                    state.show_thinking = !state.show_thinking;
                                }
                            } else if crate::clipboard::copy(&text) {
                                state.toast = Some((format!("Kopyalandı · {} karakter", text.chars().count()), Instant::now()));
                            } else {
                                state.toast = Some(("Panoya kopyalanamadı".into(), Instant::now()));
                            }
                        }
                    }
                    _ => {}
                },
                Event::Key(key) => {
                    if key.kind != KeyEventKind::Press {
                        continue;
                    }
                    let key = normalize_altgr_char(key);

                    // With text selected, Ctrl+C copies (terminal habit) instead of quitting.
                    if let Some((a, b)) = state.selection.take() {
                        if key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL) {
                            let text = selected_text(&state.screen_rows, a, b);
                            if crate::clipboard::copy(&text) {
                                state.toast = Some((format!("Kopyalandı · {} karakter", text.chars().count()), Instant::now()));
                            }
                            continue;
                        }
                    }

                    if key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL)
                    {
                        break;
                    }

                    if state.modal.is_some() {
                        handle_modal_key(key, &mut state, &engine, &mcp_path, &skills_dir).await;
                        continue;
                    }

                    // Ctrl+G: mesajı harici editörde yaz ($VISUAL / $EDITOR, Windows'ta Notepad).
                    if key.code == KeyCode::Char('g') && key.modifiers.contains(KeyModifiers::CONTROL) {
                        let draft = state.input.clone();
                        let mut out = io::stdout();
                        let _ = disable_raw_mode();
                        let _ = out.execute(DisableMouseCapture);
                        let _ = out.execute(LeaveAlternateScreen);
                        let edited = edit_in_external_editor(&draft);
                        let _ = enable_raw_mode();
                        let _ = out.execute(EnterAlternateScreen);
                        let _ = out.execute(EnableMouseCapture);
                        let _ = terminal.clear();
                        match edited {
                            Ok(text) => state.set_input(text.trim_end().to_string()),
                            Err(e) => state.push_error(e),
                        }
                        continue;
                    }

                    // Ctrl+V / Alt+V: panodaki görseli ekle (terminal metin yapıştırmadıysa).
                    if key.code == KeyCode::Char('v')
                        && (key.modifiers.contains(KeyModifiers::CONTROL) || key.modifiers.contains(KeyModifiers::ALT))
                    {
                        match crate::clipboard::paste_image() {
                            Some(path) => state.attach_image(&path),
                            None => state.toast = Some(("Panoda görsel yok".into(), Instant::now())),
                        }
                        continue;
                    }

                    // Ctrl+P -> Centered Connect Provider (AI Companies) modal
                    if key.code == KeyCode::Char('p') && key.modifiers.contains(KeyModifiers::CONTROL)
                    {
                        refresh_providers_into_state(&mut state, &engine).await;
                        state.modal = Some(ActiveModal::Providers {
                            search: String::new(),
                            selected: 0,
                        });
                        continue;
                    }

                    // Ctrl+M -> Live Model Picker for active provider (Tab switches company)
                    if key.code == KeyCode::Char('m') && key.modifiers.contains(KeyModifiers::CONTROL)
                    {
                        refresh_providers_into_state(&mut state, &engine).await;
                        let active_p = state.provider.clone();
                        let is_conf = state
                            .providers
                            .iter()
                            .find(|p| p.name == active_p)
                            .map(|p| p.configured)
                            .unwrap_or(false);
                        if is_conf {
                            open_live_model_picker(&mut state, &engine, &active_p);
                        } else {
                            state.modal = Some(ActiveModal::Providers {
                                search: String::new(),
                                selected: 0,
                            });
                        }
                        continue;
                    }

                    if key.code == KeyCode::Char('m') && key.modifiers.contains(KeyModifiers::ALT) {
                        let next = next_mode(state.agent_mode);
                        engine.set_agent_mode(next).await;
                        state.agent_mode = next;
                        state.toast = Some((format!("Mod: {next:?}"), Instant::now()));
                        continue;
                    }

                    if key.code == KeyCode::Char('l') && key.modifiers.contains(KeyModifiers::CONTROL)
                    {
                        state.show_plan_expanded = !state.show_plan_expanded;
                        continue;
                    }

                    if key.code == KeyCode::Char('u') && key.modifiers.contains(KeyModifiers::CONTROL) {
                        if let Some(text) = state.queued.pop_back() {
                            let draft = if state.input.is_empty() { text } else { format!("{text}\n{}", state.input) };
                            state.set_input(draft);
                        }
                        continue;
                    }
                    if key.code == KeyCode::Char('o') && key.modifiers.contains(KeyModifiers::CONTROL) {
                        state.expand_tools = !state.expand_tools;
                        continue;
                    }
                    if key.code == KeyCode::Char('t') && key.modifiers.contains(KeyModifiers::CONTROL)
                    {
                        state.show_thinking = !state.show_thinking;
                        continue;
                    }

                    if key.code == KeyCode::Char('j') && key.modifiers.contains(KeyModifiers::CONTROL)
                    {
                        state.insert_char('\n');
                        continue;
                    }

                    if key.code == KeyCode::BackTab {
                        let next = next_effort(state.effort);
                        if engine.update_settings(None, None, Some(next), None).await.is_ok() {
                            state.effort = next;
                            state.toast = Some((format!("Düşünme düzeyi: {}", format!("{next:?}").to_lowercase()), Instant::now()));
                        }
                        continue;
                    }

                    // A newly arrived approval must not consume letters typed into a draft.
                    if let Some(pending) = state.pending_approval.clone().filter(|_| state.input.is_empty()) {
                        let choice = match key.code {
                            KeyCode::Up => {
                                state.approval_choice = state.approval_choice.saturating_sub(1);
                                continue;
                            }
                            KeyCode::Down => {
                                state.approval_choice = (state.approval_choice + 1).min(2);
                                continue;
                            }
                            KeyCode::Enter => Some(state.approval_choice),
                            KeyCode::Char('1') => Some(0),
                            KeyCode::Char('2') => Some(1),
                            KeyCode::Char('3') | KeyCode::Esc => Some(2),
                            _ => None,
                        };
                        if let Some(choice) = choice {
                            let decision = [ApprovalDecision::ApproveOnce, ApprovalDecision::ApproveForSession, ApprovalDecision::Deny][choice.min(2)];
                            engine.permissions().resolve(&pending.request_id, decision, "tui");
                            state.approval_choice = 0;
                            continue;
                        }
                        match key.code {
                            KeyCode::Char('y') | KeyCode::Char('Y') => {
                                engine.permissions().resolve(
                                    &pending.request_id,
                                    ApprovalDecision::ApproveOnce,
                                    "tui",
                                );
                                continue;
                            }
                            KeyCode::Char('a') | KeyCode::Char('A') => {
                                engine.permissions().resolve(
                                    &pending.request_id,
                                    ApprovalDecision::ApproveForSession,
                                    "tui",
                                );
                                continue;
                            }
                            KeyCode::Char('n') | KeyCode::Char('N') => {
                                engine.permissions().resolve(
                                    &pending.request_id,
                                    ApprovalDecision::Deny,
                                    "tui",
                                );
                                continue;
                            }
                            _ => {}
                        }
                    }

                    let palette = state.filtered_palette();
                    let palette_open = !palette.is_empty();
                    let mentions = if palette_open {
                        Vec::new()
                    } else {
                        state.filtered_file_mentions()
                    };
                    let mentions_open = !mentions.is_empty();

                    match key.code {
                        KeyCode::Esc => {
                            if palette_open {
                                state.set_input(String::new());
                                continue;
                            }
                            if mentions_open {
                                if let Some((at_idx, _, _)) = state.active_file_mention() {
                                    state.mention_dismissed_at = Some(at_idx);
                                }
                                continue;
                            }
                            if state.busy {
                                let _ = engine.cancel_active_turn().await;
                            }
                        }
                        KeyCode::Up => {
                            if palette_open {
                                state.palette_idx = state.palette_idx.saturating_sub(1);
                            } else if mentions_open {
                                state.mention_idx = state.mention_idx.saturating_sub(1);
                            } else if !state.input.contains('\n') && !state.history.is_empty() {
                                let idx = match state.history_idx {
                                    None => state.history.len() - 1,
                                    Some(i) => i.saturating_sub(1),
                                };
                                state.history_idx = Some(idx);
                                let prev = state.history[idx].clone();
                                state.set_input(prev);
                            }
                        }
                        KeyCode::Down => {
                            if palette_open {
                                if state.palette_idx + 1 < palette.len() {
                                    state.palette_idx += 1;
                                }
                            } else if mentions_open {
                                if state.mention_idx + 1 < mentions.len() {
                                    state.mention_idx += 1;
                                }
                            } else if let Some(idx) = state.history_idx {
                                if idx + 1 < state.history.len() {
                                    state.history_idx = Some(idx + 1);
                                    let next = state.history[idx + 1].clone();
                                    state.set_input(next);
                                } else {
                                    state.history_idx = None;
                                    state.set_input(String::new());
                                }
                            }
                        }
                        KeyCode::Tab => {
                            if palette_open {
                                let sel = state.palette_idx.min(palette.len() - 1);
                                state.set_input(palette[sel].command.clone());
                            } else if mentions_open {
                                let sel = state.mention_idx.min(mentions.len() - 1);
                                state.apply_file_mention(&mentions[sel]);
                            }
                        }
                        KeyCode::PageUp => {
                            state.auto_scroll = false;
                            state.scroll_offset = state.scroll_offset.saturating_sub(8);
                        }
                        KeyCode::PageDown => {
                            state.scroll_offset = state.scroll_offset.saturating_add(8);
                        }
                        KeyCode::Left => state.move_left(),
                        KeyCode::Right => state.move_right(),
                        KeyCode::Home => state.cursor = 0,
                        KeyCode::End => state.cursor = state.input.len(),
                        KeyCode::Backspace => state.backspace(),
                        KeyCode::Delete => state.delete_char(),
                        KeyCode::Char('s') if key.modifiers.contains(KeyModifiers::ALT) => {
                            let text = state.input.trim().to_owned();
                            if !text.is_empty() {
                                state.set_input(String::new());
                                steer_turn(&mut state, &engine, text).await;
                            }
                        }
                        KeyCode::Char('x') if key.modifiers.contains(KeyModifiers::ALT) => {
                            if !state.input.trim().is_empty() {
                                let draft = std::mem::take(&mut state.input);
                                state.cursor = 0;
                                state.prompt_stash.push(draft);
                                state.push_system(format!(
                                    "stashed draft ({} in stash — Alt+X to restore)",
                                    state.prompt_stash.len()
                                ));
                            } else if let Some(draft) = state.prompt_stash.pop() {
                                state.set_input(draft);
                                state.push_system(format!(
                                    "restored stashed draft ({} left)",
                                    state.prompt_stash.len()
                                ));
                            }
                        }
                        KeyCode::Enter => {
                            if key.modifiers.contains(KeyModifiers::SHIFT)
                                || key.modifiers.contains(KeyModifiers::ALT)
                            {
                                state.insert_char('\n');
                                continue;
                            }
                            if mentions_open {
                                let sel = state.mention_idx.min(mentions.len() - 1);
                                state.apply_file_mention(&mentions[sel]);
                                continue;
                            }

                            let mut submitted = std::mem::take(&mut state.input);
                            state.cursor = 0;
                            state.history_idx = None;
                            if palette_open && parse_slash_command(submitted.trim()).is_none() {
                                let sel = state.palette_idx.min(palette.len() - 1);
                                submitted = palette[sel].command.clone();
                            }
                            state.palette_idx = 0;

                            let trimmed = submitted.trim().to_string();
                            if trimmed.is_empty() {
                                continue;
                            }
                            if trimmed.split_whitespace().next() != Some("/login") {
                                state.history.push(trimmed.clone());
                            }
                            state.auto_scroll = true;

                            // Inline `!cmd` (inject into context) and `!!cmd` (local only, Pi-inspired).
                            if let Some(cmd_str) = trimmed.strip_prefix("!!") {
                                if let Err(err) = engine.run_inline_bash(cmd_str, false).await {
                                    state.push_error(err.to_string());
                                }
                                continue;
                            } else if let Some(cmd_str) = trimmed.strip_prefix('!') {
                                if let Err(err) = engine.run_inline_bash(cmd_str, true).await {
                                    state.push_error(err.to_string());
                                }
                                continue;
                            }

                            if let Some(cmd) = parse_slash_command(&trimmed) {
                                let should_quit = execute_tui_slash(
                                    cmd,
                                    &mut state,
                                    &engine,
                                    &mcp_path,
                                    &skills_dir,
                                    &relay_url,
                                    creds_tx.as_ref(),
                                )
                                .await;
                                if should_quit {
                                    break;
                                }
                                continue;
                            }

                            let prompt_to_send = if trimmed.starts_with('/') {
                                if let Some((tpl_name, expanded)) = engine.expand_prompt_template(&trimmed) {
                                    state.push_system(format!("template /{tpl_name}"));
                                    expanded
                                } else {
                                    trimmed
                                }
                            } else {
                                trimmed
                            };

                            if state.busy || turn_handle.is_some() {
                                if turn_handle.is_some() {
                                    state.queued.push_back(prompt_to_send);
                                } else {
                                    state.set_input(prompt_to_send);
                                    state.push_system("Remote turn running. Draft kept.");
                                }
                                continue;
                            }
                            turn_handle = Some(start_prompt(&mut state, &engine, prompt_to_send));
                        }
                        KeyCode::Char(c) => {
                            state.insert_char(c);
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
    }

    if let Some(handle) = turn_handle {
        handle.abort();
    }
    check_session()
}

fn check_session() -> Result<(), AgentError> {
    if account::expired() {
        return Err(AgentError::Config("Google oturumu sona erdi. Yeniden giriş yapın.".into()));
    }
    Ok(())
}

fn notification_text(id: &str, title: &str, body: &str) -> String {
    let mut text = format!("Aumory · {title} — {body}  (/read {id})");
    text.retain(|c| !c.is_control());
    text
}

fn unread_notifications() -> Vec<String> {
    let mut lines = Vec::new();
    for event in account::notifications() {
        if let AgentEvent::Notification { id, title, body } = event {
            lines.push(notification_text(&id, &title, &body));
        }
    }
    if lines.is_empty() {
        lines.push("Okunmamış bildirim yok.".into());
    }
    lines
}

async fn steer_turn(state: &mut TuiState, engine: &AgentEngine, text: String) {
    let Some(id) = state.active_turn.as_deref() else {
        state.set_input(text);
        state.push_system("Steering requires an active turn. Draft kept.");
        return;
    };
    if text.is_empty() {
        state.set_input("/steer ".into());
        return;
    }
    let text = expand_paste_markers(&text, &state.pastes);
    state.local_steers.push(text.clone());
    if let Err(err) = engine.steer(id, text).await {
        state.push_error(err.to_string());
    }
}

async fn execute_tui_slash(
    cmd: SlashCommand,
    state: &mut TuiState,
    engine: &Arc<AgentEngine>,
    mcp_path: &std::path::Path,
    skills_dir: &std::path::Path,
    relay_url: &str,
    creds_tx: Option<&watch::Sender<Option<DeviceCredentials>>>,
) -> bool {
    match cmd {
        SlashCommand::Notifications => {
            for line in unread_notifications() {
                state.push_system(line);
            }
        }

        SlashCommand::ReadNotification(id) => match account::mark_read(&id).await {
            Ok(()) => state.push_system("Bildirim okundu olarak işaretlendi."),
            Err(err) => state.push_error(err),
        },
        SlashCommand::Usage(message) => state.push_error(message),
        SlashCommand::Fork(turns) => {
            if let Err(err) = engine.fork_conversation(turns).await {
                state.push_error(err.to_string());
            }
        }
        SlashCommand::Rewind(turn, restore_files) => {
            if let Some(n) = turn {
                if let Err(err) = engine.rewind_turn(n, restore_files).await {
                    state.push_error(err.to_string());
                }
            } else {
                state.checkpoints = engine.checkpoint_infos().await;
                if state.checkpoints.is_empty() {
                    state.push_system("No turn checkpoints recorded in this chat yet.");
                } else {
                    state.modal = Some(ActiveModal::Rewind {
                        selected: 0,
                        restore_files,
                    });
                }
            }
        }
        SlashCommand::Steer(text) => steer_turn(state, engine, text).await,
        SlashCommand::Context => {
            let _ = engine.inspect_context().await;
        }
        SlashCommand::Diff => match crate::git::working_diff(engine.workspace()) {
            Ok(diff) if diff.trim().is_empty() => state.push_system("No changes."),
            Ok(diff) => {
                let files = crate::git::diff_summary(&diff);
                state.push_system(format!("• Changes in {} file(s)\n  └ {}", files.len(), files.join("\n    ")));
                let lines: Vec<&str> = diff.lines().collect();
                let shown = lines.iter().take(400).copied().collect::<Vec<_>>().join("\n");
                let more = if lines.len() > 400 { format!("\n… {} more lines (git diff to see all)", lines.len() - 400) } else { String::new() };
                state.push_system(format!("{shown}{more}"));
            }
            Err(e) => state.push_error(e),
        },
        SlashCommand::Status => state.push_system(status_report(engine).await),
        SlashCommand::Ps => {
            let procs = crate::tools::process::list_sessions();
            if procs.is_empty() {
                state.push_system("No background processes.");
            }
            for (id, cmd, running, secs) in procs {
                state.push_system(format!("#{id} {} {secs}s  {cmd}", if running { "running" } else { "exited" }));
            }
        }
        SlashCommand::Stop => {
            let n = crate::tools::process::stop_all().await;
            state.push_system(format!("Stopped {n} background process(es)."));
        }
        SlashCommand::Trust(on) => match crate::trust::set(engine.workspace(), on) {
            Ok(()) => state.push_system(if on {
                "Project trusted: its hooks, custom tools and MCP servers are enabled (restart to load custom tools)."
            } else {
                "Project untrusted: its hooks, custom tools and MCP servers are disabled."
            }),
            Err(e) => state.push_error(e),
        },
        SlashCommand::Hooks => state.push_system(crate::hooks::Hooks::load(engine.workspace()).describe()),
        SlashCommand::Doctor => state.push_system(crate::update::doctor(engine.workspace()).await),
        SlashCommand::Copy(code_only) => {
            let last = state.entries.iter().rev().find_map(|e| match e {
                TranscriptEntry::Assistant(text) if !text.trim().is_empty() => Some(text.clone()),
                _ => None,
            });
            let text = match (last, code_only) {
                (Some(t), true) => last_code_block(&t),
                (t, _) => t,
            };
            match text {
                Some(t) if crate::clipboard::copy(&t) => state.toast = Some((format!("Kopyalandı · {} karakter", t.chars().count()), Instant::now())),
                Some(_) => state.push_error("Could not access the clipboard."),
                None => state.push_system("Nothing to copy yet."),
            }
        }
        SlashCommand::Worktree(name) => match crate::git::add_worktree(engine.workspace(), &name) {
            Ok(path) => state.push_system(format!(
                "Created worktree {} on branch aumory/{name}. Open it with: aumory run --workspace \"{}\"",
                path.display(),
                path.display()
            )),
            Err(e) => state.push_error(e),
        },
        SlashCommand::Agents(args) => agents_command(state, engine, &args).await,
        SlashCommand::FocusClear => {
            engine.clear_focus().await;
            state.push_system("focus contract cleared");
        }
        SlashCommand::Memory(forget) => {
            if let Some(id) = forget {
                match engine.forget_memory(id) {
                    Ok(msg) => state.push_system(msg),
                    Err(err) => state.push_error(err),
                }
            }
            let items = engine.memories();
            if items.is_empty() {
                state.push_system("Memory is empty. Tell the agent what to remember.");
            }
            for m in items {
                state.push_system(format!("#{} ({:?}) {}", m.id, m.kind, m.text));
            }
        }
        SlashCommand::SubagentSettings => {
            if let AgentEvent::SubagentSettingsState { settings, .. } = engine.subagent_settings() {
                state.modal = Some(ActiveModal::SubagentSettings { selected: 0, draft: settings, editing: None, status: None });
            }
        }
        SlashCommand::Export(path) => {
            let target = path.as_deref().unwrap_or("codeagent-export.md");
            if let Err(err) = engine.export_session(Some(target)).await {
                state.push_error(err.to_string());
            }
        }
        SlashCommand::NewChat | SlashCommand::Chat(Some(_)) => {
            let id = match cmd {
                SlashCommand::Chat(Some(n)) => Some(n.wrapping_sub(1)),
                _ => None,
            };
            if let Err(err) = engine.switch_conversation(id).await { state.push_error(err.to_string()); }
        }
        SlashCommand::Chat(None) => {
            if let AgentEvent::Conversations { active, titles, .. } = engine.conversation_list(false).await {
                for (id, title) in titles.iter().enumerate() {
                    state.push_system(format!("{} /chat {}   {}", if id == active { ">" } else { " " }, id+1, title));
                }
                state.push_system("/new starts another chat");
            }
        }
        SlashCommand::Quit => return true,
        SlashCommand::Help => {
            state.push_system(
                "Commands: Ctrl+G (editor), Ctrl+V (image), !cmd / !!cmd (inline shell), /review, /diff, /status, /ps, /stop, /copy, /trust, /hooks, /worktree, /doctor, /context, /export [file], /new, /chat, /fork [N], /rewind [N] [--keep-files], /steer <text> (Alt+S), Alt+X (stash), @file, /connect (Ctrl+P), /model (Ctrl+M), /effort (Shift+Tab), /mode, /plan (Alt+M), /compact [auto|manual], /models, /mcp, /skills, /pair, /clear, /quit",
            );
            state.push_system(if account::required() { "/notifications · /read ID" } else { "/login" });
        }
        SlashCommand::Connect => {
            refresh_providers_into_state(state, engine).await;
            state.modal = Some(ActiveModal::Providers {
                search: String::new(),
                selected: 0,
            });
        }
        SlashCommand::Clear => {
            if state.busy { state.push_system("Stop the active turn before clearing."); return false; }
            state.entries.clear();
            state.thinking_buf.clear();
            state.content_buf.clear();
            state.plan.clear();
            state.estimated_context_tokens = 0;
            engine.clear_messages().await;
        }
        SlashCommand::PlanToggle(target) => {
            let next = target.unwrap_or(match state.agent_mode {
                AgentMode::Plan => AgentMode::Build,
                _ => AgentMode::Plan,
            });
            engine.set_agent_mode(next).await;
            state.agent_mode = next;
            state.push_system(match next {
                AgentMode::Plan => "mode -> plan (read-only analysis & step checklist)",
                AgentMode::Build => "mode -> build (full file & shell tools enabled)",
                AgentMode::Focus => "mode -> focus (task contract, completion criteria, guards)",
            });
        }
        SlashCommand::AutoCompact(enabled) => {
            engine.set_auto_compact(enabled).await;
            state.auto_compact = enabled;
            state.push_system(format!(
                "context compaction -> {}",
                if enabled { "auto (80% threshold)" } else { "manual (/compact)" }
            ));
        }
        SlashCommand::Compact(focus) => {
            if state.busy {
                state.push_system("Wait for active turn to finish before compacting.");
            } else if let Err(e) = engine.compact_session(focus.as_deref(), false).await {
                state.push_error(format!("compact failed: {e}"));
            }
        }
        SlashCommand::Model(Some(id)) => {
            match engine.update_settings(None, Some(id), None, None).await {
                Ok(()) => {
                    refresh_providers_into_state(state, engine).await;
                    state.push_system(format!("active model -> {} ({})", state.model, state.provider));
                }
                Err(e) => state.push_error(e.to_string()),
            }
        }
        SlashCommand::Model(None) => {
            refresh_providers_into_state(state, engine).await;
            let active_p = state.provider.clone();
            let is_conf = state
                .providers
                .iter()
                .find(|p| p.name == active_p)
                .map(|p| p.configured)
                .unwrap_or(false);
            if is_conf {
                open_live_model_picker(state, engine, &active_p);
            } else {
                state.modal = Some(ActiveModal::Providers {
                    search: String::new(),
                    selected: 0,
                });
            }
        }
        SlashCommand::Models => match models_mgr::list_files(&state.model) {
            Ok((dir, files)) => {
                state.push_system(format!("models dir: {} ({} files)", dir.display(), files.len()));
                for f in files {
                    let gb = f.size_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                    state.push_system(format!(
                        "  {} ({:.2} GB){}",
                        f.name,
                        gb,
                        if f.active { " [active]" } else { "" }
                    ));
                }
            }
            Err(e) => state.push_error(e.to_string()),
        },
        SlashCommand::Effort(Some(level)) => {
            match engine.update_settings(None, None, Some(level), None).await {
                Ok(()) => {
                    state.effort = level;
                    state.toast = Some((format!("Düşünme düzeyi: {}", format!("{level:?}").to_lowercase()), Instant::now()));
                }
                Err(e) => state.push_error(e.to_string()),
            }
        }
        SlashCommand::Effort(None) => {
            state.modal = Some(ActiveModal::EffortPicker {
                provider: state.provider.clone(),
                model: state.model.clone(),
                selected: effort_index(state.effort),
            });
        }
        SlashCommand::Mode(Some(mode)) => {
            match engine.update_settings(None, None, None, Some(mode)).await {
                Ok(()) => {
                    state.mode = mode;
                    state.push_system(format!("permission mode -> {:?}", mode).to_lowercase());
                }
                Err(e) => state.push_error(e.to_string()),
            }
        }
        SlashCommand::Mode(None) => {
            state.modal = Some(ActiveModal::ModePicker {
                selected: mode_index(state.mode),
            });
        }
        SlashCommand::McpList => {
            state.mcp_servers = engine.refresh_mcp(false).await;
            state.modal = Some(ActiveModal::Mcp {
                search: String::new(),
                selected: 0,
                adding: false,
                add_name: String::new(),
                add_target: String::new(),
                add_field: 0,
                status: None,
            });
        }
        SlashCommand::McpToggle(name) => match McpConfigFile::load_from(mcp_path) {
            Ok(mut cfg) => {
                if let Some(srv) = cfg.servers.iter_mut().find(|s| s.name == name) {
                    srv.enabled = !srv.enabled;
                    let now = srv.enabled;
                    let _ = cfg.save_to(mcp_path);
                    state.mcp_servers = McpManager::from_config_file(cfg).list_info();
                    state.push_system(format!(
                        "mcp '{name}' -> {}",
                        if now { "enabled" } else { "disabled" }
                    ));
                } else {
                    state.push_error(format!("mcp '{name}' not found"));
                }
            }
            Err(e) => state.push_error(e.to_string()),
        },
        SlashCommand::SkillsList => {
            let (_, skills, _, _) = load_local_mcp_and_skills(engine.workspace());
            state.skills = skills;
            state.modal = Some(ActiveModal::Skills {
                search: String::new(),
                selected: 0,
                installing: false,
                install_name: String::new(),
                install_url: String::new(),
                install_field: 0,
                status: None,
            });
        }
        SlashCommand::SkillToggle(name) => {
            if let Ok(mgr) = SkillManager::discover(
                skills_dir,
                Some(&engine.workspace().join(".codeagent").join("skills")),
            ) {
                let current = mgr.list().into_iter().find(|s| s.name == name);
                if let Some(info) = current {
                    let next = !info.enabled;
                    mgr.set_enabled(&name, next);
                    state.skills = mgr.list();
                    state.push_system(format!(
                        "skill '{name}' -> {}",
                        if next { "enabled" } else { "disabled" }
                    ));
                } else {
                    state.push_error(format!("skill '{name}' not found"));
                }
            }
        }
        SlashCommand::DeviceLink | SlashCommand::Pair => {
            if state.remote_online || account::required() {
                match crate::remote::invite(engine.workspace()).await {
                    Ok(init)=>{
                        state.push_system(format!("Tam erişim daveti · {} sn · Yalnızca güvendiğiniz kişiye verin. {}",init.expires_in,init.qr_payload));
                        state.modal=Some(ActiveModal::QrPair{code:init.short_code,payload:init.qr_payload});
                    }
                    Err(e)=>state.push_error(format!("Davet oluşturulamadı: {e}")),
                }
                return false;
            }
            let srv = relay_url.to_string();
            let ws = engine.workspace().to_path_buf();
            let tx_opt = creds_tx.cloned();
            let (init_tx, init_rx) = tokio::sync::oneshot::channel();
            let eng = Arc::clone(engine);
            tokio::spawn(async move {
                let mut init_tx = Some(init_tx);
                match pair_init_and_poll(&srv, &ws, |init| {
                    let payload = crate::remote::pair_web_url(&srv, init);
                    if let Some(tx) = init_tx.take() {
                        let _ = tx.send((init.short_code.clone(), payload));
                    }
                })
                .await
                {
                    Ok(creds) => {
                        if let Some(tx) = tx_opt {
                            let _ = tx.send(Some(creds));
                        }
                    }
                    Err(e) => {
                        eng.emit_error(format!("pair error: {e}"));
                    }
                }
            });
            match tokio::time::timeout(std::time::Duration::from_secs(5), init_rx).await {
                Ok(Ok((code, payload))) => {
                    state.modal = Some(ActiveModal::QrPair {
                        code: code.clone(),
                        payload: payload.clone(),
                    });
                    state.push_system(format!(
                        "Giris & QR acildi (kod {code}). Tarayicida acin veya telefonla okutun: {payload}"
                    ));
                }
                _ => {
                    if let Some(ref portal) = state.local_portal_url {
                        state.push_error(format!(
                            "Relay unreachable at {relay_url}. Start server.exe or open {portal}"
                        ));
                    } else {
                        state.push_error(format!(
                            "Relay unreachable at {relay_url}. Start server.exe first."
                        ));
                    }
                }
            }
        }
    }
    false
}

// A blocked stdin read must not keep a revoked session alive at runtime shutdown.
async fn read_repl_line(line: &mut String) -> Result<usize, AgentError> {
    if !account::required() {
        return Ok(io::stdin().read_line(line)?);
    }
    let (tx, rx) = tokio::sync::oneshot::channel();
    std::thread::spawn(move || {
        let mut text = String::new();
        let _ = tx.send(io::stdin().read_line(&mut text).map(|_| text));
    });
    *line = rx.await.map_err(|_| AgentError::Cancelled)??;
    check_session()?;
    Ok(line.len())
}

pub async fn run_plain_repl(engine: Arc<AgentEngine>) -> Result<(), AgentError> {
    let mut rx = engine.subscribe();
    let mut input_line = String::new();

    loop {
        print!("> ");
        io::stdout().flush()?;
        input_line.clear();
        if read_repl_line(&mut input_line).await? == 0 {
            break;
        }

        let text = input_line.trim().to_string();
        if text.is_empty() {
            continue;
        }

        if let Some(cmd) = parse_slash_command(&text) {
            match cmd {
                SlashCommand::Quit => break,
                SlashCommand::Help => {
                    println!("Commands: /fork [N], /model <id>, /effort <level>, /mode <mode>, /plan, /build, /compact, /clear, /help, /quit");
                    if account::required() {
                        println!("/pair · /notifications · /read ID");
                    }
                }
                SlashCommand::Notifications => println!("{}", unread_notifications().join("\n")),
                SlashCommand::DeviceLink => match crate::remote::invite(engine.workspace()).await {
                    Ok(i)=>println!("Tam erişim daveti · {} sn · {}\n{}\n{}",i.expires_in,i.short_code,i.qr_payload,render_qr_ascii(&i.qr_payload).unwrap_or_default()),
                    Err(e)=>eprintln!("{e}"),
                },
                SlashCommand::ReadNotification(id) => match account::mark_read(&id).await {
                    Ok(()) => println!("Bildirim okundu olarak işaretlendi."),
                    Err(err) => eprintln!("{err}"),
                },
                SlashCommand::Usage(message) => eprintln!("{message}"),
                SlashCommand::Fork(turns) => match engine.fork_conversation(turns).await {
                    Ok(()) => println!("Branched chat."),
                    Err(err) => eprintln!("Error: {err}"),
                },
                SlashCommand::Clear => {
                    engine.clear_messages().await;
                    println!("Transcript cleared.");
                }
                SlashCommand::PlanToggle(target) => {
                    let cur = engine.config_snapshot().await.agent_mode;
                    let next = target.unwrap_or(match cur {
                        AgentMode::Plan => AgentMode::Build,
                        _ => AgentMode::Plan,
                    });
                    engine.set_agent_mode(next).await;
                    println!("Agent mode set to {next:?}");
                }
                SlashCommand::Compact(focus) => {
                    match engine.compact_session(focus.as_deref(), false).await {
                        Ok(AgentEvent::ContextCompacted {
                            before_messages,
                            after_messages,
                            ..
                        }) => println!("Compacted {before_messages} -> {after_messages} messages."),
                        Ok(_) => {}
                        Err(e) => eprintln!("Error: {e}"),
                    }
                }
                SlashCommand::AutoCompact(on) => {
                    engine.set_auto_compact(on).await;
                    println!("Auto-compact: {on}");
                }
                SlashCommand::Model(Some(id)) => {
                    match engine.update_settings(None, Some(id.clone()), None, None).await {
                        Ok(()) => println!("Model set to {id}"),
                        Err(e) => eprintln!("Error: {e}"),
                    }
                }
                SlashCommand::Effort(Some(level)) => {
                    match engine.update_settings(None, None, Some(level), None).await {
                        Ok(()) => println!("Effort set to {level:?}"),
                        Err(e) => eprintln!("Error: {e}"),
                    }
                }
                SlashCommand::Mode(Some(mode)) => {
                    match engine.update_settings(None, None, None, Some(mode)).await {
                        Ok(()) => println!("Mode set to {mode:?}"),
                        Err(e) => eprintln!("Error: {e}"),
                    }
                }
                _ => println!("Use TUI for interactive provider/model/mcp/skills/pair modals."),
            }
            continue;
        }

        // Markdown prompt templates (`/name args`) work here as in the TUI.
        let prompt = match text.starts_with('/').then(|| engine.expand_prompt_template(&text)).flatten() {
            Some((name, expanded)) => {
                println!("template /{name}");
                expanded
            }
            None => text.clone(),
        };
        let engine_clone = Arc::clone(&engine);
        let mut turn_handle = tokio::spawn(async move {
            engine_clone.run_turn("local", &prompt).await
        });
        let mut shown_error: Option<String> = None;
        let mut subagent_status = std::collections::HashMap::new();

        loop {
            tokio::select! {
                res = &mut turn_handle => {
                    match res {
                        Ok(Ok(_)) => break,
                        Ok(Err(e)) => {
                            // The engine usually broadcast this already; print it once.
                            if !shown_error.as_deref().is_some_and(|m| e.to_string().contains(m) || m.contains(&e.to_string())) {
                                eprintln!("Error: {e}");
                            }
                            break;
                        }
                        Err(_) => break,
                    }
                }
                ev = rx.recv() => {
                    if let Ok(ev) = ev {
                        match ev {
                            AgentEvent::ContentDelta { text, .. } => print!("{text}"),
                            AgentEvent::ToolStarted { name, args_preview, .. } => {
                                let (verb, target) = format_tool_label(&name, &args_preview);
                                println!("\n[{verb}] {target}");
                            }
                            AgentEvent::ToolFinished { ok, summary, .. } => {
                                println!("  -> {} {summary}", if ok { "ok" } else { "failed:" });
                            }
                            AgentEvent::SubagentUpdated { agent } => {
                                // Progress updates repeat the status; print changes only.
                                if subagent_status.insert(agent.id.clone(), agent.status) != Some(agent.status) {
                                    println!("\n[subagent {}] {:?}", agent.name, agent.status);
                                }
                            }
                            AgentEvent::ContextCompacted { auto: true, before_tokens, after_tokens, .. } => {
                                println!("\n[auto-compact] ~{before_tokens} -> ~{after_tokens} tokens");
                            }
                            AgentEvent::ErrorEvent { message } => {
                                eprintln!("\nError: {message}");
                                shown_error = Some(message);
                            }
                            AgentEvent::ApprovalRequest { request_id, tool_name, summary, .. } => {
                                println!("\n[Approval needed for {tool_name}: {summary}] (y/a/n) ");
                                io::stdout().flush()?;
                                let mut decision_line = String::new();
                                read_repl_line(&mut decision_line).await?;
                                let decision = match decision_line.trim() {
                                    "y" => ApprovalDecision::ApproveOnce,
                                    "a" => ApprovalDecision::ApproveForSession,
                                    _ => ApprovalDecision::Deny,
                                };
                                engine.permissions().resolve(&request_id, decision, "repl");
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        println!();
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(lines: &[Line<'static>]) -> String {
        lines.iter().map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect::<String>()).collect::<Vec<_>>().join("\n")
    }

    #[test]
    fn transcript_uses_bullets_groups_exploration_and_numbers_diffs() {
        let mut state = TuiState::new();
        let card = |verb: &str, target: &str, status: ToolRunStatus| ToolCard {
            call_id: target.into(),
            verb: verb.into(),
            target: target.into(),
            status,
            output: String::new(),
            changes: (0, 0),
            summary: None,
            diff: None,
        };
        state.entries.push(TranscriptEntry::User("fix the total".into()));
        state.entries.push(TranscriptEntry::Tool(card("read", "src/a.rs", ToolRunStatus::Ok)));
        state.entries.push(TranscriptEntry::Tool(card("search", "\"round\" in src", ToolRunStatus::Ok)));
        let mut shell = card("shell", "$ cargo test", ToolRunStatus::Ok);
        shell.output = (1..=9).map(|n| format!("line {n}")).collect::<Vec<_>>().join("\n");
        state.entries.push(TranscriptEntry::Tool(shell));
        let mut edit = card("edit", "src/a.rs", ToolRunStatus::Ok);
        edit.changes = (1, 1);
        edit.diff = Some("--- a/src/a.rs\n+++ b/src/a.rs\n@@ -11,3 +11,3 @@\n ctx\n-old\n+new\n ctx2\n".into());
        state.entries.push(TranscriptEntry::Tool(edit));
        let text = plain(&build_transcript_lines(&state));
        assert!(text.contains("› fix the total"), "{text}");
        assert!(text.contains("• Explored\n  └ Read src/a.rs\n    Search \"round\" in src"), "{text}");
        assert!(text.contains("• Ran cargo test\n  │ line 1\n  │ … +5 lines"), "{text}");
        assert!(text.contains("  └ line 9"), "{text}");
        assert!(text.contains("• Edited src/a.rs (+1 -1)"), "{text}");
        assert!(text.contains("      12 -old") && text.contains("      12 +new"), "{text}");
    }

    #[test]
    fn approval_banner_shows_readable_command_that_fits() {
        let details = r#"{"command":"Get-ChildItem \"C:\\Users\\me\\Desktop\\Folder\""}"#;
        let target = approval_target("run_shell", "run_shell {...}", details);
        assert_eq!(target, r#"$ Get-ChildItem "C:\Users\me\Desktop\Folder""#);
        let cut = fit_width(&target, 20);
        assert!(cut.ends_with('…') && Span::raw(cut.as_str()).width() <= 20);
        assert_eq!(fit_width("short", 20), "short");
        assert_eq!(approval_target("mcp__x__y", "mcp__x__y {\"a\":1}", ""), "{\"a\":1}");
    }

    fn press(code: KeyCode, m: KeyModifiers) -> Event {
        Event::Key(event::KeyEvent::new(code, m))
    }

    #[test]
    fn key_burst_with_newlines_is_one_paste_not_submits() {
        let none = KeyModifiers::NONE;
        let mut batch = vec![press(KeyCode::Char('a'), none), press(KeyCode::Char('b'), none)];
        batch.push(press(KeyCode::Enter, none));
        batch.push(press(KeyCode::Char('\n'), KeyModifiers::CONTROL)); // CRLF tail
        batch.push(press(KeyCode::Char('i'), KeyModifiers::CONTROL | KeyModifiers::ALT)); // AltGr i
        let mut release = event::KeyEvent::new(KeyCode::Char('x'), none);
        release.kind = KeyEventKind::Release;
        batch.push(Event::Key(release));
        assert_eq!(paste_from_burst(&batch).as_deref(), Some("ab\ni"));

        // Real keystrokes stay keystrokes.
        assert_eq!(paste_from_burst(&[press(KeyCode::Char('a'), none), press(KeyCode::Enter, none)]), None);
        let with_esc = [press(KeyCode::Char('a'), none), press(KeyCode::Char('b'), none), press(KeyCode::Esc, none)];
        assert_eq!(paste_from_burst(&with_esc), None);
        let shortcut = [press(KeyCode::Char('a'), none), press(KeyCode::Char('b'), none), press(KeyCode::Char('p'), KeyModifiers::CONTROL)];
        assert_eq!(paste_from_burst(&shortcut), None);
    }

    #[test]
    fn large_paste_becomes_marker_and_expands_on_send() {
        let mut state = TuiState::new();
        state.paste_text("short\r\ntext");
        assert_eq!(state.input, "short\ntext");

        state.set_input("Explain: ".into());
        let long: String = (1..=12).map(|i| format!("line {i}\n")).collect();
        state.paste_text(&long);
        assert_eq!(state.input, "Explain: [Yapıştırılan metin #1 · 86 karakter]");
        let sent = expand_paste_markers(&state.input, &state.pastes);
        assert!(sent.starts_with("Explain:"));
        assert!(sent.contains("<pasted_text id=\"1\" lines=\"12\">\nline 1\n") && sent.contains("line 12\n</pasted_text>"));

        state.backspace();
        assert_eq!(state.input, "Explain: ");
        state.paste_text(&"x".repeat(1500));
        assert_eq!(state.input, "Explain: [Yapıştırılan metin #2 · 1500 karakter]");
    }

    #[test]
    fn tool_output_lines_drop_padding_and_tabs() {
        assert_eq!(clean_output_line("-a----  index.html          \r"), "-a----  index.html");
        assert_eq!(clean_output_line("a\tb"), "a    b");
    }

    #[test]
    fn altgr_characters_are_text_not_shortcuts() {
        let ev = |c, m| normalize_altgr_char(event::KeyEvent::new(KeyCode::Char(c), m));
        let altgr = KeyModifiers::CONTROL | KeyModifiers::ALT;
        assert_eq!(ev('i', altgr).modifiers, KeyModifiers::NONE);
        assert_eq!(ev('@', altgr | KeyModifiers::SHIFT).modifiers, KeyModifiers::SHIFT);
        assert_eq!(ev('c', KeyModifiers::CONTROL).modifiers, KeyModifiers::CONTROL);
        assert_eq!(ev('s', KeyModifiers::ALT).modifiers, KeyModifiers::ALT);
    }

    #[test]
    fn google_only_commands_cannot_rebind_the_device() {
        let public = |s| parse_for_edition(s, true);
        assert_eq!(public("/pair"), Some(SlashCommand::DeviceLink));
        for command in ["/login", "/login user pass", "/pair ABC-123", "/read ../path"] {
            assert!(matches!(public(command), Some(SlashCommand::Usage(_))));
        }
        assert_eq!(public("/notifications"), Some(SlashCommand::Notifications));
        assert_eq!(public("/read notice-321"), Some(SlashCommand::ReadNotification("notice-321".into())));
        assert_eq!(parse_for_edition("/notifications", false), None);
    }

    #[test]
    fn notification_is_safe_for_plain_and_tui_output() {
        let mut state = TuiState::new();
        state.apply_event(&AgentEvent::Notification {
            id: "123".into(),
            title: "Bakım".into(),
            body: "Yakında\x1b[2J\r\n".into(),
        });
        let Some(TranscriptEntry::System(text)) = state.entries.last() else { panic!() };
        assert!(text.contains("Bakım") && text.contains("/read 123"));
        assert!(!text.chars().any(char::is_control));
    }

    #[test]
    fn counts_changes_not_headers_or_context() {
        let patch = crate::tools::make_unified_diff("a.rs", "--old\nkeep\n", "++new\nkeep\nextra\n");
        assert_eq!(diff_counts(&patch), (2, 1));
        assert_eq!(diff_counts(""), (0, 0));
    }

    fn busy_state() -> TuiState {
        let mut state = TuiState::new();
        state.model = "qwen/qwen4-35b-a3b".into();
        state.entries.push(TranscriptEntry::User("Masaüstümdeki dosyaları incele ".repeat(8)));
        state.entries.push(TranscriptEntry::Thinking { text: "plan ".repeat(60), elapsed_secs: 1.5 });
        state.entries.push(TranscriptEntry::Tool(ToolCard {
            call_id: "c1".into(),
            verb: "shell".into(),
            target: format!("$ Get-ChildItem \"C:\\Users\\max82\\{}\"", "Klasör".repeat(20)),
            status: ToolRunStatus::Ok,
            output: (1..40).map(|i| format!("-a----  dosya{i}.txt        \t  {}\n", "x".repeat(150))).collect(),
            changes: (3, 1),
            summary: Some("exit code 0".into()),
            diff: Some("--- a\n+++ b\n@@ -1 +1 @@\n-old\n+new\n".into()),
        }));
        state.entries.push(TranscriptEntry::Assistant("**Özet:** ".to_string() + &"çok uzun bir yanıt ".repeat(40)));
        state.entries.push(TranscriptEntry::Error("HTTP 429 Too Many Requests".into()));
        state.queued.push_back("sıradaki mesaj".into());
        state.paste_text(&"satır\n".repeat(30));
        state.busy = true;
        state.phase = TurnPhase::Responding;
        state.pending_approval = Some(shared::PendingApproval {
            request_id: "r1".into(),
            tool_name: "run_shell".into(),
            summary: "run_shell {...}".into(),
            details: format!(r#"{{"command":"Remove-Item \"C:\\{}\""}}"#, "uzun".repeat(60)),
            diff: None,
        });
        state
    }

    #[test]
    fn clicking_the_thinking_header_folds_it_and_settings_do_not_spam_the_chat() {
        let mut state = TuiState::new();
        state.show_thinking = true;
        state.entries.push(TranscriptEntry::Thinking { text: "plan".into(), elapsed_secs: 0.5 });
        let mut terminal = Terminal::new(ratatui::backend::TestBackend::new(60, 16)).unwrap();
        draw_ui(&mut terminal, &mut state).unwrap();
        let row = state.screen_rows.iter().position(|r| r.contains(THINKING_LABEL)).expect("header drawn") as u16;
        assert!(!state.screen_rows.iter().any(|r| r.contains("Ctrl+T")), "no shortcut hints next to thinking");
        let header = &state.screen_rows[row as usize];
        assert!(header.contains('▾') && header.contains("0.5s"));
        assert!(!header.contains("plan"), "thinking text is on its own rows");
    }

    #[test]
    fn welcome_logo_is_centered_and_leaves_after_the_first_message() {
        const MARK_ROW: &str = "██████████████";
        for (w, h, dots) in [(120u16, 40u16, true), (60, 24, false)] {
            let mut state = TuiState::new();
            let mut terminal = Terminal::new(ratatui::backend::TestBackend::new(w, h)).unwrap();
            draw_ui(&mut terminal, &mut state).unwrap();
            let row = state.screen_rows.iter().position(|r| r.contains(MARK_ROW)).unwrap_or_else(|| panic!("{w}x{h}: logo drawn"));
            assert!(row > 0, "{w}x{h}: logo is not stuck to the top");
            assert_eq!(state.screen_rows.iter().any(|r| r.contains("▆▆ ▆▆ ▆▆")), dots, "{w}x{h}: dot-matrix wordmark when it fits");
            let line = &state.screen_rows[row];
            let len = line.chars().count();
            let (left, right) = (len - line.trim_start().chars().count(), len - line.trim_end().chars().count());
            assert!(left.abs_diff(right) <= 2, "{w}x{h}: centered, got {left} vs {right}");

            state.entries.push(TranscriptEntry::User("hello".into()));
            draw_ui(&mut terminal, &mut state).unwrap();
            assert!(!state.screen_rows.iter().any(|r| r.contains(MARK_ROW) || r.contains("▆▆")), "{w}x{h}: gone after a message");
        }
        let mut terminal = Terminal::new(ratatui::backend::TestBackend::new(20, 8)).unwrap();
        draw_ui(&mut terminal, &mut TuiState::new()).expect("tiny terminals still draw");
    }

    #[test]
    fn mouse_selection_copies_reading_order_text() {
        let rows = vec!["first line   ".to_string(), "second line".to_string(), "third".to_string()];
        let (a, b) = (Position::new(6, 0), Position::new(5, 1));
        assert_eq!(selected_text(&rows, a, b), "line\nsecond");
        assert_eq!(selected_text(&rows, b, a), "line\nsecond", "drag direction does not matter");
        assert_eq!(selection_cols(a, b, 2, 20), (0, 20));
    }

    #[test]
    fn qr_modal_fits_or_falls_back_to_the_code() {
        for (w, h) in [(40u16, 12u16), (100, 40)] {
            let mut state = TuiState::new();
            state.modal = Some(ActiveModal::QrPair { code: "KQC9-YWJ3".into(), payload: "https://app.aumory.com/?pair_code=KQC9-YWJ3".into() });
            let mut terminal = Terminal::new(ratatui::backend::TestBackend::new(w, h)).unwrap();
            draw_ui(&mut terminal, &mut state).unwrap();
            let screen = state.screen_rows.join("\n");
            assert!(screen.contains("KQC9-YWJ3"), "{w}x{h}");
            assert_eq!(screen.contains('▄') || screen.contains('▀'), h >= 40, "{w}x{h}: QR only when it fits");
        }
    }

    #[test]
    fn full_screen_renders_at_every_size_and_keeps_approval_choices() {
        for (w, h) in [(20, 6), (40, 12), (80, 24), (120, 40), (200, 60)] {
            let mut state = busy_state();
            let mut terminal = Terminal::new(ratatui::backend::TestBackend::new(w, h)).unwrap();
            draw_ui(&mut terminal, &mut state).expect("draws without panicking");
            let text: String = terminal.backend().buffer().content.iter().map(|c| c.symbol()).collect();
            if w >= 80 {
                assert!(text.contains("1. Yes, proceed") && text.contains("3. No, tell the agent"), "{w}x{h}:\n{text}");
                assert!(text.contains("[Yapıştırılan metin #1 · 179 karakter]"), "{w}x{h}");
            }
        }
    }

    #[test]
    fn small_terminal_keeps_last_effort_visible() {
        let state = TuiState::new();
        let modal = ActiveModal::EffortPicker {
            provider: "local".into(), model: "test".into(), selected: 4,
        };
        for (w, h) in [(32, 8), (48, 12), (80, 24)] {
            let mut terminal = Terminal::new(ratatui::backend::TestBackend::new(w, h)).unwrap();
            terminal.draw(|f| draw_modal(f, f.area(), &state, &modal)).unwrap();
            let text: String = terminal.backend().buffer().content.iter().map(|c| c.symbol()).collect();
            assert!(text.to_lowercase().contains("xhigh"), "{text}");
        }
    }

    #[test]
    fn render_qr_ascii_produces_valid_matrix() {
        let result = render_qr_ascii("test");
        assert!(result.is_ok());
        let qr_str = result.expect("qr");
        assert!(qr_str.contains('█'));
        assert!(qr_str.contains("  "));
    }

    #[test]
    fn parse_slash_commands() {
        assert_eq!(parse_slash_command("/help"), Some(SlashCommand::Help));
        assert_eq!(parse_slash_command("/connect"), Some(SlashCommand::Connect));
        assert_eq!(parse_slash_command("/providers"), Some(SlashCommand::Connect));
        assert_eq!(parse_slash_command("/plan"), Some(SlashCommand::PlanToggle(None)));
        assert_eq!(
            parse_slash_command("/build"),
            Some(SlashCommand::PlanToggle(Some(AgentMode::Build)))
        );
        assert_eq!(parse_slash_command("/compact"), Some(SlashCommand::Compact(None)));
        assert_eq!(parse_slash_command("/compact auto"), Some(SlashCommand::AutoCompact(true)));
        assert_eq!(parse_slash_command("/compact manual"), Some(SlashCommand::AutoCompact(false)));
        assert_eq!(
            parse_slash_command("/model gpt-4"),
            Some(SlashCommand::Model(Some("gpt-4".to_string())))
        );
        assert_eq!(
            parse_slash_command("/effort high"),
            Some(SlashCommand::Effort(Some(ThinkingLevel::High)))
        );
        assert_eq!(
            parse_slash_command("/mcp toggle context7"),
            Some(SlashCommand::McpToggle("context7".to_string()))
        );
        assert_eq!(
            parse_slash_command("/pair ABC-123"),
            Some(SlashCommand::Usage("Google: /login · QR: /pair"))
        );
        assert_eq!(parse_slash_command("/quit"), Some(SlashCommand::Quit));
        assert_eq!(parse_slash_command("not a command"), None);
    }

    #[test]
    fn bracketed_paste_preserves_multiline_text_and_wraps_cursor() {
        let mut state = TuiState::new();
        state.paste_text("line one\r\nline two\rline three");
        assert_eq!(state.input, "line one\nline two\nline three");
        assert_eq!(state.cursor, state.input.len());

        let (rows, crow, ccol) = wrap_input_with_cursor(&state.input, state.cursor, 20);
        assert_eq!(rows, vec!["line one", "line two", "line three"]);
        assert_eq!(crow, 2);
        assert_eq!(ccol, 10);

        let (rows2, crow2, ccol2) = wrap_input_with_cursor("abcdefghij", 7, 4);
        assert_eq!(rows2, vec!["abcd", "efgh", "ij"]);
        assert_eq!(crow2, 1);
        assert_eq!(ccol2, 3);
    }

    #[test]
    fn slash_menu_is_concise_and_never_dumps_hardcoded_models() {
        let mut state = TuiState::new();
        state.set_input("/".into());
        let all = state.filtered_palette();
        assert!(all.len() <= 28, "slash menu must stay concise, got {}", all.len());
        assert!(all.iter().any(|i| i.command == "/connect"));
        assert!(all.iter().any(|i| i.command == "/model"));
        assert!(all.iter().any(|i| i.command == "/fork"));
        assert!(all.iter().any(|i| i.command == "/rewind"));
        assert!(all.iter().any(|i| i.command == "/steer"));
        assert!(all.iter().any(|i| i.command == "/context"));
        assert!(all.iter().any(|i| i.command == "/export"));
        assert!(!all.iter().any(|i| i.command.contains("claude-sonnet")));

        state.set_input("/con".into());
        let m = state.filtered_palette();
        assert_eq!(m[0].command, "/connect");

        let provs = state.filtered_providers("anth");
        assert_eq!(provs.len(), 1);
        assert_eq!(provs[0].name, "anthropic");
    }

    #[test]
    fn slash_parser_handles_fork_steer_rewind_and_mentions() {
        assert_eq!(parse_slash_command("/fork"), Some(SlashCommand::Fork(None)));
        assert_eq!(parse_slash_command("/fork 2"), Some(SlashCommand::Fork(Some(2))));
        assert_eq!(
            parse_slash_command("/steer skip build"),
            Some(SlashCommand::Steer("skip build".into()))
        );
        assert_eq!(parse_slash_command("/rewind"), Some(SlashCommand::Rewind(None, true)));
        assert_eq!(parse_slash_command("/undo 3"), Some(SlashCommand::Rewind(Some(3), true)));
        assert_eq!(
            parse_slash_command("/rewind 2 --keep-files"),
            Some(SlashCommand::Rewind(Some(2), false))
        );
        assert_eq!(parse_slash_command("/context"), Some(SlashCommand::Context));
        assert_eq!(parse_slash_command("/export"), Some(SlashCommand::Export(None)));
        assert_eq!(
            parse_slash_command("/export notes.md"),
            Some(SlashCommand::Export(Some("notes.md".into())))
        );

        let mut state = TuiState::new();
        state.set_input("check @eng".into());
        assert_eq!(state.active_file_mention(), Some((6, 10, "eng".into())));
        assert!(state.apply_file_mention("agent/src/engine.rs"));
        assert_eq!(state.input, "check @agent/src/engine.rs ");
        state.set_input("open @ag".into());
        assert!(state.apply_file_mention("agent/src/"));
        assert_eq!(state.active_file_mention(), Some((5, 16, "agent/src/".into())));

        // Esc dismissal suppresses mention popup until edited.
        state.set_input("open @lib".into());
        state.mention_dismissed_at = Some(5);
        assert_eq!(state.active_file_mention(), None);

        // TurnRewound restores prompt into editor and updates checkpoints.
        state.apply_event(&AgentEvent::TurnRewound {
            turn_index: 2,
            restored_prompt: "fix parser bug".into(),
            restored_files: vec!["src/lib.rs".into()],
            transcript: vec![],
            plan: vec![],
            estimated_tokens: 0,
            checkpoints: vec![],
        });
        assert_eq!(state.input, "fix parser bug");
    }

    #[test]
    fn format_tool_label_parses_shell_and_fs_args() {
        assert_eq!(format_tool_label("memory", r#"{"action":"save","kind":"project"}"#), ("memory".into(), "save · project".into()));
        assert_eq!(format_tool_label("agent_run", r#"{"name":"scout"}"#), ("agent".into(), "scout".into()));
        assert_eq!(format_tool_label("agent_control", r#"{"action":"wait","id":3}"#), ("agent".into(), "wait · 3".into()));
        let (verb, target) =
            format_tool_label("run_shell", r#"{"command":"cargo test","cwd":"agent"}"#);
        assert_eq!(verb, "shell");
        assert!(target.contains("$ cargo test"));
        assert!(target.contains("agent"));

        let (verb, target) = format_tool_label(
            "read_file",
            r#"{"path":"src/main.rs","start_line":10,"end_line":40}"#,
        );
        assert_eq!(verb, "read");
        assert_eq!(target, "src/main.rs:10-40");
    }

    #[test]
    fn tui_state_handles_live_provider_fetch_thinking_and_tools() {
        let mut state = TuiState::new();
        state.modal = Some(ActiveModal::ProviderConnect {
            provider: "openai".into(),
            display_name: "OpenAI".into(),
            requires_key: true,
            configured: false,
            api_key: "sk-test".into(),
            base_url: "https://api.openai.com/v1".into(),
            field: 0,
            verifying: true,
            error: None,
        });
        state.apply_event(&AgentEvent::ProviderModelsFetched {
            provider: "openai".into(),
            models: vec![ModelInfo {
                id: "gpt-4.1".into(),
                provider: "openai".into(),
                base_url: "https://api.openai.com/v1".into(),
                api_key_env: Some("OPENAI_API_KEY".into()),
                context_window: 1_000_000,
                max_output_tokens: 32_768,
                supports_thinking: false,
                default_effort: ThinkingLevel::Off,
            }],
            error: None,
        });
        assert!(matches!(
            state.modal,
            Some(ActiveModal::ModelPicker {
                ref provider,
                loading: false,
                ref models,
                ..
            }) if provider == "openai" && models.len() == 1
        ));

        state.apply_event(&AgentEvent::TurnStarted {
            session_id: "s1".into(),
            turn_id: "t1".into(),
        });
        state.apply_event(&AgentEvent::ThinkingDelta {
            turn_id: "t1".into(),
            text: "analyzing".into(),
        });
        assert_eq!(state.phase, TurnPhase::Thinking);
        state.apply_event(&AgentEvent::ContentDelta {
            turn_id: "t1".into(),
            text: "done".into(),
        });
        assert_eq!(state.phase, TurnPhase::Responding);
        state.apply_event(&AgentEvent::TurnFinished {
            turn_id: "t1".into(),
            prompt_tokens: 50,
            completion_tokens: 10,
            tokens_per_sec: 75.0,
        });
        assert_eq!(state.phase, TurnPhase::Idle);
        assert!(matches!(
            state.entries[state.entries.len() - 2],
            TranscriptEntry::Thinking { .. }
        ));
    }
}
