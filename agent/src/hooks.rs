//! Yaşam döngüsü hook'ları ve komut tabanlı özel araçlar.
//!
//! Hook'lar `~/.codeagent/hooks.json` ve (proje güvenilirse)
//! `<proje>/.codeagent/hooks.json` dosyalarından okunur. Biçim yaygın
//! ajanlarla uyumludur:
//!
//! ```json
//! { "hooks": { "PreToolUse": [ { "matcher": "run_shell|exec_command",
//!     "hooks": [ { "type": "command", "command": "./guard.sh", "timeout": 30 } ] } ] } }
//! ```
//!
//! Sözleşme: olay JSON'u stdin'e yazılır. Çıkış 0 → devam (stdout JSON ise
//! `decision`, `reason`, `additionalContext` okunur; düz metin ise bağlam
//! olarak eklenir). Çıkış 2 → engelle, stderr modele gerekçe olur. Diğer
//! kodlar yalnızca uyarıdır.
//!
//! Özel araçlar: `.codeagent/tools/*.json` → `{ "name", "description",
//! "parameters", "command", "mutating" }`. Argümanlar stdin'e JSON olarak
//! verilir, stdout araç sonucudur. Herhangi bir dille yazılabilir.

use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::Stdio;
use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use crate::config::AppConfig;
use crate::tools::{Tool, ToolContext};
use crate::types::{AgentError, ToolOutcome};

/// Desteklenen olaylar.
pub const EVENTS: [&str; 5] = ["UserPromptSubmit", "PreToolUse", "PostToolUse", "Stop", "SubagentStop"];
const DEFAULT_TIMEOUT_SECS: u64 = 60;
const MAX_OUTPUT: usize = 16 * 1024;

/// Bir hook çalıştırmasının birleşik sonucu.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct HookOutcome {
    /// Engellendiyse gerekçe.
    pub blocked: Option<String>,
    /// Hook işlemi açıkça onayladı (izin sorusu atlanır).
    pub allowed: bool,
    /// Modele eklenecek bağlam.
    pub context: Vec<String>,
    /// Kullanıcıya gösterilecek uyarılar.
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone)]
struct Command {
    command: String,
    timeout: u64,
    source: PathBuf,
}

/// Yüklenmiş hook tanımları.
#[derive(Debug, Clone, Default)]
pub struct Hooks {
    entries: Vec<(String, Option<regex::Regex>, Command)>,
}

fn global_dir() -> Option<PathBuf> {
    AppConfig::home_dir().ok().map(|h| h.join(".codeagent"))
}

/// Okunacak ayar klasörleri: genel ve (güvenilirse) proje.
fn config_dirs(workspace: &Path) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = global_dir().into_iter().collect();
    if crate::trust::is_trusted(workspace) {
        dirs.push(workspace.join(".codeagent"));
    }
    dirs
}

impl Hooks {
    pub fn load(workspace: &Path) -> Self {
        let mut hooks = Self::default();
        for dir in config_dirs(workspace) {
            let file = dir.join("hooks.json");
            let Ok(text) = std::fs::read_to_string(&file) else { continue };
            let Ok(v) = serde_json::from_str::<Value>(&text) else { continue };
            let Some(events) = v.get("hooks").and_then(Value::as_object) else { continue };
            for (event, groups) in events {
                for group in groups.as_array().into_iter().flatten() {
                    let matcher = group
                        .get("matcher")
                        .and_then(Value::as_str)
                        .filter(|m| !m.is_empty() && *m != "*")
                        .and_then(|m| regex::Regex::new(&format!("^(?:{m})$")).ok());
                    for h in group.get("hooks").and_then(Value::as_array).into_iter().flatten() {
                        let Some(command) = h.get("command").and_then(Value::as_str) else { continue };
                        let timeout = h.get("timeout").and_then(Value::as_u64).unwrap_or(DEFAULT_TIMEOUT_SECS);
                        hooks.entries.push((event.clone(), matcher.clone(), Command { command: command.into(), timeout, source: dir.clone() }));
                    }
                }
            }
        }
        hooks
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// `/hooks` listesi.
    pub fn describe(&self) -> String {
        if self.entries.is_empty() {
            return "No hooks configured (~/.codeagent/hooks.json, .codeagent/hooks.json).".into();
        }
        self.entries
            .iter()
            .map(|(event, m, c)| format!("{event}{} → {} ({})", m.as_ref().map(|r| format!(" [{}]", r.as_str())).unwrap_or_default(), c.command, c.source.display()))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Olaya uyan tüm hook'ları sırayla çalıştırır. Biri engellerse durur.
    pub async fn run(&self, workspace: &Path, event: &str, target: Option<&str>, mut payload: Value) -> HookOutcome {
        let mut outcome = HookOutcome::default();
        let matching: Vec<&Command> = self
            .entries
            .iter()
            .filter(|(e, m, _)| e == event && m.as_ref().is_none_or(|r| target.is_some_and(|t| r.is_match(t))))
            .map(|(_, _, c)| c)
            .collect();
        if matching.is_empty() {
            return outcome;
        }
        payload["hook_event_name"] = json!(event);
        payload["cwd"] = json!(workspace.display().to_string());
        let input = payload.to_string();
        for cmd in matching {
            match run_command(workspace, &cmd.command, &input, cmd.timeout).await {
                Ok((0, stdout, _)) => merge_stdout(&mut outcome, event, &stdout),
                Ok((2, _, stderr)) => {
                    outcome.blocked = Some(if stderr.trim().is_empty() { format!("blocked by hook `{}`", cmd.command) } else { stderr.trim().to_string() });
                }
                Ok((code, _, stderr)) => outcome.warnings.push(format!("hook `{}` exited with {code}: {}", cmd.command, stderr.trim())),
                Err(e) => outcome.warnings.push(format!("hook `{}` failed: {e}", cmd.command)),
            }
            if outcome.blocked.is_some() {
                break;
            }
        }
        outcome
    }
}

fn merge_stdout(outcome: &mut HookOutcome, event: &str, stdout: &str) {
    let text = stdout.trim();
    if text.is_empty() {
        return;
    }
    match serde_json::from_str::<Value>(text) {
        Ok(v) if v.is_object() => {
            let specific = v.get("hookSpecificOutput").cloned().unwrap_or(Value::Null);
            let reason = v
                .get("reason")
                .or_else(|| specific.get("permissionDecisionReason"))
                .and_then(Value::as_str)
                .unwrap_or("blocked by hook")
                .to_string();
            let decision = specific
                .get("permissionDecision")
                .or_else(|| v.get("decision"))
                .and_then(Value::as_str)
                .unwrap_or("");
            match decision {
                "block" | "deny" => outcome.blocked = Some(reason.clone()),
                "approve" | "allow" => outcome.allowed = true,
                _ => {}
            }
            if v.get("continue").and_then(Value::as_bool) == Some(false) {
                outcome.blocked = Some(v.get("stopReason").and_then(Value::as_str).unwrap_or(&reason).to_string());
            }
            if let Some(ctx) = v.get("additionalContext").or_else(|| specific.get("additionalContext")).and_then(Value::as_str) {
                outcome.context.push(ctx.to_string());
            }
        }
        // Düz metin yalnızca bağlam ekleyen olaylarda kullanılır.
        _ if matches!(event, "UserPromptSubmit" | "SessionStart" | "PostToolUse") => outcome.context.push(text.to_string()),
        _ => {}
    }
}

/// Komutu çalışma klasöründe, stdin'e `input` yazarak çalıştırır.
async fn run_command(workspace: &Path, command: &str, input: &str, timeout: u64) -> Result<(i32, String, String), String> {
    let mut cmd = crate::tools::shell::build_command(command);
    cmd.current_dir(workspace)
        .env("AUMORY_PROJECT_DIR", workspace)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let mut child = cmd.spawn().map_err(|e| e.to_string())?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(input.as_bytes()).await;
    }
    let (mut out, mut err) = (child.stdout.take(), child.stderr.take());
    let work = async {
        let (mut o, mut e) = (Vec::new(), Vec::new());
        if let Some(p) = out.as_mut() {
            let _ = p.read_to_end(&mut o).await;
        }
        if let Some(p) = err.as_mut() {
            let _ = p.read_to_end(&mut e).await;
        }
        let status = child.wait().await.map_err(|e| e.to_string())?;
        let clip = |b: Vec<u8>| crate::tools::truncate_middle(&String::from_utf8_lossy(&b), MAX_OUTPUT);
        Ok::<_, String>((status.code().unwrap_or(1), clip(o), clip(e)))
    };
    tokio::time::timeout(Duration::from_secs(timeout.max(1)), work)
        .await
        .map_err(|_| format!("timed out after {timeout}s"))?
}

// ---------------------------------------------------------------------------
// Komut tabanlı özel araçlar
// ---------------------------------------------------------------------------

pub struct CommandTool {
    name: String,
    description: String,
    parameters: Value,
    command: String,
    mutating: bool,
    dir: PathBuf,
}

/// Genel ve (güvenilirse) proje klasöründeki özel araç tanımları.
pub fn load_custom_tools(workspace: &Path) -> Vec<CommandTool> {
    let mut tools = Vec::new();
    for dir in config_dirs(workspace).into_iter().map(|d| d.join("tools")) {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let Some(v) = std::fs::read_to_string(&path).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok()) else { continue };
            let (Some(name), Some(command)) = (v.get("name").and_then(Value::as_str), v.get("command").and_then(Value::as_str)) else { continue };
            if !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
                continue;
            }
            tools.push(CommandTool {
                name: name.to_string(),
                description: v.get("description").and_then(Value::as_str).unwrap_or("Custom tool").to_string(),
                parameters: v.get("parameters").cloned().unwrap_or_else(|| json!({"type": "object", "properties": {}})),
                command: command.to_string(),
                mutating: v.get("mutating").and_then(Value::as_bool).unwrap_or(true),
                dir: dir.clone(),
            });
        }
    }
    tools
}

impl Tool for CommandTool {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn parameters_schema(&self) -> Value {
        self.parameters.clone()
    }

    fn is_mutating(&self) -> bool {
        self.mutating
    }

    fn execute<'a>(
        &'a self,
        args: Value,
        ctx: ToolContext,
    ) -> Pin<Box<dyn Future<Output = Result<ToolOutcome, AgentError>> + Send + 'a>> {
        Box::pin(async move {
            // Göreli komut yolları tanım dosyasının klasörüne göre çözülür.
            let command = if self.command.starts_with("./") {
                format!("{}{}", self.dir.display(), &self.command[1..])
            } else {
                self.command.clone()
            };
            let (code, stdout, stderr) = run_command(&ctx.workspace, &command, &args.to_string(), 120)
                .await
                .map_err(AgentError::Tool)?;
            let output = if stderr.trim().is_empty() { stdout } else { format!("{stdout}\n[stderr]\n{stderr}") };
            Ok(ToolOutcome { ok: code == 0, summary: format!("{} exited with {code}", self.name), output, diff: None })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stdout_json_and_text_are_understood() {
        let mut o = HookOutcome::default();
        merge_stdout(&mut o, "PreToolUse", r#"{"hookSpecificOutput":{"permissionDecision":"deny","permissionDecisionReason":"no prod"}}"#);
        assert_eq!(o.blocked.as_deref(), Some("no prod"));
        let mut o = HookOutcome::default();
        merge_stdout(&mut o, "PreToolUse", r#"{"decision":"approve"}"#);
        assert!(o.allowed && o.blocked.is_none());
        let mut o = HookOutcome::default();
        merge_stdout(&mut o, "UserPromptSubmit", "Today is release day.");
        assert_eq!(o.context, vec!["Today is release day."]);
        let mut o = HookOutcome::default();
        merge_stdout(&mut o, "PreToolUse", "plain text is ignored here");
        assert_eq!(o, HookOutcome::default());
    }

    #[tokio::test]
    async fn exit_code_two_blocks_with_stderr() {
        let dir = std::env::temp_dir().join(format!("aumory-hooks-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cmd = if cfg!(windows) { "[Console]::Error.WriteLine('stop now'); exit 2" } else { "echo 'stop now' >&2; exit 2" };
        let hooks = Hooks {
            entries: vec![(
                "PreToolUse".into(),
                Some(regex::Regex::new("^(?:run_shell)$").unwrap()),
                Command { command: cmd.into(), timeout: 20, source: dir.clone() },
            )],
        };
        let out = hooks.run(&dir, "PreToolUse", Some("run_shell"), json!({"tool_name": "run_shell"})).await;
        assert_eq!(out.blocked.as_deref(), Some("stop now"));
        let skipped = hooks.run(&dir, "PreToolUse", Some("read_file"), json!({})).await;
        assert!(skipped.blocked.is_none(), "matcher limits the hook to run_shell");
    }
}
