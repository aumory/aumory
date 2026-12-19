//! Tool trait, registry, workspace path guard and unified diff helper.

pub mod fs;
pub mod media;
pub mod patch;
pub mod process;
pub mod shell;
pub mod web;

use std::collections::HashMap;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;

use shared::{AgentEvent, PlanStep, PlanStepStatus};

use crate::types::{AgentError, ToolOutcome, ToolSpec};

/// Execution context passed to every tool invocation.
#[derive(Clone)]
pub struct ToolContext {
    pub workspace: PathBuf,
    pub turn_id: String,
    pub call_id: String,
    pub events: tokio::sync::broadcast::Sender<AgentEvent>,
    /// Becomes `true` when the user cancels the running turn.
    pub cancel: tokio::sync::watch::Receiver<bool>,
}

/// A tool the model can invoke.
///
/// Object-safe by design: `execute` returns a manually boxed future, so no
/// `async-trait` dependency is needed.
pub trait Tool: Send + Sync {
    fn name(&self) -> &str;
    fn description(&self) -> &str;
    fn parameters_schema(&self) -> serde_json::Value;
    /// Whether the tool changes state (files, system). Read-only tools are
    /// auto-approved in every permission mode.
    fn is_mutating(&self) -> bool;
    fn execute<'a>(
        &'a self,
        args: serde_json::Value,
        ctx: ToolContext,
    ) -> Pin<Box<dyn Future<Output = Result<ToolOutcome, AgentError>> + Send + 'a>>;
}

/// Name-keyed collection of available tools.
#[derive(Default, Clone)]
pub struct ToolRegistry {
    tools: HashMap<String, Arc<dyn Tool>>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registry preloaded with the built-in filesystem, shell, and plan tools.
    pub fn with_builtins() -> Self {
        let mut registry = Self::new();
        registry.register(Arc::new(fs::ReadFile));
        registry.register(Arc::new(fs::WriteFile));
        registry.register(Arc::new(fs::EditFile));
        registry.register(Arc::new(fs::MultiEdit));
        registry.register(Arc::new(patch::ApplyPatch));
        registry.register(Arc::new(fs::ListDir));
        registry.register(Arc::new(fs::Grep));
        registry.register(Arc::new(fs::Glob));
        registry.register(Arc::new(shell::RunShell));
        registry.register(Arc::new(process::ExecCommand));
        registry.register(Arc::new(process::WriteStdin));
        registry.register(Arc::new(media::ViewImage));
        registry.register(Arc::new(web::WebFetch));
        registry.register(Arc::new(web::WebSearch));
        registry.register(Arc::new(UpdatePlan));
        registry.register(Arc::new(ReadSkill));
        registry
    }

    pub fn clear_mcp(&mut self) {
        self.tools.retain(|name, _| !name.starts_with("mcp__"));
    }

    /// Yalnızca koşulu sağlayan araçları tutar.
    pub fn retain(&mut self, keep: impl Fn(&str) -> bool) {
        self.tools.retain(|name, _| keep(name));
    }

    pub fn unregister(&mut self, name: &str) {
        self.tools.remove(name);
    }

    pub fn register(&mut self, tool: Arc<dyn Tool>) {
        self.tools.insert(tool.name().to_string(), tool);
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tools.get(name).cloned()
    }

    /// Model-facing specs, sorted by name for deterministic prompts.
    pub fn specs(&self) -> Vec<ToolSpec> {
        let mut specs: Vec<ToolSpec> = self
            .tools
            .values()
            .map(|tool| ToolSpec {
                name: tool.name().to_string(),
                description: tool.description().to_string(),
                parameters: tool.parameters_schema(),
            })
            .collect();
        specs.sort_by(|a, b| a.name.cmp(&b.name));
        specs
    }
}

/// Dosya değiştiren araçlar: motor bunlar için önizleme, geri alma anlık
/// görüntüsü ve dosya kilidi hazırlar.
pub const EDIT_TOOLS: [&str; 4] = ["write_file", "edit_file", "multi_edit", "apply_patch"];

pub fn is_edit_tool(name: &str) -> bool {
    EDIT_TOOLS.contains(&name)
}

/// Bir düzenleme aracının yapacağı değişiklikleri diske dokunmadan hesaplar.
pub fn plan_file_edits(workspace: &Path, name: &str, args: &serde_json::Value) -> Option<Result<Vec<patch::PlannedEdit>, AgentError>> {
    Some(match name {
        "write_file" => fs::plan_write(workspace, args),
        "edit_file" => fs::plan_edit(workspace, args),
        "multi_edit" => fs::plan_multi_edit(workspace, args),
        "apply_patch" => patch::plan_patch(workspace, args),
        _ => return None,
    })
}

/// Bir düzenleme aracının dokunacağı yollar (plan kurulamasa bile argümanlardan).
pub fn edit_paths(name: &str, args: &serde_json::Value) -> Vec<String> {
    match name {
        "apply_patch" => patch::patch_paths(args),
        _ if is_edit_tool(name) => args.get("path").and_then(serde_json::Value::as_str).map(str::to_string).into_iter().collect(),
        _ => Vec::new(),
    }
}

/// Model ailesine göre hangi düzenleme aracının gösterileceği.
/// GPT ailesi modeller yama biçimiyle, diğerleri metin değiştirme ile daha başarılı.
/// `preference`: "patch", "replace" veya "auto".
pub fn hidden_edit_tools(model: &str, preference: &str) -> &'static [&'static str] {
    let m = model.to_ascii_lowercase();
    let patch_family = ["gpt-", "codex", "o3", "o4"].iter().any(|k| m.contains(k));
    let use_patch = match preference {
        "patch" => true,
        "replace" => false,
        _ => patch_family,
    };
    if use_patch { &["edit_file", "multi_edit"] } else { &["apply_patch"] }
}

/// Relative paths of the files in a skill folder (a few levels deep).
fn skill_files(root: &Path, dir: &Path, out: &mut Vec<String>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if path.strip_prefix(root).map_or(0, |p| p.components().count()) < 4 {
                skill_files(root, &path, out);
            }
        } else if let Ok(rel) = path.strip_prefix(root) {
            out.push(rel.to_string_lossy().replace('\\', "/"));
        }
        if out.len() >= 100 {
            return;
        }
    }
}

struct ReadSkill;

impl Tool for ReadSkill {
    fn name(&self) -> &str { "read_skill" }
    fn description(&self) -> &str {
        "Read the instructions for an enabled skill by its exact name. Pass `file` to read one of the skill's own \
         files (scripts, references) listed at the end of its instructions."
    }
    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({"type":"object","properties":{
            "name":{"type":"string"},
            "file":{"type":"string","description":"Path inside the skill folder, e.g. references/api.md"}
        },"required":["name"]})
    }
    fn is_mutating(&self) -> bool { false }
    fn execute<'a>(&'a self, args: serde_json::Value, ctx: ToolContext)
        -> Pin<Box<dyn Future<Output = Result<ToolOutcome, AgentError>> + Send + 'a>> {
        Box::pin(async move {
            let name = args["name"].as_str().unwrap_or_default();
            let global = crate::config::AppConfig::home_dir()?.join(".codeagent/skills");
            let project = ctx.workspace.join(".codeagent/skills");
            let skills = crate::skills::SkillManager::discover(&global, Some(&project))?;
            let unknown = || AgentError::Tool("Unknown or disabled skill".into());
            let body = skills.get_body(name).ok_or_else(unknown)?;
            let info = skills.list().into_iter().find(|s| s.name == name).ok_or_else(unknown)?;
            let folder = Path::new(&info.path).parent().map(Path::to_path_buf).ok_or_else(unknown)?;
            let output = match args["file"].as_str().filter(|f| !f.trim().is_empty()) {
                // Skill files sit outside the workspace, so read them here, inside the skill folder only.
                Some(file) => {
                    let rel = Path::new(file);
                    if !rel.components().all(|c| matches!(c, std::path::Component::Normal(_))) {
                        return Err(AgentError::Tool("file must be a path inside the skill folder".into()));
                    }
                    std::fs::read_to_string(folder.join(rel)).map_err(|e| AgentError::Tool(format!("{file}: {e}")))?
                }
                None => {
                    let mut files = Vec::new();
                    skill_files(&folder, &folder, &mut files);
                    files.retain(|f| f != "SKILL.md");
                    files.sort();
                    if files.is_empty() {
                        body
                    } else {
                        format!("{body}\n\nSkill folder: {}\nFiles (read with `file`): {}", folder.display(), files.join(", "))
                    }
                }
            };
            Ok(ToolOutcome { ok: true, summary: format!("Read skill {name}"), output, diff: None })
        })
    }
}

/// Built-in live step-by-step execution plan tracker.
pub struct UpdatePlan;

impl Tool for UpdatePlan {
    fn name(&self) -> &str {
        "update_plan"
    }

    fn description(&self) -> &str {
        "Publish or update the live checklist shown to the user. Send the full list every time, keep step titles stable, \
         keep exactly one step `in_progress` while working, and mark a step `done` right after it is verified. \
         Use `blocked` only when a step truly cannot proceed."
    }

    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "description": "Ordered list of plan steps.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": { "type": "string", "description": "Short step description" },
                            "status": {
                                "type": "string",
                                "enum": ["pending", "in_progress", "done", "blocked"]
                            }
                        },
                        "required": ["title", "status"]
                    }
                }
            },
            "required": ["steps"]
        })
    }

    fn is_mutating(&self) -> bool {
        false
    }

    fn execute<'a>(
        &'a self,
        args: serde_json::Value,
        _ctx: ToolContext,
    ) -> Pin<Box<dyn Future<Output = Result<ToolOutcome, AgentError>> + Send + 'a>> {
        Box::pin(async move {
            // The engine stores, normalizes for the current mode and broadcasts the plan.
            let steps = parse_plan_steps(&args)?;
            let summary = plan_summary(&steps);
            Ok(ToolOutcome {
                ok: true,
                summary: summary.clone(),
                output: summary,
                diff: None,
            })
        })
    }
}

/// Parse `update_plan` JSON arguments into validated [`PlanStep`] items.
pub fn parse_plan_steps(args: &serde_json::Value) -> Result<Vec<PlanStep>, AgentError> {
    let arr = args
        .get("steps")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| AgentError::Tool("update_plan requires a `steps` array".into()))?;
    let mut steps = Vec::with_capacity(arr.len());
    for item in arr {
        let title = item
            .get("title")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| AgentError::Tool("each plan step requires a non-empty `title`".into()))?;
        let status = match item
            .get("status")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("pending")
        {
            "in_progress" => PlanStepStatus::InProgress,
            "done" | "completed" => PlanStepStatus::Done,
            "blocked" => PlanStepStatus::Blocked,
            _ => PlanStepStatus::Pending,
        };
        // Only one step may be active at a time; later duplicates wait their turn.
        let status = if status == PlanStepStatus::InProgress
            && steps.iter().any(|s: &PlanStep| s.status == PlanStepStatus::InProgress)
        {
            PlanStepStatus::Pending
        } else {
            status
        };
        steps.push(PlanStep {
            title: title.to_string(),
            status,
        });
    }
    if steps.is_empty() {
        return Err(AgentError::Tool("update_plan requires at least one step".into()));
    }
    Ok(steps)
}

/// True while any step still needs work (`pending` or `in_progress`).
pub fn plan_has_open_steps(steps: &[PlanStep]) -> bool {
    steps
        .iter()
        .any(|s| matches!(s.status, PlanStepStatus::Pending | PlanStepStatus::InProgress))
}

/// One-line progress summary, e.g. `plan 2/5 done (active: Write tests)`.
pub fn plan_summary(steps: &[PlanStep]) -> String {
    let done = steps.iter().filter(|s| s.status == PlanStepStatus::Done).count();
    match steps.iter().find(|s| s.status == PlanStepStatus::InProgress) {
        Some(step) => format!("plan {done}/{} done (active: {})", steps.len(), step.title),
        None => format!("plan {done}/{} done", steps.len()),
    }
}

/// Numbered checklist the model sees in its system prompt every round.
pub fn plan_checklist(steps: &[PlanStep]) -> String {
    steps
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let status = match s.status {
                PlanStepStatus::Done => "done",
                PlanStepStatus::InProgress => "in_progress",
                PlanStepStatus::Blocked => "blocked",
                PlanStepStatus::Pending => "pending",
            };
            format!("{}. [{status}] {}", i + 1, s.title)
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Resolve a model-supplied path against the workspace, rejecting any path
/// that escapes the workspace boundary.
///
/// Relative paths are walked component-by-component from the canonicalized
/// workspace: `..` pops one level (escaping the root is rejected) and every
/// intermediate result is canonicalized as soon as it exists, so symlink
/// escapes are caught even when the final target does not exist yet.
pub fn resolve_workspace_path(workspace: &Path, raw: &str) -> Result<PathBuf, AgentError> {
    let workspace = workspace.canonicalize().map_err(|e| {
        AgentError::Tool(format!(
            "cannot resolve workspace {}: {e}",
            workspace.display()
        ))
    })?;
    let requested = Path::new(raw);

    let mut current = if requested.is_absolute() {
        canonicalize_nearest_ancestor(requested)?
    } else {
        workspace.clone()
    };

    for component in requested.components() {
        match component {
            std::path::Component::ParentDir => {
                if !current.pop() {
                    return Err(AgentError::PathOutsideWorkspace(raw.to_string()));
                }
            }
            std::path::Component::Normal(name) => current.push(name),
            // CurDir, Prefix and RootDir need no action here.
            _ => {}
        }
        // Resolve symlinks as soon as the path exists so escapes are caught.
        if let Ok(canonical) = current.canonicalize() {
            current = canonical;
        }
    }

    if !current.starts_with(&workspace) {
        return Err(AgentError::PathOutsideWorkspace(raw.to_string()));
    }
    Ok(current)
}

/// Canonicalize the nearest existing ancestor of `path` and re-attach the
/// missing tail, so non-existent targets can still be boundary-checked.
fn canonicalize_nearest_ancestor(path: &Path) -> Result<PathBuf, AgentError> {
    let mut missing: Vec<std::ffi::OsString> = Vec::new();
    let mut probe = path.to_path_buf();
    loop {
        if let Ok(existing) = probe.canonicalize() {
            let mut resolved = existing;
            for name in missing.iter().rev() {
                resolved.push(name);
            }
            return Ok(resolved);
        }
        let Some(name) = probe.file_name() else {
            return Err(AgentError::PathOutsideWorkspace(
                path.to_string_lossy().into_owned(),
            ));
        };
        missing.push(name.to_os_string());
        if !probe.pop() {
            return Err(AgentError::PathOutsideWorkspace(
                path.to_string_lossy().into_owned(),
            ));
        }
    }
}

/// Uzun metni baştan ve sondan koruyarak `max_chars` sınırına indirir;
/// derleyici hatası gibi sondaki bilgiler kaybolmaz.
pub fn truncate_middle(text: &str, max_chars: usize) -> String {
    let total = text.chars().count();
    if total <= max_chars {
        return text.to_string();
    }
    let head = max_chars / 3;
    let tail = max_chars - head;
    let start: String = text.chars().take(head).collect();
    let end: String = text.chars().skip(total - tail).collect();
    format!("{start}\n\n… [{} characters omitted] …\n\n{end}", total - head - tail)
}

/// Myers diff avoids allocating a quadratic matrix for large source files.
pub fn make_unified_diff(path: &str, old: &str, new: &str) -> String {
    let diff = similar::TextDiff::configure()
        .timeout(std::time::Duration::from_secs(2))
        .diff_lines(old, new);
    diff.unified_diff().context_radius(3)
        .header(&format!("a/{path}"), &format!("b/{path}")).to_string()
}

#[cfg(test)]
pub(crate) fn test_context(
    workspace: &Path,
) -> (ToolContext, tokio::sync::watch::Sender<bool>) {
    let (cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
    let ctx = ToolContext {
        workspace: workspace.to_path_buf(),
        turn_id: "turn-1".into(),
        call_id: "call-1".into(),
        events: tokio::sync::broadcast::channel(64).0,
        cancel: cancel_rx,
    };
    (ctx, cancel_tx)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_workspace(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "codeagent-tools-test-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp workspace");
        dir
    }

    #[test]
    fn guard_rejects_traversal_outside_workspace() {
        let ws = temp_workspace("guard");
        let err = resolve_workspace_path(&ws, "../outside.txt");
        assert!(matches!(err, Err(AgentError::PathOutsideWorkspace(_))));

        let err = resolve_workspace_path(&ws, "inner/../../evil.txt");
        assert!(matches!(err, Err(AgentError::PathOutsideWorkspace(_))));

        // Absolute paths outside the workspace are rejected too.
        let outside = if cfg!(windows) {
            std::path::Path::new("C:\\Windows\\temp").to_path_buf()
        } else {
            std::path::Path::new("/tmp").to_path_buf()
        };
        let err = resolve_workspace_path(&ws, &outside.to_string_lossy());
        assert!(matches!(err, Err(AgentError::PathOutsideWorkspace(_))));
    }

    #[test]
    fn guard_allows_existing_and_new_nested_paths() {
        let ws = temp_workspace("guard-ok");
        std::fs::write(ws.join("existing.txt"), "hi").expect("write");

        let existing = resolve_workspace_path(&ws, "existing.txt").expect("existing");
        assert!(existing.starts_with(ws.canonicalize().expect("canon")));

        // Non-existent nested file resolves through the nearest ancestor.
        let fresh = resolve_workspace_path(&ws, "src/deep/new.txt").expect("fresh");
        assert!(fresh.starts_with(ws.canonicalize().expect("canon")));
        assert!(fresh.ends_with("new.txt"));
    }

    #[test]
    fn diff_identical_is_empty_and_changes_emit_hunks() {
        assert_eq!(make_unified_diff("f.txt", "a\nb\n", "a\nb\n"), "");

        let diff = make_unified_diff("f.txt", "one\ntwo\nthree\n", "one\nTWO\nthree\n");
        assert!(diff.contains("--- a/f.txt"));
        assert!(diff.contains("+++ b/f.txt"));
        assert!(diff.contains("-two"));
        assert!(diff.contains("+TWO"));
        assert!(diff.contains("@@"));
    }

    #[test]
    fn registry_with_builtins_exposes_all_tools() {
        let registry = ToolRegistry::with_builtins();
        for name in [
            "read_skill",
            "read_file",
            "write_file",
            "edit_file",
            "multi_edit",
            "apply_patch",
            "list_dir",
            "grep",
            "glob",
            "run_shell",
            "exec_command",
            "write_stdin",
            "update_plan",
        ] {
            assert!(registry.get(name).is_some(), "missing tool {name}");
        }
        let specs = registry.specs();
        assert_eq!(specs.len(), 16);
        assert_eq!(specs[0].name, "apply_patch"); // sorted by name
    }

    #[test]
    fn edit_tool_choice_follows_model_family() {
        assert_eq!(hidden_edit_tools("gpt-5.5", "auto"), &["edit_file", "multi_edit"]);
        assert_eq!(hidden_edit_tools("claude-sonnet-5-5", "auto"), &["apply_patch"]);
        assert_eq!(hidden_edit_tools("claude-sonnet-5-5", "patch"), &["edit_file", "multi_edit"]);
        assert_eq!(edit_paths("apply_patch", &serde_json::json!({"patch": "*** Begin Patch\n*** Update File: a.rs\n*** Move to: b.rs\n-x\n+y\n*** End Patch"})), vec!["a.rs", "b.rs"]);
    }
}