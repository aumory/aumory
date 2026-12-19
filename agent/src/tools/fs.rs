//! Dosya sistemi araçları: read_file, write_file, edit_file, multi_edit,
//! list_dir, grep, glob. Tüm yollar çalışma alanının içinde kalmak zorundadır.
//!
//! Gezinen her araç aynı `walker` fonksiyonunu kullanır: `.gitignore`,
//! `.ignore`, `.git/info/exclude`, genel gitignore ve `.aumoryignore`
//! kurallarına uyar. Açık yolla okunan dosyalar bu kurallardan etkilenmez.

use std::future::Future;
use std::path::Path;
use std::pin::Pin;

use serde_json::{json, Value};

use super::patch::{commit_and_format, replace_lines_once, PlannedEdit};
use super::{resolve_workspace_path, Tool, ToolContext};
use crate::types::{AgentError, ToolOutcome};

/// read_file çıktısının üst sınırı.
const READ_LIMIT_BYTES: usize = 64 * 1024;
/// list_dir ve glob için kayıt sınırı.
const LIST_MAX_ENTRIES: usize = 500;
/// grep sonuç satırının kırpıldığı uzunluk.
const GREP_LINE_CHARS: usize = 300;
/// Bu boyuttan büyük dosyalar grep'te atlanır.
const GREP_MAX_FILE_BYTES: u64 = 4 * 1024 * 1024;
/// Gitignore olmasa bile (ör. git deposu olmayan klasör) atlanan ağır klasörler.
const HEAVY_DIRS: [&str; 5] = ["node_modules", "target", ".venv", "__pycache__", ".next"];
/// Ajana özel ek yok sayma dosyası.
pub const IGNORE_FILE: &str = ".aumoryignore";

fn arg_str<'a>(args: &'a Value, key: &str) -> Result<&'a str, AgentError> {
    args.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| AgentError::Tool(format!("missing or invalid '{key}' argument")))
}

fn arg_usize(args: &Value, key: &str) -> Option<usize> {
    args.get(key).and_then(Value::as_u64).map(|v| v as usize)
}

fn arg_bool(args: &Value, key: &str) -> bool {
    args.get(key).and_then(Value::as_bool).unwrap_or(false)
}

fn opt_path(args: &Value) -> &str {
    args.get("path").and_then(Value::as_str).map(str::trim).filter(|p| !p.is_empty()).unwrap_or(".")
}

fn relative(root: &Path, path: &Path) -> String {
    path.strip_prefix(root).unwrap_or(path).to_string_lossy().replace('\\', "/")
}

/// Engelleyen işi tokio iş parçacığını kilitlemeden çalıştırır.
async fn blocking<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Result<T, AgentError> {
    tokio::task::spawn_blocking(f).await.map_err(|e| AgentError::Tool(format!("worker failed: {e}")))
}

/// Çalışma alanını gitignore kurallarına uyarak gezen ortak yürüyücü.
/// `include_ignored` true ise yalnızca `.git` atlanır.
pub fn walker(root: &Path, include_ignored: bool, max_depth: Option<usize>) -> ignore::Walk {
    let respect = !include_ignored;
    let mut builder = ignore::WalkBuilder::new(root);
    builder
        .hidden(false)
        .follow_links(false)
        .require_git(false)
        .git_ignore(respect)
        .git_global(respect)
        .git_exclude(respect)
        .ignore(respect)
        .parents(respect)
        .max_depth(max_depth)
        .sort_by_file_name(|a, b| a.cmp(b))
        .filter_entry(move |entry| {
            let name = entry.file_name().to_string_lossy();
            let is_dir = entry.file_type().is_some_and(|t| t.is_dir());
            name != ".git" && !(respect && is_dir && entry.depth() > 0 && HEAVY_DIRS.contains(&name.as_ref()))
        });
    if respect {
        builder.add_custom_ignore_filename(IGNORE_FILE);
    }
    builder.build()
}

/// Çalışma alanındaki dosyaların göreli yolları (klasörler `/` ile biter).
pub fn workspace_entries(root: &Path, limit: usize) -> Vec<String> {
    walker(root, false, None)
        .flatten()
        .filter(|e| e.depth() > 0)
        .take(limit)
        .map(|e| {
            let rel = relative(root, e.path());
            if e.file_type().is_some_and(|t| t.is_dir()) { format!("{rel}/") } else { rel }
        })
        .collect()
}

fn looks_binary(bytes: &[u8]) -> bool {
    bytes.iter().take(8192).any(|b| *b == 0)
}

// ---------------------------------------------------------------------------
// read_file
// ---------------------------------------------------------------------------

pub struct ReadFile;

impl Tool for ReadFile {
    fn name(&self) -> &str {
        "read_file"
    }

    fn description(&self) -> &str {
        "Read a UTF-8 text file from the workspace with line numbers. \
         Optionally restrict to a 1-based inclusive line range."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "File path relative to workspace." },
                "start_line": { "type": "integer", "description": "First line to show (1-based, inclusive)." },
                "end_line": { "type": "integer", "description": "Last line to show (1-based, inclusive)." },
            },
            "required": ["path"],
        })
    }

    fn is_mutating(&self) -> bool {
        false
    }

    fn execute<'a>(
        &'a self,
        args: Value,
        ctx: ToolContext,
    ) -> Pin<Box<dyn Future<Output = Result<ToolOutcome, AgentError>> + Send + 'a>> {
        Box::pin(async move {
            let path_raw = arg_str(&args, "path")?;
            let path = resolve_workspace_path(&ctx.workspace, path_raw)?;
            let start_line = arg_usize(&args, "start_line").filter(|n| *n >= 1);
            let end_line = arg_usize(&args, "end_line");

            let bytes = std::fs::read(&path)?;
            if looks_binary(&bytes) {
                let hint = if crate::tools::media::is_image_path(&path) { " Use view_image to look at it." } else { "" };
                return Err(AgentError::Tool(format!("{path_raw} is a binary file ({} bytes).{hint}", bytes.len())));
            }
            let mut cut = bytes.len().min(READ_LIMIT_BYTES);
            while cut > 0 && !is_char_boundary(&bytes, cut) {
                cut -= 1;
            }
            let text = String::from_utf8_lossy(&bytes[..cut]);
            let truncated = bytes.len() > cut;

            let lines: Vec<&str> = text.lines().collect();
            let first = start_line.unwrap_or(1);
            let last = end_line.unwrap_or(lines.len()).max(first - 1);

            let mut out = String::new();
            let mut shown = 0usize;
            for (idx, line) in lines.iter().enumerate() {
                let number = idx + 1;
                if number < first {
                    continue;
                }
                if number > last {
                    break;
                }
                out.push_str(&format!("{number:>6}| {line}\n"));
                shown += 1;
            }
            if truncated {
                out.push_str("... [output truncated at 64 KiB; read later parts with start_line]\n");
            }

            Ok(ToolOutcome { ok: true, summary: format!("read {shown} lines from {path_raw}"), output: out, diff: None })
        })
    }
}

fn is_char_boundary(bytes: &[u8], index: usize) -> bool {
    bytes.get(index).is_none_or(|b| (b & 0xC0) != 0x80)
}

// ---------------------------------------------------------------------------
// Düzenleme planları (yazmadan önce hesaplanır)
// ---------------------------------------------------------------------------

fn read_optional(abs: &Path) -> Result<Option<String>, AgentError> {
    match std::fs::read_to_string(abs) {
        Ok(text) => Ok(Some(text)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(AgentError::from(e)),
    }
}

pub fn plan_write(workspace: &Path, args: &Value) -> Result<Vec<PlannedEdit>, AgentError> {
    let path = arg_str(args, "path")?;
    let content = arg_str(args, "content")?;
    let abs = resolve_workspace_path(workspace, path)?;
    if abs.is_dir() {
        return Err(AgentError::Tool(format!("{path} is a directory")));
    }
    let old = read_optional(&abs)?;
    Ok(vec![PlannedEdit { path: path.to_string(), abs, old, new: Some(content.to_string()) }])
}

/// Tek bir değiştirme: önce birebir, bulunamazsa boşluk farklarını tolere eden eşleme.
fn replace_text(current: &str, old: &str, new: &str, all: bool, path: &str) -> Result<String, AgentError> {
    if old.is_empty() {
        return Err(AgentError::Tool("old_text must not be empty".into()));
    }
    let count = current.matches(old).count();
    match (count, all) {
        (0, _) => replace_lines_once(current, old, new).map_err(|e| AgentError::Tool(format!("{path}: {e}"))),
        (1, _) | (_, true) => Ok(current.replace(old, new)),
        (n, false) => Err(AgentError::Tool(format!(
            "{path}: old_text matches {n} times; include more surrounding lines or set replace_all"
        ))),
    }
}

pub fn plan_edit(workspace: &Path, args: &Value) -> Result<Vec<PlannedEdit>, AgentError> {
    let path = arg_str(args, "path")?;
    let abs = resolve_workspace_path(workspace, path)?;
    let current = std::fs::read_to_string(&abs).map_err(|e| AgentError::Tool(format!("{path}: {e}")))?;
    let updated = replace_text(&current, arg_str(args, "old_text")?, arg_str(args, "new_text")?, arg_bool(args, "replace_all"), path)?;
    Ok(vec![PlannedEdit { path: path.to_string(), abs, old: Some(current), new: Some(updated) }])
}

pub fn plan_multi_edit(workspace: &Path, args: &Value) -> Result<Vec<PlannedEdit>, AgentError> {
    let path = arg_str(args, "path")?;
    let abs = resolve_workspace_path(workspace, path)?;
    let edits = args
        .get("edits")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .ok_or_else(|| AgentError::Tool("multi_edit requires a non-empty 'edits' array".into()))?;
    let original = read_optional(&abs)?;
    let mut text = original.clone().unwrap_or_default();
    for (i, edit) in edits.iter().enumerate() {
        let old = arg_str(edit, "old_text")?;
        let new = arg_str(edit, "new_text")?;
        // Yeni dosya: ilk düzenlemede boş old_text içeriği oluşturur.
        text = if original.is_none() && i == 0 && old.is_empty() {
            new.to_string()
        } else {
            replace_text(&text, old, new, arg_bool(edit, "replace_all"), &format!("{path} (edit {})", i + 1))?
        };
    }
    Ok(vec![PlannedEdit { path: path.to_string(), abs, old: original, new: Some(text) }])
}

// ---------------------------------------------------------------------------
// write_file / edit_file / multi_edit
// ---------------------------------------------------------------------------

macro_rules! edit_tool {
    ($ty:ident, $name:literal, $plan:path, $desc:expr, $schema:expr) => {
        pub struct $ty;

        impl Tool for $ty {
            fn name(&self) -> &str {
                $name
            }
            fn description(&self) -> &str {
                $desc
            }
            fn parameters_schema(&self) -> Value {
                $schema
            }
            fn is_mutating(&self) -> bool {
                true
            }
            fn execute<'a>(
                &'a self,
                args: Value,
                ctx: ToolContext,
            ) -> Pin<Box<dyn Future<Output = Result<ToolOutcome, AgentError>> + Send + 'a>> {
                Box::pin(async move {
                    let mut edits = $plan(&ctx.workspace, &args)?;
                    edits.retain(|e| e.old != e.new);
                    if edits.is_empty() {
                        return Ok(ToolOutcome { ok: true, summary: "no changes".into(), output: "File already has this content.".into(), diff: None });
                    }
                    commit_and_format(&ctx.workspace, &mut edits)
                })
            }
        }
    };
}

edit_tool!(
    WriteFile,
    "write_file",
    plan_write,
    "Create or overwrite a file in the workspace, creating parent directories as needed. \
     Prefer edit_file / multi_edit for changes to existing files.",
    json!({
        "type": "object",
        "properties": {
            "path": { "type": "string", "description": "File path relative to workspace." },
            "content": { "type": "string", "description": "Full new file content." },
        },
        "required": ["path", "content"],
    })
);

edit_tool!(
    EditFile,
    "edit_file",
    plan_edit,
    "Replace text in a workspace file. old_text must match exactly once (indentation differences are tolerated); \
     set replace_all to change every occurrence. Read the file first.",
    json!({
        "type": "object",
        "properties": {
            "path": { "type": "string", "description": "File path relative to workspace." },
            "old_text": { "type": "string", "description": "Text to replace, with enough surrounding lines to be unique." },
            "new_text": { "type": "string", "description": "Replacement text." },
            "replace_all": { "type": "boolean", "description": "Replace every occurrence (default false)." },
        },
        "required": ["path", "old_text", "new_text"],
    })
);

edit_tool!(
    MultiEdit,
    "multi_edit",
    plan_multi_edit,
    "Apply several replacements to one file in order, atomically (all succeed or nothing changes). \
     Each edit sees the result of the previous one. To create a file, use a first edit with empty old_text.",
    json!({
        "type": "object",
        "properties": {
            "path": { "type": "string", "description": "File path relative to workspace." },
            "edits": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "old_text": { "type": "string" },
                        "new_text": { "type": "string" },
                        "replace_all": { "type": "boolean" }
                    },
                    "required": ["old_text", "new_text"]
                }
            }
        },
        "required": ["path", "edits"],
    })
);

// ---------------------------------------------------------------------------
// list_dir
// ---------------------------------------------------------------------------

pub struct ListDir;

impl Tool for ListDir {
    fn name(&self) -> &str {
        "list_dir"
    }

    fn description(&self) -> &str {
        "List workspace files recursively, honoring .gitignore. At most 500 entries; use max_depth for an overview."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Directory relative to workspace (default: workspace root)." },
                "max_depth": { "type": "integer", "description": "Maximum recursion depth (1 = direct children)." },
                "include_ignored": { "type": "boolean", "description": "Also list gitignored files (default false)." },
            },
        })
    }

    fn is_mutating(&self) -> bool {
        false
    }

    fn execute<'a>(
        &'a self,
        args: Value,
        ctx: ToolContext,
    ) -> Pin<Box<dyn Future<Output = Result<ToolOutcome, AgentError>> + Send + 'a>> {
        Box::pin(async move {
            let path_raw = opt_path(&args).to_string();
            let root = resolve_workspace_path(&ctx.workspace, &path_raw)?;
            if !root.is_dir() {
                return Err(AgentError::Tool(format!("not a directory: {path_raw}")));
            }
            let depth = arg_usize(&args, "max_depth").filter(|d| *d > 0);
            let include = arg_bool(&args, "include_ignored");
            let (entries, truncated) = blocking(move || {
                let mut out = Vec::new();
                let mut truncated = false;
                for entry in walker(&root, include, depth).flatten().filter(|e| e.depth() > 0) {
                    if out.len() >= LIST_MAX_ENTRIES {
                        truncated = true;
                        break;
                    }
                    let rel = relative(&root, entry.path());
                    out.push(if entry.file_type().is_some_and(|t| t.is_dir()) { format!("{rel}/") } else { rel });
                }
                (out, truncated)
            })
            .await?;
            let mut out = entries.join("\n");
            if truncated {
                out.push_str(&format!("\n... [truncated at {LIST_MAX_ENTRIES} entries; narrow the path or set max_depth]"));
            }
            Ok(ToolOutcome { ok: true, summary: format!("listed {} entries under {path_raw}", entries.len()), output: out, diff: None })
        })
    }
}

// ---------------------------------------------------------------------------
// grep
// ---------------------------------------------------------------------------

pub struct Grep;

struct GrepQuery {
    regex: regex::Regex,
    glob: Option<globset::GlobMatcher>,
    context: usize,
    mode: String,
    max: usize,
    include_ignored: bool,
}

fn run_grep(root: &Path, q: &GrepQuery) -> (Vec<String>, usize, bool) {
    let mut out = Vec::new();
    let mut total = 0usize;
    let mut truncated = false;
    let files = walker(root, q.include_ignored, None)
        .flatten()
        .filter(|e| e.file_type().is_some_and(|t| t.is_file()));
    for entry in files {
        let rel = relative(root, entry.path());
        if q.glob.as_ref().is_some_and(|g| !g.is_match(&rel) && !g.is_match(entry.file_name())) {
            continue;
        }
        if entry.metadata().map(|m| m.len()).unwrap_or(0) > GREP_MAX_FILE_BYTES {
            continue;
        }
        let Ok(bytes) = std::fs::read(entry.path()) else { continue };
        if looks_binary(&bytes) {
            continue;
        }
        let text = String::from_utf8_lossy(&bytes);
        let lines: Vec<&str> = text.lines().collect();
        let hits: Vec<usize> = lines.iter().enumerate().filter(|(_, l)| q.regex.is_match(l)).map(|(i, _)| i).collect();
        if hits.is_empty() {
            continue;
        }
        total += hits.len();
        if out.len() >= q.max {
            truncated = true;
            continue;
        }
        match q.mode.as_str() {
            "files" => out.push(rel),
            "count" => out.push(format!("{rel}: {}", hits.len())),
            _ => {
                let mut last_shown: Option<usize> = None;
                for &hit in &hits {
                    if out.len() >= q.max {
                        truncated = true;
                        break;
                    }
                    let from = hit.saturating_sub(q.context);
                    let to = (hit + q.context).min(lines.len() - 1);
                    if q.context > 0 && last_shown.is_some_and(|l| from > l + 1) {
                        out.push("--".into());
                    }
                    let start = from.max(last_shown.map_or(0, |l| l + 1));
                    for (n, text) in lines.iter().enumerate().take(to + 1).skip(start) {
                        let sep = if n == hit { ':' } else { '-' };
                        let line: String = text.chars().take(GREP_LINE_CHARS).collect();
                        out.push(format!("{rel}{sep}{}{sep} {line}", n + 1));
                    }
                    last_shown = Some(to);
                }
            }
        }
    }
    (out, total, truncated)
}

impl Tool for Grep {
    fn name(&self) -> &str {
        "grep"
    }

    fn description(&self) -> &str {
        "Search file contents with a regular expression (Rust regex syntax), honoring .gitignore and skipping \
         binary files. Output modes: content (path:line: text), files (matching paths), count (matches per file)."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "pattern": { "type": "string", "description": "Regular expression. Escape regex characters, or set literal=true." },
                "path": { "type": "string", "description": "Directory to search (default: workspace root)." },
                "glob": { "type": "string", "description": "Only search files matching this glob, e.g. *.rs or src/**/*.ts" },
                "literal": { "type": "boolean", "description": "Treat pattern as plain text." },
                "case_insensitive": { "type": "boolean" },
                "context_lines": { "type": "integer", "description": "Lines of context around each match (content mode)." },
                "output": { "type": "string", "enum": ["content", "files", "count"] },
                "max_results": { "type": "integer", "description": "Default 200." },
                "include_ignored": { "type": "boolean", "description": "Also search gitignored files." },
            },
            "required": ["pattern"],
        })
    }

    fn is_mutating(&self) -> bool {
        false
    }

    fn execute<'a>(
        &'a self,
        args: Value,
        ctx: ToolContext,
    ) -> Pin<Box<dyn Future<Output = Result<ToolOutcome, AgentError>> + Send + 'a>> {
        Box::pin(async move {
            let pattern = arg_str(&args, "pattern")?.to_string();
            let source = if arg_bool(&args, "literal") { regex::escape(&pattern) } else { pattern.clone() };
            let regex = regex::RegexBuilder::new(&source)
                .case_insensitive(arg_bool(&args, "case_insensitive"))
                .size_limit(1 << 22)
                .build()
                .map_err(|e| AgentError::Tool(format!("invalid regex: {e}. Set literal=true to search plain text.")))?;
            let glob = match args.get("glob").and_then(Value::as_str).filter(|g| !g.trim().is_empty()) {
                Some(g) => Some(globset::Glob::new(g).map_err(|e| AgentError::Tool(format!("invalid glob: {e}")))?.compile_matcher()),
                None => None,
            };
            let query = GrepQuery {
                regex,
                glob,
                context: arg_usize(&args, "context_lines").unwrap_or(0).min(10),
                mode: args.get("output").and_then(Value::as_str).unwrap_or("content").to_string(),
                max: arg_usize(&args, "max_results").unwrap_or(200).clamp(1, 2000),
                include_ignored: arg_bool(&args, "include_ignored"),
            };
            let root = resolve_workspace_path(&ctx.workspace, opt_path(&args))?;
            let (lines, total, truncated) = blocking(move || run_grep(&root, &query)).await?;
            let mut out = lines.join("\n");
            if truncated {
                out.push_str(&format!("\n... [{total} matches in total; showing the first results. Narrow with path or glob]"));
            }
            if total == 0 {
                out = "No matches.".into();
            }
            Ok(ToolOutcome { ok: true, summary: format!("{total} matches for /{pattern}/"), output: out, diff: None })
        })
    }
}

// ---------------------------------------------------------------------------
// glob
// ---------------------------------------------------------------------------

pub struct Glob;

impl Tool for Glob {
    fn name(&self) -> &str {
        "glob"
    }

    fn description(&self) -> &str {
        "Find files by name pattern (e.g. **/*.rs, src/**/test_*.py), honoring .gitignore. \
         Newest files first, at most 500."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "pattern": { "type": "string", "description": "Glob pattern relative to path." },
                "path": { "type": "string", "description": "Directory to search (default: workspace root)." },
                "include_ignored": { "type": "boolean" },
            },
            "required": ["pattern"],
        })
    }

    fn is_mutating(&self) -> bool {
        false
    }

    fn execute<'a>(
        &'a self,
        args: Value,
        ctx: ToolContext,
    ) -> Pin<Box<dyn Future<Output = Result<ToolOutcome, AgentError>> + Send + 'a>> {
        Box::pin(async move {
            let pattern = arg_str(&args, "pattern")?.to_string();
            let matcher = globset::GlobBuilder::new(&pattern)
                .literal_separator(pattern.contains('/'))
                .build()
                .map_err(|e| AgentError::Tool(format!("invalid glob: {e}")))?
                .compile_matcher();
            let root = resolve_workspace_path(&ctx.workspace, opt_path(&args))?;
            let include = arg_bool(&args, "include_ignored");
            let (found, total) = blocking(move || {
                let mut found: Vec<(std::time::SystemTime, String)> = walker(&root, include, None)
                    .flatten()
                    .filter(|e| e.file_type().is_some_and(|t| t.is_file()))
                    .filter_map(|e| {
                        let rel = relative(&root, e.path());
                        matcher.is_match(&rel).then(|| {
                            (e.metadata().ok().and_then(|m| m.modified().ok()).unwrap_or(std::time::UNIX_EPOCH), rel)
                        })
                    })
                    .collect();
                let total = found.len();
                found.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                found.truncate(LIST_MAX_ENTRIES);
                (found.into_iter().map(|(_, p)| p).collect::<Vec<String>>(), total)
            })
            .await?;
            let mut out = found.join("\n");
            if total > found.len() {
                out.push_str(&format!("\n... [{total} files matched; showing {}]", found.len()));
            }
            if total == 0 {
                out = "No files matched.".into();
            }
            Ok(ToolOutcome { ok: true, summary: format!("{total} files match {pattern}"), output: out, diff: None })
        })
    }
}

// ---------------------------------------------------------------------------
// Testler
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::test_context;
    use serde_json::json;
    use std::path::PathBuf;

    fn temp_workspace(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("codeagent-fs-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp workspace");
        dir
    }

    fn ctx(ws: &Path) -> ToolContext {
        test_context(ws).0
    }

    #[tokio::test]
    async fn read_file_returns_numbered_lines_and_respects_range() {
        let ws = temp_workspace("read");
        std::fs::write(ws.join("a.txt"), "one\ntwo\nthree\nfour\n").expect("write");
        let outcome = ReadFile
            .execute(json!({"path": "a.txt", "start_line": 2, "end_line": 3}), ctx(&ws))
            .await
            .expect("read ok");
        assert!(outcome.output.contains("2| two"));
        assert!(outcome.output.contains("3| three"));
        assert!(!outcome.output.contains("one"));
        assert!(!outcome.output.contains("four"));
    }

    #[tokio::test]
    async fn read_file_rejects_outside_workspace() {
        let ws = temp_workspace("read-esc");
        let err = ReadFile.execute(json!({"path": "../secret.txt"}), ctx(&ws)).await.expect_err("must reject");
        assert!(matches!(err, AgentError::PathOutsideWorkspace(_)));
    }

    #[tokio::test]
    async fn write_file_creates_parents_and_emits_diff() {
        let ws = temp_workspace("write");
        let outcome = WriteFile
            .execute(json!({"path": "src/deep/n.txt", "content": "hello\nworld\n"}), ctx(&ws))
            .await
            .expect("write ok");
        assert_eq!(std::fs::read_to_string(ws.join("src/deep/n.txt")).expect("read back"), "hello\nworld\n");
        let diff = outcome.diff.expect("diff present");
        assert!(diff.contains("+hello") && diff.contains("+world"));
        assert!(outcome.summary.contains("(+2 -0)"), "{}", outcome.summary);
    }

    #[tokio::test]
    async fn edit_file_replaces_unique_match_and_emits_diff() {
        let ws = temp_workspace("edit");
        std::fs::write(ws.join("f.txt"), "alpha\nbeta\ngamma\n").expect("write");
        let outcome = EditFile
            .execute(json!({"path": "f.txt", "old_text": "beta", "new_text": "BETA"}), ctx(&ws))
            .await
            .expect("edit ok");
        assert_eq!(std::fs::read_to_string(ws.join("f.txt")).expect("read back"), "alpha\nBETA\ngamma\n");
        assert!(outcome.diff.expect("diff").contains("+BETA"));
    }

    #[tokio::test]
    async fn edit_file_rejects_missing_and_ambiguous_matches() {
        let ws = temp_workspace("edit-fail");
        std::fs::write(ws.join("f.txt"), "x\nx\nx\n").expect("write");
        let err = EditFile.execute(json!({"path": "f.txt", "old_text": "nope", "new_text": "y"}), ctx(&ws)).await;
        assert!(matches!(err, Err(AgentError::Tool(_))));
        let err = EditFile.execute(json!({"path": "f.txt", "old_text": "x", "new_text": "y"}), ctx(&ws)).await;
        assert!(matches!(err, Err(AgentError::Tool(_))));
        assert_eq!(std::fs::read_to_string(ws.join("f.txt")).expect("read"), "x\nx\nx\n");
        // replace_all hepsini değiştirir.
        EditFile.execute(json!({"path": "f.txt", "old_text": "x", "new_text": "y", "replace_all": true}), ctx(&ws)).await.unwrap();
        assert_eq!(std::fs::read_to_string(ws.join("f.txt")).expect("read"), "y\ny\ny\n");
    }

    #[tokio::test]
    async fn edit_file_tolerates_indentation_drift() {
        let ws = temp_workspace("edit-loose");
        std::fs::write(ws.join("f.rs"), "fn a() {\n        call();\n}\n").expect("write");
        EditFile
            .execute(json!({"path": "f.rs", "old_text": "\tcall();", "new_text": "        other();"}), ctx(&ws))
            .await
            .expect("loose match");
        assert_eq!(std::fs::read_to_string(ws.join("f.rs")).unwrap(), "fn a() {\n        other();\n}\n");
    }

    #[tokio::test]
    async fn multi_edit_is_atomic() {
        let ws = temp_workspace("multi");
        std::fs::write(ws.join("m.txt"), "one two three\n").expect("write");
        let ok = json!({"path": "m.txt", "edits": [
            {"old_text": "one", "new_text": "1"}, {"old_text": "1 two", "new_text": "1 2"}]});
        MultiEdit.execute(ok, ctx(&ws)).await.expect("multi ok");
        assert_eq!(std::fs::read_to_string(ws.join("m.txt")).unwrap(), "1 2 three\n");
        let bad = json!({"path": "m.txt", "edits": [
            {"old_text": "three", "new_text": "3"}, {"old_text": "missing", "new_text": "x"}]});
        assert!(MultiEdit.execute(bad, ctx(&ws)).await.is_err());
        assert_eq!(std::fs::read_to_string(ws.join("m.txt")).unwrap(), "1 2 three\n");
        let create = json!({"path": "n/new.txt", "edits": [{"old_text": "", "new_text": "fresh\n"}]});
        MultiEdit.execute(create, ctx(&ws)).await.expect("create");
        assert_eq!(std::fs::read_to_string(ws.join("n/new.txt")).unwrap(), "fresh\n");
    }

    #[tokio::test]
    async fn list_dir_honors_gitignore() {
        let ws = temp_workspace("list");
        std::fs::create_dir_all(ws.join(".git")).expect("mkdir");
        std::fs::write(ws.join(".git/config"), "x").expect("write");
        std::fs::create_dir_all(ws.join("target")).expect("mkdir");
        std::fs::write(ws.join("target/bin"), "x").expect("write");
        std::fs::create_dir_all(ws.join("dist")).expect("mkdir");
        std::fs::write(ws.join("dist/app.js"), "x").expect("write");
        std::fs::write(ws.join(".gitignore"), "dist/\n").expect("write");
        std::fs::write(ws.join(IGNORE_FILE), "secret.txt\n").expect("write");
        std::fs::write(ws.join("secret.txt"), "x").expect("write");
        std::fs::write(ws.join("keep.txt"), "x").expect("write");
        std::fs::create_dir_all(ws.join("sub")).expect("mkdir");
        std::fs::write(ws.join("sub/also.txt"), "x").expect("write");

        let out = ListDir.execute(json!({}), ctx(&ws)).await.expect("list ok").output;
        assert!(out.contains("keep.txt") && out.contains("sub/also.txt") && out.contains(".gitignore"));
        for hidden in [".git/", "target", "dist", "secret.txt"] {
            assert!(!out.contains(hidden), "{hidden} leaked:\n{out}");
        }
        let all = ListDir.execute(json!({"include_ignored": true}), ctx(&ws)).await.unwrap().output;
        assert!(all.contains("dist/app.js") && !all.contains(".git/"));
        let shallow = ListDir.execute(json!({"max_depth": 1}), ctx(&ws)).await.unwrap().output;
        assert!(shallow.contains("sub/") && !shallow.contains("sub/also.txt"));
    }

    #[tokio::test]
    async fn grep_supports_regex_glob_context_and_modes() {
        let ws = temp_workspace("grep");
        std::fs::write(ws.join("a.rs"), "fn alpha() {}\nlet x = 1;\nfn beta() {}\n").expect("write");
        std::fs::write(ws.join("b.txt"), "fn gamma\n").expect("write");
        std::fs::create_dir_all(ws.join("target")).expect("mkdir");
        std::fs::write(ws.join("target/c.rs"), "fn hidden() {}\n").expect("write");

        let out = Grep.execute(json!({"pattern": r"fn \w+\(", "glob": "*.rs"}), ctx(&ws)).await.unwrap().output;
        assert!(out.contains("a.rs:1: fn alpha() {}") && out.contains("a.rs:3: fn beta() {}"), "{out}");
        assert!(!out.contains("gamma") && !out.contains("hidden"));

        let out = Grep.execute(json!({"pattern": "let", "context_lines": 1}), ctx(&ws)).await.unwrap().output;
        assert!(out.contains("a.rs-1- fn alpha") && out.contains("a.rs:2: let x") && out.contains("a.rs-3- fn beta"), "{out}");

        let out = Grep.execute(json!({"pattern": "FN", "case_insensitive": true, "output": "count"}), ctx(&ws)).await.unwrap().output;
        assert!(out.contains("a.rs: 2") && out.contains("b.txt: 1"), "{out}");

        let out = Grep.execute(json!({"pattern": "alpha()", "literal": true, "output": "files"}), ctx(&ws)).await.unwrap().output;
        assert_eq!(out.trim(), "a.rs");
        assert!(Grep.execute(json!({"pattern": "("}), ctx(&ws)).await.is_err());
    }

    #[tokio::test]
    async fn glob_finds_files_by_pattern() {
        let ws = temp_workspace("glob");
        std::fs::create_dir_all(ws.join("src/deep")).expect("mkdir");
        std::fs::write(ws.join("src/a.rs"), "").unwrap();
        std::fs::write(ws.join("src/deep/b.rs"), "").unwrap();
        std::fs::write(ws.join("README.md"), "").unwrap();
        let out = Glob.execute(json!({"pattern": "**/*.rs"}), ctx(&ws)).await.unwrap().output;
        assert!(out.contains("src/a.rs") && out.contains("src/deep/b.rs") && !out.contains("README"));
        let out = Glob.execute(json!({"pattern": "src/*.rs"}), ctx(&ws)).await.unwrap().output;
        assert!(out.contains("src/a.rs") && !out.contains("deep"), "{out}");
        let out = Glob.execute(json!({"pattern": "*.md"}), ctx(&ws)).await.unwrap().output;
        assert_eq!(out.trim(), "README.md");
    }
}
