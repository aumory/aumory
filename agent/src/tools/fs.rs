//! Built-in filesystem tools: read_file, write_file, edit_file, list_dir,
//! search_files. All paths are guarded to stay inside the workspace.

use std::future::Future;
use std::path::Path;
use std::pin::Pin;

use serde_json::{json, Value};

use super::{make_unified_diff, resolve_workspace_path, Tool, ToolContext};
use crate::types::{AgentError, ToolOutcome};

/// Hard read bound for read_file output.
const READ_LIMIT_BYTES: usize = 64 * 1024;
/// Entry cap for list_dir.
const LIST_MAX_ENTRIES: usize = 500;
/// Directories never descended into.
const IGNORED_DIRS: [&str; 3] = [".git", "target", "node_modules"];
fn arg_str<'a>(args: &'a Value, key: &str) -> Result<&'a str, AgentError> {
    args.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| AgentError::Tool(format!("missing or invalid '{key}' argument")))
}

fn arg_usize(args: &Value, key: &str) -> Option<usize> {
    args.get(key).and_then(Value::as_u64).map(|v| v as usize)
}

fn relative(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

fn is_ignored(name: &str) -> bool {
    IGNORED_DIRS.contains(&name)
}

/// Read child entries of `dir` sorted by name, skipping ignored directories.
fn read_children(dir: &Path) -> Result<Vec<std::fs::DirEntry>, AgentError> {
    let mut entries: Vec<std::fs::DirEntry> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .filter(|e| !is_ignored(&e.file_name().to_string_lossy()))
        .collect();
    entries.sort_by_key(|e| e.file_name());
    Ok(entries)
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
                out.push_str("... [output truncated at 64 KiB]\n");
            }

            Ok(ToolOutcome {
                ok: true,
                summary: format!("read {shown} lines from {path_raw}"),
                output: out,
                diff: None,
            })
        })
    }
}

fn is_char_boundary(bytes: &[u8], index: usize) -> bool {
    bytes.get(index).is_none_or(|b| (b & 0xC0) != 0x80)
}

// ---------------------------------------------------------------------------
// write_file
// ---------------------------------------------------------------------------

pub struct WriteFile;

impl Tool for WriteFile {
    fn name(&self) -> &str {
        "write_file"
    }

    fn description(&self) -> &str {
        "Create or overwrite a file in the workspace, creating parent \
         directories as needed. Emits a unified diff."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "File path relative to workspace." },
                "content": { "type": "string", "description": "Full new file content." },
            },
            "required": ["path", "content"],
        })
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
            let path_raw = arg_str(&args, "path")?;
            let content = arg_str(&args, "content")?;
            let path = resolve_workspace_path(&ctx.workspace, path_raw)?;

            let old = match std::fs::read_to_string(&path) {
                Ok(text) => text,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
                Err(e) => return Err(AgentError::from(e)),
            };

            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&path, content)?;

            let diff = make_unified_diff(path_raw, &old, content);
            let verb = if old.is_empty() { "created" } else { "overwrote" };
            Ok(ToolOutcome {
                ok: true,
                summary: format!("{verb} {path_raw} ({} bytes)", content.len()),
                output: format!("{path_raw}: {verb}"),
                diff: Some(diff),
            })
        })
    }
}

// ---------------------------------------------------------------------------
// edit_file
// ---------------------------------------------------------------------------

pub struct EditFile;

impl Tool for EditFile {
    fn name(&self) -> &str {
        "edit_file"
    }

    fn description(&self) -> &str {
        "Exact search-and-replace edit of a workspace file. Fails safely \
         when old_text is missing or matches more than once. Emits a diff."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "File path relative to workspace." },
                "old_text": { "type": "string", "description": "Exact text to replace; must match exactly once." },
                "new_text": { "type": "string", "description": "Replacement text." },
            },
            "required": ["path", "old_text", "new_text"],
        })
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
            let path_raw = arg_str(&args, "path")?;
            let old_text = arg_str(&args, "old_text")?;
            let new_text = arg_str(&args, "new_text")?;
            let path = resolve_workspace_path(&ctx.workspace, path_raw)?;

            let current = std::fs::read_to_string(&path)?;
            let matches = current.matches(old_text).count();
            if matches == 0 {
                return Err(AgentError::Tool(format!(
                    "old_text not found in {path_raw}"
                )));
            }
            if matches > 1 {
                return Err(AgentError::Tool(format!(
                    "old_text matches {matches} times in {path_raw}; provide more context"
                )));
            }

            let updated = current.replacen(old_text, new_text, 1);
            std::fs::write(&path, &updated)?;

            let diff = make_unified_diff(path_raw, &current, &updated);
            Ok(ToolOutcome {
                ok: true,
                summary: format!("edited {path_raw}"),
                output: format!("{path_raw}: replaced 1 occurrence"),
                diff: Some(diff),
            })
        })
    }
}

// ---------------------------------------------------------------------------
// list_dir
// ---------------------------------------------------------------------------

pub struct ListDir;

impl Tool for ListDir {
    fn name(&self) -> &str {
        "list_dir"
    }

    fn description(&self) -> &str {
        "Recursively list workspace files, skipping .git, target and \
         node_modules. At most 500 entries."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Directory relative to workspace (default: workspace root)." },
                "max_depth": { "type": "integer", "description": "Maximum recursion depth (default: unlimited within entry cap)." },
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
            let path_raw = args
                .get("path")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|p| !p.is_empty())
                .unwrap_or(".");
            let root = resolve_workspace_path(&ctx.workspace, path_raw)?;
            let max_depth = arg_usize(&args, "max_depth");

            let mut entries = Vec::new();
            let mut truncated = false;
            walk_dir(&root, &root, 0, max_depth, &mut entries, &mut truncated)?;

            let mut out = String::new();
            for entry in &entries {
                out.push_str(entry);
                out.push('\n');
            }
            if truncated {
                out.push_str(&format!("... [truncated at {LIST_MAX_ENTRIES} entries]\n"));
            }

            Ok(ToolOutcome {
                ok: true,
                summary: format!("listed {} entries under {path_raw}", entries.len()),
                output: out,
                diff: None,
            })
        })
    }
}

fn walk_dir(
    root: &Path,
    dir: &Path,
    depth: usize,
    max_depth: Option<usize>,
    entries: &mut Vec<String>,
    truncated: &mut bool,
) -> Result<(), AgentError> {
    if entries.len() >= LIST_MAX_ENTRIES {
        *truncated = true;
        return Ok(());
    }
    if let Some(limit) = max_depth {
        if depth >= limit {
            return Ok(());
        }
    }
    if !dir.is_dir() {
        return Err(AgentError::Tool(format!(
            "not a directory: {}",
            relative(root, dir)
        )));
    }
    for entry in read_children(dir)? {
        if entries.len() >= LIST_MAX_ENTRIES {
            *truncated = true;
            break;
        }
        let path = entry.path();
        let name = relative(root, &path);
        if path.is_dir() {
            entries.push(format!("{name}/"));
            walk_dir(root, &path, depth + 1, max_depth, entries, truncated)?;
        } else {
            entries.push(name);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// search_files
// ---------------------------------------------------------------------------

pub struct SearchFiles;

impl Tool for SearchFiles {
    fn name(&self) -> &str {
        "search_files"
    }

    fn description(&self) -> &str {
        "Case-sensitive substring search across workspace text files, \
         skipping .git, target, node_modules and binary files. Returns \
         path:line: text matches."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "pattern": { "type": "string", "description": "Literal substring to find (case-sensitive)." },
                "path": { "type": "string", "description": "Directory to search (default: workspace root)." },
                "max_matches": { "type": "integer", "description": "Stop after this many matches (default: 200)." },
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
            let pattern = arg_str(&args, "pattern")?;
            let path_raw = args
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or(".");
            let max_matches = arg_usize(&args, "max_matches").unwrap_or(200);
            let root = resolve_workspace_path(&ctx.workspace, path_raw)?;

            let mut matches = Vec::new();
            let mut truncated = false;
            search_dir(&root, &root, pattern, max_matches, &mut matches, &mut truncated)?;

            let mut out = String::new();
            for m in &matches {
                out.push_str(m);
                out.push('\n');
            }
            if truncated {
                out.push_str("... [truncated]\n");
            }

            Ok(ToolOutcome {
                ok: true,
                summary: format!("found {} matches for '{pattern}'", matches.len()),
                output: out,
                diff: None,
            })
        })
    }
}

fn looks_binary(bytes: &[u8]) -> bool {
    bytes.iter().take(8192).any(|b| *b == 0)
}

fn search_dir(
    root: &Path,
    dir: &Path,
    pattern: &str,
    max_matches: usize,
    matches: &mut Vec<String>,
    truncated: &mut bool,
) -> Result<(), AgentError> {
    if matches.len() >= max_matches {
        *truncated = true;
        return Ok(());
    }
    if !dir.is_dir() {
        return Ok(());
    }
    for entry in read_children(dir)? {
        if matches.len() >= max_matches {
            *truncated = true;
            break;
        }
        let path = entry.path();
        if path.is_dir() {
            search_dir(root, &path, pattern, max_matches, matches, truncated)?;
        } else {
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            if looks_binary(&bytes) {
                continue;
            }
            let Ok(text) = String::from_utf8(bytes) else {
                continue;
            };
            let rel = relative(root, &path);
            for (idx, line) in text.lines().enumerate() {
                if line.contains(pattern) {
                    matches.push(format!("{rel}:{}: {line}", idx + 1));
                    if matches.len() >= max_matches {
                        *truncated = true;
                        break;
                    }
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use crate::tools::test_context;
    use serde_json::json;

    fn temp_workspace(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "codeagent-fs-test-{tag}-{}",
            std::process::id()
        ));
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
        assert!(outcome.ok);
        assert!(outcome.output.contains("2| two"));
        assert!(outcome.output.contains("3| three"));
        assert!(!outcome.output.contains("one"));
        assert!(!outcome.output.contains("four"));
    }

    #[tokio::test]
    async fn read_file_rejects_outside_workspace() {
        let ws = temp_workspace("read-esc");
        let err = ReadFile
            .execute(json!({"path": "../secret.txt"}), ctx(&ws))
            .await
            .expect_err("must reject");
        assert!(matches!(err, AgentError::PathOutsideWorkspace(_)));
    }

    #[tokio::test]
    async fn write_file_creates_parents_and_emits_diff() {
        let ws = temp_workspace("write");
        let outcome = WriteFile
            .execute(
                json!({"path": "src/deep/n.txt", "content": "hello\nworld\n"}),
                ctx(&ws),
            )
            .await
            .expect("write ok");
        assert!(outcome.ok);
        assert_eq!(
            std::fs::read_to_string(ws.join("src/deep/n.txt")).expect("read back"),
            "hello\nworld\n"
        );
        let diff = outcome.diff.expect("diff present");
        assert!(diff.contains("+hello"));
        assert!(diff.contains("+world"));
    }

    #[tokio::test]
    async fn edit_file_replaces_unique_match_and_emits_diff() {
        let ws = temp_workspace("edit");
        std::fs::write(ws.join("f.txt"), "alpha\nbeta\ngamma\n").expect("write");

        let outcome = EditFile
            .execute(
                json!({"path": "f.txt", "old_text": "beta", "new_text": "BETA"}),
                ctx(&ws),
            )
            .await
            .expect("edit ok");
        assert!(outcome.ok);
        assert_eq!(
            std::fs::read_to_string(ws.join("f.txt")).expect("read back"),
            "alpha\nBETA\ngamma\n"
        );
        assert!(outcome.diff.expect("diff").contains("+BETA"));
    }

    #[tokio::test]
    async fn edit_file_rejects_missing_and_ambiguous_matches() {
        let ws = temp_workspace("edit-fail");
        std::fs::write(ws.join("f.txt"), "x\nx\nx\n").expect("write");

        let err = EditFile
            .execute(
                json!({"path": "f.txt", "old_text": "nope", "new_text": "y"}),
                ctx(&ws),
            )
            .await
            .expect_err("missing match must fail");
        assert!(matches!(err, AgentError::Tool(_)));

        let err = EditFile
            .execute(
                json!({"path": "f.txt", "old_text": "x", "new_text": "y"}),
                ctx(&ws),
            )
            .await
            .expect_err("ambiguous match must fail");
        assert!(matches!(err, AgentError::Tool(_)));
        // File untouched after failed edits.
        assert_eq!(std::fs::read_to_string(ws.join("f.txt")).expect("read"), "x\nx\nx\n");
    }

    #[tokio::test]
    async fn list_dir_skips_ignored_and_caps_entries() {
        let ws = temp_workspace("list");
        std::fs::create_dir_all(ws.join(".git")).expect("mkdir");
        std::fs::write(ws.join(".git/config"), "x").expect("write");
        std::fs::create_dir_all(ws.join("target")).expect("mkdir");
        std::fs::write(ws.join("target/bin"), "x").expect("write");
        std::fs::write(ws.join("keep.txt"), "x").expect("write");
        std::fs::create_dir_all(ws.join("sub")).expect("mkdir");
        std::fs::write(ws.join("sub/also.txt"), "x").expect("write");

        let outcome = ListDir.execute(json!({}), ctx(&ws)).await.expect("list ok");
        assert!(outcome.output.contains("keep.txt"));
        assert!(outcome.output.contains("sub/also.txt"));
        assert!(!outcome.output.contains(".git"));
        assert!(!outcome.output.contains("target"));
    }

    #[tokio::test]
    async fn search_files_finds_substring_matches() {
        let ws = temp_workspace("search");
        std::fs::write(ws.join("a.txt"), "find me here\nnothing\nfind me too\n").expect("write");
        std::fs::create_dir_all(ws.join("target")).expect("mkdir");
        std::fs::write(ws.join("target/b.txt"), "find me ignored\n").expect("write");

        let outcome = SearchFiles
            .execute(json!({"pattern": "find me"}), ctx(&ws))
            .await
            .expect("search ok");
        assert!(outcome.output.contains("a.txt:1: find me here"));
        assert!(outcome.output.contains("a.txt:3: find me too"));
        assert!(!outcome.output.contains("target"));

        // Case-sensitive: no match for different case.
        let outcome = SearchFiles
            .execute(json!({"pattern": "FIND ME"}), ctx(&ws))
            .await
            .expect("search ok");
        assert!(outcome.output.trim().is_empty());
    }
}