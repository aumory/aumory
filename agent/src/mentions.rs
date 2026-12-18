//! `@` file mentions: autocomplete and prompt attachments.
//!
//! - Autocomplete (Pi/OpenCode style): fuzzy match over workspace files and
//!   folders. The scan is cached briefly so typing never re-walks the disk.
//! - Attachments (OpenCode style): when a prompt is sent, `@path`,
//!   `@path#L10-20` and `@"path with spaces"` are resolved inside the
//!   workspace. Files are attached with line numbers, folders as a listing.
//!   The visible text keeps a clean path, so models never copy `@` into tools.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::tools::resolve_workspace_path;

const IGNORED: [&str; 10] = [
    ".git", "target", "node_modules", ".codeagent", "dist", "build", ".next", ".gradle", ".venv", "__pycache__",
];
const SCAN_LIMIT: usize = 5000;
const CACHE_TTL: Duration = Duration::from_secs(5);
const MAX_MENTIONS: usize = 8;
const MAX_FILE_BYTES: usize = 64 * 1024;
const MAX_TOTAL_BYTES: usize = 192 * 1024;
const MAX_DIR_ENTRIES: usize = 200;

/// Wraps attached content in sent prompts; display code strips it again.
pub const ATTACHMENTS_OPEN: &str = "\n\n<attached_files>";
const ATTACHMENTS_CLOSE: &str = "</attached_files>";

// ---------------------------------------------------------------------------
// Autocomplete
// ---------------------------------------------------------------------------

type ScanCache = HashMap<PathBuf, (Instant, std::sync::Arc<Vec<String>>)>;
static SCAN_CACHE: Mutex<Option<ScanCache>> = Mutex::new(None);

/// Best workspace paths for `query`. Folders end with `/`.
pub fn suggest(workspace: &Path, query: &str, limit: usize) -> Vec<String> {
    let entries = scan(workspace);
    let q = query.trim().replace('\\', "/").to_ascii_lowercase();
    if q.is_empty() {
        return entries.iter().filter(|p| !p.ends_with('/')).take(limit).cloned().collect();
    }
    let mut scored: Vec<(i32, &String)> = entries
        .iter()
        .filter(|p| !(q.ends_with('/') && p.eq_ignore_ascii_case(&q))) // the folder being browsed
        .filter_map(|p| score(&q, p).map(|s| (s, p)))
        .collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.len().cmp(&b.1.len())).then(a.1.cmp(b.1)));
    scored.into_iter().take(limit.max(1)).map(|(_, p)| p.clone()).collect()
}

fn scan(workspace: &Path) -> std::sync::Arc<Vec<String>> {
    let mut guard = SCAN_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let cache = guard.get_or_insert_with(HashMap::new);
    if let Some((at, list)) = cache.get(workspace) {
        if at.elapsed() < CACHE_TTL {
            return list.clone();
        }
    }
    let mut out = Vec::new();
    walk(workspace, workspace, &mut out);
    let list = std::sync::Arc::new(out);
    cache.insert(workspace.to_path_buf(), (Instant::now(), list.clone()));
    list
}

fn walk(root: &Path, dir: &Path, out: &mut Vec<String>) {
    let Ok(read) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<_> = read
        .filter_map(Result::ok)
        .filter(|e| !IGNORED.contains(&e.file_name().to_string_lossy().as_ref()))
        .collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        if out.len() >= SCAN_LIMIT {
            return;
        }
        let path = entry.path();
        let rel = path.strip_prefix(root).unwrap_or(&path).to_string_lossy().replace('\\', "/");
        if entry.file_type().is_ok_and(|t| t.is_dir()) {
            out.push(format!("{rel}/"));
            walk(root, &path, out);
        } else {
            out.push(rel);
        }
    }
}

/// Higher is better: exact name > name prefix > name substring > path
/// substring > ordered subsequence with boundary bonuses.
fn score(q: &str, path: &str) -> Option<i32> {
    let hay = path.to_ascii_lowercase();
    let trimmed = hay.trim_end_matches('/');
    let name = trimmed.rsplit('/').next().unwrap_or(trimmed);
    if name == q || trimmed == q.trim_end_matches('/') {
        return Some(2000);
    }
    if name.starts_with(q) {
        return Some(1500 - (name.len() as i32).min(200));
    }
    if let Some(pos) = name.find(q) {
        return Some(1200 - (pos as i32 * 4).min(200));
    }
    if let Some(pos) = hay.find(q) {
        return Some(900 - (pos as i32 * 2).min(200));
    }
    let h = hay.as_bytes();
    let mut qi = q.bytes().peekable();
    let (mut streak, mut total) = (0i32, 0i32);
    for (i, &b) in h.iter().enumerate() {
        if qi.peek() == Some(&b) {
            qi.next();
            streak += 1;
            let boundary = i == 0 || matches!(h[i - 1], b'/' | b'_' | b'-' | b'.');
            total += 10 + streak * 4 + if boundary { 12 } else { 0 };
        } else {
            streak = 0;
        }
    }
    qi.peek().is_none().then_some(300 + total)
}

// ---------------------------------------------------------------------------
// Attachments
// ---------------------------------------------------------------------------

struct Mention {
    start: usize,
    end: usize,
    path: String,
    lines: Option<(usize, usize)>,
}

/// Resolve `@` mentions in a prompt and append their contents for the model.
/// Text without resolvable mentions is returned unchanged.
pub fn expand(workspace: &Path, text: &str) -> String {
    let mut body = text.to_string();
    let mut blocks = Vec::new();
    let mut seen = Vec::new();
    let mut budget = MAX_TOTAL_BYTES;
    // Walk backwards so byte offsets stay valid while replacing.
    for m in parse(text).into_iter().rev() {
        let Ok(abs) = resolve_workspace_path(workspace, &m.path) else { continue };
        let block = if abs.is_dir() {
            dir_block(&abs, &m.path)
        } else if abs.is_file() {
            file_block(&abs, &m.path, m.lines)
        } else {
            None
        };
        let Some(block) = block else { continue };
        let shown = match m.lines {
            Some((a, b)) if a == b => format!("{}#L{a}", m.path),
            Some((a, b)) => format!("{}#L{a}-{b}", m.path),
            None => m.path.clone(),
        };
        body.replace_range(m.start..m.end, &format!("`{shown}`"));
        if seen.contains(&shown) || block.len() > budget {
            continue;
        }
        budget -= block.len();
        seen.push(shown);
        blocks.push(block);
    }
    if blocks.is_empty() {
        return body;
    }
    blocks.reverse();
    format!("{body}{ATTACHMENTS_OPEN}\n{}\n{ATTACHMENTS_CLOSE}", blocks.join("\n"))
}

/// The prompt as the user typed it, without attached file contents.
pub fn strip_attachments(text: &str) -> &str {
    text.split_once(ATTACHMENTS_OPEN).map_or(text, |(visible, _)| visible)
}

fn parse(text: &str) -> Vec<Mention> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() && out.len() < MAX_MENTIONS {
        let at_boundary = i == 0 || bytes[i - 1].is_ascii_whitespace() || b"([{<\"'".contains(&bytes[i - 1]);
        if bytes[i] != b'@' || !at_boundary {
            i += 1;
            continue;
        }
        let start = i;
        let (raw, end) = if bytes.get(i + 1) == Some(&b'"') {
            match text[i + 2..].find('"') {
                Some(close) => (&text[i + 2..i + 2 + close], i + 3 + close),
                None => break,
            }
        } else {
            let len = text[i + 1..].find(char::is_whitespace).unwrap_or(text.len() - i - 1);
            // Trailing sentence punctuation is not part of the path.
            let raw = text[i + 1..i + 1 + len].trim_end_matches(['.', ',', ';', ':', ')', '?', '!']);
            (raw, i + 1 + raw.len())
        };
        let (path, lines) = split_range(raw);
        if !path.is_empty() {
            out.push(Mention { start, end, path: path.trim_end_matches('/').to_string(), lines });
        }
        i = end.max(start + 1);
    }
    out
}

/// `src/a.rs#L10-20` → (`src/a.rs`, Some((10, 20))). Also accepts `#10-20`.
fn split_range(raw: &str) -> (&str, Option<(usize, usize)>) {
    let Some((path, range)) = raw.rsplit_once('#') else { return (raw, None) };
    let range = range.trim_start_matches(['L', 'l']);
    let (a, b) = range.split_once('-').unwrap_or((range, range));
    let b = b.trim_start_matches(['L', 'l']);
    match (a.parse::<usize>(), b.parse::<usize>()) {
        (Ok(a), Ok(b)) if a >= 1 && b >= a => (path, Some((a, b))),
        _ => (raw, None),
    }
}

fn file_block(abs: &Path, rel: &str, lines: Option<(usize, usize)>) -> Option<String> {
    let bytes = std::fs::read(abs).ok()?;
    if bytes.contains(&0) {
        return Some(format!("<file path=\"{rel}\">(binary file, not attached)</file>"));
    }
    let text = String::from_utf8_lossy(&bytes);
    let all: Vec<&str> = text.lines().collect();
    let (from, to) = lines.unwrap_or((1, all.len().max(1)));
    let to = to.min(all.len());
    let mut body = String::new();
    let mut truncated = false;
    for (n, line) in all.iter().enumerate().take(to).skip(from.saturating_sub(1)) {
        if body.len() + line.len() > MAX_FILE_BYTES {
            truncated = true;
            break;
        }
        body.push_str(&format!("{:>5}\t{line}\n", n + 1));
    }
    let attr = lines.map(|(a, _)| format!(" lines=\"{a}-{to}\"")).unwrap_or_default();
    let note = if truncated { "(truncated: use read_file with a line range for the rest)\n" } else { "" };
    Some(format!("<file path=\"{rel}\"{attr}>\n{body}{note}</file>"))
}

fn dir_block(abs: &Path, rel: &str) -> Option<String> {
    let mut names: Vec<String> = std::fs::read_dir(abs)
        .ok()?
        .filter_map(Result::ok)
        .filter(|e| !IGNORED.contains(&e.file_name().to_string_lossy().as_ref()))
        .map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            if e.file_type().is_ok_and(|t| t.is_dir()) { format!("{name}/") } else { name }
        })
        .collect();
    names.sort();
    let more = names.len().saturating_sub(MAX_DIR_ENTRIES);
    names.truncate(MAX_DIR_ENTRIES);
    let tail = if more > 0 { format!("\n… {more} more") } else { String::new() };
    Some(format!("<directory path=\"{rel}/\">\n{}{tail}\n</directory>", names.join("\n")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn workspace(tag: &str) -> PathBuf {
        let ws = std::env::temp_dir().join(format!("codeagent-mentions-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ws);
        std::fs::create_dir_all(ws.join("src/core")).expect("mkdir");
        std::fs::create_dir_all(ws.join("target/debug")).expect("mkdir");
        std::fs::write(ws.join("src/core/engine.rs"), "line one\nline two\nline three\n").expect("write");
        std::fs::write(ws.join("src/readme.md"), "doc").expect("write");
        std::fs::write(ws.join("target/debug/engine.rs"), "ignored").expect("write");
        ws
    }

    #[test]
    fn suggest_ranks_files_and_folders_and_skips_ignored() {
        let ws = workspace("suggest");
        assert_eq!(suggest(&ws, "engine.rs", 10), vec!["src/core/engine.rs"]);
        assert_eq!(suggest(&ws, "sceng", 10)[0], "src/core/engine.rs");
        assert_eq!(suggest(&ws, "core", 10)[0], "src/core/");
        let all = suggest(&ws, "", 10);
        assert!(all.contains(&"src/readme.md".to_string()));
        assert!(!all.iter().any(|p| p.starts_with("target/") || p.ends_with('/')));
        std::fs::remove_dir_all(&ws).ok();
    }

    #[test]
    fn expand_attaches_files_ranges_and_folders() {
        let ws = workspace("expand");
        let out = expand(&ws, "check @src/core/engine.rs#L2-3, then @src/core and @missing.rs");
        let (visible, attached) = out.split_once(ATTACHMENTS_OPEN).expect("attachments");
        assert_eq!(visible, "check `src/core/engine.rs#L2-3`, then `src/core` and @missing.rs");
        assert!(attached.contains("<file path=\"src/core/engine.rs\" lines=\"2-3\">\n    2\tline two\n    3\tline three\n</file>"));
        assert!(attached.contains("<directory path=\"src/core/\">\nengine.rs\n</directory>"));
        assert_eq!(strip_attachments(&out), visible);
        std::fs::remove_dir_all(&ws).ok();
    }

    #[test]
    fn expand_ignores_emails_escapes_and_plain_text() {
        let ws = workspace("plain");
        assert_eq!(expand(&ws, "mail me@src/readme.md"), "mail me@src/readme.md");
        assert_eq!(expand(&ws, "@../secret.txt"), "@../secret.txt");
        assert_eq!(expand(&ws, "no mentions"), "no mentions");
        let quoted = expand(&ws, "read @\"src/readme.md\"");
        assert!(quoted.starts_with("read `src/readme.md`"));
        std::fs::remove_dir_all(&ws).ok();
    }
}
