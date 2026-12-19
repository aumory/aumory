//! Çok dosyalı düzenleme altyapısı.
//!
//! - `PlannedEdit`: bir aracın diske yazmadan önce hesapladığı değişiklik.
//!   Motor aynı planı onay önizlemesi, geri alma anlık görüntüsü ve dosya
//!   kilidi için kullanır; araç ise `commit` ile hepsini birden yazar.
//! - `apply_patch`: `*** Begin Patch` biçimindeki yamaları ayrıştırır ve
//!   uygular. Bağlam satırları birebir tutmazsa kademeli olarak gevşeyen bir
//!   eşleme dener (sondaki boşluk, baştaki/sondaki boşluk, tipografik
//!   noktalama). Tek bir parça bile tutmazsa hiçbir dosya değişmez.

use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;

use serde_json::{json, Value};

use super::{make_unified_diff, resolve_workspace_path, Tool, ToolContext};
use crate::types::{AgentError, ToolOutcome};

/// Tek bir yamanın kabul edilen en büyük boyutu.
const MAX_PATCH_BYTES: usize = 1024 * 1024;

// ---------------------------------------------------------------------------
// Planlanan değişiklik ve atomik yazma
// ---------------------------------------------------------------------------

/// Diske yazılmadan önce hesaplanmış tek dosya değişikliği.
#[derive(Debug, Clone, PartialEq)]
pub struct PlannedEdit {
    /// Modelin verdiği (çalışma alanına göre) yol; diff başlıklarında kullanılır.
    pub path: String,
    pub abs: PathBuf,
    /// `None`: dosya şu an yok.
    pub old: Option<String>,
    /// `None`: dosya silinecek.
    pub new: Option<String>,
}

impl PlannedEdit {
    pub fn diff(&self) -> String {
        make_unified_diff(&self.path, self.old.as_deref().unwrap_or(""), self.new.as_deref().unwrap_or(""))
    }
}

/// Bir diff'teki eklenen/silinen satır sayısı.
pub fn diff_stats(diff: &str) -> (usize, usize) {
    diff.lines().fold((0, 0), |(add, del), line| {
        if line.starts_with("+++") || line.starts_with("---") {
            (add, del)
        } else if line.starts_with('+') {
            (add + 1, del)
        } else if line.starts_with('-') {
            (add, del + 1)
        } else {
            (add, del)
        }
    })
}

/// Planı uygular. Bir yazma başarısız olursa önceden yazılanlar eski
/// hallerine döndürülür; böylece yarım kalmış çok dosyalı değişiklik olmaz.
pub fn commit(edits: &[PlannedEdit]) -> Result<ToolOutcome, AgentError> {
    let mut done: Vec<&PlannedEdit> = Vec::new();
    for edit in edits {
        if let Err(err) = write_one(&edit.abs, edit.new.as_deref()) {
            for prev in done.iter().rev() {
                let _ = write_one(&prev.abs, prev.old.as_deref());
            }
            return Err(AgentError::Tool(format!("{}: {err}; no files were changed", edit.path)));
        }
        done.push(edit);
    }
    Ok(outcome_for(edits))
}

/// Projede açıkça yapılandırılmış biçimlendirici için komut (yoksa `None`).
/// Yapılandırmasız projelerde dosya yeniden biçimlendirilmez; böylece küçük
/// bir düzenleme bütün dosyada gürültülü diff üretmez.
fn formatter_for(workspace: &Path, file: &Path) -> Option<(String, Vec<String>)> {
    let ext = file.extension()?.to_str()?.to_ascii_lowercase();
    let has = |names: &[&str]| names.iter().any(|n| workspace.join(n).exists());
    let file_arg = file.to_string_lossy().into_owned();
    let mentions = |manifest: &str, key: &str| std::fs::read_to_string(workspace.join(manifest)).is_ok_and(|t| t.contains(key));
    match ext.as_str() {
        "rs" if has(&["rustfmt.toml", ".rustfmt.toml"]) => Some(("rustfmt".into(), vec!["--edition".into(), "2021".into(), file_arg])),
        "go" => Some(("gofmt".into(), vec!["-w".into(), file_arg])),
        "py" if has(&["ruff.toml", ".ruff.toml"]) || mentions("pyproject.toml", "[tool.ruff") => {
            Some(("ruff".into(), vec!["format".into(), file_arg]))
        }
        "py" if mentions("pyproject.toml", "[tool.black") => Some(("black".into(), vec!["-q".into(), file_arg])),
        "js" | "jsx" | "ts" | "tsx" | "mjs" | "cjs" | "css" | "scss" | "json" | "md" | "html" | "vue" | "svelte" | "yaml" | "yml"
            if has(&[".prettierrc", ".prettierrc.json", ".prettierrc.js", ".prettierrc.cjs", ".prettierrc.yaml", ".prettierrc.yml", "prettier.config.js", "prettier.config.cjs", "prettier.config.mjs"])
                || mentions("package.json", "\"prettier\":") =>
        {
            let local = workspace.join("node_modules").join(".bin").join(if cfg!(windows) { "prettier.cmd" } else { "prettier" });
            local.exists().then(|| (local.to_string_lossy().into_owned(), vec!["--write".into(), "--log-level".into(), "warn".into(), file_arg]))
        }
        _ => None,
    }
}

/// Değişiklikleri yazar, ayar açıksa biçimlendirir ve diff'i son hale göre üretir.
pub fn commit_and_format(workspace: &Path, edits: &mut [PlannedEdit]) -> Result<ToolOutcome, AgentError> {
    let mut outcome = commit(edits)?;
    if !crate::config::AppConfig::load().map(|c| c.tools.format_on_edit).unwrap_or(true) {
        return Ok(outcome);
    }
    let mut used = Vec::new();
    for edit in edits.iter_mut().filter(|e| e.new.is_some()) {
        let Some((program, args)) = formatter_for(workspace, &edit.abs) else { continue };
        let ran = std::process::Command::new(&program)
            .args(&args)
            .current_dir(workspace)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        if let (true, Ok(after)) = (ran, std::fs::read_to_string(&edit.abs)) {
            if edit.new.as_deref() != Some(after.as_str()) {
                edit.new = Some(after);
                let name = Path::new(&program).file_stem().map_or(program.clone(), |n| n.to_string_lossy().into_owned());
                if !used.contains(&name) {
                    used.push(name);
                }
            }
        }
    }
    if !used.is_empty() {
        outcome = outcome_for(edits);
        outcome.output.push_str(&format!("\n(formatted with {}; the file on disk is the formatted version)", used.join(", ")));
    }
    Ok(outcome)
}

fn write_one(abs: &Path, content: Option<&str>) -> std::io::Result<()> {
    match content {
        Some(text) => {
            if let Some(parent) = abs.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(abs, text)
        }
        None => match std::fs::remove_file(abs) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        },
    }
}

/// Kullanıcıya ve modele gidecek özet: `Edited 2 files (+5 -2)` ve dosya listesi.
fn outcome_for(edits: &[PlannedEdit]) -> ToolOutcome {
    let mut diff = String::new();
    let mut lines = Vec::new();
    let (mut add, mut del) = (0, 0);
    for edit in edits {
        let d = edit.diff();
        let (a, r) = diff_stats(&d);
        add += a;
        del += r;
        let verb = match (&edit.old, &edit.new) {
            (None, Some(_)) => "added",
            (Some(_), None) => "deleted",
            _ => "updated",
        };
        lines.push(format!("{verb} {} (+{a} -{r})", edit.path));
        diff.push_str(&d);
    }
    let summary = match edits {
        [_] => lines[0].clone(),
        _ => format!("edited {} files (+{add} -{del})", edits.len()),
    };
    ToolOutcome { ok: true, summary, output: lines.join("\n"), diff: Some(diff) }
}

/// Satır sonu biçimini koruyarak metni satırlara böler.
/// Dönüş: (satırlar, CRLF mi, sonda yeni satır var mı).
pub fn split_lines(text: &str) -> (Vec<String>, bool, bool) {
    let crlf = text.contains("\r\n");
    let trailing = text.ends_with('\n');
    let mut lines: Vec<String> = text.split('\n').map(|l| l.strip_suffix('\r').unwrap_or(l).to_string()).collect();
    if trailing {
        lines.pop();
    }
    (lines, crlf, trailing)
}

pub fn join_lines(lines: &[String], crlf: bool, trailing: bool) -> String {
    let sep = if crlf { "\r\n" } else { "\n" };
    let mut out = lines.join(sep);
    if trailing && !lines.is_empty() {
        out.push_str(sep);
    }
    out
}

// ---------------------------------------------------------------------------
// Gevşek satır eşleme
// ---------------------------------------------------------------------------

/// Tipografik karakterleri ASCII karşılığına indirger (model çıktısında sık görülür).
fn plain(s: &str) -> String {
    s.trim()
        .chars()
        .map(|c| match c {
            '\u{2010}'..='\u{2015}' | '\u{2212}' => '-',
            '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}' => '\'',
            '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{201F}' => '"',
            '\u{00A0}' | '\u{2000}'..='\u{200A}' | '\u{202F}' | '\u{205F}' | '\u{3000}' => ' ',
            other => other,
        })
        .collect()
}

/// `needle` satır dizisini `hay` içinde `from` konumundan başlayarak arar.
/// Önce birebir, sonra giderek gevşeyen kurallarla dener; ilk bulunan konumu döner.
/// `at_end` verilirse önce dosyanın sonunda eşleşme aranır.
pub fn find_lines(hay: &[String], needle: &[String], from: usize, at_end: bool) -> Option<usize> {
    if needle.is_empty() {
        return Some(from.min(hay.len()));
    }
    if needle.len() > hay.len() {
        return None;
    }
    let rules: [fn(&str, &str) -> bool; 4] = [
        |a, b| a == b,
        |a, b| a.trim_end() == b.trim_end(),
        |a, b| a.trim() == b.trim(),
        |a, b| plain(a) == plain(b),
    ];
    let last_start = hay.len() - needle.len();
    for same in rules {
        let matches_at = |i: usize| needle.iter().enumerate().all(|(k, n)| same(&hay[i + k], n));
        if at_end && last_start >= from && matches_at(last_start) {
            return Some(last_start);
        }
        if let Some(i) = (from.min(last_start + 1)..=last_start).find(|&i| matches_at(i)) {
            return Some(i);
        }
    }
    None
}

/// Tutmayan bağlam için modelin tek seferde düzeltebileceği ipucu.
fn closest_hint(hay: &[String], needle: &[String]) -> String {
    let Some(first) = needle.iter().map(|l| plain(l)).find(|l| !l.is_empty()) else {
        return String::new();
    };
    let best = hay.iter().position(|l| plain(l) == first).or_else(|| {
        let key: String = first.chars().take(24).collect();
        hay.iter().position(|l| plain(l).contains(&key))
    });
    match best {
        Some(i) => {
            let end = (i + needle.len().max(3)).min(hay.len());
            let shown: Vec<String> = (i..end).map(|n| format!("{:>5}| {}", n + 1, hay[n])).collect();
            format!("\nClosest text in the file (line {}):\n{}", i + 1, shown.join("\n"))
        }
        None => "\nNo similar line exists in the file; read it again before editing.".into(),
    }
}

/// `old` satırlarını `new` ile değiştirir (gevşek eşleme dahil, tek eşleşme şartıyla).
/// `edit_file`'ın birebir eşleşme bulamadığı durumlar için yedek yoldur.
pub fn replace_lines_once(content: &str, old: &str, new: &str) -> Result<String, String> {
    let (mut lines, crlf, trailing) = split_lines(content);
    let (needle, _, _) = split_lines(old);
    let (with, _, _) = split_lines(new);
    let Some(at) = find_lines(&lines, &needle, 0, false) else {
        return Err(format!("old_text not found{}", closest_hint(&lines, &needle)));
    };
    if find_lines(&lines, &needle, at + 1, false).is_some() {
        return Err("old_text matches more than once (after whitespace normalization); add more surrounding lines".into());
    }
    lines.splice(at..at + needle.len(), with);
    Ok(join_lines(&lines, crlf, trailing))
}

// ---------------------------------------------------------------------------
// Yama ayrıştırıcı
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub enum Hunk {
    Add { path: String, lines: Vec<String> },
    Delete { path: String },
    Update { path: String, move_to: Option<String>, chunks: Vec<Chunk> },
}

/// Güncellenen dosya içindeki tek değişiklik bloğu.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Chunk {
    /// `@@ fn main()` gibi konum işaretleyici satır.
    pub anchor: Option<String>,
    pub old: Vec<String>,
    pub new: Vec<String>,
    /// `*** End of File`: blok dosyanın sonuna yapışık.
    pub at_eof: bool,
}

fn perr(line: usize, msg: impl std::fmt::Display) -> AgentError {
    AgentError::Tool(format!("invalid patch (line {line}): {msg}"))
}

/// Yama metnini parçalara ayırır. Başlangıç/bitiş işaretleri eksikse tolere eder,
/// çünkü bazı modeller bunları atlar.
pub fn parse_patch(text: &str) -> Result<Vec<Hunk>, AgentError> {
    let lines: Vec<&str> = text.lines().map(|l| l.strip_suffix('\r').unwrap_or(l)).collect();
    let mut i = 0;
    // Bazı modeller yamayı ```diff bloğuna veya heredoc'a sarar.
    while i < lines.len() && !lines[i].trim_start().starts_with("***") {
        i += 1;
    }
    if lines.get(i).map(|l| l.trim()) == Some("*** Begin Patch") {
        i += 1;
    }
    let mut hunks = Vec::new();
    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();
        if trimmed == "*** End Patch" {
            break;
        }
        if trimmed.is_empty() {
            i += 1;
            continue;
        }
        if let Some(path) = line.strip_prefix("*** Add File: ") {
            i += 1;
            let mut body = Vec::new();
            while i < lines.len() && !lines[i].starts_with("*** ") {
                let l = lines[i];
                body.push(l.strip_prefix('+').unwrap_or(l).to_string());
                i += 1;
            }
            hunks.push(Hunk::Add { path: path.trim().to_string(), lines: body });
        } else if let Some(path) = line.strip_prefix("*** Delete File: ") {
            hunks.push(Hunk::Delete { path: path.trim().to_string() });
            i += 1;
        } else if let Some(path) = line.strip_prefix("*** Update File: ") {
            i += 1;
            let mut move_to = None;
            if let Some(dest) = lines.get(i).and_then(|l| l.strip_prefix("*** Move to: ")) {
                move_to = Some(dest.trim().to_string());
                i += 1;
            }
            let mut chunks: Vec<Chunk> = Vec::new();
            let mut current = Chunk::default();
            let mut started = false;
            while i < lines.len() {
                let l = lines[i];
                if l.starts_with("*** End of File") {
                    current.at_eof = true;
                    i += 1;
                    continue;
                }
                if l.starts_with("*** ") {
                    break;
                }
                if l == "@@" || l.starts_with("@@ ") {
                    if started {
                        chunks.push(std::mem::take(&mut current));
                    }
                    let anchor = l.trim_start_matches('@').trim();
                    current.anchor = (!anchor.is_empty()).then(|| anchor.to_string());
                    started = true;
                } else if let Some(rest) = l.strip_prefix('+') {
                    current.new.push(rest.to_string());
                    started = true;
                } else if let Some(rest) = l.strip_prefix('-') {
                    current.old.push(rest.to_string());
                    started = true;
                } else {
                    // Bağlam satırı; boş satırın başındaki boşluğu modeller sık unutur.
                    let rest = l.strip_prefix(' ').unwrap_or(l);
                    current.old.push(rest.to_string());
                    current.new.push(rest.to_string());
                    started = true;
                }
                i += 1;
            }
            if started {
                chunks.push(current);
            }
            if chunks.is_empty() && move_to.is_none() {
                return Err(perr(i, format!("Update File {path} has no changes")));
            }
            hunks.push(Hunk::Update { path: path.trim().to_string(), move_to, chunks });
        } else {
            return Err(perr(i + 1, format!("expected '*** Add File:', '*** Update File:' or '*** Delete File:', got {line:?}")));
        }
    }
    if hunks.is_empty() {
        return Err(AgentError::Tool("invalid patch: no file operations found".into()));
    }
    Ok(hunks)
}

/// Bir dosyanın içeriğine blokları uygular.
pub fn apply_chunks(path: &str, content: &str, chunks: &[Chunk]) -> Result<String, AgentError> {
    let (mut lines, crlf, trailing) = split_lines(content);
    let mut replacements: Vec<(usize, usize, Vec<String>)> = Vec::new();
    let mut cursor = 0usize;
    for (n, chunk) in chunks.iter().enumerate() {
        if let Some(anchor) = &chunk.anchor {
            match find_lines(&lines, std::slice::from_ref(anchor), cursor, false) {
                Some(at) => cursor = at + 1,
                None => {
                    return Err(AgentError::Tool(format!(
                        "{path}: @@ {anchor} not found (chunk {}){}",
                        n + 1,
                        closest_hint(&lines, std::slice::from_ref(anchor))
                    )))
                }
            }
        }
        if chunk.old.is_empty() {
            // Saf ekleme: işaretleyici yoksa dosyanın sonuna eklenir.
            let at = if chunk.anchor.is_some() && !chunk.at_eof { cursor } else { lines.len() };
            replacements.push((at, 0, chunk.new.clone()));
            continue;
        }
        let mut old = chunk.old.clone();
        let mut new = chunk.new.clone();
        let mut found = find_lines(&lines, &old, cursor, chunk.at_eof);
        // Bloğun sonundaki boş bağlam satırı dosyada olmayabilir.
        if found.is_none() && old.last().is_some_and(|l| l.trim().is_empty()) {
            old.pop();
            if new.last().is_some_and(|l| l.trim().is_empty()) {
                new.pop();
            }
            found = find_lines(&lines, &old, cursor, chunk.at_eof);
        }
        let Some(at) = found else {
            return Err(AgentError::Tool(format!(
                "{path}: chunk {} does not match the file:\n{}{}",
                n + 1,
                chunk.old.iter().map(|l| format!("  {l}")).collect::<Vec<_>>().join("\n"),
                closest_hint(&lines, &chunk.old)
            )));
        };
        replacements.push((at, old.len(), new));
        cursor = at + old.len();
    }
    // Sondan başa uygula ki önceki indeksler kaymasın.
    replacements.sort_by_key(|r| std::cmp::Reverse(r.0));
    for (at, len, new) in replacements {
        lines.splice(at..at + len, new);
    }
    Ok(join_lines(&lines, crlf, trailing || content.is_empty()))
}

fn read_existing(abs: &Path, path: &str) -> Result<String, AgentError> {
    std::fs::read_to_string(abs).map_err(|e| AgentError::Tool(format!("{path}: {e}")))
}

/// Yamayı diske dokunmadan planlanmış değişikliklere çevirir.
pub fn plan_patch(workspace: &Path, args: &Value) -> Result<Vec<PlannedEdit>, AgentError> {
    let text = args
        .get("patch")
        .or_else(|| args.get("input"))
        .and_then(Value::as_str)
        .ok_or_else(|| AgentError::Tool("missing 'patch' argument".into()))?;
    if text.len() > MAX_PATCH_BYTES {
        return Err(AgentError::Tool("patch is larger than 1 MiB; split it into smaller patches".into()));
    }
    let mut edits: Vec<PlannedEdit> = Vec::new();
    // Aynı dosyaya ikinci kez dokunulursa önceki planın üzerine uygula.
    let current = |edits: &Vec<PlannedEdit>, abs: &Path, path: &str| -> Result<Option<String>, AgentError> {
        match edits.iter().rev().find(|e| e.abs == abs) {
            Some(prev) => Ok(prev.new.clone()),
            None if abs.exists() => read_existing(abs, path).map(Some),
            None => Ok(None),
        }
    };
    for hunk in parse_patch(text)? {
        match hunk {
            Hunk::Add { path, lines } => {
                let abs = resolve_workspace_path(workspace, &path)?;
                let old = current(&edits, &abs, &path)?;
                let mut body = lines.join("\n");
                body.push('\n');
                edits.push(PlannedEdit { path, abs, old, new: Some(body) });
            }
            Hunk::Delete { path } => {
                let abs = resolve_workspace_path(workspace, &path)?;
                let old = current(&edits, &abs, &path)?
                    .ok_or_else(|| AgentError::Tool(format!("{path}: cannot delete, file does not exist")))?;
                edits.push(PlannedEdit { path, abs, old: Some(old), new: None });
            }
            Hunk::Update { path, move_to, chunks } => {
                let abs = resolve_workspace_path(workspace, &path)?;
                let old = current(&edits, &abs, &path)?
                    .ok_or_else(|| AgentError::Tool(format!("{path}: cannot update, file does not exist (use *** Add File)")))?;
                let updated = if chunks.is_empty() { old.clone() } else { apply_chunks(&path, &old, &chunks)? };
                match move_to {
                    Some(dest) => {
                        let dest_abs = resolve_workspace_path(workspace, &dest)?;
                        let dest_old = current(&edits, &dest_abs, &dest)?;
                        if dest_old.is_some() && dest_abs != abs {
                            return Err(AgentError::Tool(format!("{dest}: move target already exists")));
                        }
                        edits.push(PlannedEdit { path: path.clone(), abs, old: Some(old), new: None });
                        edits.push(PlannedEdit { path: dest, abs: dest_abs, old: dest_old, new: Some(updated) });
                    }
                    None => edits.push(PlannedEdit { path, abs, old: Some(old), new: Some(updated) }),
                }
            }
        }
    }
    Ok(merge_same_file(edits))
}

/// Aynı dosyaya ait ardışık planları tek değişikliğe indirir (ilk eski hal, son yeni hal).
fn merge_same_file(edits: Vec<PlannedEdit>) -> Vec<PlannedEdit> {
    let mut out: Vec<PlannedEdit> = Vec::new();
    for edit in edits {
        match out.iter_mut().find(|e| e.abs == edit.abs) {
            Some(prev) => prev.new = edit.new,
            None => out.push(edit),
        }
    }
    out.retain(|e| e.old != e.new);
    out
}

/// Yamanın dokunduğu yollar (ayrıştırılamazsa boş). Motor dosya kilidi için kullanır.
pub fn patch_paths(args: &Value) -> Vec<String> {
    let Some(text) = args.get("patch").or_else(|| args.get("input")).and_then(Value::as_str) else {
        return Vec::new();
    };
    parse_patch(text)
        .map(|hunks| {
            hunks
                .into_iter()
                .flat_map(|h| match h {
                    Hunk::Add { path, .. } | Hunk::Delete { path } => vec![path],
                    Hunk::Update { path, move_to, .. } => std::iter::once(path).chain(move_to).collect(),
                })
                .collect()
        })
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------
// apply_patch aracı
// ---------------------------------------------------------------------------

pub struct ApplyPatch;

pub const APPLY_PATCH_DESCRIPTION: &str = "Edit files with a patch. Several files and several changes per file in one call; \
the whole patch is applied atomically (if any part fails, nothing changes).

Format:
*** Begin Patch
*** Add File: path/new.rs
+every line of the new file starts with +
*** Update File: path/existing.rs
*** Move to: path/renamed.rs        (optional)
@@ fn the_function_or_class_line    (optional anchor to locate the change)
 unchanged context line (leading space)
-line to remove
+line to add
*** Delete File: path/old.rs
*** End Patch

Rules: give ~3 unchanged lines of context around each change so it can be located; \
use @@ anchors when the same context appears more than once; paths are relative to the workspace.";

impl Tool for ApplyPatch {
    fn name(&self) -> &str {
        "apply_patch"
    }

    fn description(&self) -> &str {
        APPLY_PATCH_DESCRIPTION
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "patch": { "type": "string", "description": "The full patch text, from *** Begin Patch to *** End Patch." }
            },
            "required": ["patch"]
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
            let mut edits = plan_patch(&ctx.workspace, &args)?;
            if edits.is_empty() {
                return Ok(ToolOutcome { ok: true, summary: "patch made no changes".into(), output: "No changes.".into(), diff: None });
            }
            commit_and_format(&ctx.workspace, &mut edits)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ws(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("aumory-patch-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn run(dir: &Path, patch: &str) -> Result<ToolOutcome, AgentError> {
        let edits = plan_patch(dir, &json!({ "patch": patch }))?;
        commit(&edits)
    }

    #[test]
    fn adds_updates_deletes_and_moves() {
        let dir = ws("all");
        std::fs::write(dir.join("a.txt"), "one\ntwo\nthree\n").unwrap();
        std::fs::write(dir.join("gone.txt"), "x\n").unwrap();
        std::fs::write(dir.join("mv.txt"), "keep\nold\n").unwrap();
        let out = run(
            &dir,
            "*** Begin Patch\n*** Add File: new/b.txt\n+hello\n+world\n*** Update File: a.txt\n one\n-two\n+TWO\n three\n\
             *** Delete File: gone.txt\n*** Update File: mv.txt\n*** Move to: moved.txt\n keep\n-old\n+new\n*** End Patch\n",
        )
        .unwrap();
        assert_eq!(std::fs::read_to_string(dir.join("new/b.txt")).unwrap(), "hello\nworld\n");
        assert_eq!(std::fs::read_to_string(dir.join("a.txt")).unwrap(), "one\nTWO\nthree\n");
        assert!(!dir.join("gone.txt").exists());
        assert!(!dir.join("mv.txt").exists());
        assert_eq!(std::fs::read_to_string(dir.join("moved.txt")).unwrap(), "keep\nnew\n");
        assert!(out.summary.contains("5 files"), "{}", out.summary);
    }

    #[test]
    fn failing_chunk_changes_nothing() {
        let dir = ws("atomic");
        std::fs::write(dir.join("a.txt"), "alpha\nbeta\n").unwrap();
        std::fs::write(dir.join("b.txt"), "gamma\n").unwrap();
        let err = run(&dir, "*** Begin Patch\n*** Update File: a.txt\n-alpha\n+ALPHA\n*** Update File: b.txt\n-missing\n+x\n*** End Patch")
            .unwrap_err()
            .to_string();
        assert!(err.contains("does not match"), "{err}");
        assert_eq!(std::fs::read_to_string(dir.join("a.txt")).unwrap(), "alpha\nbeta\n");
    }

    #[test]
    fn loose_matching_and_anchor() {
        let dir = ws("loose");
        std::fs::write(dir.join("f.rs"), "fn a() {\n    x();   \n}\nfn b() {\n    x();\n}\n").unwrap();
        // Sondaki boşluk ve tipografik tırnak farkına rağmen eşleşir; @@ ikinci fonksiyonu seçer.
        run(&dir, "*** Begin Patch\n*** Update File: f.rs\n@@ fn b() {\n-    x();\n+    y();\n*** End Patch").unwrap();
        assert_eq!(std::fs::read_to_string(dir.join("f.rs")).unwrap(), "fn a() {\n    x();   \n}\nfn b() {\n    y();\n}\n");
        std::fs::write(dir.join("q.txt"), "say \u{201C}hi\u{201D}\n").unwrap();
        run(&dir, "*** Begin Patch\n*** Update File: q.txt\n-say \"hi\"\n+say bye\n*** End Patch").unwrap();
        assert_eq!(std::fs::read_to_string(dir.join("q.txt")).unwrap(), "say bye\n");
    }

    #[test]
    fn keeps_crlf_and_eof_chunks() {
        let dir = ws("crlf");
        std::fs::write(dir.join("w.txt"), "a\r\nb\r\na\r\n").unwrap();
        run(&dir, "*** Begin Patch\n*** Update File: w.txt\n-a\n+z\n*** End of File\n*** End Patch").unwrap();
        assert_eq!(std::fs::read_to_string(dir.join("w.txt")).unwrap(), "a\r\nb\r\nz\r\n");
    }

    #[test]
    fn rejects_escape_and_reports_hint() {
        let dir = ws("hint");
        assert!(run(&dir, "*** Begin Patch\n*** Add File: ../x.txt\n+no\n*** End Patch").is_err());
        std::fs::write(dir.join("h.txt"), "fn main() {\n    run();\n}\n").unwrap();
        let err = run(&dir, "*** Begin Patch\n*** Update File: h.txt\n fn main() {\n-    start();\n*** End Patch")
            .unwrap_err()
            .to_string();
        assert!(err.contains("Closest text") && err.contains("line 1"), "{err}");
    }

    #[test]
    fn replace_lines_once_is_whitespace_tolerant() {
        let out = replace_lines_once("a\n  b  \nc\n", "b", "B").unwrap();
        assert_eq!(out, "a\nB\nc\n");
        assert!(replace_lines_once("x\nx\n", "x", "y").is_err());
    }
}
