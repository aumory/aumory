//! Markdown ile tanımlanan ajanlar.
//!
//! ```markdown
//! ---
//! name: reviewer
//! description: Reviews code, never edits files
//! model: claude-sonnet-5-5      # isteğe bağlı
//! effort: high                  # isteğe bağlı
//! tools: read_file, grep, glob  # isteğe bağlı izin listesi
//! ---
//! Sen titiz bir kod inceleyicisisin...
//! ```
//!
//! Aranan klasörler (sonraki öncekini aynı adla geçersiz kılar):
//! `~/.codeagent/agents`, `<proje>/.claude/agents`, `<proje>/.opencode/agent(s)`,
//! `<proje>/.codeagent/agents`. Böylece başka araçlardan gelen tanımlar da çalışır.

use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Default)]
pub struct AgentDef {
    pub name: String,
    pub description: String,
    pub model: Option<String>,
    pub effort: Option<String>,
    /// `None`: tüm araçlar.
    pub tools: Option<Vec<String>>,
    pub instructions: String,
    pub path: PathBuf,
}

fn dirs(workspace: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = crate::config::AppConfig::home_dir().ok().map(|h| h.join(".codeagent").join("agents")).into_iter().collect();
    for rel in [".claude/agents", ".opencode/agent", ".opencode/agents", ".codeagent/agents"] {
        out.push(workspace.join(rel));
    }
    out
}

fn list_value(raw: &str) -> Vec<String> {
    raw.trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .map(|t| t.trim().trim_matches(|c| c == '"' || c == '\'').to_string())
        .filter(|t| !t.is_empty())
        .collect()
}

/// Ön bilgi bloğunu ve gövdeyi ayrıştırır.
pub fn parse(text: &str, path: &Path) -> Option<AgentDef> {
    let text = text.trim_start_matches('\u{feff}');
    let rest = text.strip_prefix("---")?;
    let end = rest.find("\n---")?;
    let (front, body) = (&rest[..end], &rest[end + 4..]);
    let mut def = AgentDef {
        instructions: body.trim_start_matches(['-', '\r', '\n']).trim().to_string(),
        path: path.to_path_buf(),
        ..Default::default()
    };
    let mut key_for_list: Option<String> = None;
    for line in front.lines() {
        let line = line.split(" #").next().unwrap_or(line);
        if let (Some(item), Some(key)) = (line.trim().strip_prefix("- "), key_for_list.as_deref()) {
            if key == "tools" {
                def.tools.get_or_insert_with(Vec::new).push(item.trim().to_string());
            }
            continue;
        }
        let Some((key, value)) = line.split_once(':') else { continue };
        let (key, value) = (key.trim().to_ascii_lowercase(), value.trim());
        key_for_list = value.is_empty().then(|| key.clone());
        match key.as_str() {
            "name" => def.name = value.trim_matches(['"', '\'']).to_string(),
            "description" => def.description = value.trim_matches(['"', '\'']).to_string(),
            "model" if !value.is_empty() && value != "inherit" => def.model = Some(value.to_string()),
            "effort" | "reasoning_effort" if !value.is_empty() => def.effort = Some(value.to_string()),
            "tools" if !value.is_empty() && value != "*" => def.tools = Some(list_value(value)),
            _ => {}
        }
    }
    if def.name.is_empty() {
        def.name = path.file_stem()?.to_string_lossy().into_owned();
    }
    Some(def)
}

/// Tüm tanımlar (aynı ad için en yakın klasördeki kazanır).
pub fn list(workspace: &Path) -> Vec<AgentDef> {
    let mut out: Vec<AgentDef> = Vec::new();
    for dir in dirs(workspace) {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        let mut files: Vec<PathBuf> = entries.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "md")).collect();
        files.sort();
        for file in files {
            let Some(def) = std::fs::read_to_string(&file).ok().and_then(|t| parse(&t, &file)) else { continue };
            out.retain(|d| d.name != def.name);
            out.push(def);
        }
    }
    out
}

pub fn find(workspace: &Path, name: &str) -> Option<AgentDef> {
    list(workspace).into_iter().find(|d| d.name.eq_ignore_ascii_case(name))
}

/// Sistem promptuna eklenen kısa liste.
pub fn prompt_section(workspace: &Path) -> String {
    let defs = list(workspace);
    if defs.is_empty() {
        return String::new();
    }
    let lines: Vec<String> = defs.iter().map(|d| format!("- {}: {}", d.name, d.description)).collect();
    format!(
        "<custom_agents>\nThese specialist agents are defined for this project. Start one with agent_run and its exact name:\n{}\n</custom_agents>",
        lines.join("\n")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_common_frontmatter_styles() {
        let a = parse("---\nname: reviewer\ndescription: \"Reviews code\"\nmodel: gpt-5\ntools: [read_file, grep]\n---\nBe strict.\n", Path::new("r.md")).unwrap();
        assert_eq!((a.name.as_str(), a.description.as_str(), a.model.as_deref()), ("reviewer", "Reviews code", Some("gpt-5")));
        assert_eq!(a.tools, Some(vec!["read_file".to_string(), "grep".to_string()]));
        assert_eq!(a.instructions, "Be strict.");
        let b = parse("---\ndescription: x\ntools:\n  - glob\n  - read_file\nmodel: inherit\n---\nbody", Path::new("dir/scout.md")).unwrap();
        assert_eq!(b.name, "scout");
        assert_eq!(b.tools, Some(vec!["glob".to_string(), "read_file".to_string()]));
        assert_eq!(b.model, None);
        assert!(parse("no frontmatter", Path::new("x.md")).is_none());
    }
}
