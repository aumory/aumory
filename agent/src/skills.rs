//! Skills system: SKILL.md discovery, parsing, install/remove/toggle.
//!
//! Skills live in `~/.codeagent/skills/<name>/SKILL.md` (global) and
//! `<workspace>/.codeagent/skills/<name>/SKILL.md` (project). Only the name
//! and description are listed in the system prompt; the body is read on demand.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::RwLock;

use shared::{PromptTemplateInfo, SkillInfo};

use crate::types::AgentError;

/// Strip matching surrounding YAML single/double quotes.
fn unquote_yaml(raw: &str) -> String {
    let s = raw.trim();
    if s.len() >= 2
        && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
    {
        s[1..s.len() - 1].to_string()
    } else {
        s.to_string()
    }
}

/// One loaded skill: metadata plus full Markdown body.
#[derive(Debug, Clone)]
pub struct Skill {
    pub info: SkillInfo,
    pub body: String,
}

/// Parse a SKILL.md file. Falls back to directory name and first non-empty
/// line when frontmatter is missing.
pub fn parse_skill_md(path: &Path, raw: &str) -> Result<Skill, AgentError> {
    let mut name = path
        .parent()
        .and_then(|p| p.file_name())
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "unnamed-skill".into());
    let mut description = String::new();
    let mut body = raw.to_string();

    // Try to parse YAML frontmatter between `---` lines.
    let mut lines = raw.lines().peekable();
    if lines.peek() == Some(&"---") {
        lines.next();
        let mut in_frontmatter = true;
        let mut fm_lines = Vec::new();
        for line in lines.by_ref() {
            if line == "---" {
                in_frontmatter = false;
                break;
            }
            if in_frontmatter {
                fm_lines.push(line);
            }
        }
        if !in_frontmatter {
            for line in &fm_lines {
                if let Some((key, value)) = line.split_once(':') {
                    match key.trim() {
                        "name" => name = unquote_yaml(value),
                        "description" => description = unquote_yaml(value),
                        _ => {}
                    }
                }
            }
            body = lines.collect::<Vec<_>>().join("\n");
        }
    }

    // Fallback: first non-empty line as description.
    if description.is_empty() {
        if let Some(first) = body.lines().find(|l| !l.trim().is_empty()) {
            description = first.trim().to_string();
        }
    }

    Ok(Skill {
        info: SkillInfo {
            name,
            description,
            enabled: !path.with_file_name(".disabled").exists(),
            path: path.to_string_lossy().into_owned(),
        },
        body,
    })
}

/// Manages discovered skills.
pub struct SkillManager {
    skills: RwLock<HashMap<String, Skill>>,
}

impl SkillManager {
    /// Discover skills in global and project directories. Project overrides
    /// global by skill name.
    pub fn discover(
        global_dir: &Path,
        project_dir: Option<&Path>,
    ) -> Result<Self, AgentError> {
        let mut skills = HashMap::new();

        // Global skills.
        if global_dir.is_dir() {
            for entry in std::fs::read_dir(global_dir)? {
                let entry = entry?;
                if !entry.file_type()?.is_dir() {
                    continue;
                }
                let skill_md = entry.path().join("SKILL.md");
                if skill_md.is_file() {
                    let raw = std::fs::read_to_string(&skill_md)?;
                    let skill = parse_skill_md(&skill_md, &raw)?;
                    skills.insert(skill.info.name.clone(), skill);
                }
            }
        }

        // Project overrides.
        if let Some(project_dir) = project_dir {
            if project_dir.is_dir() {
                for entry in std::fs::read_dir(project_dir)? {
                    let entry = entry?;
                    if !entry.file_type()?.is_dir() {
                        continue;
                    }
                    let skill_md = entry.path().join("SKILL.md");
                    if skill_md.is_file() {
                        let raw = std::fs::read_to_string(&skill_md)?;
                        let skill = parse_skill_md(&skill_md, &raw)?;
                        skills.insert(skill.info.name.clone(), skill);
                    }
                }
            }
        }

        Ok(Self { skills: RwLock::new(skills) })
    }

    /// Re-scan global and project skill directories in place (hot-reload).
    pub fn reload(&self, global_dir: &Path, project_dir: Option<&Path>) -> Result<(), AgentError> {
        let fresh = Self::discover(global_dir, project_dir)?;
        let fresh_map = fresh.skills.into_inner().expect("fresh skills lock");
        *self.skills.write().expect("skills write lock") = fresh_map;
        Ok(())
    }

    /// List all skills (enabled and disabled).
    pub fn list(&self) -> Vec<SkillInfo> {
        let skills = self.skills.read().expect("skills read lock");
        let mut infos: Vec<SkillInfo> = skills
            .values()
            .map(|s| s.info.clone())
            .collect();
        infos.sort_by(|a, b| a.name.cmp(&b.name));
        infos
    }

    /// Get the full body of an enabled skill.
    pub fn get_body(&self, name: &str) -> Option<String> {
        let skills = self.skills.read().expect("skills read lock");
        skills.get(name).filter(|s| s.info.enabled).map(|s| s.body.clone())
    }

    /// Enable or disable a skill. Returns `true` when the name exists.
    pub fn set_enabled(&self, name: &str, enabled: bool) -> bool {
        let mut skills = self.skills.write().expect("skills write lock");
        if let Some(skill) = skills.get_mut(name) {
            let marker = Path::new(&skill.info.path).with_file_name(".disabled");
            if enabled {
                if let Err(e) = std::fs::remove_file(marker) {
                    if e.kind() != std::io::ErrorKind::NotFound { return false; }
                }
            } else if std::fs::write(marker, "").is_err() {
                return false;
            }
            skill.info.enabled = enabled;
            true
        } else {
            false
        }
    }

    /// Low-token summary of only enabled skills for the system prompt.
    pub fn system_prompt_summary(&self) -> String {
        let mut lines = Vec::new();
        for info in self.list() {
            if info.enabled {
                lines.push(format!("{}: {}", info.name, info.description));
            }
        }
        lines.join("\n")
    }

    /// Install a skill from a raw SKILL.md URL.
    pub async fn install_from_url(
        &self,
        target_dir: &Path,
        name: &str,
        url: &str,
    ) -> Result<SkillInfo, AgentError> {
        if name.is_empty() || name.len() > 100 || !name.chars().all(|c| c.is_alphanumeric() || c == '-' || c == '_') {
            return Err(AgentError::Config("Use letters, numbers, - or _ for the skill name".into()));
        }
        let mut source = reqwest::Url::parse(url).map_err(|_| AgentError::Config("Invalid SKILL.md URL".into()))?;
        if source.host_str() == Some("github.com") && source.path().contains("/blob/") {
            let path = source.path().replacen("/blob/", "/", 1);
            source.set_host(Some("raw.githubusercontent.com")).unwrap();
            source.set_path(&path);
        }
        let mut response = reqwest::Client::new().get(source)
            .timeout(std::time::Duration::from_secs(20)).send().await?.error_for_status()?;
        let mut bytes = Vec::new();
        while let Some(chunk) = response.chunk().await? {
            if bytes.len() + chunk.len() > 1024 * 1024 {
                return Err(AgentError::Config("SKILL.md exceeds 1 MiB".into()));
            }
            bytes.extend_from_slice(&chunk);
        }
        let text = std::str::from_utf8(&bytes).map_err(|_| AgentError::Config("Expected UTF-8 Markdown".into()))?;
        if text.trim().is_empty() || text.trim_start().starts_with('<') || text.contains('\0') {
            return Err(AgentError::Config("Expected a raw SKILL.md file".into()));
        }
        let skill_dir = target_dir.join(name);
        let skill_path = skill_dir.join("SKILL.md");
        let skill = parse_skill_md(&skill_path, text)?;
        let mut skills = self.skills.write().expect("skills write lock");
        if skills.contains_key(&skill.info.name) || skill_dir.exists() {
            return Err(AgentError::Config("Skill already installed".into()));
        }
        std::fs::create_dir_all(target_dir)?;
        std::fs::create_dir(&skill_dir)?;
        if let Err(e) = std::fs::write(&skill_path, text) {
            let _ = std::fs::remove_dir(&skill_dir);
            return Err(e.into());
        }
        skills.insert(skill.info.name.clone(), skill.clone());
        Ok(skill.info)
    }

    /// Remove a skill from memory and disk. Returns `true` when removed.
    pub fn remove(&self, name: &str) -> Result<bool, AgentError> {
        let mut skills = self.skills.write().expect("skills write lock");
        if let Some(skill) = skills.get(name) {
            let path = Path::new(&skill.info.path);
            if let Some(parent) = path.parent() {
                if parent.exists() {
                    std::fs::remove_file(path)?;
                    let _ = std::fs::remove_file(parent.join(".disabled"));
                    let _ = std::fs::remove_dir(parent);
                }
            }
            skills.remove(name);
            Ok(true)
        } else {
            Ok(false)
        }
    }
}

// ---------------------------------------------------------------------------
// Markdown Prompt Templates (Pi-inspired: ~/.codeagent/prompts/*.md & project)
// ---------------------------------------------------------------------------

/// One reusable Markdown prompt template invocable via `/<name> [args...]`.
#[derive(Debug, Clone)]
pub struct PromptTemplate {
    pub info: PromptTemplateInfo,
    pub body: String,
}

/// Discover Markdown prompt templates from global (`~/.codeagent/prompts/*.md`)
/// and project (`<workspace>/.codeagent/prompts/*.md`, overriding global).
pub fn discover_prompt_templates(
    global_dir: &Path,
    project_dir: Option<&Path>,
) -> Vec<PromptTemplate> {
    let mut map: BTreeMap<String, PromptTemplate> = BTreeMap::new();
    load_templates_from(global_dir, "global", &mut map);
    if let Some(proj) = project_dir {
        load_templates_from(proj, "project", &mut map);
    }
    map.into_values().collect()
}

fn load_templates_from(dir: &Path, source: &str, out: &mut BTreeMap<String, PromptTemplate>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() || path.extension().and_then(|e| e.to_str()) != Some("md") {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let name = stem.trim().to_string();
        if name.is_empty() || !name.chars().all(|c| c.is_alphanumeric() || c == '-' || c == '_') {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(&path) else {
            continue;
        };
        let (description, body) = parse_template_frontmatter(&raw);
        let desc = if description.is_empty() {
            body.lines()
                .find(|l| !l.trim().is_empty())
                .map(|l| l.trim().trim_start_matches('#').trim().chars().take(80).collect())
                .unwrap_or_else(|| format!("Run /{name} prompt template"))
        } else {
            description
        };
        out.insert(
            name.clone(),
            PromptTemplate {
                info: PromptTemplateInfo {
                    name,
                    description: desc,
                    source: source.to_string(),
                },
                body: body.trim().to_string(),
            },
        );
    }
}

fn parse_template_frontmatter(raw: &str) -> (String, String) {
    let mut lines = raw.lines().peekable();
    if lines.peek() != Some(&"---") {
        return (String::new(), raw.to_string());
    }
    lines.next();
    let mut fm = Vec::new();
    let mut closed = false;
    for line in lines.by_ref() {
        if line.trim() == "---" {
            closed = true;
            break;
        }
        fm.push(line);
    }
    if !closed {
        return (String::new(), raw.to_string());
    }
    let mut desc = String::new();
    for line in fm {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim() == "description" {
                desc = unquote_yaml(v);
            }
        }
    }
    (desc, lines.collect::<Vec<_>>().join("\n"))
}

/// Split shell-style whitespace/quoted arguments for prompt template expansion.
fn split_template_args(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    for ch in input.chars() {
        match quote {
            Some(q) if ch == q => quote = None,
            Some(_) => cur.push(ch),
            None if ch == '"' || ch == '\'' => quote = Some(ch),
            None if ch.is_whitespace() => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            None => cur.push(ch),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Expand `$1..$9`, `${N:-default}`, `$@`, and `$ARGUMENTS` placeholders in a
/// Markdown prompt template body. If no placeholder is present and `raw_args`
/// is non-empty, appends `raw_args` cleanly at the end.
pub fn expand_prompt_template(body: &str, raw_args: &str) -> String {
    let trimmed_args = raw_args.trim();
    let args = split_template_args(trimmed_args);
    let mut out = String::with_capacity(body.len() + trimmed_args.len());
    let chars: Vec<char> = body.chars().collect();
    let mut i = 0usize;
    let mut used_placeholder = false;

    while i < chars.len() {
        if chars[i] == '$' && i + 1 < chars.len() {
            if chars[i + 1] == '@' {
                out.push_str(trimmed_args);
                used_placeholder = true;
                i += 2;
                continue;
            }
            if body[chars[..i].iter().map(|c| c.len_utf8()).sum::<usize>()..].starts_with("$ARGUMENTS") {
                out.push_str(trimmed_args);
                used_placeholder = true;
                i += "$ARGUMENTS".len();
                continue;
            }
            if chars[i + 1].is_ascii_digit() && chars[i + 1] != '0' {
                let idx = (chars[i + 1] as u8 - b'1') as usize;
                if let Some(val) = args.get(idx) {
                    out.push_str(val);
                }
                used_placeholder = true;
                i += 2;
                continue;
            }
            if chars[i + 1] == '{' {
                if let Some(rel_end) = chars[i + 2..].iter().position(|&c| c == '}') {
                    let expr: String = chars[i + 2..i + 2 + rel_end].iter().collect();
                    let (num_part, default_val) = match expr.split_once(":-") {
                        Some((n, d)) => (n, Some(d)),
                        None => (expr.as_str(), None),
                    };
                    if let Ok(n) = num_part.parse::<usize>() {
                        if n >= 1 {
                            if let Some(val) = args.get(n - 1) {
                                out.push_str(val);
                            } else if let Some(def) = default_val {
                                out.push_str(def);
                            }
                            used_placeholder = true;
                            i = i + 2 + rel_end + 1;
                            continue;
                        }
                    }
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }

    if !used_placeholder && !trimmed_args.is_empty() {
        out.push_str("\n\n");
        out.push_str(trimmed_args);
    }
    out
}

/// Try to expand `/<template-name> [args...]` against discovered global + project templates.
pub fn try_expand_slash_template(
    global_prompts_dir: &Path,
    project_prompts_dir: Option<&Path>,
    input: &str,
) -> Option<(String, String)> {
    let trimmed = input.trim();
    let rest = trimmed.strip_prefix('/')?;
    let (name, args) = match rest.split_once(char::is_whitespace) {
        Some((n, a)) => (n.trim(), a.trim()),
        None => (rest.trim(), ""),
    };
    if name.is_empty() {
        return None;
    }
    let templates = discover_prompt_templates(global_prompts_dir, project_prompts_dir);
    let tpl = templates.into_iter().find(|t| t.info.name.eq_ignore_ascii_case(name))?;
    Some((tpl.info.name, expand_prompt_template(&tpl.body, args)))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::fs;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("codeagent-skills-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    #[test]
    fn parse_skill_md_with_frontmatter() {
        let path = PathBuf::from("/fake/skills/my-skill/SKILL.md");
        let raw = "---\nname: My Skill\ndescription: Does things\n---\n\nBody text here.\n";
        let skill = parse_skill_md(&path, raw).expect("parse");
        assert_eq!(skill.info.name, "My Skill");
        assert_eq!(skill.info.description, "Does things");
        assert!(skill.body.contains("Body text here"));
    }

    #[test]
    fn parse_skill_md_without_frontmatter_falls_back() {
        let path = PathBuf::from("/fake/skills/fallback/SKILL.md");
        let raw = "First line\nSecond line\n";
        let skill = parse_skill_md(&path, raw).expect("parse");
        assert_eq!(skill.info.name, "fallback");
        assert_eq!(skill.info.description, "First line");
        assert_eq!(skill.body, raw);
    }

    #[test]
    fn discover_global_and_project_override() {
        let global = temp_dir("global");
        let project = temp_dir("project");

        // Global skill.
        let g_dir = global.join("shared-skill");
        fs::create_dir_all(&g_dir).expect("mkdir");
        fs::write(
            g_dir.join("SKILL.md"),
            "---\nname: shared-skill\ndescription: global version\n---\nGlobal body.\n",
        )
        .expect("write");

        // Project override.
        let p_dir = project.join("shared-skill");
        fs::create_dir_all(&p_dir).expect("mkdir");
        fs::write(
            p_dir.join("SKILL.md"),
            "---\nname: shared-skill\ndescription: project version\n---\nProject body.\n",
        )
        .expect("write");

        let manager = SkillManager::discover(&global, Some(&project)).expect("discover");
        assert_eq!(manager.list().len(), 1);
        let body = manager.get_body("shared-skill").expect("body");
        assert!(body.contains("Project body"));
    }

    #[test]
    fn toggle_enable_disable() {
        let dir = temp_dir("toggle");
        let skill_dir = dir.join("test-skill");
        fs::create_dir_all(&skill_dir).expect("mkdir");
        fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: test-skill\ndescription: toggle test\n---\n",
        )
        .expect("write");

        let manager = SkillManager::discover(&dir, None).expect("discover");
        assert!(manager.list()[0].enabled);
        assert!(manager.set_enabled("test-skill", false));
        assert!(!manager.list()[0].enabled);
        let reloaded = SkillManager::discover(&dir, None).unwrap();
        assert!(reloaded.get_body("test-skill").is_none());
        assert!(reloaded.set_enabled("test-skill", true));
        assert!(SkillManager::discover(&dir, None).unwrap().list()[0].enabled);
        assert!(!manager.set_enabled("nonexistent", true));
    }

    #[test]
    fn system_prompt_summary_lists_only_enabled() {
        let dir = temp_dir("summary");
        for name in ["alpha", "beta"] {
            let skill_dir = dir.join(name);
            fs::create_dir_all(&skill_dir).expect("mkdir");
            fs::write(
                skill_dir.join("SKILL.md"),
                format!("---\nname: {name}\ndescription: {name} desc\n---\n"),
            )
            .expect("write");
        }
        let manager = SkillManager::discover(&dir, None).expect("discover");
        manager.set_enabled("beta", false);
        let summary = manager.system_prompt_summary();
        assert!(summary.contains("alpha: alpha desc"));
        assert!(!summary.contains("beta"));
    }

    #[tokio::test]
    async fn rejects_unsafe_install_names_before_download() {
        let dir = temp_dir("invalid-name");
        let manager = SkillManager::discover(&dir, None).unwrap();
        for name in ["", "..", "../outside", "a/b"] {
            assert!(matches!(manager.install_from_url(&dir, name, "http://localhost").await, Err(AgentError::Config(_))));
        }
    }

    #[test]
    fn remove_skill() {
        let dir = temp_dir("remove");
        let skill_dir = dir.join("to-remove");
        fs::create_dir_all(&skill_dir).expect("mkdir");
        fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: to-remove\ndescription: bye\n---\n",
        )
        .expect("write");

        let manager = SkillManager::discover(&dir, None).expect("discover");
        assert!(manager.remove("to-remove").expect("remove ok"));
        assert!(!manager.remove("to-remove").expect("remove again"));
        assert!(manager.list().is_empty());
        assert!(!skill_dir.exists());
    }

    #[test]
    fn unquotes_frontmatter_and_hot_reloads_skills() {
        let dir = temp_dir("reload");
        let manager = SkillManager::discover(&dir, None).expect("discover");
        assert!(manager.list().is_empty());

        let sdir = dir.join("quoted");
        fs::create_dir_all(&sdir).unwrap();
        fs::write(
            sdir.join("SKILL.md"),
            "---\nname: \"quoted-skill\"\ndescription: 'Uses quotes cleanly'\n---\nBody here",
        )
        .unwrap();
        manager.reload(&dir, None).expect("reload");
        let list = manager.list();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].name, "quoted-skill");
        assert_eq!(list[0].description, "Uses quotes cleanly");
    }

    #[test]
    fn prompt_templates_discover_and_expand_positional_and_default_args() {
        let global = temp_dir("prompts-global");
        let project = temp_dir("prompts-project");
        fs::write(
            global.join("review.md"),
            "---\ndescription: \"Global review\"\n---\nReview $1 focusing on ${2:-security}.",
        )
        .unwrap();
        fs::write(
            project.join("review.md"),
            "---\ndescription: \"Project review\"\n---\nAudit $1 with focus ${2:-correctness}. Extra: $@",
        )
        .unwrap();
        fs::write(project.join("brief.md"), "Summarize changes.").unwrap();

        let list = discover_prompt_templates(&global, Some(&project));
        assert_eq!(list.len(), 2);
        let rev = list.iter().find(|t| t.info.name == "review").unwrap();
        assert_eq!(rev.info.source, "project");
        assert_eq!(rev.info.description, "Project review");

        let (name, expanded) =
            try_expand_slash_template(&global, Some(&project), "/review \"src/main.rs\"").unwrap();
        assert_eq!(name, "review");
        assert_eq!(
            expanded,
            "Audit src/main.rs with focus correctness. Extra: \"src/main.rs\""
        );

        let (_, expanded2) =
            try_expand_slash_template(&global, Some(&project), "/brief focus on perf").unwrap();
        assert_eq!(expanded2, "Summarize changes.\n\nfocus on perf");
    }
}