//! Persistent user memory.
//!
//! What the main agent learns about the user (identity, preferences, standing
//! instructions, projects, facts) survives across chats. Only the main agent
//! can write; sub-agents only read the always-on part.
//!
//! Token discipline (the point of this module): memory is not dumped into
//! every prompt.
//! - Instructions, preferences and profile facts are "always-on": a small,
//!   capped section of the system prompt that changes only when they change,
//!   so the prompt cache survives.
//! - Projects and other facts are recalled per message: a cheap lexical
//!   ranking (stemmed keywords weighted by rarity) picks the few relevant
//!   entries and appends them to that user message once.
//!
//! Storage is `<home>/.codeagent/memory.json`. In the user edition `home` is
//! the signed-in account's own directory, so each user's memory is separate.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// Marks recalled memory appended to a user message; display code cuts it.
pub const RECALL_OPEN: &str = "\n\n<recalled_memory>";
const MAX_ITEMS: usize = 300;
const MAX_TEXT: usize = 500;
/// Character cap of the always-on prompt section.
const ALWAYS_ON_LIMIT: usize = 2400;
const RECALL_LIMIT: usize = 4;
/// Same-kind entries this similar are updated instead of duplicated.
const DUPLICATE_SIMILARITY: f32 = 0.6;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// Standing instruction ("always answer in Turkish").
    Instruction,
    /// Taste or way of working ("prefers small diffs").
    Preference,
    /// Who the user is (name, role, timezone).
    Profile,
    /// A project, repo or workspace and what it is about.
    Project,
    /// Anything else worth keeping.
    Fact,
}

impl Kind {
    fn always_on(self) -> bool {
        matches!(self, Kind::Instruction | Kind::Preference | Kind::Profile)
    }

    fn parse(raw: &str) -> Option<Self> {
        serde_json::from_value(serde_json::json!(raw.trim().to_lowercase())).ok()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Memory {
    pub id: u32,
    pub kind: Kind,
    pub text: String,
    #[serde(default)]
    pub tags: Vec<String>,
    pub created: u64,
    pub updated: u64,
}

#[derive(Default, Serialize, Deserialize)]
struct File {
    next_id: u32,
    items: Vec<Memory>,
}

pub struct MemoryStore {
    path: Option<PathBuf>,
    file: Mutex<File>,
}

impl MemoryStore {
    pub fn open(path: Option<PathBuf>) -> Self {
        let file = path
            .as_ref()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default();
        Self { path, file: Mutex::new(file) }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, File> {
        self.file.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn all(&self) -> Vec<Memory> {
        self.lock().items.clone()
    }

    /// Save a memory, or refresh a near-identical one of the same kind.
    pub fn save(&self, kind: Kind, text: &str, tags: &[String]) -> Result<String, String> {
        let text = clean(text)?;
        let stems = stems(&text);
        let mut file = self.lock();
        let now = now_secs();
        if let Some(m) = file.items.iter_mut().find(|m| m.kind == kind && similarity(&stems, &stems_of(m)) >= DUPLICATE_SIMILARITY) {
            m.text = text;
            m.tags = merge_tags(&m.tags, tags);
            m.updated = now;
            let msg = format!("Updated memory #{} (it said nearly the same).", m.id);
            drop(file);
            self.persist()?;
            return Ok(msg);
        }
        if file.items.len() >= MAX_ITEMS {
            return Err(format!("memory is full ({MAX_ITEMS} items); forget something first"));
        }
        file.next_id += 1;
        let id = file.next_id;
        file.items.push(Memory { id, kind, text, tags: merge_tags(&[], tags), created: now, updated: now });
        drop(file);
        self.persist()?;
        Ok(format!("Saved memory #{id}."))
    }

    pub fn update(&self, id: u32, text: &str) -> Result<String, String> {
        let text = clean(text)?;
        let mut file = self.lock();
        let m = file.items.iter_mut().find(|m| m.id == id).ok_or_else(|| format!("no memory #{id}"))?;
        m.text = text;
        m.updated = now_secs();
        drop(file);
        self.persist()?;
        Ok(format!("Updated memory #{id}."))
    }

    pub fn forget(&self, id: u32) -> Result<String, String> {
        let mut file = self.lock();
        let before = file.items.len();
        file.items.retain(|m| m.id != id);
        if file.items.len() == before {
            return Err(format!("no memory #{id}"));
        }
        drop(file);
        self.persist()?;
        Ok(format!("Forgot memory #{id}."))
    }

    /// Ranked search over all memories (used by the tool and for recall).
    pub fn search(&self, query: &str, limit: usize, only_recallable: bool) -> Vec<Memory> {
        let file = self.lock();
        let pool: Vec<&Memory> = file.items.iter().filter(|m| !(only_recallable && m.kind.always_on())).collect();
        let query = stems(query);
        if query.is_empty() {
            return Vec::new();
        }
        // Rare words decide relevance; common ones barely count.
        let docs: Vec<HashSet<String>> = pool.iter().map(|m| stems_of(m)).collect();
        let n = docs.len().max(1) as f32;
        let mut scored: Vec<(f32, &Memory)> = pool
            .iter()
            .zip(&docs)
            .filter_map(|(m, doc)| {
                let score: f32 = query
                    .iter()
                    .filter(|q| doc.contains(*q))
                    .map(|q| (n / docs.iter().filter(|d| d.contains(q)).count() as f32).ln() + 1.0)
                    .sum();
                (score > 0.0).then_some((score, *m))
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.updated.cmp(&a.1.updated)));
        scored.into_iter().take(limit).map(|(_, m)| m.clone()).collect()
    }

    /// Memories relevant to one user message, formatted to append to it.
    pub fn recall(&self, message: &str) -> Option<String> {
        let hits = self.search(message, RECALL_LIMIT, true);
        (!hits.is_empty()).then(|| format!("{RECALL_OPEN}\n{}\n</recalled_memory>", hits.iter().map(line).collect::<Vec<_>>().join("\n")))
    }

    /// Always-on section for the system prompt (newest first, capped).
    pub fn always_on(&self) -> String {
        let file = self.lock();
        let mut items: Vec<&Memory> = file.items.iter().filter(|m| m.kind.always_on()).collect();
        items.sort_by_key(|m| (m.kind != Kind::Instruction, std::cmp::Reverse(m.updated)));
        let mut out = String::new();
        for m in items {
            let l = line(m);
            if out.len() + l.len() > ALWAYS_ON_LIMIT {
                break;
            }
            out.push_str(&l);
            out.push('\n');
        }
        out
    }

    fn persist(&self) -> Result<(), String> {
        let Some(path) = &self.path else { return Ok(()) };
        let json = serde_json::to_string_pretty(&*self.lock()).map_err(|e| e.to_string())?;
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, json).and_then(|()| std::fs::rename(&tmp, path)).map_err(|e| format!("cannot save memory: {e}"))
    }
}

/// The text a person typed, without recalled memory or attached files.
pub fn visible(text: &str) -> &str {
    let cut = [RECALL_OPEN, crate::mentions::ATTACHMENTS_OPEN].iter().filter_map(|m| text.find(m)).min();
    cut.map_or(text, |i| &text[..i])
}

fn line(m: &Memory) -> String {
    let kind = serde_json::to_value(m.kind).ok().and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default();
    let tags = if m.tags.is_empty() { String::new() } else { format!(" [{}]", m.tags.join(", ")) };
    format!("#{} ({kind}) {}{tags}", m.id, m.text)
}

/// Trim, cap and refuse secrets: memory must never hold credentials.
fn clean(text: &str) -> Result<String, String> {
    let text = text.trim();
    if text.is_empty() {
        return Err("memory text is empty".into());
    }
    let lower = text.to_lowercase();
    let secret_words = ["password", "parola", "şifre", "api key", "api_key", "secret", "token:", "private key"];
    let looks_like_key = text.split_whitespace().any(|w| {
        w.len() >= 24 && w.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c)) && w.chars().any(|c| c.is_ascii_digit())
    });
    if looks_like_key || secret_words.iter().any(|w| lower.contains(w)) && text.chars().any(|c| c.is_ascii_digit()) {
        return Err("this looks like a secret (password, key or token); memory does not store secrets".into());
    }
    Ok(text.chars().take(MAX_TEXT).collect())
}

fn merge_tags(old: &[String], new: &[String]) -> Vec<String> {
    let mut tags: Vec<String> = old.iter().chain(new).map(|t| t.trim().to_lowercase()).filter(|t| !t.is_empty()).collect();
    tags.sort();
    tags.dedup();
    tags.truncate(8);
    tags
}

fn stems_of(m: &Memory) -> HashSet<String> {
    let mut s = stems(&m.text);
    s.extend(m.tags.iter().flat_map(|t| stems(t)));
    s
}

/// Lowercased words cut to 4 characters: a crude stemmer that copes with
/// Turkish suffixes and consonant changes ("projesi" -> "proj", "kitabı" ->
/// "kita") and English plurals; ranking still favors rare words.
pub fn stems(text: &str) -> HashSet<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .map(|w| w.to_lowercase())
        .filter(|w| w.chars().count() >= 3 && !STOP.contains(&w.as_str()))
        .map(|w| w.chars().take(4).collect())
        .collect()
}

const STOP: [&str; 24] = [
    "the", "and", "for", "with", "that", "this", "from", "you", "your", "are", "was", "bir", "bu", "şu", "ile", "için",
    "gibi", "daha", "çok", "olan", "ama", "veya", "nasıl", "neden",
];

fn similarity(a: &HashSet<String>, b: &HashSet<String>) -> f32 {
    let union = a.union(b).count();
    if union == 0 { 0.0 } else { a.intersection(b).count() as f32 / union as f32 }
}

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

// ---------------------------------------------------------------------------
// Tool (main agent only; the engine passes the store).
// ---------------------------------------------------------------------------

pub const TOOL: &str = "memory";

pub struct MemoryTool;

impl crate::tools::Tool for MemoryTool {
    fn name(&self) -> &str {
        TOOL
    }

    fn description(&self) -> &str {
        "Long-term memory about the user, kept across chats. `save` when the user shares a lasting fact about \
         themselves, a preference, a standing instruction or a project, or asks you to remember something; \
         `update`/`forget` by `id` when it changes or they ask; `search` before asking the user something they \
         may have told you before. Save short, self-contained statements in the user's language. Never save \
         secrets, one-off task details or things already in the code. Instructions, preferences and profile are \
         always shown to you; projects and facts are recalled when relevant."
    }

    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "action": { "type": "string", "enum": ["save", "update", "forget", "search", "list"] },
                "kind": { "type": "string", "enum": ["instruction", "preference", "profile", "project", "fact"] },
                "text": { "type": "string", "description": "save/update: the statement (max 500 chars)" },
                "tags": { "type": "array", "items": { "type": "string" }, "description": "save: a few keywords, e.g. project name" },
                "id": { "type": "integer", "description": "update/forget" },
                "query": { "type": "string", "description": "search" }
            },
            "required": ["action"]
        })
    }

    fn is_mutating(&self) -> bool {
        false
    }

    fn execute<'a>(
        &'a self,
        _args: serde_json::Value,
        _ctx: crate::tools::ToolContext,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<crate::types::ToolOutcome, crate::types::AgentError>> + Send + 'a>> {
        Box::pin(async { Err(crate::types::AgentError::Tool("memory is executed by the engine".into())) })
    }
}

/// Run one `memory` tool call against `store`.
pub fn run_tool(store: &MemoryStore, args: &serde_json::Value) -> Result<String, String> {
    let s = |k: &str| args.get(k).and_then(serde_json::Value::as_str).unwrap_or_default();
    let id = || args.get("id").and_then(serde_json::Value::as_u64).and_then(|v| u32::try_from(v).ok()).ok_or("`id` is required");
    match s("action") {
        "save" => {
            let kind = Kind::parse(s("kind")).unwrap_or(Kind::Fact);
            let tags: Vec<String> = args
                .get("tags")
                .and_then(serde_json::Value::as_array)
                .map(|a| a.iter().filter_map(|t| t.as_str().map(str::to_string)).collect())
                .unwrap_or_default();
            store.save(kind, s("text"), &tags)
        }
        "update" => store.update(id()?, s("text")),
        "forget" => store.forget(id()?),
        "search" => {
            let hits = store.search(s("query"), 8, false);
            Ok(if hits.is_empty() { "No matching memories.".into() } else { hits.iter().map(line).collect::<Vec<_>>().join("\n") })
        }
        "list" => {
            let all = store.all();
            Ok(if all.is_empty() { "Memory is empty.".into() } else { all.iter().map(line).collect::<Vec<_>>().join("\n") })
        }
        other => Err(format!("unknown memory action `{other}`")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store(tag: &str) -> (MemoryStore, PathBuf) {
        let dir = std::env::temp_dir().join(format!("codeagent-memory-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("memory.json");
        (MemoryStore::open(Some(path.clone())), dir)
    }

    #[test]
    fn saves_dedupes_recalls_and_survives_restart() {
        let (mem, dir) = store("basic");
        mem.save(Kind::Instruction, "Always answer in Turkish", &[]).expect("save");
        mem.save(Kind::Project, "Aumory: Rust coding agent with a Go backend and Cloudflare web panel", &["aumory".into()]).expect("save");
        mem.save(Kind::Project, "Kitap uygulaması: Flutter ile okuma takibi", &[]).expect("save");
        let again = mem.save(Kind::Instruction, "Always answer in Turkish please", &[]).expect("dedupe");
        assert!(again.starts_with("Updated memory #1"));
        assert_eq!(mem.all().len(), 3);

        assert!(mem.always_on().contains("Always answer in Turkish please"));
        assert!(!mem.always_on().contains("Aumory"), "projects are not always-on");
        let recalled = mem.recall("aumory backend'inde hata var").expect("relevant");
        assert!(recalled.contains("Go backend") && !recalled.contains("Flutter"));
        assert!(mem.recall("hava nasıl?").is_none(), "nothing irrelevant is injected");
        assert!(mem.recall("kitabı uygulamasını güncelle").expect("stemmed").contains("Flutter"));

        let reopened = MemoryStore::open(Some(dir.join("memory.json")));
        assert_eq!(reopened.all().len(), 3);
        reopened.forget(2).expect("forget");
        assert!(reopened.recall("aumory").is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn refuses_secrets_and_strips_recall_from_display() {
        let (mem, dir) = store("secrets");
        assert!(mem.save(Kind::Fact, "my api key is sk-ABCDEF1234567890abcdef12", &[]).is_err());
        assert!(mem.save(Kind::Fact, "şifre: 123456", &[]).is_err());
        assert_eq!(visible("hello\n\n<recalled_memory>\n#1 x\n</recalled_memory>"), "hello");
        std::fs::remove_dir_all(&dir).ok();
    }
}
