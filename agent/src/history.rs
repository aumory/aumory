//! Chat history and continuity across chats.
//!
//! Every chat keeps a structured summary that is built from the transcript
//! itself (no model call, zero tokens) after each turn: the goal, the latest
//! requests, the outcome, files changed, errors met and work left open.
//!
//! A new chat finds earlier work cheaply, in escalating steps:
//! 1. `find`: rank chats by time window and keywords using only summaries;
//! 2. `read`: the summary plus just the messages that match a query;
//! 3. `ask`: a focused question answered by one small model call over the
//!    summary and those matching excerpts (never the whole transcript).
//! Old chats are only read, never changed.

use serde::{Deserialize, Serialize};
use shared::{MessageRole, PlanStep, PlanStepStatus};

use crate::memory::stems;
use crate::types::AgentMessage;

const MAX_LIST: usize = 6;
const LINE: usize = 160;
const EXCERPT_LIMIT: usize = 6000;

/// Structured, transcript-derived summary of one chat.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ChatSummary {
    pub goal: String,
    pub recent_requests: Vec<String>,
    pub outcome: String,
    pub files: Vec<String>,
    pub errors: Vec<String>,
    pub open: Vec<String>,
    pub turns: u32,
}

/// What `find`/`read` need to know about a stored chat.
pub struct ChatRef<'a> {
    pub number: usize,
    pub title: &'a str,
    pub created: u64,
    pub updated: u64,
    pub summary: &'a ChatSummary,
    pub messages: &'a [AgentMessage],
}

/// Build the summary from a transcript and its plan.
pub fn summarize(messages: &[AgentMessage], plan: &[PlanStep]) -> ChatSummary {
    let mut s = ChatSummary::default();
    let requests: Vec<&AgentMessage> = messages.iter().filter(|m| m.role == MessageRole::User && !m.is_steering).collect();
    s.turns = requests.len() as u32;
    s.goal = requests.first().map(|m| short(crate::memory::visible(&m.content))).unwrap_or_default();
    // The latest requests after the first one (the goal).
    let later: Vec<&&AgentMessage> = requests.iter().skip(1).collect();
    s.recent_requests = later.iter().rev().take(3).rev().map(|m| short(crate::memory::visible(&m.content))).collect();
    s.outcome = messages
        .iter()
        .rev()
        .find(|m| m.role == MessageRole::Assistant && !m.content.trim().is_empty())
        .map(|m| short(&m.content))
        .unwrap_or_default();
    for m in messages {
        for call in &m.tool_calls {
            if crate::tools::is_edit_tool(&call.name) {
                let args = serde_json::from_str::<serde_json::Value>(&call.arguments).unwrap_or_default();
                for path in crate::tools::edit_paths(&call.name, &args) {
                    if !s.files.contains(&path) {
                        s.files.push(path);
                    }
                }
            }
        }
        if m.role == MessageRole::Tool && looks_failed(&m.content) {
            let first = short(m.content.lines().next().unwrap_or_default());
            if !s.errors.contains(&first) {
                s.errors.push(first);
            }
        }
    }
    s.files.truncate(20);
    let keep = s.errors.len().saturating_sub(5);
    s.errors.drain(..keep);
    s.open = plan.iter().filter(|p| p.status != PlanStepStatus::Done).map(|p| p.title.clone()).collect();
    s
}

fn looks_failed(output: &str) -> bool {
    let head: String = output.chars().take(200).collect::<String>().to_lowercase();
    ["error", "failed", "permission denied", "panicked", "exit code: 1", "not found"].iter().any(|w| head.contains(w))
}

/// `find`: chats ranked by keywords inside an optional time window.
/// `from_hours_ago`/`to_hours_ago` bound the last update ("half an hour ago",
/// "two days ago" become 0.5 / 48). Without a query, newest first.
pub fn find(chats: &[ChatRef<'_>], query: &str, from_hours_ago: Option<f64>, to_hours_ago: Option<f64>, now: u64) -> String {
    let age_h = |c: &ChatRef<'_>| now.saturating_sub(c.updated) as f64 / 3600.0;
    let q = stems(query);
    let mut hits: Vec<(usize, &ChatRef<'_>)> = chats
        .iter()
        .filter(|c| from_hours_ago.is_none_or(|h| age_h(c) <= h + 0.25) && to_hours_ago.is_none_or(|h| age_h(c) + 0.25 >= h))
        .map(|c| {
            let doc = stems(&format!(
                "{} {} {} {} {} {}",
                c.title,
                c.summary.goal,
                c.summary.recent_requests.join(" "),
                c.summary.outcome,
                c.summary.files.join(" "),
                c.summary.open.join(" ")
            ));
            (q.iter().filter(|w| doc.contains(*w)).count(), c)
        })
        .filter(|(score, _)| q.is_empty() || *score > 0)
        .collect();
    hits.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.updated.cmp(&a.1.updated)));
    if hits.is_empty() {
        return "No earlier chat matches. Try fewer or different keywords, or a wider time window.".into();
    }
    hits.iter().take(MAX_LIST).map(|(_, c)| card(c, now)).collect::<Vec<_>>().join("\n\n")
}

/// `read`: the summary plus only the messages that match `query` (or the
/// last few when there is no query), capped in size.
pub fn read(chat: &ChatRef<'_>, query: &str, now: u64) -> String {
    let q = stems(query);
    let mut excerpt = String::new();
    let picked: Vec<&AgentMessage> = if q.is_empty() {
        chat.messages.iter().rev().filter(|m| m.role != MessageRole::Tool).take(6).collect::<Vec<_>>().into_iter().rev().collect()
    } else {
        let mut scored: Vec<(usize, usize, &AgentMessage)> = chat
            .messages
            .iter()
            .enumerate()
            .map(|(i, m)| (stems(&m.content).iter().filter(|w| q.contains(*w)).count(), i, m))
            .filter(|(s, _, _)| *s > 0)
            .collect();
        scored.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
        let mut top: Vec<(usize, &AgentMessage)> = scored.into_iter().take(8).map(|(_, i, m)| (i, m)).collect();
        top.sort_by_key(|(i, _)| *i);
        top.into_iter().map(|(_, m)| m).collect()
    };
    for m in picked {
        let role = match m.role {
            MessageRole::User => "user",
            MessageRole::Assistant => "assistant",
            MessageRole::Tool => "tool",
            MessageRole::System => continue,
        };
        let text: String = crate::memory::visible(&m.content).chars().take(1200).collect();
        if excerpt.len() + text.len() > EXCERPT_LIMIT {
            break;
        }
        excerpt.push_str(&format!("[{role}] {}\n", text.trim()));
    }
    format!("{}\n\nRelevant messages (read-only):\n{}", card(chat, now), if excerpt.is_empty() { "(none matched)".into() } else { excerpt })
}

/// Compact card of one chat (also used in the system prompt's recent list).
pub fn card(c: &ChatRef<'_>, now: u64) -> String {
    let s = c.summary;
    let mut out = format!("chat {} \"{}\" — updated {} ({}), {} turns", c.number, short(c.title), date(c.updated), ago(now, c.updated), s.turns);
    let mut field = |name: &str, value: String| {
        if !value.is_empty() {
            out.push_str(&format!("\n  {name}: {value}"));
        }
    };
    field("goal", s.goal.clone());
    if s.recent_requests.len() > 1 || s.recent_requests.first().is_some_and(|r| r != &s.goal) {
        field("latest requests", s.recent_requests.join(" | "));
    }
    field("outcome", s.outcome.clone());
    field("files", s.files.join(", "));
    field("errors", s.errors.join(" | "));
    field("open", s.open.join(" | "));
    out
}

/// Recent other chats for the system prompt. Dates only (no "x min ago"),
/// so the text does not change between rounds.
pub fn recent_list(chats: &[ChatRef<'_>]) -> String {
    let mut sorted: Vec<&ChatRef<'_>> = chats.iter().collect();
    sorted.sort_by(|a, b| b.updated.cmp(&a.updated));
    sorted
        .iter()
        .take(5)
        .map(|c| {
            let open = if c.summary.open.is_empty() { String::new() } else { format!("; open: {}", c.summary.open.len()) };
            // A few changed files answer most "what did we do" questions for free.
            let files = match c.summary.files.as_slice() {
                [] => String::new(),
                f if f.len() <= 3 => format!("; files: {}", f.join(", ")),
                f => format!("; files: {} +{}", f[..3].join(", "), f.len() - 3),
            };
            format!("- chat {} \"{}\" ({}){files}{open}", c.number, short(c.title), date(c.updated))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Prompt for `ask`: answer one question about an old chat from its card and
/// matching excerpts only.
pub fn ask_prompt(chat: &ChatRef<'_>, question: &str, now: u64) -> String {
    format!(
        "Answer the question about an earlier chat using only the record below. Be brief and concrete: list \
         what was done, decisions, files, errors and anything left open that the question needs. If the record \
         does not contain the answer, say so.\n\nQuestion: {question}\n\nRecord:\n{}",
        read(chat, question, now)
    )
}

fn short(text: &str) -> String {
    let line = text.trim().lines().next().unwrap_or_default();
    if line.chars().count() <= LINE {
        return line.to_string();
    }
    format!("{}…", line.chars().take(LINE).collect::<String>())
}

fn ago(now: u64, then: u64) -> String {
    let mins = now.saturating_sub(then) / 60;
    match mins {
        0 => "just now".into(),
        1..=59 => format!("{mins} min ago"),
        60..=2879 => format!("{} h ago", mins / 60),
        _ => format!("{} days ago", mins / 1440),
    }
}

/// `YYYY-MM-DD HH:MM` UTC from unix seconds (no date crate needed).
pub fn date(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let (h, m) = ((secs % 86_400) / 3600, (secs % 3600) / 60);
    // Howard Hinnant's civil-from-days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let mo = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(mo <= 2);
    format!("{y:04}-{mo:02}-{d:02} {h:02}:{m:02} UTC")
}

pub const TOOL: &str = "history";

pub struct HistoryTool;

impl crate::tools::Tool for HistoryTool {
    fn name(&self) -> &str {
        TOOL
    }

    fn description(&self) -> &str {
        "Earlier chats with this user, read-only. Use it when the user refers to past work (\"what did we do half an \
         hour ago\", \"continue where we left off\", \"the bug we could not fix\"), instead of asking them to repeat it. \
         Escalate only as needed: `find` (summaries ranked by `query` keywords and an optional time window in hours: \
         half an hour ago -> from_hours_ago 1; two days ago -> from_hours_ago 72, to_hours_ago 36), then `read` one \
         `chat` (its summary plus only the messages matching `query`), or `ask` a `question` about it (a short answer \
         built from its record). Never load whole chats."
    }

    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "action": { "type": "string", "enum": ["find", "read", "ask"] },
                "query": { "type": "string", "description": "keywords: project, file, error, topic" },
                "from_hours_ago": { "type": "number", "description": "find: only chats updated within this many hours" },
                "to_hours_ago": { "type": "number", "description": "find: only chats updated at least this many hours ago" },
                "chat": { "type": "integer", "description": "read/ask: chat number from find" },
                "question": { "type": "string", "description": "ask: what you need to know" }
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
        Box::pin(async { Err(crate::types::AgentError::Tool("history is executed by the engine".into())) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ToolCall;

    fn chat() -> Vec<AgentMessage> {
        vec![
            AgentMessage::user("Snake oyunu yaz, canvas ile"),
            AgentMessage::assistant("", vec![ToolCall { id: "1".into(), name: "write_file".into(), arguments: r#"{"path":"game/snake.js","content":"x"}"#.into() }]),
            AgentMessage::tool_result("1", "wrote game/snake.js"),
            AgentMessage::user("çarpışma hatasını düzelt"),
            AgentMessage::assistant("", vec![ToolCall { id: "2".into(), name: "run_shell".into(), arguments: r#"{"command":"npm test"}"#.into() }]),
            AgentMessage::tool_result("2", "Error: collision test failed at snake.js:40"),
            AgentMessage::assistant("Hata henüz çözülmedi; snake.js:40 kontrol edilmeli.", vec![]),
        ]
    }

    #[test]
    fn summary_captures_goal_files_errors_and_open_work() {
        let plan = vec![PlanStep { title: "Fix collision".into(), status: PlanStepStatus::InProgress }];
        let s = summarize(&chat(), &plan);
        assert_eq!(s.goal, "Snake oyunu yaz, canvas ile");
        assert_eq!(s.turns, 2);
        assert_eq!(s.files, vec!["game/snake.js"]);
        assert!(s.errors[0].contains("collision test failed"));
        assert_eq!(s.open, vec!["Fix collision"]);
        assert!(s.outcome.contains("çözülmedi"));
    }

    #[test]
    fn find_and_read_use_time_keywords_and_excerpts() {
        let msgs = chat();
        let snake = summarize(&msgs, &[]);
        let other_msgs = vec![AgentMessage::user("README yaz")];
        let other = summarize(&other_msgs, &[]);
        let now = 1_800_000_000;
        let chats = [
            ChatRef { number: 1, title: "Snake", created: now - 3 * 86_400, updated: now - 2 * 86_400, summary: &snake, messages: &msgs },
            ChatRef { number: 2, title: "Docs", created: now - 3600, updated: now - 1800, summary: &other, messages: &other_msgs },
        ];
        assert!(find(&chats, "oyun", None, None, now).starts_with("chat 1"));
        let recent = find(&chats, "", Some(1.0), None, now);
        assert!(recent.starts_with("chat 2") && !recent.contains("chat 1"), "half an hour ago -> only the recent chat");
        assert!(find(&chats, "", Some(72.0), Some(36.0), now).starts_with("chat 1"), "two days ago");
        let excerpt = read(&chats[0], "collision hatası", now);
        assert!(excerpt.contains("collision test failed") && !excerpt.contains("README"));
        assert!(excerpt.len() < 3000, "only matching messages are returned");
        assert_eq!(date(0), "1970-01-01 00:00 UTC");
        assert_eq!(date(1_766_000_000), "2025-12-17 19:33 UTC");
    }
}
