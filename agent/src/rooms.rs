//! Work rooms: the shared project space of an agent team.
//!
//! A room has a goal, a task board and shared notes. The board is what keeps
//! a team from duplicating work: every task has at most one owner, claiming
//! is a single locked step, and duplicate titles are refused. It supports the
//! three ways a team can be set up:
//! - managed: the main agent gives each agent its own task (no board needed);
//! - independent: agents get only the room goal, split it into board tasks
//!   and claim them;
//! - mixed: some agents have their own task, the rest pick from the board.
//!
//! Pure data with plain methods; [`crate::subagents::SubagentHub`] calls them
//! under its lock, so every operation here is atomic.

use std::collections::{HashMap, VecDeque};

use serde::{Deserialize, Serialize};
use shared::{RoomInfo, RoomTask, SubagentMessage};

/// Open + claimed tasks one room may hold.
const MAX_OPEN_TASKS: usize = 12;
/// Tasks one agent may own at the same time.
const MAX_CLAIMS_PER_AGENT: usize = 2;
const MAX_NOTES: usize = 40;
const TITLE_LIMIT: usize = 200;
const TEXT_LIMIT: usize = 2000;

#[derive(Default, Serialize, Deserialize)]
pub struct Rooms {
    rooms: HashMap<String, RoomInfo>,
    #[serde(default)]
    next_task: u32,
}

impl Rooms {
    pub fn get(&self, name: &str) -> Option<&RoomInfo> {
        self.rooms.get(name)
    }

    pub fn all(&self) -> Vec<RoomInfo> {
        let mut rooms: Vec<RoomInfo> = self.rooms.values().cloned().collect();
        rooms.sort_by(|a, b| a.name.cmp(&b.name));
        rooms
    }

    fn room(&mut self, name: &str) -> &mut RoomInfo {
        self.rooms.entry(name.to_string()).or_insert_with(|| RoomInfo { name: name.to_string(), ..Default::default() })
    }

    /// Set the shared goal (the main agent defines it; teams plan around it).
    pub fn set_goal(&mut self, name: &str, goal: &str) {
        self.room(name).goal = cut(goal.trim(), TEXT_LIMIT);
    }

    /// Add tasks to the board. Titles already on the board are skipped.
    /// Returns the ids that were added.
    pub fn plan(&mut self, name: &str, titles: &[String]) -> Result<Vec<u32>, String> {
        let mut added = Vec::new();
        for title in titles.iter().map(|t| cut(t.trim(), TITLE_LIMIT)).filter(|t| !t.is_empty()) {
            let room = self.room(name);
            if room.tasks.iter().any(|t| same(&t.title, &title)) {
                continue;
            }
            if room.tasks.iter().filter(|t| t.status != "done").count() >= MAX_OPEN_TASKS {
                return Err(format!("the board already has {MAX_OPEN_TASKS} unfinished tasks; finish some first"));
            }
            self.next_task += 1;
            let id = self.next_task;
            self.room(name).tasks.push(RoomTask { id, title, status: "open".into(), owner: None, result: String::new() });
            added.push(id);
        }
        Ok(added)
    }

    /// Take an open task. Fails if someone else already owns it.
    pub fn claim(&mut self, name: &str, task_id: u32, agent: &str) -> Result<String, String> {
        let room = self.rooms.get_mut(name).ok_or_else(|| format!("room `{name}` has no board yet"))?;
        let owned = room.tasks.iter().filter(|t| t.status == "claimed" && t.owner.as_deref() == Some(agent)).count();
        let task = room.tasks.iter_mut().find(|t| t.id == task_id).ok_or_else(|| format!("no task #{task_id} in `{name}`"))?;
        match (task.status.as_str(), task.owner.as_deref()) {
            ("done", _) => Err(format!("task #{task_id} is already done")),
            ("claimed", Some(owner)) if owner != agent => Err(format!("task #{task_id} is owned by `{owner}`; pick another or offer help")),
            ("claimed", _) => Ok(task.title.clone()),
            _ if owned >= MAX_CLAIMS_PER_AGENT => Err(format!("finish your {owned} claimed tasks before taking more")),
            _ => {
                task.status = "claimed".into();
                task.owner = Some(agent.to_string());
                Ok(task.title.clone())
            }
        }
    }

    /// Mark the caller's task done with a short result.
    pub fn complete(&mut self, name: &str, task_id: u32, agent: &str, result: &str) -> Result<String, String> {
        let task = self
            .rooms
            .get_mut(name)
            .and_then(|r| r.tasks.iter_mut().find(|t| t.id == task_id))
            .ok_or_else(|| format!("no task #{task_id} in `{name}`"))?;
        if task.owner.as_deref() != Some(agent) {
            return Err(format!("claim task #{task_id} before completing it"));
        }
        task.status = "done".into();
        task.result = cut(result.trim(), TEXT_LIMIT);
        Ok(task.title.clone())
    }

    /// Give a claimed task back to the board.
    pub fn release(&mut self, name: &str, task_id: u32, agent: &str) -> Result<(), String> {
        let task = self
            .rooms
            .get_mut(name)
            .and_then(|r| r.tasks.iter_mut().find(|t| t.id == task_id && t.status == "claimed"))
            .ok_or_else(|| format!("no claimed task #{task_id} in `{name}`"))?;
        if task.owner.as_deref() != Some(agent) {
            return Err(format!("task #{task_id} is not yours"));
        }
        task.status = "open".into();
        task.owner = None;
        Ok(())
    }

    /// Reopen everything `agent` still owns (it stopped). Returns changed rooms.
    pub fn release_all(&mut self, agent: &str) -> Vec<String> {
        self.reassign(agent, None)
    }

    /// Move `from`'s claimed tasks to `to` (a handoff) or back to open (`None`).
    pub fn reassign(&mut self, from: &str, to: Option<&str>) -> Vec<String> {
        let mut changed = Vec::new();
        for room in self.rooms.values_mut() {
            for task in room.tasks.iter_mut().filter(|t| t.status == "claimed" && t.owner.as_deref() == Some(from)) {
                task.owner = to.map(str::to_string);
                if to.is_none() {
                    task.status = "open".into();
                }
                if !changed.contains(&room.name) {
                    changed.push(room.name.clone());
                }
            }
        }
        changed
    }

    /// Share a finding, code pointer or result with the whole room.
    pub fn share(&mut self, name: &str, note: SubagentMessage) {
        let room = self.room(name);
        let mut notes: VecDeque<SubagentMessage> = std::mem::take(&mut room.notes).into();
        notes.push_back(SubagentMessage { text: cut(&note.text, TEXT_LIMIT), ..note });
        while notes.len() > MAX_NOTES {
            notes.pop_front();
        }
        room.notes = notes.into();
    }

    /// Board as text for an agent; `members` is a line per teammate.
    pub fn board_text(&self, name: &str, members: &[String]) -> String {
        let Some(room) = self.rooms.get(name) else {
            return format!("Room `{name}` has no goal or tasks yet.\nMembers:\n{}", members.join("\n"));
        };
        let tasks: Vec<String> = room
            .tasks
            .iter()
            .map(|t| {
                let owner = t.owner.as_deref().map(|o| format!(" by {o}")).unwrap_or_default();
                let result = if t.result.is_empty() { String::new() } else { format!(" -> {}", cut(&t.result, 200)) };
                format!("#{} [{}{owner}] {}{result}", t.id, t.status, t.title)
            })
            .collect();
        let notes: Vec<String> = room.notes.iter().rev().take(10).rev().map(|n| format!("- {}: {}", n.from, cut(&n.text, 300))).collect();
        format!(
            "Room `{name}`\nGoal: {}\nMembers:\n{}\nTasks:\n{}\nRecent shared notes:\n{}",
            if room.goal.is_empty() { "(none)" } else { &room.goal },
            members.join("\n"),
            if tasks.is_empty() { "(none yet; split the goal with action `plan`)".into() } else { tasks.join("\n") },
            if notes.is_empty() { "(none)".into() } else { notes.join("\n") },
        )
    }
}

fn same(a: &str, b: &str) -> bool {
    let norm = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
    norm(a) == norm(b)
}

fn cut(text: &str, limit: usize) -> String {
    if text.len() <= limit {
        return text.to_string();
    }
    let mut end = limit;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…", &text[..end])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn note(from: &str, text: &str) -> SubagentMessage {
        SubagentMessage { from: from.into(), to: "room:api".into(), kind: "note".into(), text: text.into(), at: 0 }
    }

    #[test]
    fn board_prevents_duplicates_and_double_ownership() {
        let mut rooms = Rooms::default();
        rooms.set_goal("api", "ship the users API");
        let ids = rooms.plan("api", &["Write handler".into(), "write   HANDLER".into(), "Add tests".into()]).expect("plan");
        assert_eq!(ids.len(), 2, "duplicate title skipped");

        assert!(rooms.claim("api", ids[0], "a").is_ok());
        assert!(rooms.claim("api", ids[0], "b").is_err(), "already owned");
        assert!(rooms.complete("api", ids[0], "b", "x").is_err(), "only the owner completes");
        assert!(rooms.complete("api", ids[0], "a", "handler in src/users.rs").is_ok());
        assert!(rooms.claim("api", ids[0], "b").is_err(), "done tasks stay done");

        assert!(rooms.claim("api", ids[1], "b").is_ok());
        assert_eq!(rooms.release_all("b"), vec!["api".to_string()]);
        assert_eq!(rooms.get("api").unwrap().tasks[1].status, "open", "stopped agent's task reopens");

        rooms.claim("api", ids[1], "b").expect("claim");
        rooms.reassign("b", Some("c"));
        assert_eq!(rooms.get("api").unwrap().tasks[1].owner.as_deref(), Some("c"), "handoff moves ownership");

        rooms.share("api", note("a", "endpoint is /v2/users"));
        let text = rooms.board_text("api", &["- a".into()]);
        assert!(text.contains("Goal: ship the users API") && text.contains("[done by a] Write handler") && text.contains("/v2/users"));
    }

    #[test]
    fn limits_hold() {
        let mut rooms = Rooms::default();
        let titles: Vec<String> = (0..MAX_OPEN_TASKS + 1).map(|i| format!("task {i}")).collect();
        assert!(rooms.plan("r", &titles).is_err());
        let ids = rooms.plan("s", &["a".into(), "b".into(), "c".into()]).expect("plan");
        rooms.claim("s", ids[0], "x").expect("1");
        rooms.claim("s", ids[1], "x").expect("2");
        assert!(rooms.claim("s", ids[2], "x").is_err(), "claim cap per agent");
    }
}
