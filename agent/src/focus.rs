//! Focus mode: lock onto one task and finish it.
//!
//! The model first states a contract with the `focus` tool: the goal, the kind
//! of work and 1-8 verifiable completion criteria. The runtime then enforces:
//! - no edits or commands before a contract exists;
//! - the same tool call (same name and arguments) at most twice per turn;
//! - long runs of read-only calls get a "stop exploring, act" nudge;
//! - failures get a "diagnose, fix, retry" nudge, and a third failure in a row
//!   asks for a different approach or an honest `block`;
//! - the turn may not end while criteria are unmet (up to two reminders), and
//!   a criterion is only met with evidence. After the reminders the turn ends
//!   and the dock shows the task as unfinished, so the agent can neither claim
//!   false success nor loop forever.
//!
//! Every engine (main agent and each sub-agent) owns its own state, so parallel
//! tasks never mix. Criteria are mirrored into the plan dock for live progress.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use shared::{PlanStep, PlanStepStatus};

const MAX_CRITERIA: usize = 8;
const REPEAT_LIMIT: u32 = 2;
const EXPLORE_NUDGE: u32 = 12;
const FAIL_LIMIT: u32 = 3;
const MAX_REMINDERS: u8 = 2;
const MIN_EVIDENCE: usize = 10;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Coding,
    Research,
    Debug,
    Tools,
    Team,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Criterion {
    pub text: String,
    pub met: bool,
    pub evidence: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Contract {
    pub goal: String,
    pub kind: Kind,
    pub criteria: Vec<Criterion>,
    pub blocked: Option<String>,
}

impl Contract {
    fn unmet(&self) -> Vec<(usize, &Criterion)> {
        self.criteria.iter().enumerate().filter(|(_, c)| !c.met).collect()
    }

    /// Criteria as plan steps for the live progress dock.
    pub fn as_plan(&self) -> Vec<PlanStep> {
        let first_open = self.criteria.iter().position(|c| !c.met);
        self.criteria
            .iter()
            .enumerate()
            .map(|(i, c)| PlanStep {
                title: c.text.clone(),
                status: if c.met {
                    PlanStepStatus::Done
                } else if self.blocked.is_some() {
                    PlanStepStatus::Blocked
                } else if Some(i) == first_open {
                    PlanStepStatus::InProgress
                } else {
                    PlanStepStatus::Pending
                },
            })
            .collect()
    }
}

/// Per-engine focus state: the contract (kept across turns until replaced or
/// cleared) and per-turn guard counters.
#[derive(Default)]
pub struct Focus {
    pub contract: Option<Contract>,
    calls: HashMap<String, u32>,
    explore_streak: u32,
    fail_streak: (String, u32),
    reminders: u8,
}

impl Focus {
    /// Reset the per-turn guards (the contract stays).
    pub fn new_turn(&mut self) {
        self.calls.clear();
        self.explore_streak = 0;
        self.fail_streak = (String::new(), 0);
        self.reminders = 0;
    }

    pub fn kind(&self) -> Option<Kind> {
        self.contract.as_ref().map(|c| c.kind)
    }

    /// Before a tool runs. `Some(reason)` rejects the call.
    pub fn before_tool(&mut self, name: &str, args: &str, mutating: bool) -> Option<String> {
        if name == TOOL {
            return None;
        }
        if mutating && self.contract.is_none() {
            return Some("Focus mode: first call `focus` with action `start`, the goal and the completion criteria. Then act.".into());
        }
        let key = format!("{name}\u{0}{args}");
        let seen = self.calls.entry(key).or_insert(0);
        *seen += 1;
        (*seen > REPEAT_LIMIT).then(|| {
            "Focus mode: you already made this exact call twice this turn. Use the result you have, or change the approach.".into()
        })
    }

    /// After a tool ran: a hint to append to its output, if any.
    pub fn after_tool(&mut self, name: &str, mutating: bool, ok: bool) -> Option<String> {
        if name == TOOL {
            return None;
        }
        if !ok {
            if self.fail_streak.0 == name {
                self.fail_streak.1 += 1;
            } else {
                self.fail_streak = (name.to_string(), 1);
            }
            return Some(if self.fail_streak.1 >= FAIL_LIMIT {
                format!("[focus] {} failures in a row. Stop repeating: change the approach, or if something outside your control blocks the task, call `focus` action `block` with the reason.", self.fail_streak.1)
            } else {
                "[focus] This failed. Read the error, fix its cause, then retry.".into()
            });
        }
        self.fail_streak = (String::new(), 0);
        if mutating {
            self.explore_streak = 0;
            return None;
        }
        self.explore_streak += 1;
        (self.explore_streak == EXPLORE_NUDGE).then(|| {
            format!("[focus] {EXPLORE_NUDGE} read-only calls in a row. You know enough: make the change, run it, or check a criterion.")
        })
    }

    /// When the model wants to end its turn: a reminder to continue, or
    /// `None` to let it finish.
    pub fn completion_gate(&mut self) -> Option<String> {
        if self.reminders >= MAX_REMINDERS {
            return None;
        }
        // Without a contract nothing was changed (edits are refused until one
        // exists), so a plain question may simply be answered.
        let reminder = match &self.contract {
            None => return None,
            Some(c) if c.blocked.is_some() => return None,
            Some(c) => {
                let unmet = c.unmet();
                if unmet.is_empty() {
                    return None;
                }
                let list: Vec<String> = unmet.iter().map(|(i, c)| format!("{}. {}", i + 1, c.text)).collect();
                format!(
                    "[focus] The task is not done. Unmet criteria:\n{}\nContinue the work. Mark a criterion met with `focus` action `check` and real evidence (test output, a command result). If something truly blocks you, use action `block` with the reason. Do not claim completion otherwise.",
                    list.join("\n")
                )
            }
        };
        self.reminders += 1;
        Some(reminder)
    }

    /// Run a `focus` tool call. Returns the reply and whether the plan dock
    /// should be refreshed.
    pub fn run_tool(&mut self, args: &serde_json::Value) -> Result<String, String> {
        let s = |k: &str| args.get(k).and_then(serde_json::Value::as_str).unwrap_or_default().trim().to_string();
        match s("action").as_str() {
            "start" => {
                let goal = s("goal");
                if goal.len() < 5 {
                    return Err("`start` needs the `goal`".into());
                }
                let kind: Kind = serde_json::from_value(serde_json::json!(s("kind"))).unwrap_or(Kind::Coding);
                let criteria: Vec<Criterion> = args
                    .get("criteria")
                    .and_then(serde_json::Value::as_array)
                    .map(|a| a.iter().filter_map(|c| c.as_str()).map(str::trim).filter(|c| !c.is_empty()).collect::<Vec<_>>())
                    .unwrap_or_default()
                    .into_iter()
                    .take(MAX_CRITERIA)
                    .map(|text| Criterion { text: text.into(), met: false, evidence: String::new() })
                    .collect();
                if criteria.is_empty() {
                    return Err("`start` needs 1-8 verifiable `criteria`, e.g. \"tests pass\" or \"game runs without console errors\"".into());
                }
                let n = criteria.len();
                self.contract = Some(Contract { goal, kind, criteria, blocked: None });
                self.reminders = 0;
                Ok(format!("Focus locked: {n} criteria. Work through them; check each with evidence."))
            }
            "check" => {
                let contract = self.contract.as_mut().ok_or("no focus contract; use `start` first")?;
                let index = args.get("index").and_then(serde_json::Value::as_u64).unwrap_or(0) as usize;
                let evidence = s("evidence");
                if evidence.len() < MIN_EVIDENCE {
                    return Err("`check` needs concrete `evidence` (what you ran or saw that proves it)".into());
                }
                let c = contract.criteria.get_mut(index.wrapping_sub(1)).ok_or(format!("no criterion {index}"))?;
                c.met = true;
                c.evidence = evidence;
                let left = contract.unmet().len();
                Ok(if left == 0 { "All criteria met. Give the final report now.".into() } else { format!("Criterion {index} met. {left} left.") })
            }
            "block" => {
                let reason = s("reason");
                if reason.len() < MIN_EVIDENCE {
                    return Err("`block` needs the concrete `reason`".into());
                }
                let contract = self.contract.as_mut().ok_or("no focus contract to block")?;
                contract.blocked = Some(reason);
                Ok("Marked blocked. Report what is done, the blocker, and what the user can do.".into())
            }
            "status" => Ok(match &self.contract {
                None => "No focus contract.".into(),
                Some(c) => format!(
                    "Goal: {}\n{}{}",
                    c.goal,
                    c.criteria.iter().enumerate().map(|(i, x)| format!("{}. [{}] {}", i + 1, if x.met { "x" } else { " " }, x.text)).collect::<Vec<_>>().join("\n"),
                    c.blocked.as_ref().map(|b| format!("\nBlocked: {b}")).unwrap_or_default()
                ),
            }),
            other => Err(format!("unknown focus action `{other}`")),
        }
    }
}

pub const TOOL: &str = "focus";

pub struct FocusTool;

impl crate::tools::Tool for FocusTool {
    fn name(&self) -> &str {
        TOOL
    }

    fn description(&self) -> &str {
        "Focus-mode task contract. `start`: lock the `goal`, its `kind` and 1-8 verifiable `criteria` before acting \
         (call again only if the user changes the task). `check`: mark criterion `index` (1-based) met with concrete \
         `evidence`. `block`: stop honestly with the `reason` when something outside your control prevents completion. \
         `status`: show the contract."
    }

    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "action": { "type": "string", "enum": ["start", "check", "block", "status"] },
                "goal": { "type": "string" },
                "kind": { "type": "string", "enum": ["coding", "research", "debug", "tools", "team"] },
                "criteria": { "type": "array", "items": { "type": "string" } },
                "index": { "type": "integer" },
                "evidence": { "type": "string" },
                "reason": { "type": "string" }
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
        Box::pin(async { Err(crate::types::AgentError::Tool("focus is executed by the engine".into())) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn started() -> Focus {
        let mut f = Focus::default();
        f.run_tool(&serde_json::json!({"action": "start", "goal": "Build snake game", "kind": "coding", "criteria": ["game runs", "tests pass"]}))
            .expect("start");
        f
    }

    #[test]
    fn edits_need_a_contract_and_repeats_are_cut() {
        let mut f = Focus::default();
        assert!(f.before_tool("write_file", "{}", true).is_some(), "no contract yet");
        assert!(f.before_tool("read_file", "{\"path\":\"a\"}", false).is_none(), "reading is fine");
        let mut f = started();
        assert!(f.before_tool("run_shell", "{\"command\":\"npm test\"}", true).is_none());
        assert!(f.before_tool("run_shell", "{\"command\":\"npm test\"}", true).is_none());
        assert!(f.before_tool("run_shell", "{\"command\":\"npm test\"}", true).is_some(), "third identical call");
        f.new_turn();
        assert!(f.before_tool("run_shell", "{\"command\":\"npm test\"}", true).is_none(), "counters reset per turn");
    }

    #[test]
    fn completion_needs_evidence_and_never_loops() {
        let mut f = started();
        assert!(f.completion_gate().expect("unmet").contains("1. game runs"));
        assert!(f.run_tool(&serde_json::json!({"action": "check", "index": 1, "evidence": "ok"})).is_err(), "evidence too thin");
        f.run_tool(&serde_json::json!({"action": "check", "index": 1, "evidence": "opened index.html, snake moves"})).expect("check");
        assert!(f.completion_gate().expect("one left").contains("2. tests pass"));
        assert!(f.completion_gate().is_none(), "after two reminders the turn may end");
        assert_eq!(f.contract.as_ref().unwrap().as_plan()[0].status, PlanStepStatus::Done);
        assert_eq!(f.contract.as_ref().unwrap().as_plan()[1].status, PlanStepStatus::InProgress);

        let mut f = started();
        f.run_tool(&serde_json::json!({"action": "block", "reason": "npm registry unreachable from this machine"})).expect("block");
        assert!(f.completion_gate().is_none(), "an honest block ends the task");
        assert_eq!(f.contract.as_ref().unwrap().as_plan()[0].status, PlanStepStatus::Blocked);
    }

    #[test]
    fn failures_and_exploration_get_nudges() {
        let mut f = started();
        assert!(f.after_tool("run_shell", true, false).expect("hint").contains("fix its cause"));
        f.after_tool("run_shell", true, false);
        assert!(f.after_tool("run_shell", true, false).expect("third").contains("change the approach"));
        assert!(f.after_tool("run_shell", true, true).is_none());
        let hints: Vec<_> = (0..EXPLORE_NUDGE).filter_map(|_| f.after_tool("read_file", false, true)).collect();
        assert_eq!(hints.len(), 1);
    }
}
