//! Git yardımcıları: çalışma ağacı diff'i (izlenmeyen dosyalar dahil),
//! kod inceleme istemi ve worktree oluşturma.

use std::path::{Path, PathBuf};
use std::process::Command;

const MAX_UNTRACKED_BYTES: u64 = 256 * 1024;

fn git(workspace: &Path, args: &[&str]) -> Result<String, String> {
    let out = Command::new("git")
        .args(args)
        .current_dir(workspace)
        .output()
        .map_err(|e| format!("git is not available: {e}"))?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).trim().to_string())
    }
}

pub fn is_repo(workspace: &Path) -> bool {
    git(workspace, &["rev-parse", "--is-inside-work-tree"]).is_ok_and(|o| o.trim() == "true")
}

/// İzlenen değişiklikler (HEAD'e göre) ve izlenmeyen metin dosyaları.
pub fn working_diff(workspace: &Path) -> Result<String, String> {
    if !is_repo(workspace) {
        return Err("not a git repository".into());
    }
    let has_head = git(workspace, &["rev-parse", "--verify", "HEAD"]).is_ok();
    let mut diff = if has_head { git(workspace, &["diff", "HEAD", "--no-color"])? } else { git(workspace, &["diff", "--cached", "--no-color"])? };
    for file in git(workspace, &["ls-files", "--others", "--exclude-standard"])?.lines() {
        let path = workspace.join(file);
        if std::fs::metadata(&path).map(|m| m.len() > MAX_UNTRACKED_BYTES).unwrap_or(true) {
            diff.push_str(&format!("new file {file} (too large to show)\n"));
            continue;
        }
        match std::fs::read_to_string(&path) {
            Ok(text) => diff.push_str(&crate::tools::make_unified_diff(file, "", &text)),
            Err(_) => diff.push_str(&format!("new binary file {file}\n")),
        }
    }
    Ok(diff)
}

/// Diff'in dosya bazında kısa özeti: `path (+a -b)`.
pub fn diff_summary(diff: &str) -> Vec<String> {
    let mut out: Vec<(String, usize, usize)> = Vec::new();
    for line in diff.lines() {
        if let Some(path) = line.strip_prefix("+++ b/") {
            out.push((path.to_string(), 0, 0));
        } else if let Some(last) = out.last_mut() {
            if line.starts_with('+') && !line.starts_with("+++") {
                last.1 += 1;
            } else if line.starts_with('-') && !line.starts_with("---") {
                last.2 += 1;
            }
        }
    }
    out.into_iter().map(|(p, a, d)| format!("{p} (+{a} -{d})")).collect()
}

/// `/review` istemi. Argüman: boş (commit edilmemiş değişiklikler),
/// `base <dal>`, `commit <sha>` veya serbest talimat.
pub fn review_prompt(arg: &str) -> String {
    let arg = arg.trim();
    let mut words = arg.split_whitespace();
    let target = match (words.next(), words.next()) {
        (Some("base"), Some(branch)) => format!(
            "the changes on this branch compared with `{branch}` (use `git merge-base HEAD {branch}` and `git diff <merge-base>`)"
        ),
        (Some("commit"), Some(sha)) => format!("the changes introduced by commit `{sha}` (`git show {sha}`)"),
        _ => "the uncommitted changes in the working tree (`git status`, `git diff HEAD` and new untracked files)".into(),
    };
    let extra = if arg.is_empty() || arg.starts_with("base ") || arg.starts_with("commit ") {
        String::new()
    } else {
        format!("\nFocus requested by the user: {arg}\n")
    };
    format!(
        "Review {target}. This is a code review: do not edit files.{extra}
Read the diff and enough surrounding code to judge it. Report only real problems a careful senior reviewer would flag: \
bugs, broken edge cases, security issues, data loss, races, wrong error handling, missing tests for risky logic, \
and clear violations of this repository's conventions. Skip style nits and speculation.

Answer format:
- One line per finding: `[P0|P1|P2|P3] path:line — title`, then one or two sentences on why it is wrong and how to fix it. \
P0 = must fix before merge (breaks things), P1 = should fix, P2 = worth fixing, P3 = minor.
- Order by priority. If you find nothing worth flagging, say so plainly.
- End with a one-line overall verdict."
    )
}

/// Yeni bir dal ile git worktree açar; yolunu döner.
pub fn add_worktree(workspace: &Path, name: &str) -> Result<PathBuf, String> {
    if !is_repo(workspace) {
        return Err("not a git repository".into());
    }
    let clean: String = name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '-' }).collect();
    let clean = clean.trim_matches('-');
    if clean.is_empty() {
        return Err("worktree name is empty".into());
    }
    let root = PathBuf::from(git(workspace, &["rev-parse", "--show-toplevel"])?.trim());
    let parent = root.parent().ok_or("repository has no parent folder")?;
    let repo = root.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "repo".into());
    let path = parent.join(format!("{repo}-{clean}"));
    if path.exists() {
        return Err(format!("{} already exists", path.display()));
    }
    let branch = format!("aumory/{clean}");
    git(workspace, &["worktree", "add", "-b", &branch, &path.to_string_lossy()])?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_counts_lines_per_file() {
        let diff = "--- a/x.rs\n+++ b/x.rs\n@@\n-a\n+b\n+c\n--- a/y.rs\n+++ b/y.rs\n-z\n";
        assert_eq!(diff_summary(diff), vec!["x.rs (+2 -1)", "y.rs (+0 -1)"]);
    }

    #[test]
    fn review_prompt_targets() {
        assert!(review_prompt("").contains("uncommitted changes"));
        assert!(review_prompt("base main").contains("compared with `main`"));
        assert!(review_prompt("commit abc123").contains("`git show abc123`"));
        assert!(review_prompt("security only").contains("Focus requested by the user: security only"));
    }
}
