//! `aumory update` ve `aumory doctor`.
//!
//! Güncelleme, sağlama toplamını (SHA256SUMS) zaten doğrulayan resmi kurulum
//! betiğini çalıştırır; böylece doğrulama mantığı tek yerde kalır. Windows'ta
//! çalışan .exe kilitli olduğundan önce `.old` adına taşınır.

use std::time::Duration;

use crate::config::{AppConfig, AuthStore};

const RELEASES_API: &str = "https://api.github.com/repos/aumory/aumory/releases/latest";
const INSTALL_SH: &str = "https://aumory.com/install";
const INSTALL_PS1: &str = "https://aumory.com/install.ps1";
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// "v0.2.1" / "0.2.1" → (0, 2, 1).
pub fn parse_version(text: &str) -> Option<(u64, u64, u64)> {
    let mut parts = text.trim().trim_start_matches('v').split(['.', '-']).map(|p| p.parse::<u64>());
    Some((parts.next()?.ok()?, parts.next()?.ok()?, parts.next().and_then(Result::ok).unwrap_or(0)))
}

/// Yayımlanmış en son sürüm etiketi.
pub async fn latest_version() -> Result<String, String> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(8))
        .user_agent(concat!("aumory/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|e| e.to_string())?;
    let v: serde_json::Value = client
        .get(RELEASES_API)
        .send()
        .await
        .and_then(|r| r.error_for_status())
        .map_err(|e| format!("cannot reach GitHub: {e}"))?
        .json()
        .await
        .map_err(|e| e.to_string())?;
    v.get("tag_name").and_then(|t| t.as_str()).map(str::to_string).ok_or_else(|| "no release found".into())
}

/// En son sürüm bizimkinden yeniyse etiketini döner.
pub async fn newer_version() -> Option<String> {
    let latest = latest_version().await.ok()?;
    (parse_version(&latest)? > parse_version(VERSION)?).then_some(latest)
}

/// Güncellemeyi uygular. Dönüş: kullanıcıya gösterilecek ileti.
pub async fn run_update(version: Option<String>) -> Result<String, String> {
    let target = match version {
        Some(v) => v,
        None => {
            let latest = latest_version().await?;
            if parse_version(&latest) <= parse_version(VERSION) {
                return Ok(format!("Aumory {VERSION} is already the latest version."));
            }
            latest
        }
    };
    let tag = if target.starts_with('v') { target.clone() } else { format!("v{target}") };
    if cfg!(windows) {
        // Çalışan ikili kilitli: yeniden adlandırılabilir ama üzerine yazılamaz.
        if let Ok(exe) = std::env::current_exe() {
            let old = exe.with_extension("exe.old");
            let _ = std::fs::remove_file(&old);
            let _ = std::fs::rename(&exe, &old);
        }
    }
    let status = if cfg!(windows) {
        std::process::Command::new("powershell.exe")
            .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", &format!("irm {INSTALL_PS1} | iex")])
            .env("AUMORY_VERSION", &tag)
            .status()
    } else {
        std::process::Command::new("sh")
            .args(["-c", &format!("curl -fsSL {INSTALL_SH} | sh")])
            .env("AUMORY_VERSION", &tag)
            .status()
    }
    .map_err(|e| format!("cannot start the installer: {e}"))?;
    if !status.success() {
        if cfg!(windows) {
            // Kurulum başarısızsa eski ikiliyi geri koy.
            if let Ok(exe) = std::env::current_exe() {
                let _ = std::fs::rename(exe.with_extension("exe.old"), &exe);
            }
        }
        return Err("the installer failed; your current version was kept".into());
    }
    Ok(format!("Updated Aumory {VERSION} → {tag}. Restart aumory to use it."))
}

/// Bir kontrol satırı: (tamam mı, başlık, ayrıntı).
type Check = (Option<bool>, String, String);

fn on_path(program: &str) -> bool {
    let names: Vec<String> = if cfg!(windows) {
        ["exe", "cmd", "bat"].iter().map(|e| format!("{program}.{e}")).collect()
    } else {
        vec![program.to_string()]
    };
    std::env::var_os("PATH")
        .map(|paths| std::env::split_paths(&paths).any(|dir| names.iter().any(|n| dir.join(n).is_file())))
        .unwrap_or(false)
}

/// Kurulumun sağlığını denetler ve okunur bir rapor döner.
pub async fn doctor(workspace: &std::path::Path) -> String {
    let mut checks: Vec<Check> = Vec::new();
    checks.push((Some(true), "Version".into(), VERSION.into()));
    match newer_version().await {
        Some(v) => checks.push((Some(false), "Update".into(), format!("{v} is available: run `aumory update`"))),
        None => checks.push((Some(true), "Update".into(), "up to date (or offline)".into())),
    }
    let cfg = match AppConfig::load() {
        Ok(cfg) => {
            checks.push((Some(true), "Config".into(), AppConfig::config_path().map(|p| p.display().to_string()).unwrap_or_default()));
            Some(cfg)
        }
        Err(e) => {
            checks.push((Some(false), "Config".into(), e.to_string()));
            None
        }
    };
    if let Some(cfg) = &cfg {
        let model_ok = !cfg.active_model.trim().is_empty();
        checks.push((Some(model_ok), "Model".into(), if model_ok { format!("{} / {}", cfg.active_provider, cfg.active_model) } else { "none selected: use /connect".into() }));
        if let Some(provider) = cfg.providers.iter().find(|p| p.name == cfg.active_provider) {
            let env_key = provider.api_key_env.as_deref().and_then(|k| std::env::var(k).ok()).filter(|v| !v.is_empty());
            let has_key = provider.is_local() || env_key.is_some() || AuthStore::load().get(&provider.name).is_some();
            checks.push((Some(has_key), "API key".into(), if has_key { "present".into() } else { format!("missing for {}", provider.name) }));
            let client = reqwest::Client::builder().timeout(Duration::from_secs(5)).build();
            let reachable = match client {
                Ok(c) => c.get(format!("{}/models", provider.base_url.trim_end_matches('/'))).send().await.map(|r| r.status().as_u16()).ok(),
                Err(_) => None,
            };
            checks.push((Some(reachable.is_some()), "Provider".into(), match reachable {
                Some(code) => format!("{} reachable (HTTP {code})", provider.base_url),
                None => format!("{} not reachable", provider.base_url),
            }));
        }
        checks.push((None, "Web search".into(), match cfg.tools.web_search.as_str() {
            "auto" if ["BRAVE_SEARCH_API_KEY", "BRAVE_API_KEY", "TAVILY_API_KEY", "EXA_API_KEY"].iter().any(|k| std::env::var(k).is_ok()) => "auto (API key found)".into(),
            "auto" => "auto (keyless DuckDuckGo fallback)".into(),
            other => other.to_string(),
        }));
    }
    checks.push((Some(on_path("git")), "git".into(), if on_path("git") { "found".into() } else { "not found: diff, review and worktree features need git".into() }));
    let servers: Vec<&str> = ["rust-analyzer", "typescript-language-server", "pyright-langserver", "gopls", "clangd"]
        .into_iter()
        .filter(|s| on_path(s))
        .collect();
    checks.push((None, "Language servers".into(), if servers.is_empty() { "none found (diagnostics disabled)".into() } else { servers.join(", ") }));
    let sandbox = if cfg!(target_os = "macos") {
        if on_path("sandbox-exec") { "sandbox-exec available" } else { "sandbox-exec missing" }
    } else if cfg!(target_os = "linux") {
        if on_path("bwrap") { "bubblewrap available" } else { "install bubblewrap (bwrap) to sandbox commands" }
    } else {
        "not available on Windows; approvals and command rules protect you"
    };
    checks.push((None, "Sandbox".into(), sandbox.into()));
    let mcp_path = AppConfig::home_dir().map(|h| h.join(".codeagent").join("mcp.json"));
    if let Ok(path) = mcp_path {
        let detail = match std::fs::read_to_string(&path) {
            Ok(text) => match serde_json::from_str::<serde_json::Value>(&text) {
                Ok(v) => format!("{} server(s) configured", v.get("servers").or_else(|| v.get("mcpServers")).and_then(|s| s.as_object()).map_or(0, |o| o.len())),
                Err(e) => format!("mcp.json is invalid: {e}"),
            },
            Err(_) => "no servers configured".into(),
        };
        checks.push((Some(!detail.contains("invalid")), "MCP".into(), detail));
    }
    let trusted = crate::trust::is_trusted(workspace);
    if crate::trust::has_project_automation(workspace) {
        checks.push((Some(trusted), "Project trust".into(), if trusted { "trusted".into() } else { "not trusted: project hooks, tools and MCP servers are disabled (run `aumory trust`)".into() }));
    } else {
        checks.push((None, "Project trust".into(), if trusted { "trusted".into() } else { "no project hooks, tools or MCP servers".into() }));
    }
    checks
        .into_iter()
        .map(|(ok, name, detail)| {
            let mark = match ok {
                Some(true) => "✔",
                Some(false) => "✖",
                None => "•",
            };
            format!("{mark} {name:<17} {detail}")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_compare() {
        assert_eq!(parse_version("v0.2.10"), Some((0, 2, 10)));
        assert!(parse_version("0.10.0") > parse_version("v0.9.9"));
        assert_eq!(parse_version("1.2"), Some((1, 2, 0)));
        assert_eq!(parse_version("latest"), None);
    }
}
