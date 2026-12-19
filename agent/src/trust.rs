//! Proje güveni. Güvenilmeyen bir projede projeye ait hook'lar, özel
//! araçlar ve proje MCP sunucuları çalıştırılmaz; çünkü bunlar depoyla
//! birlikte gelir ve açılır açılmaz komut çalıştırabilir.

use std::path::{Path, PathBuf};

use crate::config::AppConfig;

#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
struct TrustFile {
    #[serde(default)]
    trusted: Vec<PathBuf>,
    #[serde(default)]
    untrusted: Vec<PathBuf>,
}

fn path() -> Option<PathBuf> {
    AppConfig::home_dir().ok().map(|h| h.join(".codeagent").join("trust.json"))
}

fn load() -> TrustFile {
    path().and_then(|p| std::fs::read_to_string(p).ok()).and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
}

fn canonical(dir: &Path) -> PathBuf {
    dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf())
}

/// Proje kendisi veya bir üst klasörü üzerinden güvenilir işaretli mi.
/// Kullanıcının ev klasörü ve oturum açılan klasör dışında kalan projeler
/// açıkça onaylanmalıdır.
pub fn is_trusted(workspace: &Path) -> bool {
    let ws = canonical(workspace);
    let file = load();
    let decided = |list: &[PathBuf]| list.iter().filter(|p| ws.starts_with(p)).map(|p| p.components().count()).max();
    match (decided(&file.trusted), decided(&file.untrusted)) {
        (Some(t), Some(u)) => t > u,
        (Some(_), None) => true,
        _ => false,
    }
}

/// Projede onay gerektiren, depoyla gelen çalıştırılabilir ayar var mı.
pub fn has_project_automation(workspace: &Path) -> bool {
    let dot = workspace.join(".codeagent");
    [dot.join("hooks.json"), dot.join("mcp.json"), dot.join("tools")].iter().any(|p| p.exists())
}

/// Kullanıcıya sorulmalı mı: otomasyon var ve henüz karar verilmemiş.
pub fn needs_decision(workspace: &Path) -> bool {
    let ws = canonical(workspace);
    let file = load();
    has_project_automation(workspace)
        && !file.trusted.iter().chain(file.untrusted.iter()).any(|p| ws.starts_with(p))
}

/// Kararı kaydeder.
pub fn set(workspace: &Path, trusted: bool) -> Result<(), String> {
    let ws = canonical(workspace);
    let mut file = load();
    file.trusted.retain(|p| p != &ws);
    file.untrusted.retain(|p| p != &ws);
    if trusted { file.trusted.push(ws) } else { file.untrusted.push(ws) }
    let target = path().ok_or("no home directory")?;
    if let Some(dir) = target.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    std::fs::write(target, serde_json::to_string_pretty(&file).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}
