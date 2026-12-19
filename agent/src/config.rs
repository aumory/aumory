//! Global and project config loading (`~/.codeagent/config.toml`) and
//! local API key storage (`~/.codeagent/auth.json`).
//!
//! Ships with a curated coding-agent provider catalog (local Strata, Ollama,
//! llama.cpp, Anthropic, OpenAI, OpenRouter, Google Gemini, DeepSeek, Groq,
//! xAI, and Custom OpenAI-compatible).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use shared::{AgentMode, ModelInfo, PermissionMode, ProviderInfo, ThinkingLevel};
use tracing::{debug, warn};

use crate::types::AgentError;

fn default_true() -> bool {
    true
}

/// Provider template: how to reach one provider family.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProviderTemplate {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    /// `"openai_compat"` or `"anthropic"`.
    pub kind: String,
    pub base_url: String,
    /// Environment variable that holds the API key, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
}

impl ProviderTemplate {
    pub fn display_label(&self) -> String {
        if let Some(ref d) = self.display_name {
            if !d.trim().is_empty() {
                return d.clone();
            }
        }
        match self.name.as_str() {
            "strata" => "Strata (Local)".to_string(),
            "anthropic" => "Anthropic".to_string(),
            "openai" => "OpenAI".to_string(),
            "openrouter" => "OpenRouter".to_string(),
            "google" => "Google Gemini".to_string(),
            "deepseek" => "DeepSeek".to_string(),
            "ollama" => "Ollama (Local)".to_string(),
            "llamacpp" => "llama.cpp (Local)".to_string(),
            "groq" => "Groq".to_string(),
            "xai" => "xAI (Grok)".to_string(),
            "custom" => "Custom OpenAI-Compatible".to_string(),
            other => other.to_string(),
        }
    }

    pub fn requires_key(&self) -> bool {
        self.api_key_env.is_some() && !matches!(self.name.as_str(), "strata" | "ollama" | "llamacpp" | "custom")
    }

    pub fn is_local(&self) -> bool {
        matches!(self.name.as_str(), "strata" | "ollama" | "llamacpp")
            || self.base_url.contains("127.0.0.1")
            || self.base_url.contains("localhost")
    }
}

/// Local API key store persisted at `~/.codeagent/auth.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuthStore {
    #[serde(default)]
    pub keys: BTreeMap<String, String>,
}

impl AuthStore {
    pub fn auth_path() -> Result<PathBuf, AgentError> {
        Ok(AppConfig::home_dir()?.join(".codeagent").join("auth.json"))
    }

    pub fn load() -> Self {
        match Self::auth_path() {
            Ok(path) => Self::load_from(&path).unwrap_or_default(),
            Err(_) => Self::default(),
        }
    }

    pub fn load_from(path: &Path) -> Result<Self, AgentError> {
        match std::fs::read_to_string(path) {
            Ok(text) => serde_json::from_str(&text)
                .map_err(|e| AgentError::Config(format!("{}: {e}", path.display()))),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(AgentError::Io(e)),
        }
    }

    pub fn save(&self) -> Result<PathBuf, AgentError> {
        let path = Self::auth_path()?;
        self.save_to(&path)?;
        Ok(path)
    }

    pub fn save_to(&self, path: &Path) -> Result<(), AgentError> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let text = serde_json::to_string_pretty(self)?;
        std::fs::write(path, text)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
        }
        Ok(())
    }

    pub fn get(&self, provider: &str) -> Option<&str> {
        self.keys
            .get(provider)
            .map(String::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }

    pub fn set(&mut self, provider: impl Into<String>, key: impl Into<String>) {
        let p = provider.into();
        let k = key.into();
        let trimmed = k.trim();
        if trimmed.is_empty() {
            self.keys.remove(&p);
        } else {
            self.keys.insert(p, trimmed.to_string());
        }
    }

    pub fn remove(&mut self, provider: &str) {
        self.keys.remove(provider);
    }
}

/// Full agent configuration (global file, optionally overridden per project).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AppConfig {
    pub active_provider: String,
    pub active_model: String,
    pub effort: ThinkingLevel,
    pub permission_mode: PermissionMode,
    /// Plan/Build is a per-run choice: never saved, so every launch starts in
    /// Build instead of silently staying read-only from an earlier session.
    #[serde(skip)]
    pub agent_mode: AgentMode,
    #[serde(default = "default_true")]
    pub auto_compact: bool,
    /// Araç davranışları (`[tools]` tablosu).
    #[serde(default)]
    pub tools: ToolSettings,
    pub providers: Vec<ProviderTemplate>,
    pub models: Vec<ModelInfo>,
}

/// Araçların kullanıcı tarafından ayarlanabilen davranışları.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolSettings {
    /// "auto" (modele göre), "patch" (apply_patch) veya "replace" (edit_file/multi_edit).
    pub edit_tool: String,
    /// Web araması: "auto", "native", "brave", "tavily", "exa", "searxng", "duckduckgo" veya "off".
    pub web_search: String,
    /// SearXNG gibi kendi barındırılan arama sunucusunun adresi.
    pub web_search_url: String,
    /// web_fetch yerel ağ adreslerine (localhost, 192.168.x) erişebilir mi.
    pub allow_private_hosts: bool,
    /// Düzenlemeden sonra projenin biçimlendiricisi çalıştırılsın mı.
    pub format_on_edit: bool,
    /// Düzenlemeden sonra dil sunucusu teşhisleri modele verilsin mi.
    pub diagnostics: bool,
    /// Tur bitince çalıştırılacak bildirim komutu (olay JSON'u son argüman olarak eklenir).
    pub notify: Vec<String>,
    /// Araç çıktısının modele giden en fazla token sayısı (yaklaşık).
    pub max_output_tokens: usize,
}

impl Default for ToolSettings {
    fn default() -> Self {
        Self {
            edit_tool: "auto".into(),
            web_search: "auto".into(),
            web_search_url: String::new(),
            allow_private_hosts: false,
            format_on_edit: true,
            diagnostics: true,
            notify: Vec::new(),
            max_output_tokens: 10_000,
        }
    }
}

fn builtin_providers() -> Vec<ProviderTemplate> {
    [
        ("strata", "Strata (Local)", "http://127.0.0.1:8080/v1", ""),
        ("anthropic", "Anthropic", "https://api.anthropic.com", "ANTHROPIC_API_KEY"),
        ("openai", "OpenAI", "https://api.openai.com/v1", "OPENAI_API_KEY"),
        ("openrouter", "OpenRouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
        ("google", "Google Gemini", "https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
        ("deepseek", "DeepSeek", "https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
        ("ollama", "Ollama (Local)", "http://127.0.0.1:11434/v1", ""),
        ("llamacpp", "llama.cpp (Local)", "http://127.0.0.1:8080/v1", ""),
        ("groq", "Groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY"),
        ("xai", "xAI (Grok)", "https://api.x.ai/v1", "XAI_API_KEY"),
        ("nvidia", "NVIDIA NIM", "https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY"),
        ("mistral", "Mistral AI", "https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
        ("together", "Together AI", "https://api.together.xyz/v1", "TOGETHER_API_KEY"),
        ("fireworks", "Fireworks AI", "https://api.fireworks.ai/inference/v1", "FIREWORKS_API_KEY"),
        ("cerebras", "Cerebras", "https://api.cerebras.ai/v1", "CEREBRAS_API_KEY"),
        ("sambanova", "SambaNova", "https://api.sambanova.ai/v1", "SAMBANOVA_API_KEY"),
        ("moonshot", "Moonshot AI (Kimi)", "https://api.moonshot.ai/v1", "MOONSHOT_API_KEY"),
        ("zai", "Z.ai (GLM)", "https://api.z.ai/api/paas/v4", "ZAI_API_KEY"),
        ("alibaba", "Alibaba Cloud (Qwen)", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY"),
        ("opencode", "OpenCode Console", "https://opencode.ai/inference/openai/v1", "OPENCODE_API_KEY"),
        ("nebius", "Nebius Token Factory", "https://api.tokenfactory.nebius.com/v1", "NEBIUS_API_KEY"),
        ("huggingface", "Hugging Face", "https://router.huggingface.co/v1", "HF_TOKEN"),
        ("cohere", "Cohere", "https://api.cohere.com/compatibility/v1", "COHERE_API_KEY"),
        ("novita", "Novita AI", "https://api.novita.ai/v3/openai", "NOVITA_API_KEY"),
        ("siliconflow", "SiliconFlow", "https://api.siliconflow.com/v1", "SILICONFLOW_API_KEY"),
        ("chutes", "Chutes", "https://llm.chutes.ai/v1", "CHUTES_API_KEY"),
        ("lmstudio", "LM Studio (Local)", "http://127.0.0.1:1234/v1", ""),
        ("custom", "Custom OpenAI-Compatible", "http://127.0.0.1:8080/v1", "CUSTOM_API_KEY"),
    ].into_iter().map(|(name, label, url, key)| ProviderTemplate {
        name: name.into(),
        display_name: Some(label.into()),
        kind: if name == "anthropic" { "anthropic" } else { "openai_compat" }.into(),
        base_url: url.into(),
        api_key_env: (!key.is_empty()).then(|| key.into()),
    }).collect()
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            active_provider: "strata".to_string(),
            active_model: String::new(),
            effort: ThinkingLevel::High,
            permission_mode: PermissionMode::Ask,
            agent_mode: AgentMode::Build,
            auto_compact: true,
            tools: ToolSettings::default(),
            providers: builtin_providers(),
            // Models are fetched live from connected providers (never hardcoded).
            models: Vec::new(),
        }
    }
}

impl AppConfig {
    /// Home directory of the current user (honors `CODEAGENT_HOME` if set).
    pub fn home_dir() -> Result<PathBuf, AgentError> {
        if let Some(home) = crate::account::home() {
            return Ok(home);
        }
        if let Some(override_home) = std::env::var_os("CODEAGENT_HOME") {
            if !override_home.is_empty() {
                return Ok(PathBuf::from(override_home));
            }
        }
        let key = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
        std::env::var_os(key)
            .map(PathBuf::from)
            .ok_or_else(|| AgentError::Config(format!("{key} environment variable not set")))
    }

    /// Global config path: `~/.codeagent/config.toml`.
    pub fn config_path() -> Result<PathBuf, AgentError> {
        Ok(Self::home_dir()?.join(".codeagent").join("config.toml"))
    }

    /// Project config path: `<workspace>/.codeagent/config.toml`.
    pub fn project_config_path(workspace: &Path) -> PathBuf {
        workspace.join(".codeagent").join("config.toml")
    }

    /// Load the global config; missing file yields defaults. Built-in providers
    /// missing from an older `config.toml` are appended automatically.
    pub fn load() -> Result<Self, AgentError> {
        match Self::config_path() {
            Ok(path) => {
                let mut cfg = Self::load_from(&path)?;
                cfg.ensure_builtin_catalog();
                Ok(cfg)
            }
            Err(e) => {
                warn!(error = %e, "home directory unavailable, using default config");
                Ok(Self::default())
            }
        }
    }

    /// Load a config from an explicit path; missing file yields defaults.
    pub fn load_from(path: &Path) -> Result<Self, AgentError> {
        match std::fs::read_to_string(path) {
            Ok(text) => match toml::from_str(&text) {
                Ok(cfg) => {
                    debug!(path = %path.display(), "config loaded");
                    Ok(cfg)
                }
                Err(e) => {
                    warn!(path = %path.display(), error = %e, "config parse failed");
                    Err(AgentError::Config(format!("{}: {e}", path.display())))
                }
            },
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(AgentError::Io(e)),
        }
    }

    /// Merge any missing built-in provider endpoints without adding hardcoded models.
    pub fn ensure_builtin_catalog(&mut self) {
        for p in builtin_providers() {
            if !self.providers.iter().any(|existing| existing.name == p.name) {
                self.providers.push(p);
            }
        }
    }

    /// Replace the cached live-fetched models for a single provider.
    pub fn set_provider_models(&mut self, provider: &str, models: Vec<ModelInfo>) {
        self.models.retain(|m| m.provider != provider);
        self.models.extend(models);
    }

    /// Save configuration to `~/.codeagent/config.toml`.
    pub fn save(&self) -> Result<PathBuf, AgentError> {
        let path = Self::config_path()?;
        self.save_to(&path)?;
        Ok(path)
    }

    /// Save configuration to an explicit path.
    pub fn save_to(&self, path: &Path) -> Result<(), AgentError> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let text = self.to_toml()?;
        std::fs::write(path, text)?;
        Ok(())
    }

    /// Serialize back to TOML text.
    pub fn to_toml(&self) -> Result<String, AgentError> {
        toml::to_string_pretty(self).map_err(|e| AgentError::Config(e.to_string()))
    }

    pub fn find_model(&self, id: &str) -> Option<&ModelInfo> {
        self.models.iter().find(|m| m.id == id && m.provider == self.active_provider)
            .or_else(|| self.models.iter().find(|m| m.id == id))
    }

    pub fn find_provider(&self, name: &str) -> Option<&ProviderTemplate> {
        self.providers.iter().find(|p| p.name == name)
    }

    pub fn active_context_window(&self) -> u64 {
        self.find_model(&self.active_model)
            .map(|m| m.context_window)
            .unwrap_or_else(|| {
                if self.active_provider == "strata" {
                    204_800
                } else {
                    128_000
                }
            })
    }

    /// Resolve the API key for a provider: `~/.codeagent/auth.json` first,
    /// falling back to the provider's `api_key_env` environment variable.
    pub fn resolve_api_key(&self, provider: &str) -> Option<String> {
        let store = AuthStore::load();
        self.resolve_api_key_with_store(provider, &store)
    }

    /// Resolve the API key using an explicit [`AuthStore`] (unit-testable).
    pub fn resolve_api_key_with_store(&self, provider: &str, store: &AuthStore) -> Option<String> {
        let template = self.find_provider(provider)?;
        if let Some(saved) = store.get(provider) {
            return Some(saved.to_string());
        }
        let var = template.api_key_env.as_deref()?;
        std::env::var(var)
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    }

    /// Build safe public provider summaries (never exposing raw secret keys).
    pub fn provider_infos(&self) -> Vec<ProviderInfo> {
        let store = AuthStore::load();
        self.provider_infos_with_store(&store)
    }

    pub fn provider_infos_with_store(&self, store: &AuthStore) -> Vec<ProviderInfo> {
        self.providers
            .iter()
            .map(|p| {
                let requires_key = p.requires_key();
                let has_key = self.resolve_api_key_with_store(&p.name, store).is_some();
                let configured = !requires_key || has_key;
                let models = self
                    .models
                    .iter()
                    .filter(|m| m.provider == p.name)
                    .cloned()
                    .collect();
                ProviderInfo {
                    name: p.name.clone(),
                    display_name: p.display_label(),
                    kind: p.kind.clone(),
                    base_url: p.base_url.clone(),
                    api_key_env: p.api_key_env.clone(),
                    requires_key,
                    configured,
                    active: self.active_provider == p.name,
                    models,
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_upgrade_preserves_user_endpoints_and_has_unique_ids() {
        let mut cfg = AppConfig::default();
        cfg.providers.truncate(1);
        cfg.providers[0].base_url = "http://localhost:9000/v1".into();
        cfg.ensure_builtin_catalog();
        cfg.ensure_builtin_catalog();
        let names: std::collections::HashSet<_> = cfg.providers.iter().map(|p| &p.name).collect();
        assert_eq!(names.len(), cfg.providers.len());
        assert_eq!(cfg.providers[0].base_url, "http://localhost:9000/v1");
        let nim = cfg.find_provider("nvidia").unwrap();
        assert_eq!(nim.api_key_env.as_deref(), Some("NVIDIA_API_KEY"));
        assert!(nim.requires_key());
        assert!(cfg.models.is_empty());
    }

    #[test]
    fn default_config_has_strata_anthropic_openai_templates() {
        let cfg = AppConfig::default();
        let strata = cfg.find_provider("strata").expect("strata template");
        assert_eq!(strata.kind, "openai_compat");
        assert_eq!(strata.base_url, "http://127.0.0.1:8080/v1");
        assert!(cfg.find_provider("anthropic").is_some());
        assert!(cfg.find_provider("openai").is_some());
        assert!(cfg.find_provider("openrouter").is_some());
        assert!(cfg.find_provider("ollama").is_some());
        assert!(cfg.find_provider("deepseek").is_some());
        assert!(cfg.find_provider("google").is_some());

        // No hardcoded models are baked into defaults; models are fetched live.
        assert!(cfg.models.is_empty());
        assert_eq!(cfg.active_provider, "strata");
        assert!(cfg.active_model.is_empty());
        assert_eq!(cfg.active_context_window(), 204800);
        assert_eq!(cfg.effort, ThinkingLevel::High);
        assert_eq!(cfg.permission_mode, PermissionMode::Ask);
        assert_eq!(cfg.agent_mode, AgentMode::Build);
        assert!(cfg.auto_compact);
    }

    #[test]
    fn plan_mode_is_not_persisted_between_runs() {
        let mut cfg = AppConfig { agent_mode: AgentMode::Plan, ..AppConfig::default() };
        let text = toml::to_string(&cfg).expect("serialize");
        assert!(!text.contains("agent_mode"));
        cfg = toml::from_str(&format!("agent_mode = \"plan\"\n{text}")).expect("old files still load");
        assert_eq!(cfg.agent_mode, AgentMode::Build);
    }

    #[test]
    fn toml_roundtrip_preserves_config() {
        let cfg = AppConfig::default();
        let text = cfg.to_toml().expect("to_toml");
        let back: AppConfig = toml::from_str(&text).expect("from_str");
        assert_eq!(cfg, back);
    }

    #[test]
    fn load_from_missing_file_yields_default() {
        let path = std::env::temp_dir().join("codeagent-missing-config.toml");
        let _ = std::fs::remove_file(&path);
        let cfg = AppConfig::load_from(&path).expect("load missing");
        assert_eq!(cfg, AppConfig::default());
    }

    #[test]
    fn load_from_invalid_toml_is_error() {
        let path = std::env::temp_dir().join("codeagent-broken-config.toml");
        std::fs::write(&path, "this is not [ valid toml").expect("write");
        let err = AppConfig::load_from(&path).expect_err("must fail");
        assert!(matches!(err, AgentError::Config(_)));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn load_from_custom_file_parses_overrides() {
        let path = std::env::temp_dir().join("codeagent-custom-config.toml");
        std::fs::write(
            &path,
            r#"
active_provider = "anthropic"
active_model = "claude-sonnet-4-5"
effort = "xhigh"
permission_mode = "full_auto"

[[providers]]
name = "anthropic"
kind = "anthropic"
base_url = "https://api.anthropic.com"
api_key_env = "ANTHROPIC_API_KEY"

[[models]]
id = "claude-sonnet-4-5"
provider = "anthropic"
base_url = "https://api.anthropic.com"
api_key_env = "ANTHROPIC_API_KEY"
context_window = 200000
max_output_tokens = 64000
supports_thinking = true
default_effort = "high"
"#,
        )
        .expect("write");
        let cfg = AppConfig::load_from(&path).expect("load custom");
        assert_eq!(cfg.active_provider, "anthropic");
        assert_eq!(cfg.effort, ThinkingLevel::Xhigh);
        assert_eq!(cfg.permission_mode, PermissionMode::FullAuto);
        assert!(cfg.auto_compact);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn resolve_api_key_prefers_auth_store_and_falls_back_to_env() {
        let mut cfg = AppConfig::default();
        let empty = AuthStore::default();
        assert_eq!(cfg.resolve_api_key_with_store("strata", &empty), None);

        let var = "CODEAGENT_TEST_API_KEY_1";
        std::env::set_var(var, "env-key-value");
        if let Some(provider) = cfg
            .providers
            .iter_mut()
            .find(|p| p.name == "anthropic")
        {
            provider.api_key_env = Some(var.to_string());
        }
        assert_eq!(
            cfg.resolve_api_key_with_store("anthropic", &empty).as_deref(),
            Some("env-key-value")
        );

        let mut store = AuthStore::default();
        store.set("anthropic", "saved-store-key");
        assert_eq!(
            cfg.resolve_api_key_with_store("anthropic", &store).as_deref(),
            Some("saved-store-key")
        );

        std::env::remove_var(var);
        assert_eq!(cfg.resolve_api_key_with_store("anthropic", &empty), None);
    }

    #[test]
    fn auth_store_roundtrips_and_provider_infos_hide_secrets() {
        let path = std::env::temp_dir().join(format!("codeagent-auth-test-{}.json", std::process::id()));
        let _ = std::fs::remove_file(&path);

        let mut store = AuthStore::default();
        store.set("openai", "sk-live-secret-123");
        store.save_to(&path).expect("save auth");

        let back = AuthStore::load_from(&path).expect("load auth");
        assert_eq!(back.get("openai"), Some("sk-live-secret-123"));

        let cfg = AppConfig::default();
        let infos = cfg.provider_infos_with_store(&back);
        let openai = infos.iter().find(|p| p.name == "openai").expect("openai");
        assert!(openai.requires_key);
        assert!(openai.configured);
        let serialized = serde_json::to_string(&infos).expect("serialize");
        assert!(!serialized.contains("sk-live-secret-123"));

        let _ = std::fs::remove_file(&path);
    }
}
