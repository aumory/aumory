//! Google-bound terminal sessions. The private launcher never enables this module.
use crate::remote::{current_hostname, DeviceCredentials};
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use serde_json::json;
use shared::AgentEvent;
use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Mutex, OnceLock,
    },
    time::Duration,
};

pub const API: &str = "https://api.aumory.com";
/// Web app where users sign in and control their devices.
pub const APP: &str = "https://app.aumory.com";
static ROOT: OnceLock<PathBuf> = OnceLock::new();
static SESSION: OnceLock<Session> = OnceLock::new();
static EXPIRED: AtomicBool = AtomicBool::new(false);
static UNREAD: Mutex<Vec<AgentEvent>> = Mutex::new(Vec::new());

pub fn enable() -> Result<()> {
    let dir = std::env::home_dir()
        .context("Home directory unavailable")?
        .join(".aumory");
    std::fs::create_dir_all(&dir)?;
    #[cfg(unix)]
    std::fs::set_permissions(&dir, std::os::unix::fs::PermissionsExt::from_mode(0o700))?;
    ROOT.set(dir)
        .map_err(|_| anyhow::anyhow!("Already initialized"))
}

pub(crate) fn root() -> Option<&'static PathBuf> {
    ROOT.get()
}
pub(crate) fn home() -> Option<PathBuf> {
    root().map(|dir| match SESSION.get() {
        Some(session) => dir.join(&session.user_id),
        None => dir.clone(),
    })
}
pub fn required() -> bool {
    root().is_some()
}
pub fn expired() -> bool {
    EXPIRED.load(Ordering::Acquire)
}
pub fn notifications() -> Vec<AgentEvent> {
    UNREAD.lock().unwrap().clone()
}

#[derive(Deserialize)]
struct Notice {
    id: String,
    title: String,
    body: String,
}

#[derive(Deserialize)]
struct Receipt {
    ok: bool,
    edition: String,
    auth_provider: String,
    user_id: String,
    device_id: String,
    session_id: String,
    unread_notifications: Vec<Notice>,
}

impl Receipt {
    fn validate(&self, device: &str) -> Result<()> {
        ensure!(
            self.ok
                && self.edition == "aumory"
                && self.auth_provider == "google"
                && self.device_id == device
                && !device.is_empty()
                && !self.session_id.is_empty()
                && self.user_id.len() == 36
                && self
                    .user_id
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() || b == b'-'),
            "Google account verification failed"
        );
        Ok(())
    }

    fn refresh(&self, engine: Option<&crate::engine::AgentEngine>) {
        let clean = |s: &str| s.chars().filter(|c| !c.is_control()).take(2000).collect();
        let mut cache = UNREAD.lock().unwrap();
        let mut next = Vec::new();
        for n in &self.unread_notifications {
            if !valid_id(&n.id) {
                continue;
            }
            let event = AgentEvent::Notification {
                id: n.id.clone(),
                title: clean(&n.title),
                body: clean(&n.body),
            };
            if let Some(engine) = engine {
                if !cache.contains(&event) {
                    engine.notify(event.clone());
                }
            }
            next.push(event);
        }
        *cache = next;
    }
}

/// The server refused the device token (as opposed to a network failure).
fn is_rejected(err: &anyhow::Error) -> bool {
    err.chain().any(|e| {
        e.downcast_ref::<reqwest::Error>()
            .and_then(reqwest::Error::status)
            .is_some_and(|s| s == reqwest::StatusCode::UNAUTHORIZED || s == reqwest::StatusCode::FORBIDDEN)
    })
}

fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 64 && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

pub struct Session {
    client: reqwest::Client,
    creds: DeviceCredentials,
    id: String,
    user_id: String,
    last: Mutex<std::time::Instant>,
}

impl Session {
    pub async fn start(workspace: &Path, login: bool) -> Result<&'static Self> {
        ensure!(required(), "User profile is not initialized");
        const UNVERIFIED: &str = "Google oturumu doğrulanamadı. Bağlantıyı kontrol edin veya aumory login kullanın";
        let path = DeviceCredentials::default_path()?;
        if !login && path.exists() {
            // A stored device the server no longer accepts (revoked, expired or
            // paired elsewhere) falls through to a fresh sign-in instead of exiting.
            let stored = DeviceCredentials::load().ok().filter(|c| c.server_url == API && valid_id(&c.device_id));
            match stored {
                Some(creds) => match Self::open(creds).await {
                    Ok(session) => return Ok(SESSION.get_or_init(|| session)),
                    Err(err) if !is_rejected(&err) => return Err(err.context(UNVERIFIED)),
                    Err(_) => {}
                },
                None => {}
            }
            println!("Bu cihazın oturumu sona ermiş. Yeniden giriş yapın.");
            let _ = std::fs::remove_file(&path);
        }
        let creds = crate::remote::pair_init_and_poll(API, workspace, |init| {
            if !valid_id(&init.short_code) {
                return;
            }
            let url = format!("{APP}/?pair_code={}&edition=aumory", init.short_code);
            println!("Google ile giriş yapın ve bu bilgisayarı onaylayın.\n{url}");
            if let Ok(qr) = crate::tui::render_qr_ascii(&url) {
                println!("{qr}");
            }
            crate::remote::open_browser(&url);
        })
        .await?;
        ensure!(creds.server_url == API && valid_id(&creds.device_id), "Invalid device. Run aumory login");
        let session = Self::open(creds).await.context(UNVERIFIED)?;
        Ok(SESSION.get_or_init(|| session))
    }

    /// Verify the device with a first heartbeat and persist its credentials.
    async fn open(creds: DeviceCredentials) -> Result<Self> {
        let mut session = Self::new(creds)?;
        let receipt = session.beat(0).await?;
        receipt.refresh(None);
        session.id = receipt.session_id;
        session.user_id = receipt.user_id;
        session.creds.save()?;
        Ok(session)
    }

    fn new(creds: DeviceCredentials) -> Result<Self> {
        Ok(Self {
            client: reqwest::Client::builder()
                .https_only(true)
                .redirect(reqwest::redirect::Policy::none())
                .timeout(Duration::from_secs(10))
                .build()?,
            creds,
            id: String::new(),
            user_id: String::new(),
            last: Mutex::new(std::time::Instant::now()),
        })
    }

    pub async fn logout() -> Result<()> {
        let path = DeviceCredentials::default_path()?;
        if !path.exists() {
            return Ok(());
        }
        let session = Self::new(DeviceCredentials::load()?)?;
        let result = session.post("sessions/logout").send().await;
        std::fs::remove_file(path)?;
        let status = result
            .context("Yerel oturum silindi. Sunucuda cihazı kaldırın.")?
            .status();
        ensure!(
            status == 204 || status == 401,
            "Yerel oturum silindi. Sunucuda cihazı kaldırın ({status})."
        );
        Ok(())
    }

    pub fn credentials(&self) -> DeviceCredentials {
        self.creds.clone()
    }

    fn post(&self, path: &str) -> reqwest::RequestBuilder {
        self.client
            .post(format!("{API}/api/{path}"))
            .header("X-Device-Token", &self.creds.device_token)
    }

    async fn beat(&self, elapsed: u64) -> Result<Receipt> {
        let receipt: Receipt = self
            .post("sessions/heartbeat")
            .json(&json!({
                "edition":"aumory", "source":"terminal", "session_id": self.id,
                "delta_seconds":elapsed, "os":std::env::consts::OS,
                "app_version":env!("CARGO_PKG_VERSION"), "hostname":current_hostname()
            }))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        receipt.validate(&self.creds.device_id)?;
        if !self.id.is_empty() {
            ensure!(
                self.id == receipt.session_id && self.user_id == receipt.user_id,
                "Session changed"
            );
        }
        Ok(receipt)
    }

    pub async fn monitor(&self, engine: &crate::engine::AgentEngine) -> Result<()> {
        loop {
            tokio::time::sleep(Duration::from_secs(30)).await;
            let elapsed = self.last.lock().unwrap().elapsed().as_secs();
            match self.beat(elapsed).await {
                Ok(receipt) => {
                    *self.last.lock().unwrap() = std::time::Instant::now();
                    receipt.refresh(Some(engine));
                }
                Err(error) => {
                    EXPIRED.store(true, Ordering::Release);
                    engine.cancel_active_turn().await;
                    return Err(error);
                }
            }
        }
    }

    pub async fn end(&self) {
        let elapsed = self.last.lock().unwrap().elapsed().as_secs();
        if !expired() && elapsed > 0 {
            let _ = tokio::time::timeout(Duration::from_secs(2), self.beat(elapsed)).await;
        }
        let _ = self
            .post("sessions/end")
            .timeout(Duration::from_secs(3))
            .json(&json!({"session_id": self.id}))
            .send()
            .await;
    }
}

pub async fn mark_read(id: &str) -> Result<(), String> {
    let session = SESSION.get().ok_or("No active session")?;
    if !valid_id(id) || expired() {
        return Err("Invalid notification or session".into());
    }
    session
        .post(&format!("notifications/{id}/read"))
        .json(&json!({}))
        .send()
        .await
        .and_then(|r| r.error_for_status())
        .map_err(|e| e.to_string())?;
    UNREAD
        .lock()
        .unwrap()
        .retain(|n| !matches!(n, AgentEvent::Notification { id: seen, .. } if seen == id));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_accepts_google_receipts_bound_to_this_device() {
        let mut reply: Receipt = serde_json::from_value(json!({
            "ok":true,"edition":"aumory","auth_provider":"google",
            "device_id":"this","user_id":"ba46e16e-713c-4990-840b-282ef7f353b0",
            "session_id":"sid","unread_notifications":[]
        }))
        .unwrap();
        assert!(reply.validate("this").is_ok());
        assert!(reply.validate("other").is_err());
        reply.user_id = "../outside".into();
        assert!(reply.validate("this").is_err());
        reply.user_id = "ba46e16e-713c-4990-840b-282ef7f353b0".into();
        reply.auth_provider = "local".into();
        assert!(reply.validate("this").is_err());
        assert!(!valid_id("../sessions/logout"));
    }

    #[tokio::test]
    async fn rejected_device_is_told_apart_from_network_errors() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 1024];
            let _ = sock.read(&mut buf).await;
            let _ = sock.write_all(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await;
        });
        let rejected: anyhow::Error = reqwest::get(format!("http://{addr}/")).await.unwrap().error_for_status().unwrap_err().into();
        assert!(is_rejected(&rejected.context("heartbeat")));

        let closed = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
        let offline: anyhow::Error = reqwest::get(format!("http://{closed}/")).await.unwrap_err().into();
        assert!(!is_rejected(&offline), "no server: a network error, not a revoked device");
    }

    #[test]
    fn token_target_is_independent_of_stored_server() {
        let session = Session::new(DeviceCredentials {
            server_url: "https://other.invalid".into(),
            device_id: "device".into(),
            device_token: "example".into(),
        })
        .unwrap();
        let req = session.post("sessions/logout").build().unwrap();
        assert_eq!(
            req.url().as_str(),
            "https://api.aumory.com/api/sessions/logout"
        );
        assert_eq!(req.headers()["X-Device-Token"], "example");
    }
}
