use std::sync::Mutex;

use rusqlite::{params, Connection};
use shared::DeviceInfo;

/// SQLite-backed state store for users, devices and pairing sessions.
pub struct Database {
    conn: Mutex<Connection>,
}

impl Database {
    /// Open (or create) a database file and run migrations.
    pub fn open(path: &str) -> anyhow::Result<Self> {
        let conn = Connection::open(path)?;
        Self::from_connection(conn)
    }

    /// Open a private in-memory database (used by tests).
    pub fn open_in_memory() -> anyhow::Result<Self> {
        let conn = Connection::open_in_memory()?;
        Self::from_connection(conn)
    }

    fn from_connection(conn: Connection) -> anyhow::Result<Self> {
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA busy_timeout = 5000;
             PRAGMA foreign_keys = ON;",
        )?;
        Self::migrate(&conn)?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    fn migrate(conn: &Connection) -> rusqlite::Result<()> {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at INTEGER NOT NULL
             );
             CREATE TABLE IF NOT EXISTS devices (
                device_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                hostname TEXT NOT NULL,
                os TEXT NOT NULL,
                workspace_path TEXT NOT NULL,
                token_hash TEXT UNIQUE NOT NULL,
                active_model TEXT NOT NULL,
                effort TEXT NOT NULL,
                created_at INTEGER NOT NULL
             );
             CREATE TABLE IF NOT EXISTS pairing_sessions (
                pair_id TEXT PRIMARY KEY,
                short_code TEXT UNIQUE NOT NULL,
                hostname TEXT NOT NULL,
                os TEXT NOT NULL,
                workspace_path TEXT NOT NULL,
                agent_version TEXT NOT NULL,
                expires_at INTEGER NOT NULL,
                claimed_device_id TEXT,
                claimed_token TEXT,
                web_user_id TEXT
             );",
        )?;
        // Upgrade older databases that lack the `web_user_id` column.
        let _ = conn.execute(
            "ALTER TABLE pairing_sessions ADD COLUMN web_user_id TEXT",
            [],
        );
        Ok(())
    }

    /// Insert a new user row; returns the generated user id.
    pub fn create_user(&self, username: &str, password_hash: &str) -> anyhow::Result<String> {
        let id = uuid::Uuid::new_v4().to_string();
        let now = unix_now();
        let conn = self.lock()?;
        conn.execute(
            "INSERT INTO users (id, username, password_hash, created_at) VALUES (?1, ?2, ?3, ?4)",
            params![id, username, password_hash, now],
        )?;
        Ok(id)
    }

    /// Look up a user by unique username.
    pub fn find_user_by_username(&self, username: &str) -> anyhow::Result<Option<UserRow>> {
        let conn = self.lock()?;
        let mut stmt = conn.prepare(
            "SELECT id, username, password_hash FROM users WHERE username = ?1",
        )?;
        let row = stmt.query_row(params![username], |r| {
            Ok(UserRow {
                id: r.get(0)?,
                username: r.get(1)?,
                password_hash: r.get(2)?,
            })
        });
        match row {
            Ok(user) => Ok(Some(user)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Create an agent-initiated pending pairing session.
    #[allow(clippy::too_many_arguments)]
    pub fn create_pairing(
        &self,
        pair_id: &str,
        short_code: &str,
        hostname: &str,
        os: &str,
        workspace_path: &str,
        agent_version: &str,
        expires_at: i64,
    ) -> anyhow::Result<()> {
        let conn = self.lock()?;
        let _ = conn.execute(
            "DELETE FROM pairing_sessions WHERE expires_at <= ?1",
            params![unix_now()],
        );
        conn.execute(
            "INSERT INTO pairing_sessions
                (pair_id, short_code, hostname, os, workspace_path, agent_version, expires_at, web_user_id)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, NULL)",
            params![pair_id, short_code, hostname, os, workspace_path, agent_version, expires_at],
        )?;
        Ok(())
    }

    /// Create a web-initiated pairing session bound to `web_user_id`.
    pub fn create_web_pairing(
        &self,
        pair_id: &str,
        short_code: &str,
        web_user_id: &str,
        expires_at: i64,
    ) -> anyhow::Result<()> {
        let conn = self.lock()?;
        let _ = conn.execute(
            "DELETE FROM pairing_sessions WHERE expires_at <= ?1",
            params![unix_now()],
        );
        conn.execute(
            "INSERT INTO pairing_sessions
                (pair_id, short_code, hostname, os, workspace_path, agent_version, expires_at, web_user_id)
             VALUES (?1, ?2, '', '', '', '', ?3, ?4)",
            params![pair_id, short_code, expires_at, web_user_id],
        )?;
        Ok(())
    }

    /// Find a pairing session by its human-readable short code.
    pub fn find_pairing_by_code(&self, short_code: &str) -> anyhow::Result<Option<PairingRow>> {
        let conn = self.lock()?;
        let mut stmt = conn.prepare(
            "SELECT pair_id, short_code, hostname, os, workspace_path, agent_version, expires_at, claimed_device_id, claimed_token, web_user_id
             FROM pairing_sessions WHERE short_code = ?1",
        )?;
        let row = stmt.query_row(params![short_code], PairingRow::from_row);
        match row {
            Ok(row) => Ok(Some(row)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Atomically claim an agent-initiated pairing session and insert the paired device.
    /// Stores the plaintext `device_token` in `pairing_sessions.claimed_token` for one-time poll pickup,
    /// while `devices` only persists the SHA-256 `token_hash`.
    #[allow(clippy::too_many_arguments)]
    pub fn claim_pairing_and_insert_device(
        &self,
        short_code: &str,
        user_id: &str,
        device_id: &str,
        device_token: &str,
        token_hash: &str,
        active_model: &str,
        effort: &str,
    ) -> anyhow::Result<Option<ClaimedDevice>> {
        let now = unix_now();
        let mut conn = self.lock()?;
        let tx = conn.transaction()?;

        let pairing = tx.query_row(
            "SELECT pair_id, expires_at, claimed_device_id FROM pairing_sessions WHERE short_code = ?1",
            params![short_code],
            |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?, r.get::<_, Option<String>>(2)?)),
        );
        let (pair_id, expires_at, claimed_device_id) = match pairing {
            Ok(v) => v,
            Err(rusqlite::Error::QueryReturnedNoRows) => return Ok(None),
            Err(e) => return Err(e.into()),
        };

        if claimed_device_id.is_some() || expires_at <= now {
            return Ok(None);
        }

        tx.execute(
            "UPDATE pairing_sessions SET claimed_device_id = ?1, claimed_token = ?2 WHERE pair_id = ?3",
            params![device_id, device_token, pair_id],
        )?;

        tx.execute(
            "INSERT INTO devices
                (device_id, user_id, hostname, os, workspace_path, token_hash, active_model, effort, created_at)
             SELECT ?1, ?2, hostname, os, workspace_path, ?3, ?4, ?5, ?6 FROM pairing_sessions WHERE pair_id = ?7",
            params![device_id, user_id, token_hash, active_model, effort, now, pair_id],
        )?;

        tx.commit()?;
        Ok(Some(ClaimedDevice {
            device_id: device_id.to_string(),
            token_hash: token_hash.to_string(),
        }))
    }

    /// Atomically bind an agent to a web-created pairing session and insert the device
    /// under `web_user_id`. Returns `Some(web_user_id)` on success, `None` if invalid/expired/claimed.
    #[allow(clippy::too_many_arguments)]
    pub fn bind_agent_to_web_pairing(
        &self,
        short_code: &str,
        hostname: &str,
        os: &str,
        workspace_path: &str,
        agent_version: &str,
        device_id: &str,
        token_hash: &str,
        active_model: &str,
        effort: &str,
    ) -> anyhow::Result<Option<String>> {
        let now = unix_now();
        let mut conn = self.lock()?;
        let tx = conn.transaction()?;

        let pairing = tx.query_row(
            "SELECT pair_id, expires_at, claimed_device_id, web_user_id
             FROM pairing_sessions WHERE short_code = ?1",
            params![short_code],
            |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, Option<String>>(2)?,
                    r.get::<_, Option<String>>(3)?,
                ))
            },
        );
        let (pair_id, expires_at, claimed_device_id, web_user_id) = match pairing {
            Ok(v) => v,
            Err(rusqlite::Error::QueryReturnedNoRows) => return Ok(None),
            Err(e) => return Err(e.into()),
        };

        let Some(user_id) = web_user_id else {
            return Ok(None);
        };
        if claimed_device_id.is_some() || expires_at <= now {
            return Ok(None);
        }

        tx.execute(
            "UPDATE pairing_sessions
             SET hostname = ?1, os = ?2, workspace_path = ?3, agent_version = ?4, claimed_device_id = ?5
             WHERE pair_id = ?6",
            params![hostname, os, workspace_path, agent_version, device_id, pair_id],
        )?;

        tx.execute(
            "INSERT INTO devices
                (device_id, user_id, hostname, os, workspace_path, token_hash, active_model, effort, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                device_id,
                user_id,
                hostname,
                os,
                workspace_path,
                token_hash,
                active_model,
                effort,
                now
            ],
        )?;

        tx.commit()?;
        Ok(Some(user_id))
    }

    /// List all devices bound to a user.
    pub fn list_devices_for_user(&self, user_id: &str) -> anyhow::Result<Vec<DeviceInfo>> {
        let conn = self.lock()?;
        let mut stmt = conn.prepare(
            "SELECT device_id, hostname, os, workspace_path, active_model, effort
             FROM devices WHERE user_id = ?1 ORDER BY created_at ASC",
        )?;
        let rows = stmt.query_map(params![user_id], |r| {
            Ok(DeviceInfo {
                device_id: r.get(0)?,
                hostname: r.get(1)?,
                os: r.get(2)?,
                workspace_path: r.get(3)?,
                status: shared::DeviceStatus::Offline,
                active_model: r.get(4)?,
                effort: parse_effort(&r.get::<_, String>(5)?),
            })
        })?;
        let mut devices = Vec::new();
        for row in rows {
            devices.push(row?);
        }
        Ok(devices)
    }

    /// Verify a device token hash and return `(device_id, user_id)`.
    pub fn verify_device_token_hash(&self, token_hash: &str) -> anyhow::Result<Option<(String, String)>> {
        let conn = self.lock()?;
        let mut stmt = conn.prepare("SELECT device_id, user_id FROM devices WHERE token_hash = ?1")?;
        let row = stmt.query_row(params![token_hash], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        });
        match row {
            Ok(pair) => Ok(Some(pair)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Delete a paired device owned by `user_id`. Returns `true` if a row was removed.
    pub fn delete_device_for_user(&self, user_id: &str, device_id: &str) -> anyhow::Result<bool> {
        let conn = self.lock()?;
        let rows = conn.execute(
            "DELETE FROM devices WHERE device_id = ?1 AND user_id = ?2",
            params![device_id, user_id],
        )?;
        Ok(rows > 0)
    }

    /// Update mutable device metadata (model / effort).
    pub fn update_device_meta(&self, device_id: &str, active_model: &str, effort: &str) -> anyhow::Result<()> {
        let conn = self.lock()?;
        conn.execute(
            "UPDATE devices SET active_model = ?1, effort = ?2 WHERE device_id = ?3",
            params![active_model, effort, device_id],
        )?;
        Ok(())
    }

    /// One-time read of a claimed pairing result; clears the plaintext token.
    pub fn get_pairing_claim_result(&self, pair_id: &str) -> anyhow::Result<Option<PairClaimResultRow>> {
        let conn = self.lock()?;
        let mut stmt = conn.prepare(
            "SELECT claimed_device_id, claimed_token FROM pairing_sessions WHERE pair_id = ?1",
        )?;
        let row = stmt.query_row(params![pair_id], |r| {
            Ok((r.get::<_, Option<String>>(0)?, r.get::<_, Option<String>>(1)?))
        });
        let (device_id, token) = match row {
            Ok(v) => v,
            Err(rusqlite::Error::QueryReturnedNoRows) => return Ok(None),
            Err(e) => return Err(e.into()),
        };

        match (device_id, token) {
            (Some(device_id), Some(token)) => {
                conn.execute(
                    "UPDATE pairing_sessions SET claimed_token = NULL WHERE pair_id = ?1",
                    params![pair_id],
                )?;
                Ok(Some(PairClaimResultRow { device_id, token }))
            }
            _ => Ok(None),
        }
    }

    fn lock(&self) -> anyhow::Result<std::sync::MutexGuard<'_, Connection>> {
        self.conn.lock().map_err(|e| anyhow::anyhow!("database lock poisoned: {e}"))
    }
}

fn parse_effort(s: &str) -> shared::ThinkingLevel {
    match s {
        "off" => shared::ThinkingLevel::Off,
        "low" => shared::ThinkingLevel::Low,
        "medium" => shared::ThinkingLevel::Medium,
        "high" => shared::ThinkingLevel::High,
        "xhigh" => shared::ThinkingLevel::Xhigh,
        _ => shared::ThinkingLevel::Medium,
    }
}

fn unix_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[derive(Debug, Clone)]
pub struct UserRow {
    pub id: String,
    pub username: String,
    pub password_hash: String,
}

#[derive(Debug, Clone)]
pub struct PairingRow {
    pub pair_id: String,
    pub short_code: String,
    pub hostname: String,
    pub os: String,
    pub workspace_path: String,
    pub agent_version: String,
    pub expires_at: i64,
    pub claimed_device_id: Option<String>,
    pub claimed_token: Option<String>,
    pub web_user_id: Option<String>,
}

impl PairingRow {
    fn from_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<Self> {
        Ok(Self {
            pair_id: r.get(0)?,
            short_code: r.get(1)?,
            hostname: r.get(2)?,
            os: r.get(3)?,
            workspace_path: r.get(4)?,
            agent_version: r.get(5)?,
            expires_at: r.get(6)?,
            claimed_device_id: r.get(7)?,
            claimed_token: r.get(8)?,
            web_user_id: r.get(9)?,
        })
    }
}

#[derive(Debug, Clone)]
pub struct ClaimedDevice {
    pub device_id: String,
    pub token_hash: String,
}

#[derive(Debug, Clone)]
pub struct PairClaimResultRow {
    pub device_id: String,
    pub token: String,
}
