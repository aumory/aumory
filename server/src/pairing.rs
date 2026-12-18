use std::fmt::Write as _;
use std::sync::Arc;

use axum::{
    extract::{Path, Query, State},
    http::{header, HeaderMap, StatusCode},
    response::IntoResponse,
    Json,
};
use qrcode::{Color, QrCode};
use rand::Rng;
use serde::{Deserialize, Serialize};

use shared::{
    DeviceInfo, PairClaimRequest, PairClaimResult, PairInitRequest, PairInitResponse,
};

use crate::{auth::extract_user_id, AppState};

const PAIRING_TTL_SECS: i64 = 300;
const CODE_ALPHABET: &[u8] = b"ABCDEFGHJKLMNPQRSTUVWXYZ23456789";

/// Response of `POST /api/pair/web-session`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebPairSessionResponse {
    pub pair_id: String,
    pub short_code: String,
    pub qr_payload: String,
    pub qr_svg: String,
    pub expires_in: u64,
}

/// Body of `POST /api/pair/agent-bind`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentBindRequest {
    pub short_code: String,
    pub hostname: String,
    pub os: String,
    pub workspace_path: String,
    pub agent_version: String,
}

/// Query of `GET /api/qr?data=...`.
#[derive(Debug, Deserialize)]
pub struct QrQuery {
    pub data: String,
}

/// Render a QR code payload as a clean minimal inline SVG (`<svg ...>`).
pub fn render_qr_svg(payload: &str) -> anyhow::Result<String> {
    let code = QrCode::new(payload.as_bytes())
        .map_err(|e| anyhow::anyhow!("failed to encode QR code: {e}"))?;
    let width = code.width();
    let quiet = 2usize;
    let total = width + quiet * 2;

    let mut path = String::with_capacity(width * width * 8);
    for y in 0..width {
        for x in 0..width {
            if code[(x, y)] == Color::Dark {
                let _ = write!(path, "M{},{}h1v1h-1z", x + quiet, y + quiet);
            }
        }
    }

    Ok(format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total} {total}" shape-rendering="crispEdges"><rect width="100%" height="100%" fill="#ffffff"/><path d="{path}" fill="#000000"/></svg>"##
    ))
}

/// POST /api/pair/init (agent-initiated pairing)
pub async fn init_pairing(
    State(state): State<Arc<AppState>>,
    Json(body): Json<PairInitRequest>,
) -> Result<Json<PairInitResponse>, (StatusCode, String)> {
    let pair_id = uuid::Uuid::new_v4().to_string();
    let short_code = generate_short_code();
    let expires_at = now_secs() + PAIRING_TTL_SECS;

    state
        .db
        .create_pairing(
            &pair_id,
            &short_code,
            &body.hostname,
            &body.os,
            &body.workspace_path,
            &body.agent_version,
            expires_at,
        )
        .map_err(internal_error)?;

    let qr_payload = format!("codeagent://pair?id={pair_id}&code={short_code}");
    Ok(Json(PairInitResponse {
        pair_id,
        short_code,
        qr_payload,
        pair_url: None,
        expires_in: PAIRING_TTL_SECS as u64,
    }))
}

/// POST /api/pair/web-session (web-initiated QR pairing, requires Bearer JWT)
pub async fn web_session_pairing(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<WebPairSessionResponse>, (StatusCode, String)> {
    let user_id = extract_user_id(&headers, &state.jwt_secret).map_err(unauthorized)?;
    let pair_id = uuid::Uuid::new_v4().to_string();
    let short_code = generate_short_code();
    let expires_at = now_secs() + PAIRING_TTL_SECS;

    state
        .db
        .create_web_pairing(&pair_id, &short_code, &user_id, expires_at)
        .map_err(internal_error)?;

    let origin = resolve_origin(&headers);
    let qr_payload = format!("codeagent://pair?server={origin}&id={pair_id}&code={short_code}");
    let qr_svg = render_qr_svg(&qr_payload).map_err(internal_error)?;

    Ok(Json(WebPairSessionResponse {
        pair_id,
        short_code,
        qr_payload,
        qr_svg,
        expires_in: PAIRING_TTL_SECS as u64,
    }))
}

/// POST /api/pair/agent-bind (agent binds itself to a web-created pairing code, no JWT)
pub async fn agent_bind_pairing(
    State(state): State<Arc<AppState>>,
    Json(body): Json<AgentBindRequest>,
) -> Result<Json<PairClaimResult>, (StatusCode, String)> {
    let code = normalize_short_code(&body.short_code);
    let pairing = state
        .db
        .find_pairing_by_code(&code)
        .map_err(internal_error)?
        .ok_or_else(|| (StatusCode::NOT_FOUND, "pairing code not found".to_string()))?;

    if pairing.web_user_id.is_none() {
        return Err((StatusCode::BAD_REQUEST, "pairing code is not a web pairing session".into()));
    }
    if pairing.claimed_device_id.is_some() {
        return Err((StatusCode::CONFLICT, "pairing code already claimed".into()));
    }
    if pairing.expires_at <= now_secs() {
        return Err((StatusCode::GONE, "pairing code expired".into()));
    }

    let device_id = uuid::Uuid::new_v4().to_string();
    let device_token = random_hex(32);
    let token_hash = crate::auth::sha256_hex(&device_token);

    state
        .db
        .bind_agent_to_web_pairing(
            &code,
            &body.hostname,
            &body.os,
            &body.workspace_path,
            &body.agent_version,
            &device_id,
            &token_hash,
            "",
            "high",
        )
        .map_err(internal_error)?
        .ok_or_else(|| (StatusCode::GONE, "pairing code expired or already claimed".to_string()))?;

    Ok(Json(PairClaimResult {
        device_id,
        device_token,
    }))
}

/// GET /api/pair/poll/:pair_id
pub async fn poll_pairing(
    State(state): State<Arc<AppState>>,
    Path(pair_id): Path<String>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    match state.db.get_pairing_claim_result(&pair_id).map_err(internal_error)? {
        Some(result) => Ok(Json(serde_json::json!({
            "status": "claimed",
            "device_id": result.device_id,
            "device_token": result.token
        }))),
        None => Ok(Json(serde_json::json!({ "status": "pending" }))),
    }
}

/// POST /api/pair/claim (authenticated user claims an agent-initiated pairing code)
pub async fn claim_pairing(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<PairClaimRequest>,
) -> Result<Json<DeviceInfo>, (StatusCode, String)> {
    let user_id = extract_user_id(&headers, &state.jwt_secret).map_err(unauthorized)?;
    let code = normalize_short_code(&body.short_code);

    let pairing = state
        .db
        .find_pairing_by_code(&code)
        .map_err(internal_error)?
        .ok_or_else(|| (StatusCode::NOT_FOUND, "pairing code not found".to_string()))?;

    if pairing.web_user_id.is_some() {
        return Err((
            StatusCode::BAD_REQUEST,
            "pairing code belongs to a web session; bind from the agent CLI".into(),
        ));
    }
    if pairing.claimed_device_id.is_some() {
        return Err((StatusCode::CONFLICT, "pairing code already claimed".into()));
    }
    if pairing.expires_at <= now_secs() {
        return Err((StatusCode::GONE, "pairing code expired".into()));
    }

    let device_id = uuid::Uuid::new_v4().to_string();
    let device_token = random_hex(32);
    let token_hash = crate::auth::sha256_hex(&device_token);

    state
        .db
        .claim_pairing_and_insert_device(
            &code,
            &user_id,
            &device_id,
            &device_token,
            &token_hash,
            "",
            "medium",
        )
        .map_err(internal_error)?
        .ok_or_else(|| (StatusCode::GONE, "pairing code expired or already claimed".to_string()))?;

    Ok(Json(DeviceInfo {
        device_id,
        hostname: pairing.hostname,
        os: pairing.os,
        workspace_path: pairing.workspace_path,
        status: shared::DeviceStatus::Offline,
        active_model: String::new(),
        effort: shared::ThinkingLevel::Medium,
    }))
}

/// GET /api/qr?data=... -> returns `image/svg+xml`
pub async fn qr_svg_endpoint(
    Query(query): Query<QrQuery>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    if query.data.is_empty() {
        return Err((StatusCode::BAD_REQUEST, "data query parameter is required".into()));
    }
    let svg = render_qr_svg(&query.data).map_err(internal_error)?;
    Ok(([(header::CONTENT_TYPE, "image/svg+xml")], svg))
}

fn resolve_origin(headers: &HeaderMap) -> String {
    if let Some(origin) = headers.get("origin").and_then(|v| v.to_str().ok()) {
        let trimmed = origin.trim().trim_end_matches('/');
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    if let Some(host) = headers.get("host").and_then(|v| v.to_str().ok()) {
        let host = host.trim();
        if !host.is_empty() {
            let proto = headers
                .get("x-forwarded-proto")
                .and_then(|v| v.to_str().ok())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("http");
            return format!("{proto}://{host}");
        }
    }
    "http://127.0.0.1:3000".to_string()
}

fn normalize_short_code(raw: &str) -> String {
    let cleaned = raw.trim().to_uppercase();
    if cleaned.len() == 6 && cleaned.bytes().all(|b| b.is_ascii_alphanumeric()) {
        format!("{}-{}", &cleaned[..3], &cleaned[3..])
    } else {
        cleaned
    }
}

fn generate_short_code() -> String {
    let mut rng = rand::thread_rng();
    let code: String = (0..6)
        .map(|_| {
            let idx = rng.gen_range(0..CODE_ALPHABET.len());
            CODE_ALPHABET[idx] as char
        })
        .collect();
    format!("{}-{}", &code[..3], &code[3..])
}

fn random_hex(bytes: usize) -> String {
    let mut rng = rand::thread_rng();
    (0..bytes)
        .map(|_| format!("{:02x}", rng.gen::<u8>()))
        .collect()
}

fn now_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn internal_error(e: anyhow::Error) -> (StatusCode, String) {
    tracing::error!(%e, "internal server error");
    (StatusCode::INTERNAL_SERVER_ERROR, "internal server error".into())
}

fn unauthorized(e: anyhow::Error) -> (StatusCode, String) {
    (StatusCode::UNAUTHORIZED, e.to_string())
}
