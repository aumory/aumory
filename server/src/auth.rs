use std::sync::Arc;

use argon2::{
    password_hash::{rand_core::OsRng, PasswordHasher, PasswordVerifier, SaltString},
    Argon2,
};
use axum::{
    extract::{Path, State},
    http::{HeaderMap, StatusCode},
    Json,
};
use jsonwebtoken::{decode, encode, DecodingKey, EncodingKey, Header, Validation};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use shared::{AuthResponse, Credentials, DeviceInfo, DeviceStatus};

use crate::AppState;

/// SHA-256 hex digest used for device token hashing.
pub fn sha256_hex(token: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(token.as_bytes());
    hex::encode(hasher.finalize())
}

/// Hash a password with Argon2id.
pub fn hash_password(password: &str) -> anyhow::Result<String> {
    let salt = SaltString::generate(&mut OsRng);
    let hash = Argon2::default()
        .hash_password(password.as_bytes(), &salt)
        .map_err(|e| anyhow::anyhow!("password hash failed: {e}"))?
        .to_string();
    Ok(hash)
}

/// Verify a password against an Argon2id hash.
pub fn verify_password(password: &str, hash: &str) -> anyhow::Result<bool> {
    let parsed = argon2::password_hash::PasswordHash::new(hash)
        .map_err(|e| anyhow::anyhow!("invalid password hash: {e}"))?;
    Ok(Argon2::default().verify_password(password.as_bytes(), &parsed).is_ok())
}

#[derive(Debug, Serialize, Deserialize)]
struct Claims {
    sub: String,
    username: String,
    exp: usize,
}

/// Issue a signed HS256 JWT for a user (7-day TTL).
pub fn issue_jwt(user_id: &str, username: &str, secret: &str) -> anyhow::Result<String> {
    let exp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_secs() as usize
        + 7 * 24 * 60 * 60;
    let claims = Claims {
        sub: user_id.to_string(),
        username: username.to_string(),
        exp,
    };
    let token = encode(&Header::default(), &claims, &EncodingKey::from_secret(secret.as_bytes()))?;
    Ok(token)
}

/// Verify a JWT and return the embedded user id.
pub fn verify_jwt(token: &str, secret: &str) -> anyhow::Result<String> {
    let mut validation = Validation::default();
    validation.validate_exp = true;
    let data = decode::<Claims>(token, &DecodingKey::from_secret(secret.as_bytes()), &validation)?;
    Ok(data.claims.sub)
}

/// Resolve the user id from an `Authorization: Bearer` header.
pub fn extract_user_id(headers: &HeaderMap, jwt_secret: &str) -> anyhow::Result<String> {
    if let Some(auth) = headers.get("authorization").and_then(|v| v.to_str().ok()) {
        if let Some(token) = auth.strip_prefix("Bearer ") {
            return verify_jwt(token, jwt_secret);
        }
    }
    Err(anyhow::anyhow!("missing or invalid authorization header"))
}

/// POST /api/auth/register
pub async fn register(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Credentials>,
) -> Result<(StatusCode, Json<AuthResponse>), (StatusCode, String)> {
    let username = body.username.trim();
    if username.is_empty() || body.password.len() < 4 {
        return Err((StatusCode::BAD_REQUEST, "username and password (>=4 chars) required".into()));
    }
    if state.db.find_user_by_username(username).map_err(internal_error)?.is_some() {
        return Err((StatusCode::CONFLICT, "username already taken".into()));
    }
    let pw = body.password.clone();
    let hash = tokio::task::spawn_blocking(move || hash_password(&pw))
        .await
        .map_err(|e| internal_error(anyhow::anyhow!("hash worker failed: {e}")))?
        .map_err(internal_error)?;
    let user_id = state.db.create_user(username, &hash).map_err(internal_error)?;
    let token = issue_jwt(&user_id, username, &state.jwt_secret).map_err(internal_error)?;
    Ok((
        StatusCode::CREATED,
        Json(AuthResponse {
            token,
            username: username.to_string(),
            email: None,
            avatar_url: None,
            auth_provider: Some("local".into()),
        }),
    ))
}

/// POST /api/auth/login
pub async fn login(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Credentials>,
) -> Result<Json<AuthResponse>, (StatusCode, String)> {
    let user = state
        .db
        .find_user_by_username(body.username.trim())
        .map_err(internal_error)?
        .ok_or_else(|| (StatusCode::UNAUTHORIZED, "invalid credentials".to_string()))?;
    let pw = body.password.clone();
    let stored_hash = user.password_hash.clone();
    let ok = tokio::task::spawn_blocking(move || verify_password(&pw, &stored_hash))
        .await
        .map_err(|e| internal_error(anyhow::anyhow!("verify worker failed: {e}")))?
        .map_err(internal_error)?;
    if !ok {
        return Err((StatusCode::UNAUTHORIZED, "invalid credentials".into()));
    }
    let token = issue_jwt(&user.id, &user.username, &state.jwt_secret).map_err(internal_error)?;
    Ok(Json(AuthResponse {
        token,
        username: user.username,
        email: None,
        avatar_url: None,
        auth_provider: Some("local".into()),
    }))
}

/// GET /api/devices
pub async fn list_devices(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<Vec<DeviceInfo>>, (StatusCode, String)> {
    let user_id = extract_user_id(&headers, &state.jwt_secret).map_err(unauthorized)?;
    let mut devices = state.db.list_devices_for_user(&user_id).map_err(internal_error)?;
    for device in &mut devices {
        device.status = if state.hub.is_online(&device.device_id) {
            DeviceStatus::Online
        } else {
            DeviceStatus::Offline
        };
    }
    Ok(Json(devices))
}

/// DELETE /api/devices/:device_id
pub async fn delete_device(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(device_id): Path<String>,
) -> Result<StatusCode, (StatusCode, String)> {
    let user_id = extract_user_id(&headers, &state.jwt_secret).map_err(unauthorized)?;
    let removed = state
        .db
        .delete_device_for_user(&user_id, &device_id)
        .map_err(internal_error)?;
    if !removed {
        return Err((StatusCode::NOT_FOUND, "device not found".into()));
    }
    state.hub.disconnect_device(&device_id);
    Ok(StatusCode::NO_CONTENT)
}

fn internal_error(e: anyhow::Error) -> (StatusCode, String) {
    tracing::error!(%e, "internal server error");
    (StatusCode::INTERNAL_SERVER_ERROR, "internal server error".into())
}

fn unauthorized(e: anyhow::Error) -> (StatusCode, String) {
    (StatusCode::UNAUTHORIZED, e.to_string())
}
