//! Local model file manager: list, download with streaming progress, and safely delete.
//!
//! Resolves the model storage directory via:
//! 1. `CODEAGENT_MODELS_DIR` environment variable
//! 2. `C:\Qwen4-AI\models` on Windows if it exists
//! 3. `~/.codeagent/models`

use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use shared::{AgentEvent, ModelFileInfo};
use tokio::io::AsyncWriteExt;
use tokio::sync::broadcast;

use crate::config::AppConfig;
use crate::types::AgentError;

/// Supported local model file extensions (lowercase).
const MODEL_EXTENSIONS: &[&str] = &["gguf", "bin", "pack", "safetensors"];

/// Minimum interval between intermediate download progress broadcasts.
const PROGRESS_INTERVAL: Duration = Duration::from_millis(250);

/// Resolve the active local models directory.
pub fn resolve_models_dir() -> Result<PathBuf, AgentError> {
    if let Ok(env_dir) = std::env::var("CODEAGENT_MODELS_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed));
        }
    }

    #[cfg(windows)]
    {
        let qwen_dir = PathBuf::from(r"C:\Qwen4-AI\models");
        if qwen_dir.is_dir() {
            return Ok(qwen_dir);
        }
    }

    Ok(AppConfig::home_dir()?.join(".codeagent").join("models"))
}

/// Recursively list model files (`.gguf`, `.bin`, `.pack`, `.safetensors`)
/// in the resolved local models directory.
pub fn list_files(active_model: &str) -> Result<(PathBuf, Vec<ModelFileInfo>), AgentError> {
    let dir = resolve_models_dir()?;
    let files = list_files_in(&dir, active_model)?;
    Ok((dir, files))
}

/// Recursively list model files inside an explicit directory.
pub fn list_files_in(dir: &Path, active_model: &str) -> Result<Vec<ModelFileInfo>, AgentError> {
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut results = Vec::new();
    collect_model_files(dir, dir, active_model, &mut results)?;
    results.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(results)
}

fn collect_model_files(
    root: &Path,
    current: &Path,
    active_model: &str,
    out: &mut Vec<ModelFileInfo>,
) -> Result<(), AgentError> {
    for entry in std::fs::read_dir(current)? {
        let entry = entry?;
        let path = entry.path();
        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            collect_model_files(root, &path, active_model, out)?;
        } else if file_type.is_file() && is_model_file(&path) {
            let meta = entry.metadata()?;
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            let path_str = path.to_string_lossy().into_owned();
            let active = is_active_match(active_model, &rel, &path);
            out.push(ModelFileInfo {
                name: rel,
                path: path_str,
                size_bytes: meta.len(),
                active,
            });
        }
    }
    Ok(())
}

fn is_model_file(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| {
            let lower = ext.to_ascii_lowercase();
            MODEL_EXTENSIONS.contains(&lower.as_str())
        })
}

fn is_active_match(active_model: &str, rel_name: &str, full_path: &Path) -> bool {
    if active_model.is_empty() {
        return false;
    }
    let active_lower = active_model.to_ascii_lowercase();
    if rel_name.to_ascii_lowercase() == active_lower {
        return true;
    }
    if full_path.to_string_lossy().to_ascii_lowercase() == active_lower {
        return true;
    }
    if let Some(fname) = full_path.file_name().and_then(|s| s.to_str()) {
        if fname.to_ascii_lowercase() == active_lower {
            return true;
        }
    }
    if let Some(stem) = full_path.file_stem().and_then(|s| s.to_str()) {
        if stem.to_ascii_lowercase() == active_lower {
            return true;
        }
    }
    false
}

/// Safely delete a model file inside the resolved local models directory.
/// Rejects path traversal (`..`), absolute paths, and symlink escapes.
pub fn delete_file(filename: &str) -> Result<bool, AgentError> {
    let dir = resolve_models_dir()?;
    delete_file_in(&dir, filename)
}

/// Safely delete a model file inside `dir`.
pub fn delete_file_in(dir: &Path, filename: &str) -> Result<bool, AgentError> {
    let target = resolve_safe_model_path(dir, filename)?;
    if !target.exists() {
        return Ok(false);
    }
    let canonical_root = dir.canonicalize()?;
    let canonical_target = target.canonicalize()?;
    if !canonical_target.starts_with(&canonical_root) {
        return Err(AgentError::PathOutsideWorkspace(filename.to_string()));
    }
    if !canonical_target.is_file() {
        return Err(AgentError::Tool(format!("not a file: {filename}")));
    }
    std::fs::remove_file(&canonical_target)?;
    Ok(true)
}

fn resolve_safe_model_path(dir: &Path, relative: &str) -> Result<PathBuf, AgentError> {
    let trimmed = relative.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return Err(AgentError::PathOutsideWorkspace(relative.to_string()));
    }
    let rel_path = Path::new(trimmed);
    if rel_path.is_absolute() {
        return Err(AgentError::PathOutsideWorkspace(relative.to_string()));
    }

    let mut clean = PathBuf::new();
    for comp in rel_path.components() {
        match comp {
            Component::Normal(part) => clean.push(part),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(AgentError::PathOutsideWorkspace(relative.to_string()));
            }
        }
    }

    if clean.as_os_str().is_empty() {
        return Err(AgentError::PathOutsideWorkspace(relative.to_string()));
    }

    Ok(dir.join(clean))
}

/// Sanitize a user- or URL-supplied filename into a safe single filename component.
pub fn sanitize_filename(raw: &str) -> Result<String, AgentError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(AgentError::Config("empty model filename".into()));
    }
    // Reject obvious traversal segments before taking the final path component.
    if trimmed.contains("..") {
        return Err(AgentError::PathOutsideWorkspace(raw.to_string()));
    }
    let last_segment = trimmed
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(trimmed);

    let sanitized: String = last_segment
        .chars()
        .map(|c| {
            if c.is_ascii_control() || matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') {
                '_'
            } else {
                c
            }
        })
        .collect();

    let cleaned = sanitized.trim_matches(|c: char| c == '.' || c.is_whitespace());
    if cleaned.is_empty() || cleaned == "." || cleaned == ".." {
        return Err(AgentError::Config(format!("invalid model filename: {raw}")));
    }
    Ok(cleaned.to_string())
}

/// Extract a default filename from a download URL.
pub fn filename_from_url(url: &str) -> String {
    let without_query = url.split(['?', '#']).next().unwrap_or(url);
    let after_scheme = match without_query.find("://") {
        Some(idx) => &without_query[idx + 3..],
        None => without_query,
    };
    let path_part = match after_scheme.find('/') {
        Some(idx) => after_scheme[idx + 1..].trim_end_matches('/'),
        None => "",
    };
    let segment = path_part.rsplit('/').next().unwrap_or("");
    if segment.is_empty() || segment.contains("..") {
        "model.gguf".to_string()
    } else {
        segment.to_string()
    }
}

/// Stream-download a model file into the resolved models directory via a `.part`
/// temporary file and atomic rename, broadcasting progress events.
pub async fn download_model(
    url: &str,
    filename: Option<&str>,
    events: broadcast::Sender<AgentEvent>,
) -> Result<PathBuf, AgentError> {
    let dir = resolve_models_dir()?;
    download_model_to(&dir, url, filename, events).await
}

/// Stream-download a model file into an explicit directory.
pub async fn download_model_to(
    dir: &Path,
    url: &str,
    filename: Option<&str>,
    events: broadcast::Sender<AgentEvent>,
) -> Result<PathBuf, AgentError> {
    let raw_name = filename
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| filename_from_url(url));
    let safe_name = sanitize_filename(&raw_name)?;

    tokio::fs::create_dir_all(dir).await?;
    let part_path = dir.join(format!("{safe_name}.part"));
    let final_path = dir.join(&safe_name);

    let result = download_inner(url, &safe_name, &part_path, &final_path, &events).await;
    if let Err(ref err) = result {
        let _ = tokio::fs::remove_file(&part_path).await;
        let _ = events.send(AgentEvent::ModelDownloadProgress {
            filename: safe_name,
            downloaded_bytes: 0,
            total_bytes: None,
            done: true,
            error: Some(err.to_string()),
        });
    }
    result
}

async fn download_inner(
    url: &str,
    safe_name: &str,
    part_path: &Path,
    final_path: &Path,
    events: &broadcast::Sender<AgentEvent>,
) -> Result<PathBuf, AgentError> {
    let client = reqwest::Client::new();
    let response = client.get(url).send().await?;
    if !response.status().is_success() {
        return Err(AgentError::Provider(format!(
            "model download failed with HTTP {}",
            response.status()
        )));
    }
    let total_bytes = response.content_length();

    let mut file = tokio::fs::File::create(part_path).await?;
    let mut stream = response.bytes_stream();
    let mut downloaded_bytes: u64 = 0;
    let mut last_emit = Instant::now();

    let _ = events.send(AgentEvent::ModelDownloadProgress {
        filename: safe_name.to_string(),
        downloaded_bytes: 0,
        total_bytes,
        done: false,
        error: None,
    });

    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res?;
        file.write_all(&chunk).await?;
        downloaded_bytes = downloaded_bytes.saturating_add(chunk.len() as u64);

        if last_emit.elapsed() >= PROGRESS_INTERVAL {
            let _ = events.send(AgentEvent::ModelDownloadProgress {
                filename: safe_name.to_string(),
                downloaded_bytes,
                total_bytes,
                done: false,
                error: None,
            });
            last_emit = Instant::now();
        }
    }

    file.flush().await?;
    drop(file);

    // Replace existing target if present (needed on Windows where rename fails if dest exists).
    if final_path.exists() {
        let _ = tokio::fs::remove_file(final_path).await;
    }
    tokio::fs::rename(part_path, final_path).await?;

    let _ = events.send(AgentEvent::ModelDownloadProgress {
        filename: safe_name.to_string(),
        downloaded_bytes,
        total_bytes: total_bytes.or(Some(downloaded_bytes)),
        done: true,
        error: None,
    });

    Ok(final_path.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_models_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "codeagent-models-test-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    #[test]
    fn list_files_discovers_supported_extensions_recursively() {
        let dir = temp_models_dir("list");
        let sub = dir.join("nested");
        std::fs::create_dir_all(&sub).expect("mkdir sub");

        std::fs::write(dir.join("qwen4.gguf"), vec![1u8; 128]).expect("write gguf");
        std::fs::write(dir.join("weights.bin"), vec![2u8; 64]).expect("write bin");
        std::fs::write(sub.join("model.pack"), vec![3u8; 32]).expect("write pack");
        std::fs::write(sub.join("shard.safetensors"), vec![4u8; 16]).expect("write st");
        std::fs::write(dir.join("notes.txt"), "ignored").expect("write txt");
        std::fs::write(dir.join("partial.gguf.part"), "ignored").expect("write part");

        let files = list_files_in(&dir, "qwen4").expect("list");
        assert_eq!(files.len(), 4);

        let gguf = files.iter().find(|f| f.name == "qwen4.gguf").expect("gguf");
        assert_eq!(gguf.size_bytes, 128);
        assert!(gguf.active);

        let pack = files
            .iter()
            .find(|f| f.name == "nested/model.pack")
            .expect("pack");
        assert_eq!(pack.size_bytes, 32);
        assert!(!pack.active);

        let st = files
            .iter()
            .find(|f| f.name == "nested/shard.safetensors")
            .expect("safetensors");
        assert_eq!(st.size_bytes, 16);

        let bin = files.iter().find(|f| f.name == "weights.bin").expect("bin");
        assert_eq!(bin.size_bytes, 64);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn delete_file_guards_against_path_traversal() {
        let dir = temp_models_dir("delete");
        let outside = dir.parent().expect("parent").join("codeagent-outside-sentinel.gguf");
        std::fs::write(&outside, "keep me").expect("write outside");
        std::fs::write(dir.join("inside.gguf"), "delete me").expect("write inside");

        // Traversal attempts must be rejected.
        for bad in [
            "../codeagent-outside-sentinel.gguf",
            "sub/../../codeagent-outside-sentinel.gguf",
            &outside.to_string_lossy(),
            "",
        ] {
            let err = delete_file_in(&dir, bad).expect_err("must reject traversal");
            assert!(
                matches!(err, AgentError::PathOutsideWorkspace(_)),
                "unexpected error for {bad}: {err:?}"
            );
        }
        assert!(outside.exists(), "outside file must not be deleted");

        // Deleting a valid file succeeds.
        assert!(delete_file_in(&dir, "inside.gguf").expect("delete ok"));
        assert!(!dir.join("inside.gguf").exists());

        // Deleting again returns Ok(false).
        assert!(!delete_file_in(&dir, "inside.gguf").expect("delete missing"));

        let _ = std::fs::remove_file(&outside);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sanitize_filename_and_url_extraction() {
        assert_eq!(
            sanitize_filename("qwen4-35b.gguf").expect("ok"),
            "qwen4-35b.gguf"
        );
        assert_eq!(
            sanitize_filename("dir/my:bad*name?.gguf").expect("ok"),
            "my_bad_name_.gguf"
        );
        assert!(sanitize_filename("../evil.gguf").is_err());
        assert!(sanitize_filename("   ").is_err());

        assert_eq!(
            filename_from_url("https://huggingface.co/org/repo/resolve/main/qwen4.gguf?download=true"),
            "qwen4.gguf"
        );
        assert_eq!(filename_from_url("https://example.com/"), "model.gguf");
    }
}
