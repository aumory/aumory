//! Görseller: dosyadan yükleme, boyut küçültme, `view_image` aracı ve
//! kullanıcı mesajındaki `[Image: yol]` işaretlerinin eke dönüştürülmesi.

use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;

use base64::Engine as _;
use serde_json::{json, Value};

use super::{resolve_workspace_path, Tool, ToolContext};
use crate::types::{AgentError, Attachment, ToolCall, ToolOutcome};

/// Uzun kenar bu değeri aşarsa görsel küçültülür.
const MAX_SIDE: u32 = 2048;
/// Kabul edilen en büyük dosya.
const MAX_FILE_BYTES: u64 = 20 * 1024 * 1024;
/// Küçültmeden olduğu gibi gönderilebilecek en büyük dosya.
const PASSTHROUGH_BYTES: usize = 4 * 1024 * 1024;
/// Bir mesajdaki en fazla görsel.
pub const MAX_IMAGES_PER_MESSAGE: usize = 10;
/// Kullanıcı metnindeki görsel işareti.
pub const IMAGE_MARKER: &str = "[Image: ";

/// Uzantısına göre görsel dosya mı.
pub fn is_image_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| matches!(e.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg" | "gif" | "webp" | "bmp"))
        .unwrap_or(false)
}

/// Görseli okur, gerekirse küçültür ve base64 eke çevirir.
pub fn load_image(path: &Path) -> Result<Attachment, AgentError> {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let size = std::fs::metadata(path).map_err(|e| AgentError::Tool(format!("{}: {e}", path.display())))?.len();
    if size > MAX_FILE_BYTES {
        return Err(AgentError::Tool(format!("{name} is larger than 20 MB")));
    }
    let bytes = std::fs::read(path)?;
    encode_image(&bytes, &name)
}

/// Bellekteki görsel baytlarını (dosya veya pano) eke çevirir.
pub fn encode_image(bytes: &[u8], name: &str) -> Result<Attachment, AgentError> {
    let format = image::guess_format(bytes).map_err(|_| AgentError::Tool(format!("{name} is not a supported image")))?;
    let img = image::load_from_memory_with_format(bytes, format)
        .map_err(|e| AgentError::Tool(format!("{name} could not be decoded: {e}")))?;
    let (w, h) = (img.width(), img.height());
    let passthrough = matches!(format, image::ImageFormat::Png | image::ImageFormat::Jpeg)
        && w.max(h) <= MAX_SIDE
        && bytes.len() <= PASSTHROUGH_BYTES;
    let (mime, data, width, height) = if passthrough {
        (format.to_mime_type().to_string(), bytes.to_vec(), w, h)
    } else {
        // Büyük görseli oranı koruyarak küçült; fotoğraflar JPEG, diğerleri PNG.
        let img = if w.max(h) > MAX_SIDE { img.resize(MAX_SIDE, MAX_SIDE, image::imageops::FilterType::Triangle) } else { img };
        let mut out = std::io::Cursor::new(Vec::new());
        let (fmt, mime) = if format == image::ImageFormat::Jpeg {
            (image::ImageFormat::Jpeg, "image/jpeg")
        } else {
            (image::ImageFormat::Png, "image/png")
        };
        let img = if fmt == image::ImageFormat::Jpeg { image::DynamicImage::ImageRgb8(img.to_rgb8()) } else { img };
        img.write_to(&mut out, fmt).map_err(|e| AgentError::Tool(format!("{name}: {e}")))?;
        (mime.to_string(), out.into_inner(), img.width(), img.height())
    };
    Ok(Attachment {
        name: name.to_string(),
        mime,
        data_b64: base64::engine::general_purpose::STANDARD.encode(data),
        width,
        height,
    })
}

/// Kullanıcı metnindeki `[Image: yol]` işaretlerini bulur ve görselleri yükler.
/// Yüklenemeyenler için açıklama metni döner (model ve kullanıcı görsün diye).
pub fn attachments_from_text(workspace: &Path, text: &str) -> (Vec<Attachment>, Vec<String>) {
    let mut images = Vec::new();
    let mut problems = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find(IMAGE_MARKER) {
        let after = &rest[start + IMAGE_MARKER.len()..];
        let Some(end) = after.find(']') else { break };
        let raw = after[..end].trim();
        rest = &after[end + 1..];
        if images.len() >= MAX_IMAGES_PER_MESSAGE {
            problems.push(format!("{raw}: more than {MAX_IMAGES_PER_MESSAGE} images in one message"));
            continue;
        }
        let path = if Path::new(raw).is_absolute() { PathBuf::from(raw) } else { workspace.join(raw) };
        match load_image(&path) {
            Ok(img) => images.push(img),
            Err(e) => problems.push(e.to_string()),
        }
    }
    (images, problems)
}

/// `view_image` çağrısının sonuç mesajına eklenecek görsel.
pub fn result_images(workspace: &Path, call: &ToolCall) -> Vec<Attachment> {
    if call.name != "view_image" {
        return Vec::new();
    }
    serde_json::from_str::<Value>(&call.arguments)
        .ok()
        .and_then(|a| a.get("path").and_then(Value::as_str).map(str::to_string))
        .and_then(|p| resolve_workspace_path(workspace, &p).ok())
        .and_then(|p| load_image(&p).ok())
        .into_iter()
        .collect()
}

/// Model adına göre görsel görebilir mi (sağlayıcılar bunu her zaman bildirmez).
pub fn model_supports_vision(model: &str) -> bool {
    let m = model.to_ascii_lowercase();
    const YES: [&str; 22] = [
        "claude", "gpt-4o", "gpt-4.1", "gpt-5", "o3", "o4", "gemini", "gemma-3", "llava", "-vl", "vl-", "vision",
        "pixtral", "llama-4", "grok-4", "kimi-k2.5", "glm-4.5v", "glm-4.6v", "minicpm-v", "moondream", "qwen3-vl", "mistral-medium",
    ];
    const NO: [&str; 4] = ["embed", "whisper", "tts", "codestral"];
    YES.iter().any(|k| m.contains(k)) && !NO.iter().any(|k| m.contains(k))
}

pub struct ViewImage;

impl Tool for ViewImage {
    fn name(&self) -> &str {
        "view_image"
    }

    fn description(&self) -> &str {
        "Look at an image file in the workspace (screenshots, diagrams, UI renders). \
         The image is attached to the result so you can see it."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": { "path": { "type": "string", "description": "Image path relative to workspace." } },
            "required": ["path"],
        })
    }

    fn is_mutating(&self) -> bool {
        false
    }

    fn execute<'a>(
        &'a self,
        args: Value,
        ctx: ToolContext,
    ) -> Pin<Box<dyn Future<Output = Result<ToolOutcome, AgentError>> + Send + 'a>> {
        Box::pin(async move {
            let raw = args.get("path").and_then(Value::as_str).ok_or_else(|| AgentError::Tool("missing 'path' argument".into()))?;
            let path = resolve_workspace_path(&ctx.workspace, raw)?;
            let img = tokio::task::spawn_blocking(move || load_image(&path))
                .await
                .map_err(|e| AgentError::Tool(e.to_string()))??;
            Ok(ToolOutcome {
                ok: true,
                summary: format!("viewed {raw} ({}x{})", img.width, img.height),
                output: format!("Image {raw} ({}x{}, {}) is attached.", img.width, img.height, img.mime),
                diff: None,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png(w: u32, h: u32) -> Vec<u8> {
        let img = image::DynamicImage::new_rgb8(w, h);
        let mut out = std::io::Cursor::new(Vec::new());
        img.write_to(&mut out, image::ImageFormat::Png).unwrap();
        out.into_inner()
    }

    #[test]
    fn small_png_passes_through_and_large_is_resized() {
        let small = encode_image(&png(10, 20), "s.png").unwrap();
        assert_eq!((small.width, small.height, small.mime.as_str()), (10, 20, "image/png"));
        let big = encode_image(&png(4096, 1024), "b.png").unwrap();
        assert_eq!((big.width, big.height), (2048, 512));
        assert!(encode_image(b"not an image", "x.png").is_err());
    }

    #[test]
    fn markers_load_images_and_report_problems() {
        let dir = std::env::temp_dir().join(format!("aumory-media-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("shot.png"), png(4, 4)).unwrap();
        let (imgs, problems) = attachments_from_text(&dir, "fix this [Image: shot.png] and [Image: missing.png]");
        assert_eq!(imgs.len(), 1);
        assert_eq!(problems.len(), 1);
    }

    #[test]
    fn vision_heuristic() {
        assert!(model_supports_vision("claude-sonnet-5-5"));
        assert!(model_supports_vision("qwen2.5-vl-72b"));
        assert!(!model_supports_vision("deepseek-coder"));
        assert!(!model_supports_vision("text-embedding-3-small"));
    }
}
