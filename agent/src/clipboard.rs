//! Copy text to the system clipboard without extra dependencies.
//!
//! Windows uses the Win32 clipboard directly (works in every console host and
//! keeps Unicode intact). Elsewhere the terminal is asked via OSC 52, which
//! modern terminals (and SSH sessions) forward to the local clipboard.

/// Put `text` on the clipboard. Returns false when it could not be done.
pub fn copy(text: &str) -> bool {
    #[cfg(windows)]
    {
        win::copy(text)
    }
    #[cfg(not(windows))]
    {
        use std::io::Write;
        let mut out = std::io::stdout();
        write!(out, "\x1b]52;c;{}\x07", base64(text.as_bytes())).and_then(|_| out.flush()).is_ok()
    }
}

/// Panodaki görseli `~/.codeagent/attachments/` altına PNG olarak kaydeder.
/// Panoda görsel yoksa veya okunamıyorsa `None` döner.
pub fn paste_image() -> Option<std::path::PathBuf> {
    let dir = crate::config::AppConfig::home_dir().ok()?.join(".codeagent").join("attachments");
    std::fs::create_dir_all(&dir).ok()?;
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).ok()?.as_millis();
    let path = dir.join(format!("paste-{stamp}.png"));
    let target = path.to_string_lossy().into_owned();
    let run = |program: &str, args: &[&str]| {
        std::process::Command::new(program)
            .args(args)
            .stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .output()
            .ok()
    };
    if cfg!(windows) {
        let script = format!(
            "Add-Type -AssemblyName System.Windows.Forms; $i = [Windows.Forms.Clipboard]::GetImage(); \
             if ($i) {{ $i.Save('{}', [System.Drawing.Imaging.ImageFormat]::Png) }}",
            target.replace('\'', "''")
        );
        run("powershell.exe", &["-NoProfile", "-STA", "-Command", &script]);
    } else if cfg!(target_os = "macos") {
        let script = format!(
            "try\nset d to the clipboard as «class PNGf»\nset f to open for access POSIX file \"{}\" with write permission\n\
             write d to f\nclose access f\nend try",
            target.replace('"', "\\\"")
        );
        run("osascript", &["-e", &script]);
    } else {
        let bytes = run("wl-paste", &["--no-newline", "--type", "image/png"])
            .filter(|o| o.status.success() && !o.stdout.is_empty())
            .or_else(|| run("xclip", &["-selection", "clipboard", "-t", "image/png", "-o"]).filter(|o| o.status.success()))
            .map(|o| o.stdout)?;
        std::fs::write(&path, bytes).ok()?;
    }
    let ok = std::fs::metadata(&path).map(|m| m.len() > 0).unwrap_or(false)
        && crate::tools::media::load_image(&path).is_ok();
    if !ok {
        let _ = std::fs::remove_file(&path);
    }
    ok.then_some(path)
}

#[cfg_attr(windows, allow(dead_code))]
fn base64(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = chunk.iter().enumerate().fold(0u32, |acc, (i, b)| acc | (u32::from(*b) << (16 - 8 * i)));
        for i in 0..4 {
            out.push(if i <= chunk.len() { T[(n >> (18 - 6 * i) & 63) as usize] as char } else { '=' });
        }
    }
    out
}

#[cfg(windows)]
mod win {
    use std::ffi::c_void;

    const CF_UNICODETEXT: u32 = 13;
    const GMEM_MOVEABLE: u32 = 0x0002;

    #[link(name = "user32")]
    extern "system" {
        fn OpenClipboard(owner: *mut c_void) -> i32;
        fn EmptyClipboard() -> i32;
        fn SetClipboardData(format: u32, mem: *mut c_void) -> *mut c_void;
        fn CloseClipboard() -> i32;
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalAlloc(flags: u32, bytes: usize) -> *mut c_void;
        fn GlobalLock(mem: *mut c_void) -> *mut c_void;
        fn GlobalUnlock(mem: *mut c_void) -> i32;
        fn GlobalFree(mem: *mut c_void) -> *mut c_void;
    }

    pub fn copy(text: &str) -> bool {
        let wide: Vec<u16> = text.replace('\n', "\r\n").encode_utf16().chain(Some(0)).collect();
        // SAFETY: plain Win32 clipboard protocol. The buffer is sized for `wide`,
        // written only while locked, and owned by the system once
        // SetClipboardData succeeds (we free it ourselves otherwise).
        unsafe {
            if OpenClipboard(std::ptr::null_mut()) == 0 {
                return false;
            }
            let mut ok = false;
            let mem = GlobalAlloc(GMEM_MOVEABLE, wide.len() * 2);
            if !mem.is_null() {
                let dst = GlobalLock(mem) as *mut u16;
                if !dst.is_null() {
                    std::ptr::copy_nonoverlapping(wide.as_ptr(), dst, wide.len());
                    GlobalUnlock(mem);
                    ok = EmptyClipboard() != 0 && !SetClipboardData(CF_UNICODETEXT, mem).is_null();
                }
                if !ok {
                    GlobalFree(mem);
                }
            }
            CloseClipboard();
            ok
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn base64_matches_reference() {
        assert_eq!(super::base64(b""), "");
        assert_eq!(super::base64(b"f"), "Zg==");
        assert_eq!(super::base64(b"fo"), "Zm8=");
        assert_eq!(super::base64("çğ!".as_bytes()), "w6fEnyE=");
    }
}
