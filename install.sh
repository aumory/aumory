#!/bin/sh
# Aumory installer for macOS and Linux.
#   curl -fsSL https://aumory.com/install | sh
# Optional: AUMORY_VERSION=v0.1.0 to pin a release (default: latest).
set -eu

REPO="aumory/aumory"
INSTALL_DIR="$HOME/.aumory/bin"

say() { printf '%s\n' "$*"; }
fail() { printf 'error: %s\n' "$*" >&2; exit 1; }

main() {
    command -v curl >/dev/null 2>&1 || fail "curl is required."
    command -v tar >/dev/null 2>&1 || fail "tar is required."

    os=$(uname -s)
    arch=$(uname -m)
    case "$arch" in
        x86_64 | amd64) arch="x86_64" ;;
        arm64 | aarch64) arch="aarch64" ;;
        *) fail "unsupported architecture: $arch" ;;
    esac
    case "$os" in
        Darwin)
            # Rosetta reports x86_64; prefer the native Apple Silicon build.
            if [ "$arch" = "x86_64" ] && [ "$(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0)" = "1" ]; then
                arch="aarch64"
            fi
            target="$arch-apple-darwin" ;;
        Linux) target="$arch-unknown-linux-gnu" ;;
        *) fail "unsupported OS: $os (on Windows use: irm https://aumory.com/install.ps1 | iex)" ;;
    esac

    asset="aumory-$target.tar.gz"
    if [ -n "${AUMORY_VERSION:-}" ]; then
        base="https://github.com/$REPO/releases/download/$AUMORY_VERSION"
    else
        base="https://github.com/$REPO/releases/latest/download"
    fi

    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT

    say "Downloading $asset..."
    curl -fsSL "$base/$asset" -o "$tmp/$asset" || fail "download failed: $base/$asset"
    curl -fsSL "$base/SHA256SUMS" -o "$tmp/SHA256SUMS" || fail "checksum download failed"

    expected=$(awk -v f="$asset" '{ n = $2; sub(/^\*/, "", n) } n == f { print $1; exit }' "$tmp/SHA256SUMS")
    [ -n "$expected" ] || fail "no checksum found for $asset"
    if command -v sha256sum >/dev/null 2>&1; then
        actual=$(sha256sum "$tmp/$asset" | awk '{ print $1 }')
    else
        actual=$(shasum -a 256 "$tmp/$asset" | awk '{ print $1 }')
    fi
    [ "$expected" = "$actual" ] || fail "checksum mismatch for $asset"

    tar -xzf "$tmp/$asset" -C "$tmp"
    mkdir -p "$INSTALL_DIR"
    mv -f "$tmp/aumory" "$INSTALL_DIR/aumory"
    chmod 755 "$INSTALL_DIR/aumory"

    add_to_path
    say ""
    say "Aumory installed to $INSTALL_DIR/aumory"
    say "Run 'aumory' in any project folder to start."
}

add_to_path() {
    case ":$PATH:" in *":$INSTALL_DIR:"*) return ;; esac
    case "$(basename "${SHELL:-sh}")" in
        zsh) rc="$HOME/.zshrc"; line="export PATH=\"$INSTALL_DIR:\$PATH\"" ;;
        bash)
            if [ "$(uname -s)" = "Darwin" ]; then rc="$HOME/.bash_profile"; else rc="$HOME/.bashrc"; fi
            line="export PATH=\"$INSTALL_DIR:\$PATH\"" ;;
        fish) rc="$HOME/.config/fish/config.fish"; line="fish_add_path \"$INSTALL_DIR\"" ;;
        *) rc="$HOME/.profile"; line="export PATH=\"$INSTALL_DIR:\$PATH\"" ;;
    esac
    mkdir -p "$(dirname "$rc")"
    if ! grep -qsF "$INSTALL_DIR" "$rc"; then
        printf '\n# aumory\n%s\n' "$line" >> "$rc"
    fi
    say "Added $INSTALL_DIR to PATH in $rc. Open a new terminal to use 'aumory'."
}

main "$@"
