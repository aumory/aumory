#!/bin/sh
# Aumory installer for macOS and Linux.
#   curl -fsSL https://aumory.com/install | sh
# Optional: AUMORY_VERSION=v0.1.1 to pin a release (default: latest).
#           AUMORY_NO_LOGIN=1 to skip signing in after install.
set -eu

REPO="aumory/aumory"
INSTALL_DIR="$HOME/.aumory/bin"

if [ -t 1 ]; then
    BOLD=$(printf '\033[1m'); DIM=$(printf '\033[2m'); GREEN=$(printf '\033[32m'); RED=$(printf '\033[31m'); RESET=$(printf '\033[0m')
else
    BOLD=""; DIM=""; GREEN=""; RED=""; RESET=""
fi

step() { printf '  %s✓%s %s\n' "$GREEN" "$RESET" "$*"; }
fail() { printf '  %s✗%s %s\n' "$RED" "$RESET" "$*" >&2; exit 1; }

logo() {
    printf '\n'
    printf '  %s   ▄▄████████▄▄ %s\n' "$BOLD" "$RESET"
    printf '  %s  ██████████████%s\n' "$BOLD" "$RESET"
    printf '  %s  ██▄ ▀█████▀▀██%s\n' "$BOLD" "$RESET"
    printf '  %s  ████▄ ▀███  ██    aumory%s\n' "$BOLD" "$RESET"
    printf '  %s  ███▀ ▄████  ██%s    %sThe coding agent for your terminal%s\n' "$BOLD" "$RESET" "$DIM" "$RESET"
    printf '  %s  ██▄▄██████████%s\n' "$BOLD" "$RESET"
    printf '  %s   ▀███▀▀▀▀███▀ %s\n\n' "$BOLD" "$RESET"
}

main() {
    logo
    command -v curl >/dev/null 2>&1 || fail "curl is required."
    command -v tar >/dev/null 2>&1 || fail "tar is required."

    os=$(uname -s)
    arch=$(uname -m)
    case "$arch" in
        x86_64 | amd64) arch="x86_64" ;;
        arm64 | aarch64) arch="aarch64" ;;
        *) fail "Unsupported architecture: $arch" ;;
    esac
    case "$os" in
        Darwin)
            # Rosetta reports x86_64; prefer the native Apple Silicon build.
            if [ "$arch" = "x86_64" ] && [ "$(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0)" = "1" ]; then
                arch="aarch64"
            fi
            target="$arch-apple-darwin"; label="macOS $arch" ;;
        Linux) target="$arch-unknown-linux-gnu"; label="Linux $arch" ;;
        *) fail "Unsupported OS: $os (on Windows use: irm https://aumory.com/install.ps1 | iex)" ;;
    esac
    step "$label"

    version="${AUMORY_VERSION:-}"
    if [ -z "$version" ]; then
        # /releases/latest redirects to /releases/tag/<tag>.
        version=$(curl -fsSI "https://github.com/$REPO/releases/latest" | tr -d '\r' | sed -n 's#^[Ll]ocation: .*/tag/##p' | tail -1)
    fi
    [ -n "$version" ] || fail "Could not find the latest release. Check your connection and try again."

    asset="aumory-$target.tar.gz"
    base="https://github.com/$REPO/releases/download/$version"
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT

    curl -fsSL "$base/$asset" -o "$tmp/$asset" || fail "No build for $label in $version yet: $base/$asset"
    size=$(du -k "$tmp/$asset" | awk '{ printf "%.1f MB", $1 / 1024 }')
    step "Downloaded aumory $version ($size)"

    curl -fsSL "$base/SHA256SUMS" -o "$tmp/SHA256SUMS" || fail "Checksum download failed."
    expected=$(awk -v f="$asset" '{ n = $2; sub(/^\*/, "", n) } n == f { print $1; exit }' "$tmp/SHA256SUMS")
    [ -n "$expected" ] || fail "No checksum found for $asset."
    if command -v sha256sum >/dev/null 2>&1; then
        actual=$(sha256sum "$tmp/$asset" | awk '{ print $1 }')
    else
        actual=$(shasum -a 256 "$tmp/$asset" | awk '{ print $1 }')
    fi
    [ "$expected" = "$actual" ] || fail "Checksum mismatch for $asset. Nothing was installed."
    step "Verified SHA-256 checksum"

    tar -xzf "$tmp/$asset" -C "$tmp"
    mkdir -p "$INSTALL_DIR"
    mv -f "$tmp/aumory" "$INSTALL_DIR/aumory"
    chmod 755 "$INSTALL_DIR/aumory"
    step "Installed to $INSTALL_DIR"

    add_to_path

    if [ ! -f "$HOME/.aumory/device.json" ] && [ -z "${AUMORY_NO_LOGIN:-}" ] && [ -r /dev/tty ]; then
        printf '\n  %sSign in to finish setup.%s\n\n' "$BOLD" "$RESET"
        "$INSTALL_DIR/aumory" login </dev/tty || true
    fi

    printf '\n  %sReady.%s Open a project folder and run:\n\n    %saumory%s\n' "$BOLD" "$RESET" "$GREEN" "$RESET"
    if [ -n "${rc:-}" ]; then
        printf '\n  %sOpen a new terminal first so your shell finds it.%s\n' "$DIM" "$RESET"
    fi
    printf '\n'
}

add_to_path() {
    rc=""
    case ":$PATH:" in *":$INSTALL_DIR:"*) step "Already on PATH"; return ;; esac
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
    step "Added to PATH in $rc"
}

main "$@"
