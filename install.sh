#!/usr/bin/env sh
# Cross-platform installer for telltail (Linux x86_64/arm64, macOS Apple Silicon aarch64).
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/tracecollective/telltail/main/install.sh | sh
#   sh install.sh --from-source
# Environment overrides:
#   TELLTAIL_VERSION      Release tag to install (default: v0.1.0-rc1)
#   TELLTAIL_INSTALL_DIR  Target bin directory (default: $HOME/.local/bin)
#   TELLTAIL_REPO         GitHub owner/repo (default: tracecollective/telltail)

set -eu

REPO="${TELLTAIL_REPO:-tracecollective/telltail}"
VERSION="${TELLTAIL_VERSION:-v0.1.0-rc1}"
INSTALL_DIR="${TELLTAIL_INSTALL_DIR:-$HOME/.local/bin}"
FROM_SOURCE=0

for arg in "$@"; do
    case "$arg" in
        --from-source) FROM_SOURCE=1 ;;
        -h|--help)
            sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "error: unknown option '$arg' (try --help)" >&2
            exit 1
            ;;
    esac
done

detect_target() {
    os="$(uname -s)"
    arch="$(uname -m)"
    case "$os" in
        Linux)
            case "$arch" in
                x86_64|amd64)  echo "x86_64-unknown-linux-gnu" ;;
                aarch64|arm64) echo "aarch64-unknown-linux-gnu" ;;
                *)
                    echo "error: unsupported Linux architecture '$arch' (supported: x86_64, aarch64)" >&2
                    exit 1
                    ;;
            esac
            ;;
        Darwin)
            case "$arch" in
                arm64|aarch64) echo "aarch64-apple-darwin" ;;
                x86_64)        echo "x86_64-apple-darwin" ;;
                *)
                    echo "error: unsupported macOS architecture '$arch'" >&2
                    exit 1
                    ;;
            esac
            ;;
        *)
            echo "error: unsupported OS '$os' (supported: Linux, Darwin)" >&2
            exit 1
            ;;
    esac
}

install_from_source() {
    if ! command -v cargo >/dev/null 2>&1; then
        echo "error: cargo not found on PATH; install Rust from https://rustup.rs" >&2
        exit 1
    fi
    if [ -f "./Cargo.toml" ] && grep -q '^name = "telltail"' ./Cargo.toml; then
        echo "Building telltail from local checkout..."
        cargo install --path . --locked --root "${INSTALL_DIR%/bin}"
    else
        echo "Building telltail from git ($REPO @ $VERSION)..."
        cargo install --git "https://github.com/${REPO}.git" --tag "$VERSION" --locked --root "${INSTALL_DIR%/bin}"
    fi
}

TARGET="$(detect_target)"
mkdir -p "$INSTALL_DIR"

if [ "$FROM_SOURCE" -eq 1 ]; then
    install_from_source
else
    ARCHIVE="telltail-${VERSION}-${TARGET}.tar.gz"
    URL="https://github.com/${REPO}/releases/download/${VERSION}/${ARCHIVE}"
    TMP_DIR="$(mktemp -d)"
    trap 'rm -rf "$TMP_DIR"' EXIT

    echo "Downloading telltail ${VERSION} for ${TARGET}..."
    if command -v curl >/dev/null 2>&1 && curl -fsSL "$URL" -o "${TMP_DIR}/${ARCHIVE}" 2>/dev/null; then
        tar -xzf "${TMP_DIR}/${ARCHIVE}" -C "$TMP_DIR"
        BIN_PATH="$(find "$TMP_DIR" -maxdepth 2 -type f -name telltail | head -n 1)"
        if [ -z "$BIN_PATH" ]; then
            echo "error: archive did not contain a 'telltail' binary" >&2
            exit 1
        fi
        install -m 0755 "$BIN_PATH" "${INSTALL_DIR}/telltail"
    else
        echo "Prebuilt archive not available at ${URL}; falling back to cargo install..."
        install_from_source
    fi
fi

echo "Installed: ${INSTALL_DIR}/telltail"
if ! printf '%s' ":$PATH:" | grep -q ":${INSTALL_DIR}:"; then
    echo "Add ${INSTALL_DIR} to your PATH:"
    echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
fi
"${INSTALL_DIR}/telltail" --version
