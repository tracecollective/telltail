#!/usr/bin/env bash
set -euo pipefail

# Public repository hygiene guard: fail closed if any private files,
# encryption configs, personal home paths, internal IDs, or secrets appear.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

FAIL=0

fail() {
    echo "HYGIENE FAIL: $1" >&2
    FAIL=1
}

# 1. Forbidden file paths / extensions (glob classes avoid literal self-matches)
FORBIDDEN_FILES="$(find . \
    -path './.git' -prune -o \
    -path './target' -prune -o \
    \( \
        -name '*.a[g]e' \
        -o -name '.s[o]ps.yaml' \
        -o -name '*s[o]ps*' \
        -o -name '*.pdf' \
        -o -name '.private-guard.lock' \
        -o -name '.env' \
        -o -name '.env.*' \
        -o -path './private' \
        -o -path './private/*' \
    \) -print)"

if [[ -n "$FORBIDDEN_FILES" ]]; then
    fail "forbidden files present:"
    echo "$FORBIDDEN_FILES" >&2
fi

# 2. Forbidden content patterns across all non-git, non-target files.
# Patterns use bracket escapes so this guard script does not self-match.
PATTERNS=(
    "/home/r[a]w"
    "s[o]ps"
    "\\.a[g]e([^a-zA-Z0-9_]|$)"
    "th[r]_[a-z0-9]{6,}"
    "AGE-SECRET-KEY-[A-Z0-9]+"
    "BEGIN (RSA |EC |OPENSSH |PGP |AGE )?PRIVATE KEY"
)

for pat in "${PATTERNS[@]}"; do
    MATCHES="$(grep -rnEI \
        --exclude-dir=.git \
        --exclude-dir=target \
        --exclude='check-public-hygiene.sh' \
        "$pat" . || true)"
    if [[ -n "$MATCHES" ]]; then
        fail "forbidden pattern '$pat' matched:"
        echo "$MATCHES" >&2
    fi
done

if [[ "$FAIL" -ne 0 ]]; then
    echo "Public hygiene check FAILED." >&2
    exit 1
fi

echo "Public hygiene check PASSED."
