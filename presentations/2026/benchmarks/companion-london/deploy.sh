#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
SPACE="${SPACE:-evalstate/benchmark-evaluate-train}"
hf repos create "$SPACE" --repo-type space --space-sdk static --public --exist-ok
hf upload "$SPACE" . . --repo-type space --exclude "qr/*" --exclude "deploy.sh" --commit-message "${COMMIT_MESSAGE:-Publish Benchmark x Evaluate x Train companion page}" --delete '*'
