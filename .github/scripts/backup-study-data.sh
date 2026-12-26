#!/usr/bin/env bash
# Download the study export zip and merge session JSON into data/sessions/.
# Never deletes existing session files. Exits 0 without touching data/ when
# the server is down or the response is not a usable zip.
set -euo pipefail

EXPORT_URL="${EXPORT_URL:-}"
if [[ -z "$EXPORT_URL" ]]; then
  echo "EXPORT_URL is not set; leaving data/ unchanged."
  exit 0
fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMPDIR_BACKUP="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_BACKUP"' EXIT

ZIP_PATH="$TMPDIR_BACKUP/export.zip"
UNPACK_DIR="$TMPDIR_BACKUP/unpacked"
mkdir -p "$UNPACK_DIR"

if ! curl -fsSL \
  --max-time 60 \
  -H "ngrok-skip-browser-warning: true" \
  -o "$ZIP_PATH" \
  "$EXPORT_URL"; then
  echo "Server unreachable or download failed; leaving data/ unchanged."
  exit 0
fi

if [[ ! -s "$ZIP_PATH" ]]; then
  echo "Empty export response; leaving data/ unchanged."
  exit 0
fi

if ! unzip -t "$ZIP_PATH" >/dev/null 2>&1; then
  echo "Export was not a zip; leaving data/ unchanged."
  exit 0
fi

unzip -o "$ZIP_PATH" -d "$UNPACK_DIR" >/dev/null

shopt -s nullglob
copied=0
for src in "$UNPACK_DIR"/*; do
  [[ -f "$src" ]] || continue
  base="$(basename "$src")"
  # Keep only plain session JSON files; ignore nested or unexpected names.
  if [[ "$base" != *.json || "$base" == .* || "$base" == *"/"* ]]; then
    continue
  fi
  mkdir -p "$ROOT/data/sessions"
  cp -f "$src" "$ROOT/data/sessions/$base"
  copied=$((copied + 1))
done

if [[ "$copied" -eq 0 ]]; then
  echo "Zip contained no session JSON files; leaving data/ unchanged."
  exit 0
fi

count="$(find "$ROOT/data/sessions" -maxdepth 1 -type f -name '*.json' | wc -l | tr -d ' ')"
now="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

mkdir -p "$ROOT/data"
cat > "$ROOT/data/README.md" <<EOF
# Study data backup

- Session files: ${count}
- Last backup: ${now}

JSON files in \`sessions/\` are copied from the study server export.
Same-named files are overwritten. Files that disappear from the server are kept.
EOF

echo "Backed up ${copied} session file(s); ${count} kept in data/sessions/."
