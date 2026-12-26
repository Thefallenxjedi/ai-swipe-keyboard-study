#!/usr/bin/env bash
# Download the study export zip and rewrite data/sessions/ to the cleaned set.
# If the server is down or the export is invalid, leave data/ unchanged.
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

python3 - "$ROOT" "$UNPACK_DIR" <<'PY'
import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone

root, unpack_dir = sys.argv[1], sys.argv[2]
sessions_dir = os.path.join(root, "data", "sessions")
denylist_path = os.path.join(root, "data", "excluded_sessions.txt")
readme_path = os.path.join(root, "data", "README.md")
tester_re = re.compile(r"^Tester-\d{4}$")
clean_name_re = re.compile(r"^Tester-\d{4}\.json$")

def load_denylist(path):
    denied = set()
    if not os.path.isfile(path):
        return denied
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#"):
                denied.add(line)
    return denied

def session_number(session_id):
    match = re.search(r"(\d+)$", str(session_id or ""))
    return int(match.group(1)) if match else -1

def test_word_count(results):
    return sum(1 for row in results or [] if not row.get("isPractice"))

def read_session(path):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        return None
    profile = data.get("profile") or {}
    results = data.get("results") or []
    tester = str(profile.get("testerName") or "")
    session_id = str(profile.get("sessionId") or "")
    return {
        "path": path,
        "data": data,
        "tester": tester,
        "session_id": session_id,
        "test_words": test_word_count(results),
        "session_number": session_number(session_id),
    }

def is_real_tester(tester):
    return bool(tester_re.fullmatch(tester)) and tester != "Tester-0000"

def passes_rules(session, denied):
    if session is None:
        return False
    if not is_real_tester(session["tester"]):
        return False
    if session["session_id"] in denied:
        return False
    if session["test_words"] < 5:
        return False
    return True

def better(candidate, current):
    if current is None:
        return True
    if candidate["test_words"] != current["test_words"]:
        return candidate["test_words"] > current["test_words"]
    return candidate["session_number"] > current["session_number"]

denied = load_denylist(denylist_path)

export_sessions = []
export_testers = set()
json_files = 0
for name in sorted(os.listdir(unpack_dir)):
    path = os.path.join(unpack_dir, name)
    if not os.path.isfile(path) or not name.endswith(".json") or name.startswith("."):
        continue
    json_files += 1
    try:
        session = read_session(path)
    except (OSError, json.JSONDecodeError):
        continue
    if session is None:
        continue
    if session["tester"]:
        export_testers.add(session["tester"])
    export_sessions.append(session)

if json_files == 0:
    print("Zip contained no session JSON files; leaving data/ unchanged.")
    sys.exit(0)

best = {}
for session in export_sessions:
    if not passes_rules(session, denied):
        continue
    current = best.get(session["tester"])
    if better(session, current):
        best[session["tester"]] = session

os.makedirs(sessions_dir, exist_ok=True)

# Keep a previously saved tester file only when that tester is gone from the server
# and the saved file still satisfies the cleanup rules.
kept_missing = {}
if os.path.isdir(sessions_dir):
    for name in os.listdir(sessions_dir):
        path = os.path.join(sessions_dir, name)
        if not os.path.isfile(path) or not clean_name_re.fullmatch(name):
            continue
        tester = name[:-5]
        if tester in best or tester in export_testers:
            continue
        try:
            session = read_session(path)
        except (OSError, json.JSONDecodeError):
            continue
        if session and session["tester"] == tester and passes_rules(session, denied):
            kept_missing[tester] = path

final_testers = set(best) | set(kept_missing)

# Write cleaned export winners first, then drop anything that is not in the final set.
for tester, session in best.items():
    dest = os.path.join(sessions_dir, f"{tester}.json")
    shutil.copyfile(session["path"], dest)

for name in list(os.listdir(sessions_dir)):
    path = os.path.join(sessions_dir, name)
    if not os.path.isfile(path):
        continue
    if not clean_name_re.fullmatch(name) or name[:-5] not in final_testers:
        os.remove(path)

count = len([n for n in os.listdir(sessions_dir) if clean_name_re.fullmatch(n)])
now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
os.makedirs(os.path.join(root, "data"), exist_ok=True)
with open(readme_path, "w", encoding="utf-8") as fh:
    fh.write(
        "# Study data backup\n\n"
        f"- Session files: {count}\n"
        f"- Last backup: {now}\n\n"
        "Kept files in `sessions/` are one JSON file per real tester, named `Tester-NNNN.json`.\n"
        "The original export content is unchanged, including swipe paths.\n\n"
        "Cleanup rules:\n"
        "- Keep only tester names matching `^Tester-\\d{4}$`, excluding `Tester-0000`.\n"
        "- Drop session IDs listed in `excluded_sessions.txt`.\n"
        "- Drop any session with fewer than 5 test words (`isPractice` is false).\n"
        "- If a tester has more than one remaining session, keep the one with the most test words; on a tie keep the highest sessionId number.\n"
        "- Remove old long export filenames and any file that fails these rules.\n"
        "- If a kept tester later disappears from the server export, keep the existing `Tester-NNNN.json` file.\n"
        "- If the server is unreachable or the export is invalid, leave `data/` unchanged.\n"
    )

print(f"Kept {count} cleaned tester session file(s) in data/sessions/.")
PY
