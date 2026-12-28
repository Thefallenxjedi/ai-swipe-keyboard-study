#!/usr/bin/env python3
"""Rebuild the frozen real user test set (real_user_test_v1) from the live study log.

The log is append-only and is only READ here, never changed.
Only log lines with server_time <= CUTOFF_SERVER_TIME are used, so the result
stays the same even when new swipes are added to the log later.

Usage:
  python3 build_real_user_test.py                       # uses the default log path, writes next to this script
  python3 build_real_user_test.py --log PATH --out DIR  # other paths
"""
import argparse, csv, hashlib, json, os, statistics, sys
from datetime import datetime, timezone, timedelta

import numpy as np

# ---------------- frozen settings ----------------
CUTOFF_SERVER_TIME = 1798391473.683608   # server_time of the last log line included (line 690)
CUTOFF_LINES = 690                      # number of log lines up to and including that line
DEFAULT_LOG = "/workspace/keypad_live/logs/telemetry.jsonl"
FROZEN_DATE = "Dec 28, 2026 (IST)"
IST = timezone(timedelta(hours=5, minutes=30))

EXCLUDED_SESSIONS = {"sess_1798259331070", "sess_1798259419593"}          # Tester-3214, Tester-5698 (agent test runs)
PROBE_TESTERS = {"PersistProbe", "CollectProbe", "SessionEndProbe", "Tester-0000"}
BROKEN_TESTERS = {"Tester-8431", "Tester-3677"}                          # only 4-6 points per swipe, basically taps
MIN_POINTS = 10
MIN_WORDS_PER_TESTER = 10
LETTERS32_METHOD = "32 equidistant points, nearest key centre (CHI 2025)"

# ---------------- 32-letter conversion, copied from /workspace/hf_space/app.py (letters32_for) ----------------
# The model learned from real phone swipes (How We Swipe data). In that data the three letter rows sit
# at y = 0.147, 0.431, 0.70. A point v (0..1) over the frontend's three letter rows maps to Y_OFF + Y_SCALE*v.
Y_OFF, Y_SCALE = 0.01, 0.83

QWERTY_ROWS = [("qwertyuiop", 0.0, 0), ("asdfghjkl", 0.5, 1), ("zxcvbnm", 1.5, 2)]
KEY_CHARS, KEY_CENTERS = [], []
for row, off, r in QWERTY_ROWS:
    for c, ch in enumerate(row):
        KEY_CHARS.append(ch)
        KEY_CENTERS.append(((c + off + 0.5) / 10.0, (r + 0.5) / 4.0))
KC32 = np.array(KEY_CENTERS, dtype=np.float32)

def resample_equidistant(p, n_points=32):
    if len(p) == 1:
        return np.repeat(p, n_points, axis=0)
    d = np.diff(p, axis=0)
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(d[:, 0], d[:, 1]))])
    if cum[-1] < 1e-6:
        return np.repeat(p[:1], n_points, axis=0)
    t = np.linspace(0.0, cum[-1], n_points)
    return np.stack([np.interp(t, cum, p[:, 0]), np.interp(t, cum, p[:, 1])], axis=1)

def points_to_key_sequence(p):
    d = np.linalg.norm(p[:, None, :] - KC32[None, :, :], axis=2)
    return "".join(KEY_CHARS[i] for i in np.argmin(d, axis=1))

def letters32_for(d):
    # Same conversion as /predict (run_model): keyboard size -> training coords -> 32 equidistant points -> nearest key.
    # Returns a 32-letter string, or None when it cannot be computed (no path, missing keyboard size, bad numbers).
    try:
        path = d.get("swipePath")
        if not isinstance(path, list) or not path:
            return None
        pts_raw = []
        for pt in path:
            if isinstance(pt, dict):
                x, y = float(pt["x"]), float(pt["y"])
            else:
                x, y = float(pt.x), float(pt.y)
            pts_raw.append((x, y))
        kb = d.get("keyboard")
        if isinstance(kb, dict) and kb.get("width") and kb.get("height"):
            width, height = float(kb["width"]), float(kb["height"])
        else:
            kw, kh = d.get("keyboardWidth"), d.get("keyboardHeight")
            if not kw or not kh:
                return None
            lr = float(d.get("letterRows") or 3)
            tr = float(d.get("totalRows") or 4)
            width, height = float(kw), float(kh) * lr / tr
        if not (width > 0 and height > 0):
            return None
        pts = np.array([[x / width, Y_OFF + Y_SCALE * (y / height)] for x, y in pts_raw], dtype=np.float32)
        if not np.isfinite(pts).all():
            return None
        keys = points_to_key_sequence(resample_equidistant(pts, 32))
        return keys if len(keys) == 32 else None
    except Exception:
        return None
# ---------------- end of copied code ----------------


def ist(ts):
    return datetime.fromtimestamp(ts, IST).strftime("%Y-%m-%d %H:%M:%S IST")


def is_subsequence(word, letters):
    it = iter(letters)
    return all(ch in it for ch in word)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(log_path, out_dir):
    # 1. read the log (read only) and keep lines up to the cutoff
    lines = []
    with open(log_path, "r", encoding="utf-8") as f:
        for raw in f:
            if not raw.strip():
                continue
            x = json.loads(raw)
            if x.get("server_time", 0) <= CUTOFF_SERVER_TIME:
                lines.append(x)
    if len(lines) != CUTOFF_LINES:
        print(f"WARNING: expected {CUTOFF_LINES} log lines up to the cutoff, found {len(lines)}", file=sys.stderr)

    drops = {
        "not a swipe (predict calls)": 0,
        "not a swipe (session_end event)": 0,
        "practice (warm-up) words": 0,
        "excluded sessions (Tester-3214, Tester-5698)": 0,
        "probe testers": 0,
        "broken testers (Tester-8431, Tester-3677)": 0,
        "fewer than 10 points or empty path": 0,
        "duplicates (same session, word, position; older copy)": 0,
        "testers with fewer than 10 test words": 0,
    }
    small_by_tester = {}
    candidates = []   # (line_index, server_time, data)
    for i, x in enumerate(lines):
        if x.get("type") != "log":
            drops["not a swipe (predict calls)"] += 1
            continue
        d = x["data"]
        if "swipePath" not in d or d.get("event") == "session_end":
            drops["not a swipe (session_end event)"] += 1
            continue
        if d.get("isPractice"):
            drops["practice (warm-up) words"] += 1
            continue
        if d.get("sessionId") in EXCLUDED_SESSIONS:
            drops["excluded sessions (Tester-3214, Tester-5698)"] += 1
            continue
        if d.get("testerName") in PROBE_TESTERS:
            drops["probe testers"] += 1
            continue
        if d.get("testerName") in BROKEN_TESTERS:
            drops["broken testers (Tester-8431, Tester-3677)"] += 1
            n = len(d.get("swipePath") or [])
            small_by_tester.setdefault(d["testerName"], []).append(n)
            continue
        if len(d.get("swipePath") or []) < MIN_POINTS:
            drops["fewer than 10 points or empty path"] += 1
            small_by_tester.setdefault(d["testerName"], []).append(len(d.get("swipePath") or []))
            continue
        candidates.append((i, x["server_time"], d))

    # 2. dedupe by (sessionId, targetWord, testPosition), keep the last
    last = {}
    for item in candidates:
        d = item[2]
        key = (d.get("sessionId"), d.get("targetWord"), d.get("testPosition"))
        if key in last:
            drops["duplicates (same session, word, position; older copy)"] += 1
        last[key] = item
    kept = sorted(last.values(), key=lambda t: t[0])

    # 3. keep testers with >= 10 test words
    per_tester = {}
    for item in kept:
        per_tester.setdefault(item[2]["testerName"], []).append(item)
    good = {t for t, v in per_tester.items() if len(v) >= MIN_WORDS_PER_TESTER}
    small_testers = {t: len(v) for t, v in per_tester.items() if t not in good}
    final = [item for item in kept if item[2]["testerName"] in good]
    drops["testers with fewer than 10 test words"] = sum(small_testers.values())

    # 4. rows
    rows = []
    stored_mismatch = 0
    for i, st, d in final:
        path = d["swipePath"]
        l32 = letters32_for(d)
        if l32 is None:
            raise SystemExit(f"letters32 could not be computed for {d['testerName']} {d['targetWord']}")
        if d.get("letters32") and d["letters32"] != l32:
            stored_mismatch += 1
        ts = [p.get("t") for p in path]
        if d.get("timeMs") is not None:
            dur = d["timeMs"]
        elif ts[0] is not None and ts[-1] is not None:
            dur = ts[-1] - ts[0]
        else:
            dur = None
        rows.append({
            "tester": d["testerName"],
            "session_id": d["sessionId"],
            "word": d["targetWord"],
            "test_position": d.get("testPosition"),
            "block": d.get("block"),
            "wordlist_version": d.get("wordlist_version"),
            "keyboard_width": d.get("keyboardWidth"),
            "keyboard_height": d.get("keyboardHeight"),
            "n_points": len(path),
            "duration_ms": dur,
            "letters32": l32,
            "swipe_path": path,
            "_server_time": st,
        })

    os.makedirs(out_dir, exist_ok=True)
    p_jsonl = os.path.join(out_dir, "real_user_test_v1.jsonl")
    p_csv = os.path.join(out_dir, "real_user_test_v1.csv")
    p_testers = os.path.join(out_dir, "testers_v1.csv")

    cols = ["tester", "session_id", "word", "test_position", "block", "wordlist_version",
            "keyboard_width", "keyboard_height", "n_points", "duration_ms", "letters32"]
    with open(p_jsonl, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in cols + ["swipe_path"]}, ensure_ascii=False, separators=(",", ":")) + "\n")
    with open(p_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow(["" if r[k] is None else r[k] for k in cols])

    # 5. per-tester table, ordered by words (most first), then tester name
    by_t = {}
    for r in rows:
        by_t.setdefault(r["tester"], []).append(r)
    order = sorted(by_t, key=lambda t: (-len(by_t[t]), t))
    tcols = ["tester", "words", "sessions", "first_time_ist", "last_time_ist", "median_points",
             "first_and_last_letter_match_pct", "letters_in_order_pct"]
    trows = []
    for t in order:
        rs = by_t[t]
        both = sum(1 for r in rs if r["letters32"][0] == r["word"][0] and r["letters32"][-1] == r["word"][-1])
        inorder = sum(1 for r in rs if is_subsequence(r["word"], r["letters32"]))
        med = statistics.median(r["n_points"] for r in rs)
        med = int(med) if float(med).is_integer() else med
        trows.append({
            "tester": t,
            "words": len(rs),
            "sessions": len({r["session_id"] for r in rs}),
            # time of the swipe itself (first/last finger point), not when the server saved it
            "first_time_ist": ist(min(r["swipe_path"][0]["t"] for r in rs) / 1000.0),
            "last_time_ist": ist(max(r["swipe_path"][-1]["t"] for r in rs) / 1000.0),
            "median_points": med,
            "first_and_last_letter_match_pct": round(100.0 * both / len(rs), 1),
            "letters_in_order_pct": round(100.0 * inorder / len(rs), 1),
        })
    with open(p_testers, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=tcols, lineterminator="\n")
        w.writeheader()
        w.writerows(trows)

    summary = {
        "log_lines_used": len(lines),
        "cutoff_server_time": CUTOFF_SERVER_TIME,
        "cutoff_ist": ist(CUTOFF_SERVER_TIME),
        "testers": len(by_t),
        "words": len(rows),
        "drops": drops,
        "small_testers": small_testers,
        "broken_point_counts": {k: {"n": len(v), "min": min(v), "median": statistics.median(v), "max": max(v)} for k, v in small_by_tester.items()},
        "stored_letters32_mismatch": stored_mismatch,
        "missing_position": sum(1 for r in rows if r["test_position"] is None),
        "tester_rows": trows,
    }
    return summary


def write_readme(out_dir, s):
    d = s["drops"]
    tr = s["tester_rows"]
    lines = []
    A = lines.append
    A("# Real user test set (v1)")
    A("")
    A("## What this is")
    A("")
    A("This is a fixed test set of real swipes from our live swipe study.")
    A("Friends used our test website and swiped words on a phone-style keyboard.")
    A("We saved their swipes here, cleaned them, and froze them on " + FROZEN_DATE + ".")
    A("")
    A("**This test set is never used for training.** It is only for testing models.")
    A("")
    A(f"- Testers: **{s['testers']}**")
    A(f"- Test words (swipes): **{s['words']}**")
    A(f"- Frozen from the log up to: {s['cutoff_ist']} (log line {s['log_lines_used']})")
    A("")
    A("## Files")
    A("")
    A("| File | What it has |")
    A("|---|---|")
    A("| real_user_test_v1.jsonl | One swipe per line, with the raw finger path (swipe_path) |")
    A("| real_user_test_v1.csv | The same swipes without the raw path, easy to open in a sheet |")
    A("| testers_v1.csv | One row per tester, with counts and simple quality checks |")
    A("| build_real_user_test.py | Rebuilds these files exactly from the live log |")
    A("| SHA256SUMS.txt | Checksums, to prove the files did not change |")
    A("")
    A("Columns in the swipe files:")
    A("")
    A("- tester: the tester's code name (for example Tester-6087)")
    A("- session_id: the session the swipe came from")
    A("- word: the word the tester was asked to swipe")
    A("- test_position, block, wordlist_version: where the word was in the test (empty for the first testers, who used the old word list)")
    A("- keyboard_width, keyboard_height: keyboard size in pixels on the tester's screen")
    A("- n_points: how many finger points the swipe has")
    A("- duration_ms: how long the swipe took, in milliseconds")
    A("- letters32: the swipe turned into 32 letters. Method: " + LETTERS32_METHOD + ". Same code as the live site.")
    A("- swipe_path (jsonl only): the raw finger points, each with x, y and t (time)")
    A("")
    A("No user IDs, no browser details, nothing personal is saved here.")
    A("")
    A("## Rules used to clean the data")
    A("")
    A("1. Use only swipe logs (not model prediction calls or session-end events).")
    A("2. Remove practice (warm-up) words. These are the hidden words hello, world and start (and swipe on the old version).")
    A("3. Remove two sessions that were our own test runs: sess_1798259331070 (Tester-3214) and sess_1798259419593 (Tester-5698).")
    A("4. Remove probe testers: PersistProbe, CollectProbe, SessionEndProbe, Tester-0000.")
    A("5. Remove two broken testers: Tester-8431 and Tester-3677. Their swipes had only 4-6 points, so they were basically taps.")
    A("6. Remove any swipe with fewer than 10 points, or with an empty path.")
    A("7. If the same word was saved twice in the same session and position, keep only the last copy.")
    A("8. Keep only testers with 10 or more test words after cleaning.")
    A("9. If a tester has more than one session, keep all their sessions.")
    A("")
    A("## What was removed")
    A("")
    A(f"The log had {s['log_lines_used']} lines up to the cutoff.")
    A("")
    A("| Reason | Lines removed |")
    A("|---|---|")
    for k, v in d.items():
        A(f"| {k} | {v} |")
    A(f"| **Kept** | **{s['words']}** |")
    A("")
    if s["small_testers"]:
        A("Testers left out because they had fewer than 10 test words: " +
          ", ".join(f"{t} ({n})" for t, n in sorted(s["small_testers"].items())) + ".")
        A("")
    A("## Testers")
    A("")
    A("| Tester | Words | Sessions | First swipe (IST) | Last swipe (IST) | Median points | First+last letter match % | Letters in order % |")
    A("|---|---|---|---|---|---|---|---|")
    for r in tr:
        A(f"| {r['tester']} | {r['words']} | {r['sessions']} | {r['first_time_ist']} | {r['last_time_ist']} | {r['median_points']} | {r['first_and_last_letter_match_pct']} | {r['letters_in_order_pct']} |")
    A(f"| **Total** | **{s['words']}** | | | | | | |")
    A("")
    A("What the two checks mean (both use letters32 compared with the word):")
    A("")
    A("- First+last letter match %: share of swipes where the first letter of letters32 is the first letter of the word AND the last letter of letters32 is the last letter of the word.")
    A("- Letters in order %: share of swipes where all letters of the word appear in letters32, in the right order (other letters can be in between).")
    A("- First swipe / last swipe: the time of the tester's first and last test swipe, taken from the finger points (IST).")
    A("")
    A("## Notes")
    A("")
    A("- Tester-4093's swipes were saved on the server about 57 minutes after they were made (sent again later). The times above use the swipe time, so this does not matter.")
    A("- Some tester names share the same browser user ID: Tester-5516, Tester-5541, Tester-6087 and Tester-9575 share one, and Tester-4093, Tester-7606 and Tester-5457 share another. They may be the same person or the same phone. We kept them as separate testers, as named. The user ID itself is not saved here.")
    A("- The probe testers had no test swipes left after the earlier rules, so they show as 0 removed.")
    A("- Tester-5516 did the test twice (2 sessions, 15 words each). Both sessions are kept.")
    A("")
    A("## How to rebuild")
    A("")
    A("Run: python3 build_real_user_test.py --log /workspace/keypad_live/logs/telemetry.jsonl")
    A("")
    A(f"The script only reads log lines with server_time <= {CUTOFF_SERVER_TIME}, so new swipes added later do not change v1.")
    A("Then check the files with: sha256sum -c SHA256SUMS.txt")
    A("")
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def write_sums(out_dir):
    names = ["real_user_test_v1.jsonl", "real_user_test_v1.csv", "testers_v1.csv", "README.md", "build_real_user_test.py"]
    with open(os.path.join(out_dir, "SHA256SUMS.txt"), "w", encoding="utf-8") as f:
        for n in names:
            f.write(f"{sha256(os.path.join(out_dir, n))}  {n}\n")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=DEFAULT_LOG)
    ap.add_argument("--out", default=here)
    a = ap.parse_args()
    s = build(a.log, a.out)
    write_readme(a.out, s)
    # the script itself is part of the checksums; copy is not needed when run in place
    me = os.path.abspath(__file__)
    dest = os.path.join(os.path.abspath(a.out), "build_real_user_test.py")
    if me != dest:
        import shutil
        shutil.copyfile(me, dest)
    write_sums(a.out)
    print(json.dumps({k: v for k, v in s.items()}, indent=1, default=str))


if __name__ == "__main__":
    main()
