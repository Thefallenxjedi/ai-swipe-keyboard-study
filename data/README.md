# Study data backup

- Session files: 10
- Last backup: 2026-12-27T12:00:17Z

Kept files in `sessions/` are one JSON file per real tester, named `Tester-NNNN.json`.
The original export content is unchanged, including swipe paths.

Cleanup rules:
- Keep only tester names matching `^Tester-\d{4}$`, excluding `Tester-0000`.
- Drop session IDs listed in `excluded_sessions.txt`.
- Drop any session with fewer than 5 test words (`isPractice` is false).
- If a tester has more than one remaining session, keep the one with the most test words; on a tie keep the highest sessionId number.
- Remove old long export filenames and any file that fails these rules.
- If a kept tester later disappears from the server export, keep the existing `Tester-NNNN.json` file.
- If the server is unreachable or the export is invalid, leave `data/` unchanged.
