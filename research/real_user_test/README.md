# Real user test set (v1)

## What this is

This is a fixed test set of real swipes from our live swipe study.
Friends used our test website and swiped words on a phone-style keyboard.
We saved their swipes here, cleaned them, and froze them on Dec 28, 2026 (IST).

**This test set is never used for training.** It is only for testing models.

- Testers: **14**
- Test words (swipes): **454**
- Frozen from the log up to: 2026-12-27 22:41:13 IST (log line 690)

## Files

| File | What it has |
|---|---|
| real_user_test_v1.jsonl | One swipe per line, with the raw finger path (swipe_path) |
| real_user_test_v1.csv | The same swipes without the raw path, easy to open in a sheet |
| testers_v1.csv | One row per tester, with counts and simple quality checks |
| build_real_user_test.py | Rebuilds these files exactly from the live log |
| SHA256SUMS.txt | Checksums, to prove the files did not change |

Columns in the swipe files:

- tester: the tester's code name (for example Tester-6087)
- session_id: the session the swipe came from
- word: the word the tester was asked to swipe
- test_position, block, wordlist_version: where the word was in the test (empty for the first testers, who used the old word list)
- keyboard_width, keyboard_height: keyboard size in pixels on the tester's screen
- n_points: how many finger points the swipe has
- duration_ms: how long the swipe took, in milliseconds
- letters32: the swipe turned into 32 letters. Method: 32 equidistant points, nearest key centre (CHI 2025). Same code as the live site.
- swipe_path (jsonl only): the raw finger points, each with x, y and t (time)

No user IDs, no browser details, nothing personal is saved here.

## Rules used to clean the data

1. Use only swipe logs (not model prediction calls or session-end events).
2. Remove practice (warm-up) words. These are the hidden words hello, world and start (and swipe on the old version).
3. Remove two sessions that were our own test runs: sess_1798259331070 (Tester-3214) and sess_1798259419593 (Tester-5698).
4. Remove probe testers: PersistProbe, CollectProbe, SessionEndProbe, Tester-0000.
5. Remove two broken testers: Tester-8431 and Tester-3677. Their swipes had only 4-6 points, so they were basically taps.
6. Remove any swipe with fewer than 10 points, or with an empty path.
7. If the same word was saved twice in the same session and position, keep only the last copy.
8. Keep only testers with 10 or more test words after cleaning.
9. If a tester has more than one session, keep all their sessions.

## What was removed

The log had 690 lines up to the cutoff.

| Reason | Lines removed |
|---|---|
| not a swipe (predict calls) | 65 |
| not a swipe (session_end event) | 1 |
| practice (warm-up) words | 85 |
| excluded sessions (Tester-3214, Tester-5698) | 30 |
| probe testers | 0 |
| broken testers (Tester-8431, Tester-3677) | 52 |
| fewer than 10 points or empty path | 0 |
| duplicates (same session, word, position; older copy) | 0 |
| testers with fewer than 10 test words | 3 |
| **Kept** | **454** |

Testers left out because they had fewer than 10 test words: Tester-4502 (2), Tester-6943 (1).

## Testers

| Tester | Words | Sessions | First swipe (IST) | Last swipe (IST) | Median points | First+last letter match % | Letters in order % |
|---|---|---|---|---|---|---|---|
| Tester-6087 | 104 | 1 | 2026-12-27 16:04:56 IST | 2026-12-27 16:09:10 IST | 103 | 93.3 | 78.8 |
| Tester-1176 | 50 | 1 | 2026-12-27 20:56:56 IST | 2026-12-27 20:58:37 IST | 73 | 46.0 | 70.0 |
| Tester-7606 | 50 | 1 | 2026-12-27 13:10:36 IST | 2026-12-27 13:12:47 IST | 68 | 96.0 | 94.0 |
| Tester-5541 | 33 | 1 | 2026-12-27 12:19:11 IST | 2026-12-27 12:20:40 IST | 118 | 87.9 | 69.7 |
| Tester-5516 | 30 | 2 | 2026-12-25 23:48:58 IST | 2026-12-26 00:04:11 IST | 137.5 | 90.0 | 90.0 |
| Tester-6008 | 27 | 1 | 2026-12-27 22:38:08 IST | 2026-12-27 22:41:13 IST | 113 | 77.8 | 81.5 |
| Tester-9403 | 27 | 1 | 2026-12-27 21:20:50 IST | 2026-12-27 21:21:51 IST | 78 | 55.6 | 48.1 |
| Tester-1471 | 22 | 1 | 2026-12-27 16:19:41 IST | 2026-12-27 16:20:33 IST | 53 | 59.1 | 63.6 |
| Tester-9575 | 21 | 1 | 2026-12-27 13:02:22 IST | 2026-12-27 13:03:15 IST | 97 | 76.2 | 66.7 |
| Tester-5457 | 20 | 1 | 2026-12-27 18:37:14 IST | 2026-12-27 18:37:56 IST | 55.5 | 95.0 | 85.0 |
| Tester-9534 | 20 | 1 | 2026-12-27 19:31:54 IST | 2026-12-27 19:34:10 IST | 149 | 90.0 | 95.0 |
| Tester-9938 | 20 | 1 | 2026-12-27 17:08:33 IST | 2026-12-27 17:09:32 IST | 63.5 | 90.0 | 70.0 |
| Tester-1379 | 15 | 1 | 2026-12-26 09:54:41 IST | 2026-12-26 09:57:10 IST | 253 | 80.0 | 86.7 |
| Tester-4093 | 15 | 1 | 2026-12-26 09:09:11 IST | 2026-12-26 09:09:49 IST | 71 | 73.3 | 86.7 |
| **Total** | **454** | | | | | | |

What the two checks mean (both use letters32 compared with the word):

- First+last letter match %: share of swipes where the first letter of letters32 is the first letter of the word AND the last letter of letters32 is the last letter of the word.
- Letters in order %: share of swipes where all letters of the word appear in letters32, in the right order (other letters can be in between).
- First swipe / last swipe: the time of the tester's first and last test swipe, taken from the finger points (IST).

## Notes

- Tester-4093's swipes were saved on the server about 57 minutes after they were made (sent again later). The times above use the swipe time, so this does not matter.
- Some tester names share the same browser user ID: Tester-5516, Tester-5541, Tester-6087 and Tester-9575 share one, and Tester-4093, Tester-7606 and Tester-5457 share another. They may be the same person or the same phone. We kept them as separate testers, as named. The user ID itself is not saved here.
- The probe testers had no test swipes left after the earlier rules, so they show as 0 removed.
- Tester-5516 did the test twice (2 sessions, 15 words each). Both sessions are kept.

## How to rebuild

Run: python3 build_real_user_test.py --log /workspace/keypad_live/logs/telemetry.jsonl

The script only reads log lines with server_time <= 1798391473.683608, so new swipes added later do not change v1.
Then check the files with: sha256sum -c SHA256SUMS.txt
