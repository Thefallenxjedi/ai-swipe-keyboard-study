"""Build the How We Swipe TEST letters32 file (17,954 swipes, phrase split seed 42).

Source: the cached parsed How We Swipe data /workspace/heavy_run/hws_raw.pkl (train, test),
which was made from swipelogs.zip with the same parser and split as the training notebook.
The 32-letter conversion is the same function the training data scripts use.
Ids are real_<idx> like split_test_ids.txt.
"""
import os, sys, pickle, gzip
sys.path.insert(0, "/workspace/heavy_run/repo_ready/research/training_data/scripts")
from swipe_helpers import points_to_key_sequence, write_jsonl_gz, read_jsonl_gz, real_id

D = "/workspace/heavy_run/repo_ready/research/training_data/data"
train, test = pickle.load(open("/workspace/heavy_run/hws_raw.pkl", "rb"))
assert len(train) == 71560 and len(test) == 17954

# check 1: ids match the stored split lists
tr_ids = open(f"{D}/split_train_ids.txt").read().split()
te_ids = open(f"{D}/split_test_ids.txt").read().split()
assert [real_id(g) for g in train] == tr_ids, "train ids differ"
assert [real_id(g) for g in test] == te_ids, "test ids differ"

# check 2: rebuilding letters32 of the TRAIN swipes gives exactly the stored real_train_letters32
stored = list(read_jsonl_gz(f"{D}/real_train_letters32.jsonl.gz"))
mine = [(real_id(g), g["word"], points_to_key_sequence(g["pts32"])) for g in train]
ok = all(s["id"] == m[0] and s["word"] == m[1] and s["letters32"] == m[2] for s, m in zip(stored, mine)) and len(stored) == len(mine)
print("train letters32 rebuilt == stored real_train_letters32:", ok)
assert ok

rows = [{"id": real_id(g), "source": "real_test", "word": g["word"],
         "letters32": points_to_key_sequence(g["pts32"]), "n_points": int(len(g["raw"]))}
        for g in test]
out = sys.argv[1] if len(sys.argv) > 1 else "/workspace/step3/hws_test/hws_test_letters32.jsonl.gz"
print("wrote", out, write_jsonl_gz(out, rows), "bytes,", len(rows), "rows")
print("bad length:", sum(len(r["letters32"]) != 32 for r in rows))
