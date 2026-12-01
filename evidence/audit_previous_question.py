from collections import Counter, defaultdict
import csv
from pathlib import Path
import json
import pyarrow.parquet as parquet

root = Path(__file__).resolve().parents[1]
raw = {}
turns = defaultdict(set)
for split in ("train", "test"):
    columns = ("url", "question_order", "interview_question")
    path = root / "data/raw" / f"qevasion-{split}.parquet"
    for offset, row in enumerate(parquet.read_table(path, columns=list(columns)).to_pylist()):
        ident = f"qevasion-{split}-{offset:04d}"
        text = " ".join((row["interview_question"] or "").split())
        key = (row["url"], row["question_order"])
        raw[ident] = (key, text)
        if text and all(v is not None for v in key):
            turns[key].add(text)

summary = {}
with (root / "data/processed/qevasion_grouped.csv").open(encoding="utf-8-sig", newline="") as stream:
    for row in csv.DictReader(stream):
        split = row["split"]
        if split not in ("validation", "test") or int(row["answer_length"]) >= 100:
            continue
        sub = summary.setdefault(split, Counter(short_answers=0, previous_unique_distinct=0))
        sub["short_answers"] += 1
        (url, order), text = raw[row["id"]]
        if order is None:
            continue
        previous = turns[url, order - 1]
        if len(previous) == 1 and text not in previous:
            sub["previous_unique_distinct"] += 1
            if row.get("fine_label") == "Clarification":
                sub["clarification_with_previous"] += 1
print(json.dumps(summary, indent=2))
