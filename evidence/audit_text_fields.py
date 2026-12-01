"""Audit raw text fields and the disposition of extreme QEvasion lengths."""

import argparse
import csv
from pathlib import Path

from pyarrow import parquet

from prepare_data import ROOT, length, read_config, sha256_file, write_json


def partition_ids(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return {row["id"]: row["split"] for row in csv.DictReader(stream)}


def audit_partition(path, split, expected_sha, assigned):
    actual_sha = sha256_file(path)
    if actual_sha != expected_sha:
        raise ValueError(f"Unexpected snapshot hash for {path.name}")
    table = parquet.read_table(path)
    rows = table.to_pylist()
    fields = {}
    for field in table.schema:
        values = [row[field.name] for row in rows]
        fields[field.name] = {
            "type": str(field.type),
            "null": sum(value is None for value in values),
            "empty_string": sum(value == "" for value in values),
            "whitespace_only_nonempty": sum(isinstance(value, str) and bool(value) and not value.strip() for value in values),
        }
    text_lengths = {}
    for name in ("question", "interview_answer"):
        counts = [length(row[name] or "") for row in rows]
        extremes = []
        for offset, count in enumerate(counts):
            if count == 0 or count > 2000:
                sample_id = f"qevasion-{split}-{offset:04d}"
                extremes.append({
                    "sample_id": sample_id,
                    "words": count,
                    "partitions": {protocol: mapping.get(sample_id) for protocol, mapping in assigned.items()},
                })
        text_lengths[name] = {"min_words": min(counts), "max_words": max(counts), "extremes": extremes}
    return {"rows": len(rows), "file_sha256": actual_sha, "fields": fields, "text_lengths": text_lengths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--out", type=Path, default=ROOT / "evidence" / "qevasion_text_field_audit.json")
    args = parser.parse_args()
    manifest = read_config()["qevasion"]
    assigned = {
        protocol: partition_ids(args.processed_dir / f"qevasion_{protocol}.csv")
        for protocol in ("official", "grouped")
    }
    payload = {"dataset": manifest["dataset"], "revision": manifest["revision"], "extreme_length_rule": "zero or more than 2000 normalized words"}
    for split in ("train", "test"):
        name = f"qevasion-{split}.parquet"
        payload[split] = audit_partition(args.raw_dir / name, split, manifest["files"][name]["sha256"], assigned)
    write_json(args.out, payload)


if __name__ == "__main__":
    main()
