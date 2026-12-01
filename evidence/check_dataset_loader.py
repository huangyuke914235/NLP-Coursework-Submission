"""Compare the pinned QEvasion Hub loader with the checksummed training inputs."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import datasets
from datasets import load_dataset
import pyarrow
from pyarrow import parquet

ROOT = Path(__file__).resolve().parents[1]


def compare(loaded, raw_tables, hashes):
    result = {}
    if set(loaded) != set(raw_tables):
        raise ValueError(f"Unexpected QEvasion partitions: {list(loaded)}")
    for split, rows in raw_tables.items():
        dataset = loaded[split]
        if len(dataset) != len(rows):
            raise ValueError(f"QEvasion {split} has {len(dataset)} rows, expected {len(rows)}")
        for offset, (actual, expected) in enumerate(zip(dataset, rows, strict=True)):
            if actual != expected:
                raise ValueError(f"QEvasion loader mismatch in {split} row {offset}")
        result[split] = {"rows": len(rows), "sha256": hashes[split], "rowwise_equal_to_pyarrow": True}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--out", type=Path, default=ROOT / "evidence" / "dataset_loader_check.json")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "data_sources.json").read_text("utf-8-sig"))["qevasion"]
    paths = {split: args.raw_dir / f"qevasion-{split}.parquet" for split in ("train", "test")}
    raw_tables, hashes = {}, {}
    for split, path in paths.items():
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != manifest["files"][path.name]["sha256"]:
            raise ValueError(f"QEvasion {split} training file does not match the pinned SHA-256")
        raw_tables[split] = parquet.read_table(path).to_pylist()
        hashes[split] = actual
    cache = ROOT / "data" / ".hf-data-audit"
    repo = manifest["dataset"]
    revision = manifest["revision"]
    hub = load_dataset(repo, revision=revision, cache_dir=cache)
    local = load_dataset("parquet", data_files={split: str(path) for split, path in paths.items()}, cache_dir=cache)
    report = {
        "dataset": repo,
        "revision": revision,
        "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"datasets": datasets.__version__, "pyarrow": pyarrow.__version__},
        "training_loader": "pyarrow.parquet.read_table on SHA-256 verified raw files",
        "hub_loader": {"call": f'load_dataset("{repo}", revision="{revision}")', "splits": compare(hub, raw_tables, hashes)},
        "local_datasets_loader": {"call": 'load_dataset("parquet", data_files=verified QEvasion revision files)', "splits": compare(local, raw_tables, hashes)},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
