"""Verify raw-column switching and the hashes of the rebuilt study partitions."""

import argparse
import csv
import io
import json
from pathlib import Path
import sys
import zipfile

from pyarrow import parquet

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import prepare_data as prep


def rejected(call, name):
    try:
        call()
    except ValueError as error:
        if name in str(error):
            return str(error)
        raise
    raise ValueError(f"The invalid field or label {name!r} was accepted")


def compare_sample(row, options, convert, dataset):
    original = prep.PairFields(options, dataset)
    keys = ("text_a_column", "text_b_column", "label_column")
    renamed = ("custom_question", "custom_answer", "custom_label")
    input_row = dict(row)
    for old, new in zip(original.columns(), renamed, strict=True):
        input_row[new] = input_row.pop(old)
    recoded_label = "demo_class_code"
    input_row[renamed[-1]] = recoded_label
    config = dict(options, **dict(zip(keys, renamed, strict=True)))
    config["label_mapping"] = {recoded_label: original.labels[row[original.label]]}
    configured = prep.PairFields(config, dataset)
    prep.require_columns(input_row, configured.columns(), dataset)
    before, after = convert(row, original), convert(input_row, configured)
    if before != after:
        raise ValueError(f"{dataset}: canonical record changed after renaming and recoding")
    invalid_name = "missing_answer_column"
    invalid = prep.PairFields(dict(config, text_b_column=invalid_name), dataset)
    no_column = rejected(lambda: prep.require_columns(input_row, invalid.columns(), dataset), invalid_name)
    unknown_label = rejected(
        lambda: convert(dict(input_row, custom_label="unmapped_demo_code"), configured),
        "unmapped_demo_code",
    )
    return {
        "id": before["id"], "label": before["label"], "group": before["group"],
        "original_columns": dict(zip(keys, original.columns(), strict=True)),
        "renamed_columns": dict(zip(keys, renamed, strict=True)),
        "renamed_label_mapping": config["label_mapping"],
        "canonical_record_equal": True,
        "invalid_column_error": no_column, "unmapped_label_error": unknown_label,
    }


def sample_checks(raw_dir):
    options = prep.read_adapter()
    source_options = options["source"]
    source_test = parquet.read_table(raw_dir / "qevasion-test.parquet")
    source_raw, = source_test.slice(119, 1).to_pylist()
    source = compare_sample(
        source_raw, source_options,
        lambda record, fields: prep.qevasion_record(
            record, "test", 119, fields, source_options["group_column"], source_options["fine_label_column"]
        ),
        "QEvasion",
    )

    articles = prep.squad_articles(raw_dir)
    roots = prep.article_components(articles)
    with zipfile.ZipFile(raw_dir / "QNLI.zip") as archive, archive.open("QNLI/dev.tsv") as stream:
        rows = csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8", newline=""), delimiter="\t", quoting=csv.QUOTE_NONE)
        target_raw = next(row for row in rows if row["index"] == "743")
    target = compare_sample(
        target_raw, options["target"],
        lambda record, fields: prep.qnli_record(record, "dev", fields, articles, roots),
        "QNLI",
    )
    return {"qevasion": source, "qnli": target}


def verify_partitions(rebuilt_dir):
    result = {}
    for manifest_name, csv_names in (
        ("qevasion_manifest.json", ("qevasion_official.csv", "qevasion_grouped.csv")),
        ("qnli_manifest.json", ("qnli.csv",)),
    ):
        reference = ROOT / "data" / "processed" / manifest_name
        expected = json.loads(reference.read_text("utf-8-sig"))["generated_files"]
        for name in csv_names:
            path = rebuilt_dir / name
            actual = prep.sha256_file(path)
            if actual != expected[name]:
                raise ValueError(f"Study partition mismatch for {name}: {actual} != {expected[name]}")
            with path.open(encoding="utf-8", newline="") as handle:
                count = sum(1 for _ in csv.DictReader(handle))
            result[name] = {"rows": count, "sha256": actual, "bytewise_equal_to_study_partition": True}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuilt-dir", type=Path, required=True, help="processed directory created by the current prepare_data.py")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--out", type=Path, default=ROOT / "evidence" / "field_adapter_check.json")
    args = parser.parse_args()
    report = {
        "config": "configs/adapter.json",
        "renamed_real_sample_checks": sample_checks(args.raw_dir),
        "rebuilt_partitions": verify_partitions(args.rebuilt_dir),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    prep.write_json(args.out, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
