"""Score the released Llama-2-7B clarity predictions on resolvable author rows."""

import argparse
import ast
from collections import Counter
import csv
import io
import json
from pathlib import Path

from reproduce_thomas import ANNOTATION_COLUMNS, PrimitiveUnpickler, REVISION, Snapshot, TEST_FILE


PREDICTIONS = "results/llama-2-7b_qaevasion_clarity_test_set.pickle"
LABELS = ("Direct Reply", "Indirect", "Direct Non-Reply")


def replay(snapshot):
    evaluation = ast.parse(snapshot.read("scripts/results.py"))
    mapping = next(ast.literal_eval(node.value) for node in evaluation.body
                   if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id == "mapping")
    assert set(mapping.values()) == set(LABELS)
    annotations = list(csv.DictReader(io.StringIO(snapshot.read(TEST_FILE).decode("utf-8-sig"))))
    ids, outcomes = PrimitiveUnpickler(io.BytesIO(snapshot.read(PREDICTIONS))).load()
    if len(ids) != len(outcomes) or len(set(ids)) != len(ids) or set(ids) - set(range(len(annotations))):
        raise ValueError("Invalid released prediction indices")
    linked = dict(zip(ids, outcomes, strict=True))

    excluded = {reason: [] for reason in ("unmapped_annotator_label", "no_strict_majority", "missing_prediction", "unmapped_prediction")}
    scored = []
    for ident, row in enumerate(annotations):
        raw = [row[key] for key in ANNOTATION_COLUMNS]
        if any(label not in mapping for label in raw):
            excluded["unmapped_annotator_label"].append(ident)
            continue
        (gold, votes), = Counter(mapping[label] for label in raw).most_common(1)
        if votes < 2:
            excluded["no_strict_majority"].append(ident)
            continue
        if ident not in linked:
            excluded["missing_prediction"].append(ident)
            continue
        prediction = str(linked[ident])
        prediction = mapping.get(prediction, prediction)
        if prediction not in LABELS:
            excluded["unmapped_prediction"].append(ident)
            continue
        scored.append({"author_row_index": ident, "gold": gold, "prediction": prediction})

    assert len(scored) + sum(map(len, excluded.values())) == len(annotations)
    cells = Counter((r["gold"], r["prediction"]) for r in scored)
    matrix = [[cells[g, p] for p in LABELS] for g in LABELS]
    per_label = {}
    for i, label in enumerate(LABELS):
        match = matrix[i][i]
        support = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        per_label[label] = {
            "support": support,
            "predicted": predicted,
            "precision": match / predicted if predicted else 0,
            "recall": match / support if support else 0,
            "f1": 2 * match / (support + predicted) if support + predicted else 0,
        }
    return {
        "upstream_commit": REVISION,
        "released_prediction_file": PREDICTIONS,
        "author_test_rows": len(annotations),
        "released_prediction_ids": len(linked),
        "scored_rows": len(scored),
        "excluded_indices": excluded,
        "label_order": LABELS,
        "confusion_matrix": matrix,
        "per_label": per_label,
        "accuracy": sum(row[i] for i, row in enumerate(matrix)) / len(scored),
        **{f"macro_{key}": sum(row[key] for row in per_label.values()) / len(LABELS)
           for key in ("precision", "recall", "f1")},
        "input_sha256": snapshot.hashes,
        "rows": scored,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = replay(Snapshot(args.repo))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    excluded = {key: len(indices) for key, indices in result["excluded_indices"].items()}
    print(f"Author commit: {REVISION}")
    print(f"Published predictions: {result['released_prediction_ids']} indexed rows")
    print(f"Scored: {result['scored_rows']}/{result['author_test_rows']} | excluded: {excluded}")
    print(f"Accuracy: {result['accuracy']:.4f} | Macro-F1: {result['macro_f1']:.4f}")
    print(f"Confusion matrix: {result['confusion_matrix']}")
    print(f"Output: {args.output.name}")


if __name__ == "__main__":
    main()
