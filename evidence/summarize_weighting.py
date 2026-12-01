"""Validate and summarize the paired validation results for source loss weights."""

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics

from verify_predictions import independent_scores, read_csv, score_set


ROOT = Path(__file__).resolve().parents[1]
CR = "Clear Reply"
AM = "Ambivalent"
FIELDS = ("macro_f1", "accuracy", "clear_reply_precision", "clear_reply_recall", "ambivalent_recall")


def read(path):
    return json.loads(path.read_text("utf-8-sig"))


def class_counts(predictions, name):
    gold = sum(row["gold"] == name for row in predictions)
    selected = sum(row["prediction"] == name for row in predictions)
    hits = sum(row["gold"] == row["prediction"] == name for row in predictions)
    return {
        "support": gold, "true_positive": hits, "predicted": selected, "false_positive": selected - hits,
        "precision": hits / selected if selected else 0.0, "recall": hits / gold if gold else 0.0,
    }


def summary(values):
    return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = read(ROOT / "configs" / "source_class_weighting.json")
    runs = {}
    common_gold = None
    common_truncation = None
    for folder in args.inputs:
        metrics = read(folder / "metrics.json")
        independent = score_set(folder)
        slices = read(folder / "slices.json")
        truncated = {row["id"] for row in read_csv(folder / "tokenization_audit.csv")
                     if row["split"] == "validation" and row["truncated"] == "True"}
        if common_truncation is None:
            common_truncation = truncated
        assert common_truncation == truncated, folder
        for key, item in independent.items():
            assert key not in runs, key
            _, seed, weighting = key.split("_", maxsplit=2)
            reported = metrics[key]
            assert reported["split"] == "validation", key
            rows = list(item["rows"].values())
            gold = {row["id"]: row["gold"] for row in rows}
            if common_gold is None:
                common_gold = gold
            assert common_gold == gold and truncated <= set(gold), key
            truncated_rows = [row for row in rows if row["id"] in truncated]
            truncated_score = independent_scores(truncated_rows, reported["labels"])
            assert truncated_score["confusion_matrix"] == slices[key]["truncated"]["confusion_matrix"], key
            cr = class_counts(rows, CR)
            runs[key] = {
                "seed": int(seed), "weighting": weighting, "selected_epoch": reported["parameters"]["best_epoch"],
                "macro_f1": item["scores"]["macro_f1"], "accuracy": item["scores"]["accuracy"],
                "clear_reply_precision": cr["precision"], "clear_reply_recall": cr["recall"],
                "clear_reply": cr, "ambivalent_recall": class_counts(rows, AM)["recall"],
                "truncated_clear_reply": class_counts(truncated_rows, CR),
                "prediction_sha256": item["sha256"],
            }
    seeds, modes = config["seeds"], config["weightings"]
    assert runs.keys() == {f"weighting_{seed}_{weight}" for seed in seeds for weight in modes}
    paired = {}
    for field in FIELDS:
        deltas = [runs[f"weighting_{seed}_{modes[1]}"][field] - runs[f"weighting_{seed}_{modes[0]}"][field] for seed in seeds]
        paired[field] = {"per_seed": dict(zip(seeds, deltas)), **summary(deltas)}
    result = {
        "selection_rule": config["selection_rule"], "validation_support": dict(Counter(common_gold.values())),
        "truncated_validation_count": len(common_truncation), "seeds": seeds,
        "results": [runs[f"weighting_{seed}_{weight}"] for seed in seeds for weight in modes],
        "by_weight": {weight: {field: summary([runs[f"weighting_{seed}_{weight}"][field] for seed in seeds])
                               for field in FIELDS} for weight in modes},
        "inverse_frequency_minus_inverse_square_root": paired,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(runs)} predictions on {len(common_gold)} validation IDs; {len(common_truncation)} truncated")


if __name__ == "__main__":
    main()
