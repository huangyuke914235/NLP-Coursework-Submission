"""Compare test-interview overlap and training volume under matched QEvasion settings."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

from run_experiments import (
    ROOT, Experiment, FrozenEncoder, index_split, ordered_probabilities, pair_features,
    pair_text, predicted, read_data, score, write_json,
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stratum_indices(rows, columns):
    return {key: part.index.to_numpy() for key, part in rows.groupby(columns, sort=True)}


def sample_smaller(strata, count, rng):
    total = sum(map(len, strata.values()))
    quotas = {key: len(rows) * count / total for key, rows in strata.items()}
    sizes = {key: int(quota) for key, quota in quotas.items()}
    remainders = sorted(quotas, key=lambda key: sizes[key] - quotas[key])
    for key in remainders[:count - sum(sizes.values())]:
        sizes[key] += 1
    return np.sort(np.concatenate([
        rng.choice(rows, size=sizes[key], replace=False) for key, rows in strata.items()
    ]))


def matched_overlap(strict, candidate, rng):
    retained, exposed = [], []
    for key, clean_rows in strict.items():
        seen_rows = candidate.get(key, np.empty(0, dtype=int))
        swaps = min(len(clean_rows), len(seen_rows))
        removed = rng.choice(clean_rows, size=swaps, replace=False)
        retained.extend(np.setdiff1d(clean_rows, removed, assume_unique=True))
        exposed.extend(rng.choice(seen_rows, size=swaps, replace=False))
    return np.sort(np.array(retained + exposed)), len(exposed)


def tfidf_features(corpus, train, config, settings):
    vectorizer = TfidfVectorizer(
        ngram_range=(1, settings["ngram_top"]), min_df=config["tfidf_min_document_frequency"],
        max_features=config["tfidf_max_features"], sublinear_tf=True,
        token_pattern=r"(?u)\[sep\]|\b\w\w+\b",
    )
    return vectorizer.fit(corpus[train]).transform(corpus)


def fit_arm(exp, frame, labels, validation, test, train, arm, config, corpus, dense, exposed_test):
    y = frame["label"].to_numpy()
    summary = {}
    for method in ("tfidf", "minilm"):
        settings = config[method]
        features = tfidf_features(corpus, train, exp.config, settings) if method == "tfidf" else dense
        model = exp.logistic(features[train], y[train], settings["c"], settings["class_weight"])
        p_val = ordered_probabilities(model, features[validation], labels)
        p_test = ordered_probabilities(model, features[test], labels)
        val = score(y[validation], predicted(p_val, labels), labels)
        metrics = exp.evaluate(f"{arm}_{method}", frame.iloc[test], y[test], p_test, labels, {
            **settings, "train_count": len(train), "validation_macro_f1": val["macro_f1"],
            "feature_count": features.shape[1], "iterations": model.n_iter_.tolist(),
        })
        hard = predicted(p_test, labels)
        summary[method] = {
            "test_macro_f1": metrics["macro_f1"],
            "test_accuracy": metrics["accuracy"],
            "validation_macro_f1": val["macro_f1"],
            "test_candidate_interviews": score(y[test][exposed_test], hard[exposed_test], labels),
            "test_other_interviews": score(y[test][~exposed_test], hard[~exposed_test], labels),
        }
    return summary


def summary_values(values):
    return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values), "per_seed": values}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)
    config_path = ROOT / "configs" / "source_overlap_control.json"
    base_path = ROOT / "configs" / "experiment.json"
    config = json.loads(config_path.read_text("utf-8"))
    base = json.loads(base_path.read_text("utf-8"))
    labels = base["source_labels"]
    grouped_path = args.data / "qevasion_grouped.csv"
    official_path = args.data / "qevasion_official.csv"
    grouped = read_data(grouped_path, labels)
    official = read_data(official_path, labels)
    test_groups = set(grouped.loc[grouped["split"] == "test", "group"])
    validation_groups = set(grouped.loc[grouped["split"] == "validation", "group"])
    grouped_train = grouped.loc[grouped["split"] == "train"]
    official_train = official.loc[official["split"] == "train"]
    extra = official_train.loc[~official_train["id"].isin(grouped_train["id"])]
    columns = ["id", "label", "group", "question", "answer"]
    old_test = official.loc[official["split"] == "test", columns]
    fixed_test = grouped.loc[grouped["split"] == "test", columns]
    assert old_test.reset_index(drop=True).equals(fixed_test.reset_index(drop=True))
    grouped_common = grouped_train[columns].sort_values("id").reset_index(drop=True)
    official_common = official_train.loc[official_train["id"].isin(grouped_train["id"]), columns]
    assert grouped_common.equals(official_common.sort_values("id").reset_index(drop=True))
    assert len(grouped_train) + len(extra) == len(official_train)
    assert not set(grouped_train["group"]) & (test_groups | validation_groups)
    assert set(extra["group"]) <= test_groups and not set(extra["id"]) & set(grouped["id"])
    assert not set(extra["component"]) & set(grouped.loc[grouped["split"] == "validation", "component"])

    frame = pd.concat([grouped, extra.assign(split="exposure")], ignore_index=True)
    frame["answer_length_bin"] = np.searchsorted(config["length_bin_boundaries"], frame["answer_length"], side="right")
    source_ids = set(extra["group"])
    all_train, validation, test, candidate = (
        index_split(frame, split) for split in ("train", "validation", "test", "exposure")
    )
    exposed_test = frame.iloc[test]["group"].isin(source_ids).to_numpy()
    strict_strata = stratum_indices(frame.iloc[all_train], config["strata"])
    candidate_strata = stratum_indices(frame.iloc[candidate], config["strata"])
    strict_counts = Counter(map(tuple, frame.iloc[all_train][config["strata"]].to_numpy()))
    all_arms = {"strict_full": all_train}
    draw_manifest = []
    for seed in config["seeds"]:
        rng = np.random.default_rng(seed)
        overlap, n_exposed = matched_overlap(strict_strata, candidate_strata, rng)
        smaller = sample_smaller(strict_strata, config["smaller_strict_train_size"], rng)
        assert len(set(overlap)) == len(overlap) == len(all_train)
        assert strict_counts == Counter(map(tuple, frame.iloc[overlap][config["strata"]].to_numpy()))
        assert len(set(smaller)) == len(smaller) == config["smaller_strict_train_size"]
        assert not set(overlap) & set(np.concatenate((validation, test)))
        assert set(smaller) <= set(all_train)
        all_arms[f"matched_overlap_{seed}"] = overlap
        all_arms[f"strict_smaller_{seed}"] = smaller
        actual_groups = set(frame.iloc[overlap]["group"]) & test_groups
        draw_manifest.append({
            "seed": seed, "exposed_train_rows": n_exposed, "exposed_interview_groups": len(actual_groups),
            "test_rows_from_actually_exposed_groups": int(frame.iloc[test]["group"].isin(actual_groups).sum()),
            "exact_full_vs_overlap_stratum_match": True,
        })

    exp = Experiment(args.output, base)
    corpus = pair_text(frame)
    encoder = FrozenEncoder(exp, args.device)
    dense = pair_features(encoder.pairs(frame), config["minilm"]["interactions"])
    arms = {}
    with threadpool_limits(limits=base["threads"]):
        for name, chosen in all_arms.items():
            arm = frame.iloc[chosen]
            arms[name] = {
                "training_count": len(arm),
                "labels": dict(Counter(arm["label"])),
                "speakers": dict(Counter(arm["president"])),
                "scores": fit_arm(exp, frame, labels, validation, test, chosen, name, config, corpus, dense, exposed_test),
            }
    effects = {}
    for method in ("tfidf", "minilm"):
        effects[method] = {}
        for metric in ("test_macro_f1", "test_accuracy"):
            fixed = arms["strict_full"]["scores"][method][metric]
            effects[method][metric] = {
                "matched_overlap_minus_strict_full": summary_values([
                    arms[f"matched_overlap_{seed}"]["scores"][method][metric] - fixed for seed in config["seeds"]
                ]),
                "strict_full_minus_strict_smaller": summary_values([
                    fixed - arms[f"strict_smaller_{seed}"]["scores"][method][metric] for seed in config["seeds"]
                ]),
            }
    pd.concat([
        frame.iloc[indices][["id", "label", "president", "answer_length_bin"]].assign(arm=name)
        for name, indices in all_arms.items()
    ]).to_csv(args.output / "train_draws.csv", index=False, encoding="utf-8")
    write_json(args.output / "overlap_control.json", {
        "protocol": {
            "test_and_validation_fixed": True, "source_exposure_is_retrospective": True,
            "full_strict_train_count": len(all_train), "eligible_exposed_count": len(candidate),
            "validation_count": len(validation), "test_count": len(test), "candidate_exposed_test_count": int(exposed_test.sum()),
            "settings_selected_in_grouped_validation_before_diagnostic": True, "config": config,
        },
        "input_sha256": {p.name: sha256(p) for p in (grouped_path, official_path, config_path, base_path, Path(__file__))},
        "model_weight_sha256": encoder.model_hash,
        "device": encoder.device,
        "draws": draw_manifest,
        "arms": arms,
        "paired_effects": effects,
    })


if __name__ == "__main__":
    main()
