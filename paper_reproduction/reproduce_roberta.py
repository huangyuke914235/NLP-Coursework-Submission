"""Train and score the released QEvasion RoBERTa direct_clarity configuration."""

import argparse
import ast
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import random
import time

from replay_published_predictions import LABELS, replay
from reproduce_thomas import ANNOTATION_COLUMNS, REPOSITORY, REVISION, Snapshot, TEST_FILE


MODEL = "FacebookAI/roberta-base"
MODEL_REVISION = "e2da8e2f811d1448a5b465c236feacd80ffbac7b"
MODEL_FILES = {
    "config.json": "ef0185e2aae6e06c5f105a285006952c340e20c7dbf43c86ec82601b13fc45e9",
    "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    "model.safetensors": "5bde1d28afb363d0103324efeb5afc8b2b397fe5e04beabb9b1ef355255ade81",
    "tokenizer_config.json": "994f46754c5bf4014f1aa92d34b1374319c3a6b3f702105cd5b742beaecd18ce",
    "vocab.json": "9e7f63c2d15d666b52e21d250d2e513b87c9b713cfa6987a82ed89e5e6e50655",
}
TRAIN_FILE = "dataset/QAEvasion.csv"
TRAIN_SCRIPT = "scripts/encoder_train.py"
INFER_SCRIPT = "scripts/encoder_inference.py"
SOURCE_HASHES = {
    TRAIN_FILE: "f84f7ca5b767bbc7ca8e62f823b6326541fe136970070e8968152de2cbc1a04f",
    TEST_FILE: "67876435ff69a1d1f965253338d9a7c6c50e80927c16d8184a1a208f4e429d77",
    TRAIN_SCRIPT: "6ded4b49650b002aa145685f08a3a98cd8304f9599202b5b41f32819ca8b3b8e",
    INFER_SCRIPT: "2129b2559121231f46f1910727278d70d9ea37159f3a346a30810e190c3b0a92",
}
TRAIN_COLUMNS = ("interview_question", "interview_answer", "question")
TEST_COLUMNS = ("Interview Question", "Interview Answer", "Question")
SPLIT = 2700
MAX_TOKENS = 512
LABEL_IDS = {label: index for index, label in enumerate(LABELS)}
PREDICTION_FIELDS = (
    "author_row_index", "author_csv_index", "input_tokens", "used_tokens", "truncated", "prediction",
    *(f"probability_{label}" for label in LABELS),
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def csv_rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))


def read_source(snapshot, name):
    data = snapshot.read(name)
    if snapshot.hashes[name] != SOURCE_HASHES[name]:
        raise ValueError(f"Author file has an unexpected SHA-256: {name}")
    return data


def author_mapping(data, variable):
    return next(
        ast.literal_eval(node.value)
        for node in ast.parse(data).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == variable
    )


def read_test(snapshot):
    rows = csv_rows(read_source(snapshot, TEST_FILE))
    if len(rows) != 317 or len({row[""] for row in rows}) != len(rows):
        raise ValueError("Unexpected author test file size or duplicate CSV indices")
    return rows


def author_input(row, columns):
    question, answer, subquestion = (row[column] for column in columns)
    if not all(part.strip() for part in (question, answer, subquestion)):
        raise ValueError("Missing author model input text")
    return f"Question: {question}\n\nAnswer: {answer}\n\nSubanswer: {subquestion}"


def split_audit(train, valid, test):
    def text_keys(rows, columns):
        return [tuple(" ".join(row[column].split()).casefold() for column in columns) for row in rows]

    train_pairs = text_keys(train, TRAIN_COLUMNS)
    valid_pairs = text_keys(valid, TRAIN_COLUMNS)
    test_pairs = text_keys(test, TEST_COLUMNS)
    train_urls = {row["url"] for row in train}
    valid_urls = {row["url"] for row in valid}
    return {
        "author_training_csv_rows": len(train) + len(valid),
        "author_training_csv_unique_index_values": len({row["index"] for row in train + valid}),
        "author_training_partition_rows": len(train),
        "author_validation_partition_rows": len(valid),
        "author_test_csv_rows": len(test),
        "unique_normalized_input_tuples": {
            "train": len(set(train_pairs)),
            "validation": len(set(valid_pairs)),
            "test": len(set(test_pairs)),
        },
        "normalized_input_tuple_overlap": {
            "train_validation": len(set(train_pairs) & set(valid_pairs)),
            "train_test": len(set(train_pairs) & set(test_pairs)),
            "validation_test": len(set(valid_pairs) & set(test_pairs)),
        },
        "distinct_interview_urls": {
            "train": len(train_urls),
            "validation": len(valid_urls),
            "overlap": len(train_urls & valid_urls),
        },
        "author_test_has_no_source_url_column": True,
        "ordered_row_split_before_length_filter": True,
    }


def load_training_inputs(snapshot):
    source = read_source(snapshot, TRAIN_SCRIPT)
    released_mapping = author_mapping(source, "clarity_mapping")
    inference_mapping = author_mapping(read_source(snapshot, INFER_SCRIPT), "clarity_mapping")
    if released_mapping != inference_mapping or set(released_mapping.values()) != set(LABELS):
        raise ValueError("Inconsistent three-class mapping in the pinned author scripts")
    unprefixed_mapping = {label.split(" ", 1)[1]: value for label, value in released_mapping.items()}
    rows = csv_rows(read_source(snapshot, TRAIN_FILE))
    if len(rows) != 3448 or set(row["label"] for row in rows) != set(unprefixed_mapping):
        raise ValueError("Unexpected training row count or label vocabulary")
    return rows[:SPLIT], rows[SPLIT:], unprefixed_mapping


def prepare_tokens(torch, tokenizer, rows, columns, device, length_limit, truncate):
    texts = [author_input(row, columns) for row in rows]
    inputs = tokenizer(texts, padding=False, truncation=False, verbose=False)["input_ids"]
    lengths = [len(tokens) for tokens in inputs]
    selected = [index for index, length in enumerate(lengths) if truncate or length <= length_limit]
    used_lengths = [min(lengths[index], length_limit) for index in selected]
    # Reapply the author's tokenizer truncation so its terminal special token is retained.
    ids = tokenizer(
        [texts[index] for index in selected], padding="max_length",
        truncation=truncate, max_length=length_limit, return_tensors="pt",
    )
    return ids["input_ids"].to(device), ids["attention_mask"].to(device), selected, lengths, used_lengths


def run_batches(torch, model, tokens, target, order, optimizer, progress, epoch):
    training = optimizer is not None
    model.train(training)
    ids, mask, _, _, lengths = tokens
    losses = torch.zeros(len(order), device=ids.device)
    hits = torch.zeros(len(order), dtype=torch.bool, device=ids.device)
    started = time.perf_counter()
    with torch.set_grad_enabled(training):
        for step, index in enumerate(order, start=1):
            # Shortening only masked padding retains the content and byte-BPE positions.
            width = min(MAX_TOKENS, ((lengths[index] + 7) // 8) * 8)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(
                    input_ids=ids[index:index + 1, :width],
                    attention_mask=mask[index:index + 1, :width],
                    labels=target[index:index + 1],
                )
            if training:
                output.loss.backward()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            losses[step - 1] = output.loss.detach()
            hits[step - 1] = output.logits.detach().argmax() == target[index]
            if training and progress and step % progress == 0:
                loss = losses[step - progress:step].mean().item()
                seconds = time.perf_counter() - started
                print(f"Epoch {epoch} | step {step}/{len(order)} | loss {loss:.4f} | elapsed {seconds:.1f} s", flush=True)
    loss, accuracy = losses.mean().item(), hits.float().mean().item()
    return {"mean_loss": loss, "accuracy": accuracy, "seconds": time.perf_counter() - started}


def train(args):
    import torch
    import transformers
    from transformers import RobertaForSequenceClassification, RobertaTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This run configuration requires a CUDA device with bfloat16 support")
    started = time.perf_counter()
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    source = Snapshot(args.repo)
    train_rows, valid_rows, label_map = load_training_inputs(source)
    audit = split_audit(train_rows, valid_rows, read_test(source))
    print(f"Author commit {REVISION} | RoBERTa {MODEL_REVISION}", flush=True)
    print(f"Author rows: train {len(train_rows)}, validation {len(valid_rows)}, test {audit['author_test_csv_rows']}", flush=True)
    checked_model_files = {name: sha256(args.model_dir / name) for name in MODEL_FILES}
    if checked_model_files != MODEL_FILES:
        raise ValueError("Local model or tokenizer files do not match the pinned revision")
    tokenizer = RobertaTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    if args.smoke:
        train_rows, valid_rows = train_rows[:24], valid_rows[:12]
    train_input = prepare_tokens(torch, tokenizer, train_rows, TRAIN_COLUMNS, device, MAX_TOKENS, False)
    valid_input = prepare_tokens(torch, tokenizer, valid_rows, TRAIN_COLUMNS, device, MAX_TOKENS, False)
    train_labels = [label_map[train_rows[index]["label"]] for index in train_input[2]]
    valid_labels = [label_map[valid_rows[index]["label"]] for index in valid_input[2]]
    train_target = torch.tensor([LABEL_IDS[label] for label in train_labels], device=device)
    valid_target = torch.tensor([LABEL_IDS[label] for label in valid_labels], device=device)
    print(f"512-token filter: train {len(train_labels)}/{len(train_rows)}, validation {len(valid_labels)}/{len(valid_rows)}", flush=True)
    model = RobertaForSequenceClassification.from_pretrained(
        args.model_dir, local_files_only=True, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id=LABEL_IDS, attn_implementation="sdpa",
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-5, betas=(0.9, 0.999), eps=1e-6, weight_decay=0.0, fused=True,
    )
    epochs = 1 if args.smoke else 5
    print(f"GPU {torch.cuda.get_device_name(device)} | epochs {epochs} | batch 1 | AdamW lr 1e-5 | BF16 autocast", flush=True)
    history = []
    for epoch in range(1, epochs + 1):
        indices = list(range(len(train_labels)))
        rng.shuffle(indices)
        training = run_batches(torch, model, train_input, train_target, indices, optimizer, args.progress, epoch)
        validation = run_batches(torch, model, valid_input, valid_target, list(range(len(valid_labels))), None, 0, epoch)
        history.append({"epoch": epoch, "train": training, "validation": validation})
        print(
            f"Epoch {epoch}/{epochs} | train loss {training['mean_loss']:.4f}, {training['seconds']:.1f} s"
            f" | validation loss {validation['mean_loss']:.4f}, accuracy {validation['accuracy']:.4f}, {validation['seconds']:.1f} s",
            flush=True,
        )
    model.save_pretrained(args.checkpoint, safe_serialization=True)
    tokenizer.save_pretrained(args.checkpoint)
    checkpoint_hashes = {
        file.name: sha256(file) for file in sorted(args.checkpoint.iterdir()) if file.is_file()
    }
    payload = {
        "run": "smoke" if args.smoke else "full",
        "author_repository": REPOSITORY,
        "author_commit": REVISION,
        "author_source_sha256": source.hashes,
        "pretrained_model": MODEL,
        "pretrained_model_revision": MODEL_REVISION,
        "pretrained_files_sha256": checked_model_files,
        "training_label_map": label_map,
        "split_audit": audit,
        "length_filter": {
            "max_tokens_including_special_tokens": MAX_TOKENS,
            "train_used": len(train_labels),
            "validation_used": len(valid_labels),
            "train_label_support": Counter(train_labels),
            "validation_label_support": Counter(valid_labels),
            "train_excluded_zero_based_author_rows": sorted(set(range(len(train_rows))) - set(train_input[2])),
            "validation_excluded_zero_based_author_rows": [
                SPLIT + idx for idx in sorted(set(range(len(valid_rows))) - set(valid_input[2]))
            ],
        },
        "configuration": {
            "seed": args.seed, "epochs": epochs, "per_device_batch_size": 1,
            "optimizer": "torch.optim.AdamW (fused)",
            "learning_rate": 1e-5, "betas": [0.9, 0.999], "epsilon": 1e-6, "weight_decay": 0.0,
            "precision": "bfloat16 autocast with FP32 parameters and optimizer states",
            "attention": "SDPA", "train_order": "Python seeded shuffle per epoch",
            "train_padding": "masked padding cropped to nearest multiple of eight per example",
            "checkpoint_epoch": epochs, "scheduler": None, "gradient_clipping": None,
        },
        "environment": {
            "python": platform.python_version(), "platform": platform.system(), "torch": torch.__version__,
            "transformers": transformers.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1),
        },
        "epoch_history": history,
        "optimizer_steps": epochs * len(train_labels),
        "checkpoint_files_sha256": checkpoint_hashes,
        "wall_seconds": time.perf_counter() - started,
    }
    write_json(args.output / "roberta_training.json", payload)
    print(f"Checkpoint saved | optimizer steps {payload['optimizer_steps']} | seconds {payload['wall_seconds']:.1f}", flush=True)
    print(f"Checkpoint model SHA-256 {checkpoint_hashes['model.safetensors']}", flush=True)


def predict(args):
    import torch
    from transformers import RobertaForSequenceClassification, RobertaTokenizer

    started = time.perf_counter()
    provenance = json.loads((args.output / "roberta_training.json").read_text(encoding="utf-8"))
    for name, expected in provenance["checkpoint_files_sha256"].items():
        if sha256(args.checkpoint / name) != expected:
            raise ValueError(f"Saved checkpoint file does not match the training record: {name}")
    device = torch.device("cuda")
    rows = read_test(Snapshot(args.repo))
    if provenance["run"] == "smoke":
        rows = rows[:12]
    tokenizer = RobertaTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    ids, mask, selected, lengths, used = prepare_tokens(
        torch, tokenizer, rows, TEST_COLUMNS, device, MAX_TOKENS, truncate=True,
    )
    assert selected == list(range(len(rows)))
    model = RobertaForSequenceClassification.from_pretrained(
        args.checkpoint, local_files_only=True, attn_implementation="sdpa",
    ).to(device).eval()
    print(f"Reloaded saved checkpoint SHA-256 {provenance['checkpoint_files_sha256']['model.safetensors']}", flush=True)
    with torch.inference_mode():
        probabilities = torch.empty((len(rows), len(LABELS)), device=device)
        for index in range(len(rows)):
            output = model(input_ids=ids[index:index + 1], attention_mask=mask[index:index + 1])
            probabilities[index] = output.logits.float().softmax(dim=-1)[0]
        probabilities = probabilities.tolist()
    path = args.output / "roberta_predictions.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        for index, probs in enumerate(probabilities):
            writer.writerow({
                "author_row_index": index,
                "author_csv_index": rows[index][""],
                "input_tokens": lengths[index],
                "used_tokens": used[index],
                "truncated": int(lengths[index] > MAX_TOKENS),
                "prediction": LABELS[max(range(len(LABELS)), key=probs.__getitem__)],
                **{f"probability_{label}": value for label, value in zip(LABELS, probs, strict=True)},
            })
    truncated = sum(length > MAX_TOKENS for length in lengths)
    write_json(args.output / "roberta_inference.json", {
        "checkpoint_model_sha256": provenance["checkpoint_files_sha256"]["model.safetensors"],
        "checkpoint_files_verified_before_reload": True,
        "precision": "FP32",
        "padding": "fixed 512 tokens",
        "batch_size": 1,
        "test_predicted": len(rows),
        "test_truncated": truncated,
        "prediction_csv_sha256": sha256(path),
        "wall_seconds": time.perf_counter() - started,
    })
    print(f"Inference complete | predictions {len(rows)} | truncated {truncated}", flush=True)


def classification(pairs):
    counts = Counter(pairs)
    matrix = [[counts[gold, prediction] for prediction in LABELS] for gold in LABELS]
    summary = {}
    for index, label in enumerate(LABELS):
        correct = matrix[index][index]
        support = sum(matrix[index])
        predicted = sum(row[index] for row in matrix)
        summary[label] = {
            "support": support,
            "predicted": predicted,
            "precision": correct / predicted if predicted else 0.0,
            "recall": correct / support if support else 0.0,
            "f1": 2 * correct / (support + predicted) if support + predicted else 0.0,
        }
    return {
        "n": len(pairs),
        "accuracy": sum(matrix[index][index] for index in range(len(LABELS))) / len(pairs),
        **{f"macro_{name}": sum(values[name] for values in summary.values()) / len(LABELS)
           for name in ("precision", "recall", "f1")},
        "confusion_matrix": matrix,
        "per_label": summary,
    }


def score(args):
    snapshot = Snapshot(args.repo)
    rows = read_test(snapshot)
    prediction_path = args.output / "roberta_predictions.csv"
    predictions = csv_rows(prediction_path.read_bytes())
    if len(predictions) != len(rows):
        raise ValueError("Scoring requires one new prediction for each of the 317 author test rows")
    inference = json.loads((args.output / "roberta_inference.json").read_text(encoding="utf-8"))
    if sha256(prediction_path) != inference["prediction_csv_sha256"]:
        raise ValueError("Prediction file does not match the inference record")
    for index, (row, prediction) in enumerate(zip(rows, predictions, strict=True)):
        assert int(prediction["author_row_index"]) == index and prediction["author_csv_index"] == row[""]
        length = int(prediction["input_tokens"])
        assert int(prediction["used_tokens"]) == min(MAX_TOKENS, length)
        assert int(prediction["truncated"]) == (length > MAX_TOKENS)
        probs = {label: float(prediction[f"probability_{label}"]) for label in LABELS}
        assert all(0 <= val <= 1 for val in probs.values()) and math.isclose(sum(probs.values()), 1, abs_tol=2e-7)
        assert prediction["prediction"] == max(probs, key=probs.__getitem__)
    mapping = author_mapping(snapshot.read("scripts/results.py"), "mapping")
    gold = {}
    excluded = {"unmapped_annotator_label": [], "no_strict_majority": []}
    for index, row in enumerate(rows):
        raw = [row[key] for key in ANNOTATION_COLUMNS]
        if any(label not in mapping for label in raw):
            excluded["unmapped_annotator_label"].append(index)
            continue
        (label, votes), = Counter(mapping[value] for value in raw).most_common(1)
        if votes < 2:
            excluded["no_strict_majority"].append(index)
            continue
        gold[index] = label
    published = replay(snapshot)
    common = [row["author_row_index"] for row in published["rows"]]
    assert len(common) == 302 and all(row["gold"] == gold[row["author_row_index"]] for row in published["rows"])
    own_scored = classification([(label, predictions[index]["prediction"]) for index, label in gold.items()])
    common_scored = classification([(gold[index], predictions[index]["prediction"]) for index in common])
    published_on_common = classification([(row["gold"], row["prediction"]) for row in published["rows"]])
    score_rows = [
        {
            "author_row_index": index,
            "gold": label,
            "new_prediction": predictions[index]["prediction"],
            "in_common_subset": index in common,
        }
        for index, label in gold.items()
    ]
    write_json(args.output / "roberta_metrics.json", {
        "label_order": LABELS,
        "author_test_rows": len(rows),
        "new_predictions_covered": len(predictions),
        "test_truncated": sum(int(row["truncated"]) for row in predictions),
        "gold_excluded_indices": excluded,
        "common_additional_excluded_indices": sorted(set(gold) - set(common)),
        "new_roberta_all_resolvable": own_scored,
        "new_roberta_common": common_scored,
        "released_llama2_7b_common": published_on_common,
        "scores_by_row": score_rows,
        "input_sha256": snapshot.hashes,
        "prediction_csv_sha256": sha256(prediction_path),
    })
    print(f"Author test predictions {len(predictions)}/{len(rows)} | excluded for gold {len(rows) - len(gold)}", flush=True)
    print(f"New model | n={own_scored['n']} | Accuracy {own_scored['accuracy']:.4f} | Macro-F1 {own_scored['macro_f1']:.4f}", flush=True)
    print(f"Common IDs | n={common_scored['n']} | Accuracy {common_scored['accuracy']:.4f} | Macro-F1 {common_scored['macro_f1']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, entrypoint in (("train", train), ("predict", predict), ("score", score)):
        command = commands.add_parser(name)
        command.add_argument("--repo", type=Path, required=True, help="pinned upstream Git repository")
        command.add_argument("--output", type=Path, required=True)
        command.set_defaults(entrypoint=entrypoint)
        if name in ("train", "predict"):
            command.add_argument("--checkpoint", type=Path, required=True)
        if name == "train":
            command.add_argument("--model-dir", type=Path, required=True)
            command.add_argument("--seed", type=int, default=20251201)
            command.add_argument("--progress", type=int, default=200)
            command.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.entrypoint(args)


if __name__ == "__main__":
    main()
