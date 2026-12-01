"""Run a fine-tuning sweep for joint shopping intent and BIO extraction."""

import argparse
import hashlib
import itertools
import json
import math
import random
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch import nn

from shopping_nlu_dataset import JointNLUCollator, ShoppingTurns


MODELS = {
    "bert-tiny": "google/bert_uncased_L-2_H-128_A-2",
    "bert-mini": "google/bert_uncased_L-4_H-256_A-4",
}
MODEL_CHOICES = {**MODELS, "minilm-l6": "nreimers/MiniLM-L6-H384-uncased"}


def write_json(path, data):
    staged = path.with_suffix(".json.tmp")
    staged.write_text(json.dumps(data, indent=2), encoding="utf-8")
    staged.replace(path)


def save_checkpoint(path, data):
    staged = path.with_suffix(".tmp")
    torch.save(data, staged)
    staged.replace(path)


def cpu_weights(model):
    return {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}


def sample_dialogues(root, split, count, seed):
    """Reservoir sample whole dialogues within each scenario, then allocate round robin."""
    rng = random.Random(seed)
    pools, seen = defaultdict(list), Counter()
    capacity = count
    for _, group in itertools.groupby(ShoppingTurns(root, split), key=lambda row: row["dialogue_id"]):
        dialogue = list(group)
        scenario = dialogue[0]["scenario"]
        seen[scenario] += 1
        pool = pools[scenario]
        if len(pool) < capacity:
            pool.append(dialogue)
        elif (position := rng.randrange(seen[scenario])) < capacity:
            pool[position] = dialogue
    for pool in pools.values():
        rng.shuffle(pool)
    selection = []
    for level in range(capacity):
        for scenario in sorted(pools):
            if level < len(pools[scenario]):
                selection.append(pools[scenario][level])
            if len(selection) == count:
                return selection
    raise ValueError(f"Requested {count} dialogues from {split}; found {len(selection)}.")


def load_dialogues(root, split, limit, seed, schema):
    if limit is not None:
        return sample_dialogues(root, split, limit, seed)
    dialogues = [list(group) for _, group in itertools.groupby(
        ShoppingTurns(root, split), key=lambda row: row["dialogue_id"],
    )]
    expected = schema["splits"][split]
    if len(dialogues) != expected["dialogues"] or sum(map(len, dialogues)) != expected["turns"]:
        raise ValueError(f"{split}: dialogue or turn count differs from the dataset manifest.")
    return dialogues


class JointNLU(nn.Module):
    def __init__(self, encoder, intents, tags, dropout):
        super().__init__()
        self.encoder = encoder
        width = encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.intent_head = nn.Linear(width, intents)
        self.slot_head = nn.Linear(width, tags)

    def forward(self, **features):
        hidden = self.dropout(self.encoder(**features).last_hidden_state)
        return self.intent_head(hidden[:, 0]), self.slot_head(hidden)


def batch_rows(rows, collator, batch_size):
    rows = iter(rows)
    while examples := list(itertools.islice(rows, batch_size)):
        try:
            batch = collator(examples)
        except ValueError as exc:
            raise ValueError(f"Tokenization failed in batch with dialogue IDs "
                             f"{[row['dialogue_id'] for row in examples]}: {exc}") from exc
        intents = batch.pop("intent_labels")
        slots = batch.pop("slot_labels")
        yield batch, intents, slots


def batches(dialogues, collator, batch_size, seed):
    rows = [row for dialogue in dialogues for row in dialogue]
    random.Random(seed).shuffle(rows)
    return list(batch_rows(rows, collator, batch_size))


def buffered_shuffle(rows, capacity, rng):
    rows = iter(rows)
    buffer = list(itertools.islice(rows, capacity))
    for row in rows:
        index = rng.randrange(len(buffer))
        previous, buffer[index] = buffer[index], row
        yield previous
    rng.shuffle(buffer)
    yield from buffer


class StreamingBatches:
    def __init__(self, dataset, collator, batch_size, expected_turns, shuffle_buffer=0):
        if expected_turns < 1:
            raise ValueError(f"{dataset.path}: expected a nonempty split")
        self.dataset = dataset
        self.collator = collator
        self.batch_size = batch_size
        self.expected_turns = expected_turns
        self.shuffle_buffer = shuffle_buffer

    def __len__(self):
        return math.ceil(self.expected_turns / self.batch_size)

    def __iter__(self):
        return self.epoch()

    def epoch(self, rng=None):
        render = getattr(self.dataset, "render", None)
        rows = render(rng.getrandbits(64)) if rng is not None and render else iter(self.dataset)
        if rng is not None and self.shuffle_buffer:
            rows = buffered_shuffle(rows, self.shuffle_buffer, rng)
        seen = 0
        for batch in batch_rows(rows, self.collator, self.batch_size):
            seen += len(batch[1])
            if seen > self.expected_turns:
                raise ValueError(f"{self.dataset.path}: more rows than the manifest declares")
            yield batch
        if seen != self.expected_turns:
            raise ValueError(f"{self.dataset.path}: expected {self.expected_turns} rows, found {seen}")


def entities(labels, tags):
    """Decode BIO into exact word spans. Treat an invalid I transition as a new span."""
    start, active = 0, None
    spans = set()
    for index, label in enumerate([*(tags[i] for i in labels), "O"]):
        prefix, _, kind = label.partition("-")
        if active is not None and (prefix != "I" or kind != active):
            spans.add((start, index, active))
            active = None
        if active is None and prefix in {"B", "I"}:
            start, active = index, kind
    return spans


def f1(tp, fp, fn):
    return 2 * tp / max(1, 2 * tp + fp + fn)


@torch.inference_mode()
def evaluate(model, data, schema):
    model.eval()
    device = next(model.parameters()).device
    hits, joint_hits, turns = 0, 0, 0
    confusion = Counter()
    slot_counts = Counter()
    for features, intents, slots in data:
        intent_logits, slot_logits = model(**{key: tensor.to(device) for key, tensor in features.items()})
        for actual_intent, predicted_intent, gold, prediction in zip(
            intents.tolist(), intent_logits.argmax(-1).cpu().tolist(), slots, slot_logits.argmax(-1).cpu()
        ):
            mask = gold.ne(-100)
            actual = entities(gold[mask].tolist(), schema["bio_tags"])
            predicted = entities(prediction[mask].tolist(), schema["bio_tags"])
            confusion[actual_intent, predicted_intent] += 1
            hits += actual_intent == predicted_intent
            joint_hits += actual_intent == predicted_intent and actual == predicted
            slot_counts.update(tp=len(actual & predicted), fp=len(predicted - actual),
                               fn=len(actual - predicted))
            turns += 1
    per_intent = {}
    for index, intent in enumerate(schema["intents"]):
        tp = confusion[index, index]
        fp = sum(n for (a, p), n in confusion.items() if a != index and p == index)
        fn = sum(n for (a, p), n in confusion.items() if a == index and p != index)
        per_intent[intent] = {"f1": f1(tp, fp, fn), "support": tp + fn}
    macro = statistics.mean(row["f1"] for row in per_intent.values() if row["support"])
    span = f1(**{name: slot_counts[name] for name in ("tp", "fp", "fn")})
    return {"intent_accuracy": hits / turns, "intent_macro_f1": macro, "span_f1": span,
            "joint_exact_match": joint_hits / turns, "selection_score": (macro + span) / 2,
            "turns": turns, "per_intent": per_intent}


def scalars(metrics, prefix):
    return {f"{prefix}_{key}": value for key, value in metrics.items() if isinstance(value, (int, float))}


@torch.inference_mode()
def latency(model, row, collator):
    model.eval()
    durations = []
    for index in range(60):
        started = time.perf_counter()
        features = collator([row])
        features.pop("intent_labels")
        features.pop("slot_labels")
        model(**features)
        if index >= 10:
            durations.append(1000 * (time.perf_counter() - started))
    return {"cpu_p50_ms": statistics.median(durations),
            "cpu_p95_ms": sorted(durations)[47]}


def train_trial(model, data, validation, schema, settings, folder, mlflow, resume=False):
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=0.01)
    limit = settings["epochs"] * len(data)
    warmup = min(1000, max(1, int(0.1 * limit)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: (step + 1) / warmup if step < warmup
        else max(0.0, (limit - step) / max(1, limit - warmup)),
    )
    intent_weights = settings.get("intent_class_weights")
    intent_loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor(intent_weights, dtype=torch.float, device=device)
        if intent_weights else None)
    slot_loss_fn = nn.CrossEntropyLoss()
    slot_loss_sum = nn.CrossEntropyLoss(reduction="sum")
    started = time.perf_counter()
    rng = random.Random(settings["seed"])
    step = completed = 0
    elapsed = 0.0
    best = None
    latest = folder / "last.pt"
    if resume and latest.is_file():
        state = torch.load(latest, weights_only=True, map_location="cpu")
        if state["version"] != 1 or state["steps_per_epoch"] != len(data):
            raise ValueError("Resume checkpoint is incompatible with this training schedule.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        rng.setstate(state["shuffle_rng"])
        completed, step = state["epoch"], state["step"]
        best, curves, elapsed = state["best"], state["curves"], state["training_seconds"]
        # Recover the best file if the process stopped just after publishing last.pt.
        if best and best["epoch"] == completed:
            save_checkpoint(folder / "weights.pt", state["model"])
        del state
        print(f"Resumed from epoch {completed:,}, optimizer step {step:,}.", flush=True)
    else:
        curves = [scalars(evaluate(model, validation, schema), "val")]
        if mlflow:
            mlflow.log_metrics(curves[0], step=0)
    write_json(folder / "curves.json", curves)
    for epoch in range(completed + 1, settings["epochs"] + 1):
        if best and settings["patience"] and completed - best["epoch"] >= settings["patience"]:
            break
        epoch_start = time.perf_counter()
        model.train()
        loss_total = 0.0
        intent_total = slot_total = 0.0
        if isinstance(data, StreamingBatches):
            epoch_batches = data.epoch(rng)
        else:
            order = list(range(len(data)))
            rng.shuffle(order)
            epoch_batches = (data[index] for index in order)
        for features, intents, slots in epoch_batches:
            features = {key: tensor.to(device) for key, tensor in features.items()}
            intents, slots = intents.to(device), slots.to(device)
            optimizer.zero_grad(set_to_none=True)
            intent_logits, slot_logits = model(**features)
            intent_loss = intent_loss_fn(intent_logits, intents)
            if schema.get("human_training"):
                slot_loss = slot_loss_sum(slot_logits.transpose(1, 2), slots) / slots.ne(-100).sum().clamp_min(1)
            else:
                slot_loss = slot_loss_fn(slot_logits.transpose(1, 2), slots)
            loss = intent_loss + settings["slot_weight"] * slot_loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at update {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            loss_total += loss.item()
            intent_total += intent_loss.item()
            slot_total += slot_loss.item()
            step += 1
            if mlflow and (step % 25 == 0 or step == 1 and settings["streaming"]):
                mlflow.log_metrics({"batch_loss": loss.item(), "learning_rate": scheduler.get_last_lr()[0]}, step=step)
        val = evaluate(model, validation, schema)
        metrics = {**scalars(val, "val"), "train_loss": loss_total / len(data),
                   "train_intent_loss": intent_total / len(data), "train_slot_loss": slot_total / len(data),
                   "epoch_seconds": time.perf_counter() - epoch_start}
        curves.append(metrics)
        print(f"{folder.name} epoch {epoch}: loss {metrics['train_loss']:.3f}, "
              f"intent F1 {val['intent_macro_f1']:.3f}, span F1 {val['span_f1']:.3f}", flush=True)
        if mlflow:
            mlflow.log_metrics(metrics, step=epoch)
        improved = best is None or val["selection_score"] > best["selection_score"]
        if improved:
            best = {"epoch": epoch, **val}
        if settings["save_resume"]:
            save_checkpoint(latest, {
                "version": 1, "epoch": epoch, "step": step, "steps_per_epoch": len(data),
                "model": cpu_weights(model), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                "shuffle_rng": rng.getstate(), "best": best, "curves": curves,
                "training_seconds": elapsed + time.perf_counter() - started,
            })
        if improved:
            save_checkpoint(folder / "weights.pt", cpu_weights(model))
        write_json(folder / "curves.json", curves)
        completed = epoch
        if settings["patience"] and epoch - best["epoch"] >= settings["patience"]:
            print(f"{folder.name}: stopped after {epoch} epochs; best was {best['epoch']}.", flush=True)
            break
    best["epochs_completed"] = len(curves) - 1
    best["training_seconds"] = elapsed + time.perf_counter() - started
    best["checkpoint_bytes"] = (folder / "weights.pt").stat().st_size
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/shopping-nlu-v1"))
    parser.add_argument("--online-catalog", type=Path,
                        help="Stream catalog products into every training wording in the active template CSV each epoch.")
    parser.add_argument("--template-csv", type=Path, help="Select another wording bank for online catalog training.")
    parser.add_argument("--online-history-messages", type=int, default=4,
                        help="Prior messages supplied to online examples; use 0 for current-turn-only training.")
    parser.add_argument("--intent-balance-power", type=float, default=0,
                        help="Weight rarer online intents by inverse frequency to this power (0 disables).")
    parser.add_argument("--intent-balance-cap", type=float, default=8,
                        help="Maximum intent loss weight relative to the most frequent intent.")
    parser.add_argument("--online-history-dropout", type=float, default=0,
                        help="Fraction of eligible training turns to give no history or shopper-only history.")
    parser.add_argument("--online-human-training", type=Path,
                        help="Blend human-labeled or weakly labeled shopper turns from JSONL into online training.")
    parser.add_argument("--online-human-repeats", type=int, default=1,
                        help="Number of passes through the human training file per epoch.")
    parser.add_argument("--online-scan-limit", type=int, default=0, help="Catalog rows per shard for a quick test. 0 scans all rows.")
    parser.add_argument("--online-reservoir", action="store_true",
                        help="Use the older bounded product reservoirs instead of the full catalog index.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", action="append", choices=MODEL_CHOICES)
    parser.add_argument("--lr", type=float, action="append")
    parser.add_argument("--slot-weight", type=float, action="append")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--train-dialogues", type=int)
    parser.add_argument("--validation-dialogues", type=int)
    parser.add_argument("--test-dialogues", type=int)
    parser.add_argument("--full-data", action="store_true", help="Use every dialogue in each split.")
    parser.add_argument("--require-current-templates", action="store_true",
                        help="On a fresh full-data run, require the current template fingerprint and complete coverage.")
    parser.add_argument("--streaming", action="store_true", help="With --full-data, stream and collate one batch at a time.")
    parser.add_argument("--shuffle-buffer", type=int, default=4096, help="Training turns to buffer in streaming mode.")
    parser.add_argument("--patience", type=int, default=0, help="Stop after this many epochs without improvement; 0 disables.")
    parser.add_argument("--save-resume", action="store_true", help="Save a continuation checkpoint after each epoch.")
    parser.add_argument("--resume", action="store_true", help="Continue a single saved run with its original settings.")
    parser.add_argument("--init-from", type=Path,
                        help="Initialize a fresh run from an NLU trial's weights.pt, remapping shared intent labels.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Training device. Checkpoint latency is always measured on CPU.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--tracking-db", type=Path, help="Log into an existing pilot's MLflow database.")
    args = parser.parse_args()
    requested = (args.train_dialogues, args.validation_dialogues, args.test_dialogues)
    online = args.online_catalog is not None
    if args.template_csv and not online:
        parser.error("--template-csv requires --online-catalog.")
    if not 0 <= args.online_history_dropout <= 1 or (args.online_history_dropout and not online):
        parser.error("--online-history-dropout requires --online-catalog and a fraction from 0 to 1.")
    if args.online_history_messages < 0 or (args.online_history_messages != 4 and not online):
        parser.error("--online-history-messages requires --online-catalog and a nonnegative count.")
    if (not math.isfinite(args.intent_balance_power) or not math.isfinite(args.intent_balance_cap)
            or not 0 <= args.intent_balance_power <= 1 or args.intent_balance_cap < 1
            or (args.intent_balance_power and not online)):
        parser.error("Intent balance requires online training, power 0–1, and cap at least 1.")
    if args.online_human_training and not online:
        parser.error("--online-human-training requires --online-catalog.")
    if args.online_human_repeats < 1 or (args.online_human_repeats != 1 and not args.online_human_training):
        parser.error("--online-human-repeats requires a positive count and a human training file.")
    if args.online_scan_limit < 0 or (args.online_scan_limit and not online):
        parser.error("--online-scan-limit requires --online-catalog and a nonnegative limit.")
    if online:
        args.streaming = args.full_data = True
    if args.full_data and not online and any(value is not None for value in requested):
        parser.error("--full-data cannot be combined with split sample limits.")
    defaults = (24000, 3000, 3000) if online else (700, 140, 140)
    limits = (None, None, None) if args.full_data and not online else tuple(
        default if value is None else value for value, default in zip(requested, defaults)
    )
    positive_counts = (args.epochs, args.batch_size, args.threads,
                       *(value for value in limits if value is not None))
    if min(positive_counts) < 1 or args.max_length < 8:
        parser.error("Epochs, batch size, thread count, and sample counts must be positive.")
    if args.patience < 0:
        parser.error("--patience must be nonnegative.")
    if args.streaming and (not args.full_data or args.shuffle_buffer < 1):
        parser.error("--streaming requires --full-data and a positive shuffle buffer.")
    if args.require_current_templates and not args.full_data:
        parser.error("--require-current-templates requires --full-data.")
    rates = args.lr or ([2e-4] if args.full_data else [5e-5, 2e-4])
    models = args.model or (["minilm-l6"] if args.full_data else list(MODELS))
    weights = args.slot_weight or [1.0]
    if any(not math.isfinite(value) or value <= 0 for value in rates + weights):
        parser.error("Learning rates and slot weights must be positive.")
    if args.tracking_db and (args.no_mlflow or not args.tracking_db.is_file()):
        parser.error("--tracking-db requires MLflow and an existing database file.")
    save_resume = args.save_resume or args.resume
    if save_resume and len(models) * len(rates) * len(weights) != 1:
        parser.error("Checkpoint continuation is supported for one model, learning rate, and slot weight per run.")
    output = args.output.resolve()
    if args.resume:
        if args.init_from:
            parser.error("--init-from is for a fresh run; use --resume to continue a run.")
        if not output.is_dir() or (output / "leaderboard.json").exists():
            parser.error("--resume requires an unfinished output directory.")
    elif output.exists():
        parser.error("Choose a new --output directory or use --resume.")
    if args.init_from and not ((args.init_from / "weights.pt").is_file()
                               and (args.init_from.parent / "labels.json").is_file()):
        parser.error("--init-from requires a trial with weights.pt and its parent labels.json.")
    data_root = args.online_catalog if online else args.dataset
    if online:
        from online_shopping_turns import minimum_training_dialogues, prepare_online
        from shopping_dialogue_templates import SCENARIOS, TEMPLATE_PATH, load_templates

        template_path = args.template_csv.resolve() if args.template_csv else TEMPLATE_PATH
        try:
            scenarios = load_templates(template_path) if args.template_csv else SCENARIOS
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        from qa_template_boundaries import validate_templates
        try:
            checked = validate_templates(scenarios)
        except ValueError as exc:
            parser.error(f"Template preflight failed: {exc}")
        print(f"Validated {checked:,} injected template wordings before training.", flush=True)
        if args.train_dialogues is None:
            limits = (max(limits[0], minimum_training_dialogues(scenarios)), *limits[1:])
        print(f"Online template CSV: {template_path}", flush=True)
        try:
            online_streams, schema = prepare_online(
                data_root, limits, args.seed, args.online_scan_limit, scenarios=scenarios,
                history_messages=args.online_history_messages,
                history_dropout=args.online_history_dropout, human_training=args.online_human_training,
                human_repeats=args.online_human_repeats, full_catalog=not args.online_reservoir,
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        train_template_count = len(schema["splits"]["train"]["template_ids"])
        print(f"{train_template_count:,} training templates scheduled per epoch.", flush=True)
        if args.online_human_training:
            human = schema["human_training"]
            print(f"Blending {human['unique_turns']:,} distinct human turns "
                  f"({human['repeats']} passes per epoch).", flush=True)
        schema_text = json.dumps(schema, sort_keys=True)
    else:
        schema_text = (data_root / "manifest.json").read_text(encoding="utf-8")
        schema = json.loads(schema_text)
    fingerprint = hashlib.sha256(schema_text.encode()).hexdigest()
    intent_class_weights = None
    if args.intent_balance_power:
        counts = Counter()
        training_stream = online_streams["train"]
        for name, appearances in training_stream.appearances.items():
            for turn in scenarios[name].turns:
                counts[turn.intent] += appearances
        for row in training_stream.human_rows:
            counts[row["intent"]] += training_stream.human_repeats
        highest = max(counts.values())
        intent_class_weights = [min(args.intent_balance_cap,
                                    (highest / max(1, counts[label])) ** args.intent_balance_power)
                                for label in schema["intents"]]
        print("Intent loss weights: " + ", ".join(
            f"{label}={intent_class_weights[schema['intents'].index(label)]:.2f}"
            for label in ("SEARCH", "ADD", "REMOVE", "CLEAR_CART", "VIEW_CART")
            if label in schema["intents"]), flush=True)
    if args.require_current_templates and not args.resume and not online:
        from generate_shopping_dialogues import SPLITS, expected_template_ids, template_fingerprint

        if schema.get("template_sha256") != template_fingerprint():
            parser.error("Dataset was generated with a different template bank. Regenerate it first.")
        for split in SPLITS:
            counts = schema["splits"][split].get("template_ids", {})
            if {key for key, count in counts.items() if count > 0} != expected_template_ids(split):
                parser.error(f"Dataset is missing current template coverage in {split}.")
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    torch.set_num_threads(args.threads)
    training_device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    training_device = "cpu" if training_device == "auto" else training_device
    if training_device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable in this PyTorch environment.")
    device_name = torch.cuda.get_device_name() if training_device == "cuda" else "CPU"
    print(f"Training device: {training_device} ({device_name}). Latency benchmark: CPU.", flush=True)
    if not args.resume:
        output.mkdir(parents=True, exist_ok=False)
    mlflow = None
    tracking_db = None
    if not args.no_mlflow:
        import mlflow

        tracking_db = args.tracking_db.resolve() if args.tracking_db else output / "mlflow.db"
        mlflow.set_tracking_uri(f"sqlite:///{tracking_db.as_posix()}")
        experiment = mlflow.get_experiment_by_name("shopping-nlu-cpu")
        experiment_id = experiment.experiment_id if experiment else mlflow.create_experiment(
            "shopping-nlu-cpu", artifact_location=(output / "mlflow-artifacts").as_uri()
        )
        mlflow.set_experiment(experiment_id=experiment_id)
    label_map = {key: schema[key] for key in ("intents", "bio_tags")}
    if not args.resume:
        write_json(output / "labels.json", label_map)

    def stream_source(split):
        return online_streams[split] if online else ShoppingTurns(data_root, split)

    def stream(split, collator, shuffle_buffer=0):
        return StreamingBatches(stream_source(split), collator, args.batch_size,
                                schema["splits"][split]["turns"], shuffle_buffer)

    if args.streaming:
        selection_path = output / "split_selection.json"
        if not args.resume:
            write_json(selection_path, {"mode": "online" if online else "all", "dataset": str(data_root.resolve()),
                                        "manifest_sha256": fingerprint,
                                        "splits": {split: {key: stats[key] for key in ("dialogues", "turns")}
                                                   for split, stats in schema["splits"].items()}})
            if online:
                write_json(output / "online_schema.json", schema)
        train_count = schema["splits"]["train"]["dialogues"]
        val_count = schema["splits"]["validation"]["dialogues"]
        with_rows = iter(stream_source("validation"))
        latency_row = next(with_rows)
        with_rows.close()
        print(f"Streaming {train_count:,} training and {val_count:,} validation dialogues "
              f"with a {args.shuffle_buffer:,}-turn shuffle buffer.", flush=True)
    else:
        selection_path = output / "split_ids.json"
        training = load_dialogues(args.dataset, "train", limits[0], args.seed, schema)
        validation = load_dialogues(args.dataset, "validation", limits[1], args.seed + 1, schema)
        train_count, val_count = len(training), len(validation)
        latency_row = validation[0][-1]
        print(f"Loaded {train_count:,} training and {val_count:,} validation dialogues.", flush=True)
        sampled = {"train": training, "validation": validation}
        if not args.resume:
            write_json(selection_path, {key: [d[0]["dialogue_id"] for d in value] for key, value in sampled.items()})
    runs = []
    for alias in models:
        model_id = MODEL_CHOICES[alias]
        tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True, local_files_only=args.offline)
        collator = JointNLUCollator(tokenizer, schema["bio_tags"], args.max_length)
        if args.streaming:
            train_data = stream("train", collator, args.shuffle_buffer)
            val_data = stream("validation", collator)
        else:
            train_data = batches(training, collator, args.batch_size, args.seed)
            val_data = batches(validation, collator, args.batch_size, args.seed)
        for rate, weight in itertools.product(rates, weights):
            torch.manual_seed(args.seed)
            encoder, loading = AutoModel.from_pretrained(
                model_id, local_files_only=args.offline, output_loading_info=True,
            )
            if any(not key.startswith("pooler.") for key in loading["missing_keys"]):
                raise RuntimeError(f"Incomplete pretrained encoder for {model_id}: {loading['missing_keys']}")
            model = JointNLU(encoder, len(schema["intents"]), len(schema["bio_tags"]), dropout=0.1).to(training_device)
            if args.init_from:
                source = args.init_from.resolve()
                old_labels = json.loads((source.parent / "labels.json").read_text(encoding="utf-8"))
                old_state = torch.load(source / "weights.pt", map_location="cpu", weights_only=True)
                current = model.state_dict()
                for key, value in old_state.items():
                    if key not in {"intent_head.weight", "intent_head.bias"} and key in current and current[key].shape == value.shape:
                        current[key] = value
                shared = set(old_labels["intents"]) & set(schema["intents"])
                for label in shared:
                    previous = old_labels["intents"].index(label)
                    updated = schema["intents"].index(label)
                    for key in ("intent_head.weight", "intent_head.bias"):
                        current[key][updated] = old_state[key][previous]
                model.load_state_dict(current)
                print(f"Initialized encoder, slot head, and {len(shared)} intent labels from {source}.", flush=True)
            trial = output / f"{alias}-lr{rate:g}-slot{weight:g}"
            settings = {"model": model_id, "model_revision": getattr(encoder.config, "_commit_hash", None),
                        "lr": rate, "slot_weight": weight, "epochs": args.epochs, "seed": args.seed,
                        "max_length": args.max_length, "batch_size": args.batch_size, "cpu_threads": args.threads,
                        "training_device": training_device, "training_device_name": device_name,
                        "manifest_sha256": fingerprint, "train_dialogues": train_count,
                        "validation_dialogues": val_count, "streaming": args.streaming,
                        "shuffle_buffer": args.shuffle_buffer if args.streaming else 0,
                        "full_data": args.full_data, "patience": args.patience,
                        "save_resume": save_resume,
                        "init_from": str(args.init_from.resolve()) if args.init_from else None,
                        "parameters": sum(p.numel() for p in model.parameters())}
            if online:
                settings["online_injection"] = True
                settings["template_sha256"] = schema["template_sha256"]
                if args.online_history_messages != 4:
                    settings["online_history_messages"] = args.online_history_messages
                if intent_class_weights:
                    settings["intent_class_weights"] = intent_class_weights
            run_config_path = trial / "resume_config.json"
            resume_identity = {"settings": settings, "dataset": str(data_root.resolve()),
                               "split_limits": list(limits), "mlflow_db": str(tracking_db) if tracking_db else None}
            if args.resume:
                if not run_config_path.is_file():
                    parser.error("No resume metadata for this trial. Use the original run command plus --resume.")
                prior = json.loads(run_config_path.read_text(encoding="utf-8"))
                if prior["identity"] != resume_identity:
                    parser.error("Resume settings differ. Reuse the original model, dataset, device, and schedule.")
                run_id = prior["mlflow_run_id"]
            else:
                trial.mkdir()
                encoder.config.save_pretrained(trial)
                tokenizer.save_pretrained(trial)
                run_id = None
            if mlflow:
                run_id = mlflow.start_run(run_id=run_id, run_name=trial.name).info.run_id
            try:
                if save_resume and not args.resume:
                    write_json(run_config_path, {"identity": resume_identity, "mlflow_run_id": run_id})
                if mlflow:
                    mlflow.log_params(settings)
                    mlflow.log_artifact(str(output / "labels.json"))
                    mlflow.log_artifact(str(selection_path))
                    if online:
                        mlflow.log_artifact(str(output / "online_schema.json"))
                    print(f"MLflow run ID: {run_id} ({trial.name})", flush=True)
                score = train_trial(model, train_data, val_data, schema, settings, trial, mlflow, args.resume)
                model.cpu()
                model.load_state_dict(torch.load(trial / "weights.pt", weights_only=True, map_location="cpu"))
                score.update(latency(model, latency_row, collator))
                result = {"trial": trial.name, "run_id": run_id, "settings": settings, "validation": score}
                write_json(trial / "result.json", result)
                runs.append(result)
                if mlflow:
                    mlflow.log_metrics(scalars(score, "best"))
                    for artifact in trial.iterdir():
                        if artifact.is_file() and artifact.name not in {"last.pt", "last.tmp"}:
                            mlflow.log_artifact(str(artifact), artifact_path="checkpoint")
            except KeyboardInterrupt:
                if mlflow:
                    mlflow.end_run(status="KILLED")
                if save_resume:
                    print("Stopped. Rerun the same command with --resume to continue from the last completed epoch.",
                          flush=True)
                raise
            except BaseException:
                if mlflow:
                    mlflow.end_run(status="FAILED")
                raise
            else:
                if mlflow:
                    mlflow.end_run()
    runs.sort(key=lambda run: (-run["validation"]["selection_score"], run["validation"]["cpu_p95_ms"]))
    winner = runs[0]
    folder = output / winner["trial"]
    encoder = AutoModel.from_config(AutoConfig.from_pretrained(folder))
    model = JointNLU(encoder, len(schema["intents"]), len(schema["bio_tags"]), dropout=0.1)
    model.load_state_dict(torch.load(folder / "weights.pt", weights_only=True, map_location="cpu"))
    collator = JointNLUCollator(AutoTokenizer.from_pretrained(folder, use_fast=True),
                                schema["bio_tags"], args.max_length)
    if args.streaming:
        test_data = stream("test", collator)
    else:
        test = load_dialogues(args.dataset, "test", limits[2], args.seed + 2, schema)
        write_json(output / "test_split_ids.json", [d[0]["dialogue_id"] for d in test])
        test_data = batches(test, collator, args.batch_size, args.seed)
    winner_test = evaluate(model, test_data, schema)
    write_json(output / "leaderboard.json", {"winner": winner["trial"], "runs": runs, "winner_test": winner_test})
    if mlflow:
        with mlflow.start_run(run_id=winner["run_id"]):
            mlflow.log_metrics(scalars(winner_test, "test"))
            if not args.streaming:
                mlflow.log_artifact(str(output / "test_split_ids.json"))
            mlflow.log_artifact(str(output / "leaderboard.json"))
            mlflow.set_tag("selected_on_validation", "true")
    print(f"Winner: {winner['trial']}. Test intent F1 {winner_test['intent_macro_f1']:.3f}, "
          f"span F1 {winner_test['span_f1']:.3f}", flush=True)


if __name__ == "__main__":
    main()
