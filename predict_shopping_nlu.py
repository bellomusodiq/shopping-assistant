"""Run one CPU inference request against a saved shopping NLU trial."""

import argparse
import io
import json
import os
import re
from pathlib import Path

import torch

from shopping_nlu_dataset import JointNLUCollator
from train_shopping_nlu import JointNLU, entities

TOKEN = re.compile(r"\w+(?:[’'-]\w+)*|[^\w\s]", re.UNICODE)


def resolve_trial(path):
    if (path / "config.json").is_file():
        return path
    leaderboard = path / "leaderboard.json"
    if leaderboard.is_file():
        return path / json.loads(leaderboard.read_text(encoding="utf-8"))["winner"]
    candidates = sorted(folder for folder in path.iterdir()
                        if folder.is_dir() and (folder / "config.json").is_file())
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(f"Choose a specific trial directory inside {path}.")


class Predictor:
    def __init__(self, trial, max_length=None):
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        self.trial = resolve_trial(trial)
        schema_path = self.trial / "labels.json"
        if not schema_path.is_file():
            schema_path = self.trial.parent / "labels.json"
        self.schema = json.loads(schema_path.read_text(encoding="utf-8"))
        if max_length is None:
            result = self.trial / "result.json"
            resumable = self.trial / "resume_config.json"
            if result.is_file():
                max_length = json.loads(result.read_text(encoding="utf-8"))["settings"]["max_length"]
            elif resumable.is_file():
                settings = json.loads(resumable.read_text(encoding="utf-8"))["identity"]["settings"]
                max_length = settings["max_length"]
            else:
                raise ValueError("Training settings are unavailable. Pass --max-length explicitly.")
        tokenizer = AutoTokenizer.from_pretrained(self.trial, local_files_only=True, use_fast=True)
        config = AutoConfig.from_pretrained(self.trial, local_files_only=True)
        if max_length > config.max_position_embeddings:
            raise ValueError(f"This encoder supports at most {config.max_position_embeddings} tokens.")
        encoder = AutoModel.from_config(config)
        self.model = JointNLU(encoder, len(self.schema["intents"]), len(self.schema["bio_tags"]), dropout=0.1)
        self.model.eval()
        self.collator = JointNLUCollator(tokenizer, self.schema["bio_tags"], max_length)
        self.loaded = False

    def reload(self, checkpoint="best"):
        if checkpoint not in {"best", "last"}:
            raise ValueError("Choose best or last.")
        path = self.trial / ("weights.pt" if checkpoint == "best" else "last.pt")
        # Close the live file before deserialization so the trainer can replace it.
        with path.open("rb") as stream:
            snapshot_time = os.fstat(stream.fileno()).st_mtime
            data = stream.read()
        with io.BytesIO(data) as snapshot:
            state = torch.load(snapshot, map_location="cpu", weights_only=True)
        if checkpoint == "last":
            epoch = state["epoch"]
            self.model.load_state_dict(state["model"])
        else:
            epoch = None
            self.model.load_state_dict(state)
        self.loaded = True
        return path, snapshot_time, epoch

    @torch.inference_mode()
    def predict(self, text, history):
        if not self.loaded:
            raise ValueError("Load a checkpoint before predicting.")
        tokens = list(TOKEN.finditer(text))
        if not tokens:
            raise ValueError("Provide a user utterance containing at least one token.")
        batch = self.collator([{"tokens": [token.group() for token in tokens], "history": history,
                                "intent_id": 0, "bio_tags": ["O"] * len(tokens)}])
        mask = batch.pop("slot_labels")[0].ne(-100)
        batch.pop("intent_labels")
        intent, slots = self.model(**batch)
        intent_scores = intent[0].softmax(-1)
        intent_id = int(intent_scores.argmax())
        predicted = slots[0, mask].argmax(-1).tolist()
        extracted = []
        for start, end, label in sorted(entities(predicted, self.schema["bio_tags"])):
            first, last = tokens[start].start(), tokens[end - 1].end()
            extracted.append({"label": label, "text": text[first:last], "start": first, "end": last})
        return {"intent": self.schema["intents"][intent_id],
                "confidence": float(intent_scores[intent_id]), "spans": extracted}


def predict(text, history, trial):
    predictor = Predictor(trial)
    predictor.reload()
    return predictor.predict(text, history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path, help="Trial directory, or sweep directory with leaderboard.json")
    parser.add_argument("text")
    parser.add_argument("--history", type=Path, help="JSON list of previous messages with role and text")
    args = parser.parse_args()
    history = json.loads(args.history.read_text(encoding="utf-8")) if args.history else []
    torch.set_num_threads(4)
    print(json.dumps(predict(args.text, history, args.trial), indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
