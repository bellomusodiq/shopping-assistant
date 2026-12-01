"""PyTorch streaming input and a fast-tokenizer collator for joint NLU."""

import gzip
import json
import re
from pathlib import Path

import torch
from torch.utils.data import IterableDataset, get_worker_info


class ShoppingTurns(IterableDataset):
    def __init__(self, root, split="train"):
        super().__init__()
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Unknown split: {split}")
        self.path = Path(root) / f"{split}.jsonl.gz"

    def __iter__(self):
        # One gzip stream per split. Multiple workers would each decompress it.
        if get_worker_info() is not None:
            raise RuntimeError("Use num_workers=0 for the single gzip stream per split.")
        with gzip.open(self.path, "rt", encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)


class JointNLUCollator:
    def __init__(self, tokenizer, bio_tags, max_length=256):
        if not tokenizer.is_fast:
            raise ValueError("A fast tokenizer is required for word and sequence IDs.")
        if max_length < 8:
            raise ValueError("max_length must be at least 8.")
        self.tokenizer = tokenizer
        self.tag_to_id = {tag: index for index, tag in enumerate(bio_tags)}
        self.max_length = max_length

    def __call__(self, examples):
        encoded_rows, all_tags = [], []
        for example in examples:
            current = example["tokens"]
            current_encoding = self.tokenizer(current, is_split_into_words=True, add_special_tokens=False)
            present = set(current_encoding.word_ids())
            if len(present) != len(current):
                # Some catalog titles contain standalone control or combining marks
                # that BERT normalizes away. Retain one aligned unknown token.
                unknown = getattr(self.tokenizer, "unk_token", "[UNK]")
                current = [word if index in present else unknown for index, word in enumerate(current)]
                current_encoding = self.tokenizer(current, is_split_into_words=True, add_special_tokens=False)
            current_ids = current_encoding["input_ids"]
            room = self.max_length - len(current_ids) - self.tokenizer.num_special_tokens_to_add(pair=True)
            if room < 0:
                raise ValueError("Current utterance exceeds max_length. Increase it or filter long examples.")
            # Use the newest visible history. No gold intent, state, or current reply enters the encoder.
            context = " ".join(f"{message['role']}: {message['text']}" for message in example["history"])
            context_words = re.findall(r"\S+", context)[-self.max_length:]
            if context_words and room:
                context_encoding = self.tokenizer(context_words, is_split_into_words=True, add_special_tokens=False)
                if len(context_encoding["input_ids"]) > room:
                    boundary = len(context_encoding["input_ids"]) - room
                    first = context_encoding.word_ids()[boundary]
                    if boundary and context_encoding.word_ids()[boundary - 1] == first:
                        first += 1
                    context_words = context_words[first:]
            else:
                context_words = []
            encoded = self.tokenizer(current, context_words or None, is_split_into_words=True,
                                     truncation=False, return_attention_mask=True)
            tag_ids = []
            seen = set()
            bio_tags = example["bio_tags"]
            for sequence, word in zip(encoded.sequence_ids(), encoded.word_ids()):
                if sequence == 0 and word is not None and word not in seen:
                    tag_ids.append(-100 if bio_tags is None else self.tag_to_id[bio_tags[word]])
                    seen.add(word)
                else:
                    tag_ids.append(-100)
            if len(seen) != len(current) or len(tag_ids) > self.max_length:
                raise ValueError("Tokenizer dropped an annotated word or exceeded max_length.")
            encoded_rows.append(dict(encoded))
            all_tags.append(tag_ids)
        batch = self.tokenizer.pad(encoded_rows, padding=True, return_tensors="pt")
        width = batch["input_ids"].shape[1]
        if self.tokenizer.padding_side == "left":
            labels = [[-100] * (width - len(tags)) + tags for tags in all_tags]
        else:
            labels = [tags + [-100] * (width - len(tags)) for tags in all_tags]
        batch["slot_labels"] = torch.tensor(labels, dtype=torch.long)
        batch["intent_labels"] = torch.tensor([row["intent_id"] for row in examples], dtype=torch.long)
        return batch
