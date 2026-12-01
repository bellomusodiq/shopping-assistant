"""Small learned resolver for result and cart references; no text rules at inference."""

import argparse
import csv
import random
from pathlib import Path

import torch
from torch import nn


CHARS = "abcdefghijklmnopqrstuvwxyz0123456789 #'-?.,!"
CHAR_IDS = {char: index + 1 for index, char in enumerate(CHARS)}
LABELS = ("FIRST", "SECOND", "THIRD", "FOURTH", "FIFTH", "LAST", "FOCUS", "NONE")
DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "reference_best.pt"


def encode(text, width=128):
    return [CHAR_IDS.get(char, 0) for char in text.casefold()[:width]].__add__(
        [0] * max(0, width - len(text[:width])))


class ReferenceNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(len(CHARS) + 1, 16, padding_idx=0)
        self.conv1 = nn.Conv1d(16, 48, 3, padding=1)
        self.conv2 = nn.Conv1d(48, 48, 3, padding=1)
        self.head = nn.Linear(48, len(LABELS))

    def forward(self, chars):
        hidden = self.conv1(self.embedding(chars).transpose(1, 2)).relu()
        hidden = self.conv2(hidden).relu()
        return self.head(hidden.amax(-1))


class ReferenceSelector:
    def __init__(self, checkpoint=DEFAULT_CHECKPOINT):
        self.model = None
        path = Path(checkpoint)
        if path.is_file():
            self.model = ReferenceNet().eval()
            self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))

    def choose(self, text, candidates, focused_id=None):
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]
        if self.model is None:
            return None
        with torch.inference_mode():
            scores = self.model(torch.tensor([encode(text)], dtype=torch.long))[0].softmax(-1)
        label = LABELS[int(scores.argmax())]
        if float(scores.max()) < 0.8:
            return None
        if label == "FOCUS":
            return next((item for item in candidates if item["id"] == focused_id), None)
        if label == "LAST":
            return candidates[-1]
        if label == "NONE":
            return None
        position = LABELS.index(label)
        return candidates[position] if position < len(candidates) else None


ORDINAL_FORMS = {
    "FIRST": ("first", "first one", "the first one", "number one", "option one", "option 1", "result 1", "1st", "#1", "item one"),
    "SECOND": ("second", "second one", "the second one", "number two", "option two", "option 2", "result 2", "2nd", "#2", "item two"),
    "THIRD": ("third", "third one", "the third one", "number three", "option three", "option 3", "result 3", "3rd", "#3", "item three"),
    "FOURTH": ("fourth", "fourth one", "the fourth one", "number four", "option four", "option 4", "result 4", "4th", "#4", "item four"),
    "FIFTH": ("fifth", "fifth one", "the fifth one", "number five", "option five", "option 5", "result 5", "5th", "#5", "item five"),
    "LAST": ("last", "last one", "the last one", "final option", "the final result", "the one at the bottom"),
    "FOCUS": ("it", "that", "that one", "this one", "the one you showed me", "the item I just added", "the same one"),
}
WRAPPERS = (
    "{}", "add {}", "please add {}", "add {} to my cart", "I'd like {}",
    "I want {}", "I'll take {}", "choose {}", "pick {}", "remove {}",
    "remove {} from my cart", "show me {}", "what about {}?", "make {} five",
    "can you add {} please?", "put {} in my basket", "I'll go with {}",
    "add {} too", "can you change {}?", "please select {}",
)
NEGATIVES = (
    "hello", "thank you", "show my cart", "search for a t-shirt", "apple pencil",
    "add the blue bag", "do you deliver?", "change the quantity to five",
    "what is the price?", "I'm looking for a phone", "add solimo designer red moon uv",
    "what colors are available?", "show me more options", "I need help",
    "I want to return my order", "the second generation apple pencil",
    "remove my old address", "what's in my cart?", "black beaded bag",
)


def examples():
    rows = []
    for label, forms in ORDINAL_FORMS.items():
        for form in forms:
            for wrapper in WRAPPERS:
                rows.append((wrapper.format(form), label))
    rows.extend((text, "NONE") for text in NEGATIVES)
    return rows


def train(output, epochs=45, seed=42):
    torch.manual_seed(seed)
    random.seed(seed)
    output.mkdir(parents=True, exist_ok=True)
    rows = examples()
    with (output / "examples.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("text", "target"))
        writer.writerows(rows)
    # Hold out wrapper families, so validation checks phrasing transfer.
    train_rows, valid_rows = [], []
    for text, label in rows:
        (valid_rows if any(text.startswith(prefix) for prefix in ("can you change ", "please select ", "put "))
         else train_rows).append((text, label))
    model = ReferenceNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    best = -1.0
    for epoch in range(1, epochs + 1):
        random.shuffle(train_rows)
        model.train()
        for offset in range(0, len(train_rows), 64):
            batch = train_rows[offset:offset + 64]
            x = torch.tensor([encode(text) for text, _ in batch], dtype=torch.long)
            y = torch.tensor([LABELS.index(label) for _, label in batch], dtype=torch.long)
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            x = torch.tensor([encode(text) for text, _ in valid_rows], dtype=torch.long)
            y = torch.tensor([LABELS.index(label) for _, label in valid_rows], dtype=torch.long)
            accuracy = float((model(x).argmax(-1) == y).float().mean())
        torch.save(model.state_dict(), output / "last.pt")
        if accuracy > best:
            best = accuracy
            torch.save(model.state_dict(), output / "best.pt")
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"epoch {epoch}/{epochs}: validation accuracy {accuracy:.3f}", flush=True)
    print(f"best validation accuracy {best:.3f}; {len(train_rows)} train, {len(valid_rows)} validation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_CHECKPOINT.parent)
    parser.add_argument("--epochs", type=int, default=45)
    args = parser.parse_args()
    train(args.output, args.epochs)
