"""Character vocabulary for CTC: index 0 reserved for the CTC blank token."""
import json
from pathlib import Path

BLANK = "<blank>"


def build_vocab(texts) -> list[str]:
    chars = set()
    for t in texts:
        chars.update(t)
    return [BLANK] + sorted(chars)


def save_vocab(vocab: list[str], path: str) -> None:
    Path(path).write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")


def load_vocab(path: str) -> list[str]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class CharTokenizer:
    def __init__(self, vocab: list[str]):
        self.vocab = vocab
        self.char_to_idx = {c: i for i, c in enumerate(vocab)}
        self.blank_idx = 0

    def encode(self, text: str) -> list[int]:
        return [self.char_to_idx[c] for c in text]

    def decode_greedy(self, indices: list[int]) -> str:
        """Collapse repeats and drop blanks (standard CTC greedy decode)."""
        out = []
        prev = None
        for idx in indices:
            if idx != prev and idx != self.blank_idx:
                out.append(self.vocab[idx])
            prev = idx
        return "".join(out)

    @property
    def num_classes(self) -> int:
        return len(self.vocab)
