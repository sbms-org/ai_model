"""Deterministic word-level tokenizer and vocabulary artifact."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, List, Sequence

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN]

_TOKEN_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)?|[.,!?;:]", re.UNICODE)
_PUNCTUATION = {".", ",", "!", "?", ";", ":"}


def tokenize(text: str) -> List[str]:
    """Lowercase word tokenization with deterministic apostrophe handling.

    A small set of sentence punctuation tokens is retained so the
    sequence-to-sequence model can learn bullet/sentence boundaries.
    """
    if not text:
        return []
    return [token.replace("'", "") for token in _TOKEN_RE.findall(text.lower())]


class VocabTokenizer:
    def __init__(
        self,
        vocab: dict[str, int] | None = None,
        max_len: int = 160,
    ) -> None:
        self.vocab: dict[str, int] = dict(vocab or {})
        self.max_len = int(max_len)
        if not self.vocab:
            self.vocab = {token: index for index, token in enumerate(SPECIAL_TOKENS)}

    @property
    def pad_id(self) -> int:
        return self.vocab[PAD_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.vocab[BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.vocab[EOS_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.vocab[UNK_TOKEN]

    @property
    def size(self) -> int:
        return len(self.vocab)

    @classmethod
    def fit(
        cls,
        texts: Iterable[str],
        max_vocab: int = 2000,
        min_freq: int = 1,
        max_len: int = 160,
    ) -> "VocabTokenizer":
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(token for token in tokenize(text) if token)
        specials = set(SPECIAL_TOKENS)
        ranked = sorted(
            ((token, freq) for token, freq in counts.items() if token not in specials and freq >= min_freq),
            key=lambda item: (-item[1], item[0]),
        )
        vocab = {token: index for index, token in enumerate(SPECIAL_TOKENS)}
        for token, _freq in ranked[: max(0, max_vocab - len(SPECIAL_TOKENS))]:
            vocab[token] = len(vocab)
        return cls(vocab=vocab, max_len=max_len)

    def encode(
        self,
        text: str | Sequence[str],
        add_bos: bool = False,
        add_eos: bool = False,
        max_len: int | None = None,
    ) -> List[int]:
        tokens = tokenize(text) if isinstance(text, str) else list(text)
        ids = [self.vocab.get(token, self.unk_id) for token in tokens]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        limit = int(max_len if max_len is not None else self.max_len)
        return ids[:limit]

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        id_to_token = {index: token for token, index in self.vocab.items()}
        special_ids = {self.vocab[token] for token in SPECIAL_TOKENS}
        words: List[str] = []
        for raw_id in ids:
            item = int(raw_id)
            if skip_special and item in special_ids:
                continue
            if item in id_to_token:
                words.append(id_to_token[item])
        return " ".join(words)

    def detokenize(self, ids: Iterable[int]) -> str:
        """Join decoded tokens into readable text, restoring punctuation spacing."""
        id_to_token = {index: token for token, index in self.vocab.items()}
        special_ids = {self.vocab[token] for token in SPECIAL_TOKENS}
        pieces: List[str] = []
        for raw_id in ids:
            item = int(raw_id)
            if item in special_ids or item not in id_to_token:
                continue
            token = id_to_token[item]
            if token in _PUNCTUATION:
                if pieces:
                    pieces[-1] = pieces[-1] + token
                else:
                    pieces.append(token)
            else:
                pieces.append(token)

        text = " ".join(part for part in pieces if part).strip()
        if not text:
            return ""
        # Capitalize start and sentence starts for readable bullet summaries.
        chars = list(text)
        capitalize_next = True
        for index, char in enumerate(chars):
            if capitalize_next and char.isalpha():
                chars[index] = char.upper()
                capitalize_next = False
            elif char in ".!?":
                capitalize_next = True
        return "".join(chars)

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "tokenizer": "regex-word-punct-v1",
            "max_len": self.max_len,
            "special_tokens": SPECIAL_TOKENS,
            "vocab": dict(self.vocab),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "VocabTokenizer":
        vocab = {str(token): int(index) for token, index in data.get("vocab", {}).items()}
        return cls(vocab=vocab, max_len=int(data.get("max_len", 160)))

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "VocabTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)
