import tempfile
import unittest
from pathlib import Path

from app.tokenizer import BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, UNK_TOKEN, VocabTokenizer, tokenize


class TokenizerTests(unittest.TestCase):
    def test_tokenize_keeps_words_and_sentence_punctuation(self):
        self.assertEqual(
            tokenize("Great service! Very fast."),
            ["great", "service", "!", "very", "fast", "."],
        )
        self.assertEqual(tokenize(""), [])

    def test_fit_is_deterministic_and_ranks_by_frequency_then_alpha(self):
        corpus = ["good service", "great service", "good price"]
        first = VocabTokenizer.fit(corpus, max_vocab=50)
        second = VocabTokenizer.fit(list(reversed(corpus)), max_vocab=50)
        self.assertEqual(first.vocab, second.vocab)
        self.assertEqual(first.vocab[PAD_TOKEN], 0)
        self.assertEqual(first.vocab[BOS_TOKEN], 1)
        self.assertEqual(first.vocab[EOS_TOKEN], 2)
        self.assertEqual(first.vocab[UNK_TOKEN], 3)
        # "good" and "service" both occur twice; ties break alphabetically.
        self.assertLess(first.vocab["good"], first.vocab["service"])
        self.assertLess(first.vocab["service"], first.vocab["price"])

    def test_encode_decode_detokenize_roundtrip(self):
        tokenizer = VocabTokenizer.fit(["Great service! Very fast and professional."])
        ids = tokenizer.encode("Great service! Very fast.", add_bos=True, add_eos=True)
        decoded = tokenizer.detokenize(ids)
        self.assertEqual(decoded, "Great service! Very fast.")
        self.assertIn("great", tokenizer.decode(ids))

    def test_unknown_and_max_len(self):
        tokenizer = VocabTokenizer.fit(["good service"])
        ids = tokenizer.encode("unseen words here", max_len=2)
        self.assertEqual(len(ids), 2)
        self.assertEqual(ids[0], tokenizer.unk_id)

    def test_save_and_load_roundtrip(self):
        tokenizer = VocabTokenizer.fit(["good service", "bad service"], max_len=32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tokenizer.json"
            tokenizer.save(path)
            loaded = VocabTokenizer.load(path)
        self.assertEqual(loaded.vocab, tokenizer.vocab)
        self.assertEqual(loaded.max_len, 32)


if __name__ == "__main__":
    unittest.main()
