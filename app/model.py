"""Small from-scratch PyTorch GRU encoder-decoder with additive attention.

Kept compact and CPU-friendly: one-layer GRU encoder/decoder, dot/additive
attention over encoder states, teacher forcing for training and greedy decoding
for inference. PyTorch is an optional import so preprocessing, the extractive
fallback and the unit tests run on machines without PyTorch installed.
"""

from __future__ import annotations

from typing import List

try:  # pragma: no cover - exercised in the Docker/CI environment
    import torch
    from torch import nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - local machines without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


if TORCH_AVAILABLE:

    class Seq2Seq(nn.Module):
        def __init__(
            self,
            vocab_size: int,
            embed_dim: int = 48,
            hidden_dim: int = 72,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            self.vocab_size = vocab_size
            self.embed_dim = embed_dim
            self.hidden_dim = hidden_dim
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.embedding_dropout = nn.Dropout(dropout)
            self.encoder = nn.GRU(embed_dim, hidden_dim, batch_first=True)
            self.decoder = nn.GRU(embed_dim + hidden_dim, hidden_dim, batch_first=True)
            self.attn_proj = nn.Linear(hidden_dim * 2, hidden_dim)
            self.attn_score = nn.Linear(hidden_dim, 1)
            self.out_proj = nn.Linear(hidden_dim * 2, hidden_dim)
            self.output_layer = nn.Linear(hidden_dim, vocab_size)

        def encode(self, source):
            mask = source.ne(0)
            embedded = self.embedding_dropout(self.embedding(source))
            encoded, hidden = self.encoder(embedded)
            encoded = encoded * mask.unsqueeze(-1).to(encoded.dtype)
            return encoded, hidden, mask

        def step(self, token, hidden, encoded, mask):
            embedded = self.embedding(token)  # [B, E]
            query = hidden.squeeze(0)  # [B, H]
            seq_len = encoded.size(1)
            expanded_query = query.unsqueeze(1).expand(-1, seq_len, -1)
            attention_input = torch.cat([expanded_query, encoded], dim=-1)
            scores = self.attn_score(torch.tanh(self.attn_proj(attention_input))).squeeze(-1)
            scores = scores.masked_fill(~mask, -1e9)
            weights = torch.softmax(scores, dim=-1)
            context = torch.bmm(weights.unsqueeze(1), encoded).squeeze(1)
            decoder_input = torch.cat([embedded, context], dim=-1).unsqueeze(1)
            output, hidden = self.decoder(decoder_input, hidden)
            combined = torch.cat([output.squeeze(1), context], dim=-1)
            logits = self.output_layer(torch.tanh(self.out_proj(combined)))
            return logits, hidden

        def forward(self, source, target_input):
            encoded, hidden, mask = self.encode(source)
            decoder_tokens = target_input
            logits: List[object] = []
            for step_index in range(decoder_tokens.size(1)):
                step_logits, hidden = self.step(
                    decoder_tokens[:, step_index], hidden, encoded, mask
                )
                logits.append(step_logits)
            return torch.stack(logits, dim=1)

        def generate(self, source, bos_id: int, eos_id: int, max_len: int = 72):
            encoded, hidden, mask = self.encode(source)
            batch_size = source.size(0)
            token = torch.full((batch_size,), bos_id, dtype=torch.long, device=source.device)
            outputs = []
            for _ in range(max_len):
                logits, hidden = self.step(token, hidden, encoded, mask)
                token = logits.argmax(dim=-1)
                if int((token == eos_id).all().item()):
                    break
                outputs.append(token)
            if not outputs:
                return torch.zeros((batch_size, 0), dtype=torch.long, device=source.device)
            return torch.stack(outputs, dim=1)


else:

    class Seq2Seq:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None:
            raise RuntimeError("PyTorch is not installed; install requirements.txt")


def build_model(
    vocab_size: int,
    embed_dim: int = 48,
    hidden_dim: int = 72,
    dropout: float = 0.1,
):
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required to build the seq2seq model")
    return Seq2Seq(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
    )
