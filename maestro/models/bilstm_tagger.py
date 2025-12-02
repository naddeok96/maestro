"""Simple BiLSTM tagger for sequence labeling (e.g., NER)."""

from __future__ import annotations

import torch
from torch import nn
from torchcrf import CRF


class BiLSTMTagger(nn.Module):
    """BiLSTM-based token classifier."""

    def __init__(
        self,
        vocab_size: int,
        num_tags: int,
        embedding_dim: int = 100,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        embedding_dropout: float = 0.0,
        recurrent_dropout: float = 0.0,
        padding_idx: int = 0,
        use_crf: bool = False,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        self.embedding_dropout = nn.Dropout(embedding_dropout)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=recurrent_dropout if num_layers > 1 else 0.0,
        )
        self.output_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, num_tags)
        self.use_crf = use_crf
        if self.use_crf:
            self.crf = CRF(num_tags, batch_first=True)
        else:
            self.crf = None

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        embedded = self.embedding_dropout(self.embedding(input_ids))
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            outputs, _ = self.lstm(packed)
            outputs, _ = nn.utils.rnn.pad_packed_sequence(
                outputs, batch_first=True, total_length=input_ids.size(1)
            )
        else:
            outputs, _ = self.lstm(embedded)
        logits = self.classifier(self.output_dropout(outputs))
        return logits

    def decode(self, emissions: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Return [B, T] predicted tag ids. For CRF: Viterbi decode; else argmax."""
        if not self.use_crf or self.crf is None:
            return emissions.argmax(dim=-1)

        paths = self.crf.decode(emissions, mask=mask)
        B, T, _ = emissions.shape
        preds = emissions.new_zeros((B, T), dtype=torch.long)
        for i, seq in enumerate(paths):
            seq_len = min(len(seq), T)
            preds[i, :seq_len] = torch.tensor(seq[:seq_len], device=emissions.device)
        return preds


__all__ = ["BiLSTMTagger"]
