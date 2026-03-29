"""
models/textcnn.py
Text-CNN: CNN component requirement.
Uses parallel Conv1D filters of different kernel sizes to capture n-gram patterns,
then max-pools each channel and concatenates for a final classification head.

Reference: Kim (2014) "Convolutional Neural Networks for Sentence Classification"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextCNN(nn.Module):
    """
    Text-CNN classifier.

    Architecture:
        Embedding → [Conv1D(k=2), Conv1D(k=3), Conv1D(k=4)] (parallel)
        → MaxPool over time → Concat → Dropout → Linear(2)

    Args:
        vocab_size   : vocabulary size (from VocabBuilder)
        embed_dim    : embedding dimension (default 128)
        num_filters  : number of filters per kernel size (default 100)
        kernel_sizes : list of kernel sizes / n-gram windows (default [2,3,4])
        num_classes  : output classes (default 2 — real vs fake)
        dropout      : dropout probability (default 0.5)
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        num_filters: int = 100,
        kernel_sizes: list = None,
        num_classes: int = 2,
        dropout: float = 0.5,
        pad_idx: int = 0,
    ):
        super().__init__()
        if kernel_sizes is None:
            kernel_sizes = [2, 3, 4]

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)

        # One Conv1D per kernel size — captures bigrams, trigrams, 4-grams
        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=embed_dim,
                out_channels=num_filters,
                kernel_size=k,
            )
            for k in kernel_sizes
        ])

        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(num_filters * len(kernel_sizes), num_classes)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.fc.weight)
        for conv in self.convs:
            nn.init.kaiming_uniform_(conv.weight, nonlinearity="relu")

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids : (batch, seq_len) LongTensor
        Returns:
            logits    : (batch, num_classes)
        """
        # (B, L) → (B, L, E) → (B, E, L)  [Conv1d expects channels first]
        x = self.embedding(input_ids)          # (B, L, E)
        x = x.permute(0, 2, 1)                 # (B, E, L)

        # Apply each conv + ReLU + global max-pool
        pooled = []
        for conv in self.convs:
            c = F.relu(conv(x))                # (B, num_filters, L-k+1)
            c = F.max_pool1d(c, c.size(2))     # (B, num_filters, 1)
            pooled.append(c.squeeze(2))        # (B, num_filters)

        # Concatenate across kernel sizes → (B, num_filters * len(kernel_sizes))
        out = torch.cat(pooled, dim=1)
        out = self.dropout(out)
        return self.fc(out)                    # (B, num_classes)

    def get_feature_vector(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return the pre-FC feature vector (for analysis / visualization)."""
        x = self.embedding(input_ids).permute(0, 2, 1)
        pooled = [F.max_pool1d(F.relu(conv(x)), F.relu(conv(x)).size(2)).squeeze(2)
                  for conv in self.convs]
        return self.dropout(torch.cat(pooled, dim=1))


def build_textcnn(vocab_size: int, config: dict = None) -> TextCNN:
    """Factory — builds TextCNN from a config dict or defaults."""
    cfg = config or {}
    return TextCNN(
        vocab_size   = vocab_size,
        embed_dim    = cfg.get("embed_dim",    128),
        num_filters  = cfg.get("num_filters",  100),
        kernel_sizes = cfg.get("kernel_sizes", [2, 3, 4]),
        num_classes  = cfg.get("num_classes",  2),
        dropout      = cfg.get("dropout",      0.5),
    )


if __name__ == "__main__":
    # Quick shape test
    model = build_textcnn(vocab_size=30002)
    dummy = torch.randint(0, 30002, (8, 256))  # batch=8, seq_len=256
    logits = model(dummy)
    print(f"TextCNN output shape: {logits.shape}")  # Expected: torch.Size([8, 2])
    total = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total:,}")
