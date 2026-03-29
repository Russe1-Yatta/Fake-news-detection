"""
models/distilbert_clf.py
Core deep learning model: fine-tuned DistilBERT for binary classification.
DistilBERT is 40% smaller and 60% faster than BERT while retaining 97% of its
language understanding — ideal for Colab / CPU-constrained environments.
"""

import torch
import torch.nn as nn
from transformers import DistilBertModel, DistilBertConfig


class DistilBertClassifier(nn.Module):
    """
    DistilBERT with a custom classification head.

    Architecture:
        DistilBERT encoder → [CLS] token representation
        → Dropout → Linear(768, 256) → GELU → Dropout → Linear(256, 2)

    Args:
        pretrained_name : HuggingFace model ID (default "distilbert-base-uncased")
        num_classes     : output classes (default 2)
        dropout         : dropout rate (default 0.3)
        freeze_layers   : number of transformer layers to freeze (0 = fine-tune all)
    """

    def __init__(
        self,
        pretrained_name: str = "distilbert-base-uncased",
        num_classes: int = 2,
        dropout: float = 0.3,
        freeze_layers: int = 0,
    ):
        super().__init__()
        self.bert    = DistilBertModel.from_pretrained(pretrained_name)
        hidden_size  = self.bert.config.dim  # 768

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

        # Optionally freeze the first N transformer layers (ablation: frozen vs unfrozen)
        if freeze_layers > 0:
            self._freeze(freeze_layers)

        self._init_classifier()

    def _freeze(self, n_layers: int):
        """Freeze embeddings + first n_layers transformer blocks."""
        for param in self.bert.embeddings.parameters():
            param.requires_grad = False
        for layer in self.bert.transformer.layer[:n_layers]:
            for param in layer.parameters():
                param.requires_grad = False
        frozen = sum(1 for p in self.bert.parameters() if not p.requires_grad)
        print(f"[model] Froze {frozen:,} BERT parameters ({n_layers} layers)")

    def _init_classifier(self):
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            input_ids      : (B, L) LongTensor
            attention_mask : (B, L) BoolTensor
        Returns:
            logits         : (B, num_classes)
        """
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        # outputs.last_hidden_state : (B, L, 768)
        # [CLS] token is at position 0
        cls_repr = outputs.last_hidden_state[:, 0, :]   # (B, 768)
        return self.classifier(cls_repr)                 # (B, 2)

    def get_embeddings(self, input_ids, attention_mask):
        """Return [CLS] embeddings (useful for analysis and error inspection)."""
        with torch.no_grad():
            out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state[:, 0, :]


def build_distilbert(config: dict = None) -> DistilBertClassifier:
    """Factory — builds DistilBertClassifier from a config dict or defaults."""
    cfg = config or {}
    return DistilBertClassifier(
        pretrained_name = cfg.get("pretrained_name", "distilbert-base-uncased"),
        num_classes     = cfg.get("num_classes",     2),
        dropout         = cfg.get("dropout",         0.3),
        freeze_layers   = cfg.get("freeze_layers",   0),
    )


if __name__ == "__main__":
    print("Building DistilBERT classifier...")
    model  = build_distilbert()
    ids    = torch.randint(0, 30522, (4, 256))
    masks  = torch.ones(4, 256, dtype=torch.long)
    logits = model(ids, masks)
    print(f"DistilBERT output shape: {logits.shape}")  # Expected: torch.Size([4, 2])
    total  = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total:,}  |  Trainable: {trainable:,}")
