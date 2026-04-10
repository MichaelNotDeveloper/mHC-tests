from __future__ import annotations

import torch
import torch.nn as nn

from modular_hc.metrics import ForwardResult, init_model_diagnostics, register_gain_record
from modular_hc.models.common import FeedForward, MultiHeadSelfAttention, TokenPositionEmbedding


class PreNormBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
        attention_dropout: float,
        layer_index: int,
    ) -> None:
        super().__init__()
        self.layer_index = layer_index
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model=d_model, num_heads=num_heads, dropout=attention_dropout)
        self.ff = FeedForward(d_model=d_model, mlp_ratio=mlp_ratio, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, diagnostics=None) -> torch.Tensor:
        residual = x
        attn_out = self.attn(self.norm1(x))
        x = residual + self.dropout(attn_out)
        register_gain_record(diagnostics, f"layer_{self.layer_index:02d}_attn", residual, x)

        residual = x
        ff_out = self.ff(self.norm2(x))
        x = residual + self.dropout(ff_out)
        register_gain_record(diagnostics, f"layer_{self.layer_index:02d}_ff", residual, x)
        return x


class PreNormTransformerClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
        attention_dropout: float,
        max_seq_len: int,
        target_position: int,
    ) -> None:
        super().__init__()
        self.target_position = target_position
        self.embedding = TokenPositionEmbedding(
            vocab_size=vocab_size,
            d_model=d_model,
            max_seq_len=max_seq_len,
            dropout=dropout,
        )
        self.blocks = nn.ModuleList(
            [
                PreNormBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    attention_dropout=attention_dropout,
                    layer_index=layer_index,
                )
                for layer_index in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, input_ids: torch.Tensor, collect_diagnostics: bool = False) -> ForwardResult:
        diagnostics = init_model_diagnostics(enabled=collect_diagnostics)
        x = self.embedding(input_ids)

        if diagnostics is not None:
            diagnostics.layer_summaries.append(("input", x.detach().float().cpu()))

        for layer_index, block in enumerate(self.blocks):
            x = block(x, diagnostics=diagnostics)
            if diagnostics is not None:
                diagnostics.layer_summaries.append((f"layer_{layer_index:02d}", x.detach().float().cpu()))

        logits = self.classifier(self.final_norm(x[:, self.target_position]))
        return ForwardResult(logits=logits, diagnostics=diagnostics)

