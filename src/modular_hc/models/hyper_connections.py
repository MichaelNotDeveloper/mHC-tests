from __future__ import annotations

import math

import torch
import torch.nn as nn

from modular_hc.metrics.hyper_diagnostics import (
    ForwardResult,
    HyperConnectionRecord,
    init_model_diagnostics,
    register_gain_record,
)
from modular_hc.models.common import FeedForward, MultiHeadSelfAttention, TokenPositionEmbedding


def _entropy_from_matrix(matrix: torch.Tensor, dim: int) -> torch.Tensor:
    probs = matrix.abs()
    probs = probs / probs.sum(dim=dim, keepdim=True).clamp_min(1e-8)
    return -(probs * probs.clamp_min(1e-8).log()).sum(dim=dim)


def _sinkhorn_project(
    logits: torch.Tensor,
    num_iters: int,
    eps: float,
) -> torch.Tensor:
    matrix = torch.exp(logits - logits.amax(dim=(-2, -1), keepdim=True))
    for _ in range(num_iters):
        matrix = matrix / matrix.sum(dim=-1, keepdim=True).clamp_min(eps)
        matrix = matrix / matrix.sum(dim=-2, keepdim=True).clamp_min(eps)
    return matrix


class DynamicHyperConnection(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_streams: int,
        dynamic_scale: float,
        base_scale: float,
        dropout: float,
        name: str,
        module: nn.Module,
        residual_projection: str = "unconstrained",
        sinkhorn_iters: int = 5,
        sinkhorn_temperature: float = 1.0,
        sinkhorn_eps: float = 1e-6,
        identity_init_bias: float = 0.0,
    ) -> None:
        super().__init__()
        self.name = name
        self.num_streams = num_streams
        self.dynamic_scale = dynamic_scale
        self.base_scale = base_scale
        self.module = module
        self.residual_projection = residual_projection
        self.sinkhorn_iters = sinkhorn_iters
        self.sinkhorn_temperature = sinkhorn_temperature
        self.sinkhorn_eps = sinkhorn_eps
        self.identity_init_bias = identity_init_bias

        self.branch_norm = nn.LayerNorm(d_model)
        self.router_norm = nn.LayerNorm(d_model)
        self.router = nn.Linear(d_model, num_streams * num_streams + 2 * num_streams)
        self.residual_base = nn.Parameter(torch.zeros(num_streams, num_streams))
        self.read_base = nn.Parameter(torch.zeros(num_streams))
        self.write_base = nn.Parameter(torch.zeros(num_streams))
        self.dropout = nn.Dropout(dropout)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        with torch.no_grad():
            self.residual_base.zero_()
            self.read_base.zero_()
            self.write_base.zero_()
            self.read_base[0] = 2.0
            self.write_base[0] = 2.0

            if self.residual_projection == "sinkhorn":
                diagonal = torch.arange(self.num_streams, device=self.residual_base.device)
                self.residual_base[diagonal, diagonal] = self.identity_init_bias

    def _record_hres(self, diagnostics, h_res: torch.Tensor) -> None:
        if diagnostics is None:
            return

        identity = torch.eye(self.num_streams, device=h_res.device, dtype=h_res.dtype)
        diff = h_res - identity
        off_diag = h_res - torch.diag_embed(torch.diagonal(h_res, dim1=-2, dim2=-1))
        row_entropy = _entropy_from_matrix(h_res, dim=-1).mean()
        column_entropy = _entropy_from_matrix(h_res, dim=-2).mean()
        singular_values = torch.linalg.svdvals(h_res.float()).mean(dim=(0, 1))

        batch_index = int(torch.randint(0, h_res.size(0), (1,), device=h_res.device).item())
        token_index = int(torch.randint(0, h_res.size(1), (1,), device=h_res.device).item())

        diagnostics.hyper_connection_records.append(
            HyperConnectionRecord(
                name=self.name,
                mean_matrix=h_res.mean(dim=(0, 1)).detach().cpu(),
                sample_matrix=h_res[batch_index, token_index].detach().cpu(),
                fro_norm_to_identity=float(diff.flatten(-2).norm(dim=-1).mean().item()),
                off_diagonal_mass=float(off_diag.abs().mean().item()),
                row_entropy=float(row_entropy.item()),
                column_entropy=float(column_entropy.item()),
                singular_values=[float(value) for value in singular_values.detach().cpu().tolist()],
            )
        )

    def _build_h_res(self, streams: torch.Tensor, residual_delta: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _, _ = streams.shape
        residual_delta = residual_delta.view(batch_size, seq_len, self.num_streams, self.num_streams)

        if self.residual_projection == "unconstrained":
            identity = torch.eye(self.num_streams, device=streams.device, dtype=streams.dtype)
            return identity + self.base_scale * self.residual_base + (
                self.dynamic_scale * residual_delta / math.sqrt(self.num_streams)
            )

        if self.residual_projection == "sinkhorn":
            logits = self.base_scale * self.residual_base + (
                self.dynamic_scale * residual_delta / math.sqrt(self.num_streams)
            )
            logits = logits / max(self.sinkhorn_temperature, 1e-8)
            return _sinkhorn_project(
                logits=logits,
                num_iters=self.sinkhorn_iters,
                eps=self.sinkhorn_eps,
            )

        raise ValueError(f"Unknown residual projection: {self.residual_projection}")

    def forward(self, streams: torch.Tensor, diagnostics=None) -> torch.Tensor:
        context = streams.mean(dim=2)
        router_out = self.router(self.router_norm(context))
        residual_delta, read_delta, write_delta = torch.split(
            router_out,
            [self.num_streams * self.num_streams, self.num_streams, self.num_streams],
            dim=-1,
        )

        h_res = self._build_h_res(streams, residual_delta=residual_delta)

        read_logits = self.read_base + read_delta
        write_logits = self.write_base + write_delta
        read_weights = torch.softmax(read_logits, dim=-1)
        write_weights = torch.softmax(write_logits, dim=-1)

        branch_input = torch.einsum("bts,btsd->btd", read_weights, streams)
        branch_output = self.module(self.branch_norm(branch_input))
        branch_output = self.dropout(branch_output)

        residual_mixed = torch.einsum("btij,btjd->btid", h_res, streams)
        updated = residual_mixed + write_weights.unsqueeze(-1) * branch_output.unsqueeze(2)

        register_gain_record(diagnostics, self.name, streams.mean(dim=2), updated.mean(dim=2))
        self._record_hres(diagnostics, h_res)
        return updated


class ResidualMixerHyperConnectionsBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
        attention_dropout: float,
        num_streams: int,
        dynamic_scale: float,
        base_scale: float,
        layer_index: int,
        residual_projection: str,
        sinkhorn_iters: int = 5,
        sinkhorn_temperature: float = 1.0,
        sinkhorn_eps: float = 1e-6,
        identity_init_bias: float = 0.0,
    ) -> None:
        super().__init__()
        common_kwargs = {
            "d_model": d_model,
            "num_streams": num_streams,
            "dynamic_scale": dynamic_scale,
            "base_scale": base_scale,
            "dropout": dropout,
            "residual_projection": residual_projection,
            "sinkhorn_iters": sinkhorn_iters,
            "sinkhorn_temperature": sinkhorn_temperature,
            "sinkhorn_eps": sinkhorn_eps,
            "identity_init_bias": identity_init_bias,
        }
        self.attn_hc = DynamicHyperConnection(
            **common_kwargs,
            name=f"layer_{layer_index:02d}_attn",
            module=MultiHeadSelfAttention(d_model=d_model, num_heads=num_heads, dropout=attention_dropout),
        )
        self.ff_hc = DynamicHyperConnection(
            **common_kwargs,
            name=f"layer_{layer_index:02d}_ff",
            module=FeedForward(d_model=d_model, mlp_ratio=mlp_ratio, dropout=dropout),
        )

    def forward(self, streams: torch.Tensor, diagnostics=None) -> torch.Tensor:
        streams = self.attn_hc(streams, diagnostics=diagnostics)
        streams = self.ff_hc(streams, diagnostics=diagnostics)
        return streams


class ResidualMixerHyperConnectionsTransformerClassifier(nn.Module):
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
        num_streams: int,
        dynamic_scale: float,
        base_scale: float,
        final_readout: str = "mean",
        residual_projection: str = "unconstrained",
        sinkhorn_iters: int = 5,
        sinkhorn_temperature: float = 1.0,
        sinkhorn_eps: float = 1e-6,
        identity_init_bias: float = 0.0,
    ) -> None:
        super().__init__()
        self.target_position = target_position
        self.final_readout = final_readout
        self.num_streams = num_streams

        self.embedding = TokenPositionEmbedding(
            vocab_size=vocab_size,
            d_model=d_model,
            max_seq_len=max_seq_len,
            dropout=dropout,
        )
        self.blocks = nn.ModuleList(
            [
                ResidualMixerHyperConnectionsBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    attention_dropout=attention_dropout,
                    num_streams=num_streams,
                    dynamic_scale=dynamic_scale,
                    base_scale=base_scale,
                    layer_index=layer_index,
                    residual_projection=residual_projection,
                    sinkhorn_iters=sinkhorn_iters,
                    sinkhorn_temperature=sinkhorn_temperature,
                    sinkhorn_eps=sinkhorn_eps,
                    identity_init_bias=identity_init_bias,
                )
                for layer_index in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_classes)
        if final_readout == "learned":
            self.final_read_logits = nn.Parameter(torch.zeros(num_streams))
        else:
            self.register_parameter("final_read_logits", None)

    def _collapse_streams(self, streams: torch.Tensor) -> torch.Tensor:
        if self.final_readout == "learned" and self.final_read_logits is not None:
            weights = torch.softmax(self.final_read_logits, dim=0)
            return torch.einsum("s,btsd->btd", weights, streams)
        return streams.mean(dim=2)

    def forward(self, input_ids: torch.Tensor, collect_diagnostics: bool = False) -> ForwardResult:
        diagnostics = init_model_diagnostics(enabled=collect_diagnostics)
        token_states = self.embedding(input_ids)
        streams = token_states.unsqueeze(2).repeat(1, 1, self.num_streams, 1)

        if diagnostics is not None:
            diagnostics.layer_summaries.append(("input", streams.mean(dim=2).detach().float().cpu()))

        for layer_index, block in enumerate(self.blocks):
            streams = block(streams, diagnostics=diagnostics)
            if diagnostics is not None:
                diagnostics.layer_summaries.append(
                    (f"layer_{layer_index:02d}", streams.mean(dim=2).detach().float().cpu())
                )

        summary = self._collapse_streams(streams)
        logits = self.classifier(self.final_norm(summary[:, self.target_position]))
        return ForwardResult(logits=logits, diagnostics=diagnostics)


class HyperConnectionsTransformerClassifier(ResidualMixerHyperConnectionsTransformerClassifier):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs, residual_projection="unconstrained")


class ManifoldConstrainedHyperConnectionsTransformerClassifier(
    ResidualMixerHyperConnectionsTransformerClassifier
):
    def __init__(
        self,
        *args,
        sinkhorn_iters: int = 5,
        sinkhorn_temperature: float = 1.0,
        sinkhorn_eps: float = 1e-6,
        identity_init_bias: float = 4.0,
        **kwargs,
    ) -> None:
        super().__init__(
            *args,
            **kwargs,
            residual_projection="sinkhorn",
            sinkhorn_iters=sinkhorn_iters,
            sinkhorn_temperature=sinkhorn_temperature,
            sinkhorn_eps=sinkhorn_eps,
            identity_init_bias=identity_init_bias,
        )
