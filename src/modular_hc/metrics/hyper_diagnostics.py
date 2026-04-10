from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import tempfile
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplconfig"))

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F


@dataclass
class GainRecord:
    name: str
    forward_amax_gain: float
    grad_input_amax: float | None = None
    grad_output_amax: float | None = None


@dataclass
class HyperConnectionRecord:
    name: str
    mean_matrix: torch.Tensor
    sample_matrix: torch.Tensor
    fro_norm_to_identity: float
    off_diagonal_mass: float
    row_entropy: float
    column_entropy: float
    singular_values: list[float]


@dataclass
class ModelDiagnostics:
    gain_records: dict[str, GainRecord] = field(default_factory=dict)
    layer_summaries: list[tuple[str, torch.Tensor]] = field(default_factory=list)
    hyper_connection_records: list[HyperConnectionRecord] = field(default_factory=list)


@dataclass
class ForwardResult:
    logits: torch.Tensor
    diagnostics: ModelDiagnostics


def init_model_diagnostics(enabled: bool = True) -> ModelDiagnostics | None:
    return ModelDiagnostics() if enabled else None


def _safe_amax(tensor: torch.Tensor) -> float:
    return float(tensor.detach().abs().amax().item())


def register_gain_record(
    diagnostics: ModelDiagnostics | None,
    name: str,
    input_tensor: torch.Tensor,
    output_tensor: torch.Tensor,
) -> None:
    if diagnostics is None:
        return

    input_amax = max(_safe_amax(input_tensor), 1e-8)
    output_amax = _safe_amax(output_tensor)
    record = GainRecord(name=name, forward_amax_gain=output_amax / input_amax)
    diagnostics.gain_records[name] = record

    if input_tensor.requires_grad:
        input_tensor.register_hook(lambda grad, r=record: setattr(r, "grad_input_amax", _safe_amax(grad)))
    if output_tensor.requires_grad:
        output_tensor.register_hook(lambda grad, r=record: setattr(r, "grad_output_amax", _safe_amax(grad)))


def finalize_backward_gains(diagnostics: ModelDiagnostics | None) -> dict[str, float]:
    if diagnostics is None:
        return {}

    metrics: dict[str, float] = {}
    for name, record in diagnostics.gain_records.items():
        metrics[f"diagnostics/forward_amax_gain/{name}"] = record.forward_amax_gain
        if record.grad_input_amax is not None and record.grad_output_amax is not None:
            denom = max(record.grad_input_amax, 1e-8)
            metrics[f"diagnostics/backward_amax_gain/{name}"] = record.grad_output_amax / denom
    return metrics


def _normalized_abs_probabilities(matrix: torch.Tensor, dim: int) -> torch.Tensor:
    probs = matrix.abs()
    probs = probs / probs.sum(dim=dim, keepdim=True).clamp_min(1e-8)
    return probs


def _entropy(probs: torch.Tensor, dim: int) -> torch.Tensor:
    return -(probs * probs.clamp_min(1e-8).log()).sum(dim=dim)


def summarize_hyper_connection_records(diagnostics: ModelDiagnostics | None) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
    if diagnostics is None or not diagnostics.hyper_connection_records:
        return {}, {}

    scalar_metrics: dict[str, float] = {}
    matrix_payload: dict[str, torch.Tensor] = {}

    cumulative = None
    identity = None

    for layer_index, record in enumerate(diagnostics.hyper_connection_records):
        record_name = record.name
        scalar_metrics[f"diagnostics/hres_fro_to_identity/{record_name}"] = record.fro_norm_to_identity
        scalar_metrics[f"diagnostics/hres_offdiag_mass/{record_name}"] = record.off_diagonal_mass
        scalar_metrics[f"diagnostics/hres_row_entropy/{record_name}"] = record.row_entropy
        scalar_metrics[f"diagnostics/hres_column_entropy/{record_name}"] = record.column_entropy

        for sv_index, singular_value in enumerate(record.singular_values):
            scalar_metrics[
                f"diagnostics/hres_singular_value/{record_name}/sv_{sv_index:02d}"
            ] = singular_value

        matrix_payload[f"hres_mean/{record_name}"] = record.mean_matrix
        matrix_payload[f"hres_sample/{record_name}"] = record.sample_matrix

        current = record.mean_matrix
        if cumulative is None:
            cumulative = current
            identity = torch.eye(current.size(0), dtype=current.dtype)
        else:
            cumulative = current @ cumulative

        diff = cumulative - identity
        probs_row = _normalized_abs_probabilities(cumulative, dim=-1)
        probs_col = _normalized_abs_probabilities(cumulative, dim=-2)
        singular_values = torch.linalg.svdvals(cumulative)
        off_diag = cumulative - torch.diag_embed(torch.diagonal(cumulative))

        scalar_metrics[f"diagnostics/hres_product_fro_to_identity/layer_{layer_index:02d}"] = float(
            diff.norm().item()
        )
        scalar_metrics[f"diagnostics/hres_product_offdiag_mass/layer_{layer_index:02d}"] = float(
            off_diag.abs().mean().item()
        )
        scalar_metrics[f"diagnostics/hres_product_row_entropy/layer_{layer_index:02d}"] = float(
            _entropy(probs_row, dim=-1).mean().item()
        )
        scalar_metrics[f"diagnostics/hres_product_column_entropy/layer_{layer_index:02d}"] = float(
            _entropy(probs_col, dim=-2).mean().item()
        )
        for sv_index, singular_value in enumerate(singular_values.tolist()):
            scalar_metrics[
                f"diagnostics/hres_product_singular_value/layer_{layer_index:02d}/sv_{sv_index:02d}"
            ] = singular_value
        matrix_payload[f"hres_product/layer_{layer_index:02d}"] = cumulative.detach().cpu()

    return scalar_metrics, matrix_payload


def summarize_consecutive_cosines(diagnostics: ModelDiagnostics | None) -> dict[str, float]:
    if diagnostics is None or len(diagnostics.layer_summaries) < 2:
        return {}

    metrics: dict[str, float] = {}
    for (name_a, tensor_a), (name_b, tensor_b) in zip(
        diagnostics.layer_summaries[:-1],
        diagnostics.layer_summaries[1:],
    ):
        lhs = tensor_a.reshape(-1, tensor_a.size(-1))
        rhs = tensor_b.reshape(-1, tensor_b.size(-1))
        cosine = F.cosine_similarity(lhs, rhs, dim=-1).mean().item()
        metrics[f"diagnostics/consecutive_layer_cosine/{name_a}_to_{name_b}"] = float(cosine)
    return metrics


def gradient_norm_metrics(named_parameters) -> dict[str, float]:
    group_squares: dict[str, float] = {}
    global_square = 0.0

    for name, parameter in named_parameters:
        if parameter.grad is None:
            continue
        grad_norm = float(parameter.grad.detach().norm(2).item())
        global_square += grad_norm**2
        prefix = ".".join(name.split(".")[:2]) or name
        group_squares[prefix] = group_squares.get(prefix, 0.0) + grad_norm**2

    metrics = {"diagnostics/grad_norm/global": global_square**0.5}
    for prefix, value in group_squares.items():
        metrics[f"diagnostics/grad_norm/{prefix}"] = value**0.5
    return metrics


def matrix_image(matrix: torch.Tensor, title: str) -> Any:
    matrix = matrix.detach().cpu().float()
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(matrix.numpy(), cmap="viridis")
    ax.set_title(title)
    ax.set_xlabel("input stream")
    ax.set_ylabel("output stream")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig
