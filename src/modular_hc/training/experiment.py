from __future__ import annotations

from modular_hc.data import build_modular_addition_dataloaders
from modular_hc.models import (
    HyperConnectionsTransformerClassifier,
    ManifoldConstrainedHyperConnectionsTransformerClassifier,
    PreNormTransformerClassifier,
)
from modular_hc.training.trainer import Trainer
from modular_hc.utils import ensure_dir, resolve_device, seed_everything


def build_model(cfg, metadata):
    model_name = str(cfg.model.name)
    common_kwargs = {
        "vocab_size": metadata.vocab_size,
        "num_classes": metadata.num_classes,
        "d_model": int(cfg.model.d_model),
        "num_layers": int(cfg.model.num_layers),
        "num_heads": int(cfg.model.num_heads),
        "mlp_ratio": float(cfg.model.mlp_ratio),
        "dropout": float(cfg.model.dropout),
        "attention_dropout": float(cfg.model.attention_dropout),
        "max_seq_len": int(cfg.model.max_seq_len),
        "target_position": int(metadata.target_position),
    }
    if model_name == "prenorm_transformer":
        return PreNormTransformerClassifier(**common_kwargs)
    if model_name == "hyper_connections_transformer":
        return HyperConnectionsTransformerClassifier(
            **common_kwargs,
            num_streams=int(cfg.model.hc.num_streams),
            dynamic_scale=float(cfg.model.hc.dynamic_scale),
            base_scale=float(cfg.model.hc.base_scale),
            final_readout=str(cfg.model.hc.final_readout),
        )
    if model_name == "manifold_constrained_hyper_connections_transformer":
        return ManifoldConstrainedHyperConnectionsTransformerClassifier(
            **common_kwargs,
            num_streams=int(cfg.model.hc.num_streams),
            dynamic_scale=float(cfg.model.hc.dynamic_scale),
            base_scale=float(cfg.model.hc.base_scale),
            final_readout=str(cfg.model.hc.final_readout),
            sinkhorn_iters=int(cfg.model.hc.sinkhorn_iters),
            sinkhorn_temperature=float(cfg.model.hc.sinkhorn_temperature),
            sinkhorn_eps=float(cfg.model.hc.sinkhorn_eps),
            identity_init_bias=float(cfg.model.hc.identity_init_bias),
        )
    raise ValueError(f"Unknown model name: {model_name}")


def run_experiment(cfg):
    seed_everything(int(cfg.seed))
    device = resolve_device(str(cfg.device))
    ensure_dir(cfg.output_dir)

    loaders, metadata = build_modular_addition_dataloaders(cfg)
    cfg.model.vocab_size = metadata.vocab_size
    cfg.model.num_classes = metadata.num_classes

    model = build_model(cfg, metadata)
    trainer = Trainer(
        cfg=cfg,
        model=model,
        loaders=loaders,
        device=device,
    )
    return trainer.fit()
