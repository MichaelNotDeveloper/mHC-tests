from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True)
class ModularAdditionMetadata:
    vocab_size: int
    num_classes: int
    bos_token_id: int
    plus_token_id: int
    equals_token_id: int
    target_position: int


class ModularAdditionDataset(Dataset):
    def __init__(self, modulus: int, size: int, seed: int) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        a = torch.randint(0, modulus, (size,), generator=generator)
        b = torch.randint(0, modulus, (size,), generator=generator)
        bos_token_id = modulus
        plus_token_id = modulus + 1
        equals_token_id = modulus + 2

        self.inputs = torch.stack(
            [
                torch.full_like(a, bos_token_id),
                a,
                torch.full_like(a, plus_token_id),
                b,
                torch.full_like(a, equals_token_id),
            ],
            dim=1,
        )
        self.labels = (a + b) % modulus

    def __len__(self) -> int:
        return self.labels.size(0)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.inputs[index],
            "labels": self.labels[index],
        }


def _make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    persistent_workers: bool,
    prefetch_factor: int,
) -> DataLoader:
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = persistent_workers
        loader_kwargs["prefetch_factor"] = prefetch_factor
    return DataLoader(dataset, **loader_kwargs)


def build_modular_addition_dataloaders(cfg) -> tuple[dict[str, DataLoader], ModularAdditionMetadata]:
    modulus = int(cfg.data.modulus)
    train_dataset = ModularAdditionDataset(modulus=modulus, size=int(cfg.data.train_size), seed=int(cfg.seed))
    val_dataset = ModularAdditionDataset(modulus=modulus, size=int(cfg.data.val_size), seed=int(cfg.seed) + 1)
    test_dataset = ModularAdditionDataset(
        modulus=modulus,
        size=int(cfg.data.test_size),
        seed=int(cfg.seed) + 2,
    )

    loaders = {
        "train": _make_loader(
            train_dataset,
            batch_size=int(cfg.data.batch_size),
            shuffle=True,
            num_workers=int(cfg.data.num_workers),
            pin_memory=bool(cfg.data.pin_memory),
            persistent_workers=bool(cfg.data.persistent_workers),
            prefetch_factor=int(cfg.data.prefetch_factor),
        ),
        "val": _make_loader(
            val_dataset,
            batch_size=int(cfg.data.eval_batch_size),
            shuffle=False,
            num_workers=int(cfg.data.num_workers),
            pin_memory=bool(cfg.data.pin_memory),
            persistent_workers=bool(cfg.data.persistent_workers),
            prefetch_factor=int(cfg.data.prefetch_factor),
        ),
        "test": _make_loader(
            test_dataset,
            batch_size=int(cfg.data.eval_batch_size),
            shuffle=False,
            num_workers=int(cfg.data.num_workers),
            pin_memory=bool(cfg.data.pin_memory),
            persistent_workers=bool(cfg.data.persistent_workers),
            prefetch_factor=int(cfg.data.prefetch_factor),
        ),
    }

    metadata = ModularAdditionMetadata(
        vocab_size=modulus + 3,
        num_classes=modulus,
        bos_token_id=modulus,
        plus_token_id=modulus + 1,
        equals_token_id=modulus + 2,
        target_position=int(cfg.data.seq_length) - 1,
    )
    return loaders, metadata

