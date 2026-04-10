# mHC-tests

Исследовательский каркас под искусственную задачу modular addition с двумя моделями:

- `PreNorm Transformer`
- `Hyper Connections Transformer`
- `Manifold-Constrained Hyper Connections Transformer`

Что уже включено:

- `src`-layout и конфиги в стиле PyTorch project template
- запуск экспериментов из `ipynb`
- логирование в `wandb`
- метрики loss / accuracy
- диагностика геометрии `H_res`
- композиции `\prod_{i <= l} H_res^i`
- `amax` forward/backward gains
- gradient norms
- cosine similarity соседних hidden states
- логирование средней и случайной `H_res`-матрицы по каждому HC-слою

## Структура

```text
mHC-tests/
  notebooks/
  src/
    configs/
    modular_hc/
  pyproject.toml
  train.py
```

## Установка

```bash
pip install -e .[notebooks]
```

## Запуск из ноутбука

Откройте [notebooks/run_modular_addition.ipynb](/Users/meshaza/Desktop/mHC/mHC-tests/notebooks/run_modular_addition.ipynb) и выберите один из конфигов:

- `src/configs/experiments/prenorm_modular_addition.yaml`
- `src/configs/experiments/hyper_connections_modular_addition.yaml`
- `src/configs/experiments/manifold_hyper_connections_modular_addition.yaml`

## CLI-запуск

```bash
python train.py --config src/configs/experiments/hyper_connections_modular_addition.yaml
```

## Замечания по производительности

- используется `torch.nn.functional.scaled_dot_product_attention`
- можно включить `bf16`, `torch.compile`, `fused AdamW`, `TF32`
- `wandb`-логирование матриц вынесено на отдельный интервал, чтобы не тормозить train loop
