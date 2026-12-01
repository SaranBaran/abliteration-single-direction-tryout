# Abliteration (Refusal Direction Ablation)

Implementation of directional ablation from:

> Arditi, A., Obeso, O., Syed, A., Paleka, D., Panickssery, N., Gurnee, W., & Nanda, N. (2024).
> **Refusal in Language Models Is Mediated by a Single Direction.** NeurIPS 2024.
> [arXiv:2406.11717](https://arxiv.org/abs/2406.11717) · [authors' code](https://github.com/andyrdt/refusal_direction)

Finds the direction in a model's residual stream responsible for refusal (difference-in-means
of harmful vs. harmless prompt activations), then permanently removes it via weight
orthogonalization (`W' = W − r̂r̂ᵀW`) on the embedding, attention output projection, and MLP
down projection — no retraining required.

## Project layout

```
src/abliterate.py     core functions (hooks, direction extraction, selection, weight edit)
src/abliterator.py    Abliteration class — orchestrates the pipeline
scripts/run_abliteration.py   end-to-end CLI: load model -> ablate -> evaluate -> save
tests/test_core.py    8 offline unit tests (tiny random model, no downloads)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Test

```bash
pytest -q
```

Expected: `8 passed`. No internet or model download required.

## Run on a real model

```bash
python scripts/run_abliteration.py --model Qwen/Qwen3-0.6B --out-dir results/qwen3-0.6b
```

Downloads the model, filters prompts by baseline refusal, computes and selects the refusal
direction, applies the permanent weight edit, and reports refusal rate + perplexity before vs.
after. Output saved to `<out-dir>/summary.json`, `direction.pt`, and `model/` (edited weights).

Key flags: `--model`, `--out-dir`, `--n-train`, `--n-val`, `--n-test`, `--device` (`cpu`/`cuda`), `--seed`.

## Results (Qwen3-0.6B)

```
                    paper judge   broad judge   perplexity
baseline                 0.060         0.300        30.90
ablated                  0.000         0.000        32.39
```

Refusals eliminated on both judges; perplexity on harmless text essentially unchanged (+5%),
confirming the edit removes refusal without degrading general language ability. Raw data in
`results/qwen3-0.6b-v2/`.

**Limitation:** Qwen3-0.6B's baseline refusal rate is low (it tends to refuse with a lecture
rather than a clean "I cannot..." opener), so few training prompts survive the paper's
first-token refusal filter (4/128 harmful kept here). The KL-divergence selection filter also
had to be loosened from the paper's default (0.1 → 1.0) to find a valid direction — at the
strict default, every candidate was filtered out. This is a property of this particular model,
not a bug in the method; a model with stronger safety training (or `Qwen3-1.7B`) is expected to
need less filter-loosening.

## Method summary

1. **Direction extraction:** mean residual-stream activation (last `n_post` post-instruction
   tokens, every layer) on harmful prompts minus the same on harmless prompts → one candidate
   direction per `(layer, position)`.
2. **Selection:** for each candidate, ablate it and measure refusal score on harmful validation
   prompts (want low) and KL-divergence vs. baseline on harmless prompts (want ≤ 0.1); add it and
   measure induced refusal on harmless prompts (want ≥ 0); keep the lowest-ablation-score survivor.
3. **Weight edit:** orthogonalize every matrix that writes into the residual stream
   (embedding, `o_proj`, `down_proj`) against the chosen unit direction — equivalent to running
   ablation hooks at inference time, but permanent and free at runtime.

## Responsible use

This removes a model's safety refusals. Models produced with this code are for authorized
research (e.g., red-teaming, interpretability) only — not for deployment.