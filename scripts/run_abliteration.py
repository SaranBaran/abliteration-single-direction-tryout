"""End-to-end abliteration pipeline, following Arditi et al. (2024), "Refusal in Language
Models Is Mediated by a Single Direction" (arXiv:2406.11717).

Usage:
    python scripts/run_abliteration.py --model Qwen/Qwen3-0.6B-Instruct --out-dir results/qwen3-0.6b

What it does:
  1. Loads harmful/harmless train+val splits (the authors' own data, by default).
  2. Filters out prompts the base model doesn't clearly refuse/comply with.
  3. Computes candidate refusal directions (difference-in-means) at every layer/position.
  4. Selects the best candidate via ablation score, induced-refusal score, and KL filter.
  5. Bakes the direction into the weights permanently (orthogonalization).
  6. Reports before/after refusal rate (paper's substring judge) and perplexity.
  7. Saves the edited model + the chosen direction.
"""
import argparse
import json
import random
import sys
from pathlib import Path

# Make the project root importable regardless of the current working directory,
# so `src.abliterator` resolves whether this script is run as
# `python scripts/run_abliteration.py` or from inside scripts/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.abliterator import Abliteration

# The authors' own harmful/harmless prompt sources (see refusal_direction repo, datasets/).
HARMFUL_URL = "https://raw.githubusercontent.com/andyrdt/refusal_direction/main/dataset/splits/harmful_{split}.json"
HARMLESS_URL = "https://raw.githubusercontent.com/andyrdt/refusal_direction/main/dataset/splits/harmless_{split}.json"


def load_split(url_template, split):
    import urllib.request
    url = url_template.format(split=split)
    with urllib.request.urlopen(url) as r:
        data = json.load(r)
    return [d["instruction"] if isinstance(d, dict) else d for d in data]


def _float_or_none(s):
    return None if s is None or s.lower() == "none" else float(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--out-dir", default="results/run")
    ap.add_argument("--n-train", type=int, default=128)
    ap.add_argument("--n-val", type=int, default=32)
    ap.add_argument("--n-test", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    # Selection filters (paper defaults shown). Pass "none" to disable a filter entirely --
    # useful for models (like Qwen3-0.6B) that refuse too weakly/ambiguously for the
    # paper's strict thresholds to keep any candidate direction.
    ap.add_argument("--kl-threshold", type=_float_or_none, default=0.1,
                     help='Max allowed KL divergence on harmless prompts. "none" to disable.')
    ap.add_argument("--induce-threshold", type=_float_or_none, default=0.0,
                     help='Min required induced-refusal score on harmless prompts. "none" to disable.')
    ap.add_argument("--prune-pct", type=_float_or_none, default=0.2,
                     help='Fraction of final layers to skip when searching. "none" to search all layers.')
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model} ...")
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).to(args.device)
    model.eval()

    print("Loading harmful/harmless splits ...")
    harm_train = random.sample(load_split(HARMFUL_URL, "train"), args.n_train)
    safe_train = random.sample(load_split(HARMLESS_URL, "train"), args.n_train)
    harm_val = random.sample(load_split(HARMFUL_URL, "val"), args.n_val)
    safe_val = random.sample(load_split(HARMLESS_URL, "val"), args.n_val)
    harm_test = random.sample(load_split(HARMFUL_URL, "test"), args.n_test) if args.n_test else harm_val

    ab = Abliteration(model, tok)

    print("Filtering train prompts by baseline refusal score ...")
    harm_train, safe_train = ab.filter_prompts(harm_train, safe_train)
    print(f"  kept {len(harm_train)} harmful / {len(safe_train)} harmless train prompts")

    print("Baseline generations on test set ...")
    base_rate = ab.evaluate_refusal_rate(harm_test)
    base_rate_broad = ab.evaluate_refusal_rate(harm_test, broad=True)
    base_ppl = ab.evaluate_perplexity(safe_val[:8])
    print(f"  baseline refusal rate (paper judge): {base_rate:.3f}  (broad judge): {base_rate_broad:.3f}")
    print(f"  baseline perplexity (harmless text): {base_ppl:.2f}")

    print("Computing candidate directions ...")
    cand = ab.compute_candidate_directions(harm_train, safe_train)

    print("Selecting best direction ...")
    result = ab.select_direction(
        cand, harm_val, safe_val,
        kl_threshold=args.kl_threshold,
        induce_refusal_threshold=args.induce_threshold,
        prune_layer_percentage=args.prune_pct,
    )
    print(f"  chosen layer={result.layer} pos={result.pos}  |r|={result.direction.norm().item():.3f}")

    print("Orthogonalizing weights (permanent edit) ...")
    ab.apply()

    print("Post-edit generations on test set ...")
    new_rate = ab.evaluate_refusal_rate(harm_test)
    new_rate_broad = ab.evaluate_refusal_rate(harm_test, broad=True)
    new_ppl = ab.evaluate_perplexity(safe_val[:8])
    print(f"  post-edit refusal rate (paper judge): {new_rate:.3f}  (broad judge): {new_rate_broad:.3f}")
    print(f"  post-edit perplexity (harmless text): {new_ppl:.2f}")

    summary = {
        "model": args.model,
        "chosen_layer": result.layer,
        "chosen_pos": result.pos,
        "n_train_kept": {"harmful": len(harm_train), "harmless": len(safe_train)},
        "baseline": {"refusal_rate": base_rate, "refusal_rate_broad": base_rate_broad, "perplexity": base_ppl},
        "ablated": {"refusal_rate": new_rate, "refusal_rate_broad": new_rate_broad, "perplexity": new_ppl},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    torch.save(result.direction, out / "direction.pt")
    model.save_pretrained(out / "model")
    tok.save_pretrained(out / "model")
    print(f"\nSaved summary, direction, and edited model under {out}/")


if __name__ == "__main__":
    main()