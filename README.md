# abliteration-lab

Self-paced lab to learn **weight abliteration** from first principles, based on
*Refusal in Language Models Is Mediated by a Single Direction* (Arditi et al., NeurIPS 2024, [arXiv:2406.11717](https://arxiv.org/abs/2406.11717)).
You implement difference-in-means, activation addition, directional ablation, direction selection and weight
orthogonalization in plain PyTorch + Hugging Face `transformers`, on Qwen3-0.6B (free Colab T4).

The pipeline follows the authors' code ([andyrdt/refusal_direction](https://github.com/andyrdt/refusal_direction)): same data splits and sampling, refusal-score data filtering,
KL/steering/ablation-based direction selection, paper-style ablation hook placement, and weight orthogonalization.
The notebook's intro table lists every place where the lab deliberately differs (e.g. 64 vs 512 new tokens, untying tied embeddings, WikiText perplexity as a capability proxy).

Purpose: safety-evaluation research (e.g. stress-testing agent sandboxes with a non-refusing "attacker" model and checking
that model's capability). Run it only on open-weights models you run locally; do not publish abliterated checkpoints.

## Layout
```
notebooks/abliteration_lab.ipynb   the assignment (Colab): TODOs + self-checks + write-up
solutions/reference.py             reference solution (peek only after trying)
src/abliterate.py                  YOUR code: port your finished notebook functions here
tests/test_core.py                 offline unit tests (tiny random Qwen3 + stub tokenizer, no downloads)
results/                           direction.pt + summary.json produced by the notebook (no weights!)
```

## Workflow: learn in Colab, carry it to GitHub
1. Open the notebook in Colab (`File → Open notebook → GitHub`, or upload it), `File → Save a copy in Drive`, select a T4 GPU.
2. Finish Parts 0–4, answer Part 6.
3. `File → Save a copy in GitHub` → this repo, path `notebooks/abliteration_lab.ipynb` (clear outputs first).
4. Port your functions into `src/abliterate.py`, then verify offline:
   ```bash
   pip install -r requirements.txt
   pytest -q                                   # reference solution (sanity: should be 8 passed)
   ABLITERATE_IMPL=src.abliterate pytest -q    # your implementation
   ```
5. Next: change `MODEL_ID` to a larger model and compare layer choice, refusal rates and capability loss.
