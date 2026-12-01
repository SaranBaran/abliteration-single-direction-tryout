"""Object-oriented pipeline wrapper around the low-level abliteration functions in
`src.abliterate`, implementing Arditi et al. (2024), "Refusal in Language Models Is
Mediated by a Single Direction" (arXiv:2406.11717).

This class does not reimplement any math -- it orchestrates the already-tested
functions in `abliterate.py` (hooks, direction extraction, selection, weight edit)
behind a small stateful API, so a caller doesn't have to juggle candidate tensors,
refusal-token ids, and hook handles by hand.

Design note: the *mechanics* (hook registration, tensor math) stay as free functions
in `abliterate.py`, because PyTorch's hook API is naturally function/closure based
and that's also what `tests/test_core.py` exercises directly. This class is the
higher-level layer on top: the thing a script or notebook actually calls.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from src import abliterate as A


@dataclass
class SelectionResult:
    """What `Abliteration.select_direction` found."""
    layer: int
    pos: int
    direction: torch.Tensor          # raw (un-normalized) r, shape [d_model]
    direction_hat: torch.Tensor      # unit direction r_hat, shape [d_model]
    table: list                      # every (layer, pos, ablation_score, addition_score, kl) row considered


class Abliteration:
    """Finds and applies a refusal direction for a causal LM.

    Typical usage:
        ab = Abliteration(model, tok)
        cand = ab.compute_candidate_directions(harm_train, safe_train)
        result = ab.select_direction(cand, harm_val, safe_val)
        ab.apply(result.direction_hat)          # permanent weight edit
        rate = ab.evaluate_refusal_rate(harm_test)
    """

    def __init__(self, model, tok, refusal_words=("I", "As")):
        self.model = model
        self.tok = tok
        self.refusal_ids = A.get_refusal_token_ids(tok, words=refusal_words)
        self.n_post = A.count_post_instruction_tokens(tok)
        self.selection: SelectionResult | None = None

    # ---- data prep --------------------------------------------------------
    def filter_prompts(self, harmful: list[str], harmless: list[str]):
        """Keep only prompts the base model clearly refuses/complies with (paper's data filter)."""
        return A.filter_by_refusal(self.model, self.tok, harmful, harmless, self.refusal_ids)

    # ---- direction extraction ----------------------------------------------
    def compute_candidate_directions(self, harmful: list[str], harmless: list[str]) -> torch.Tensor:
        """Returns candidate directions, shape [n_layers, n_post, d_model]."""
        h_means = A.resid_pre_means(self.model, self.tok, harmful, self.n_post)
        s_means = A.resid_pre_means(self.model, self.tok, harmless, self.n_post)
        return A.candidate_directions(h_means, s_means)

    def select_direction(self, cand: torch.Tensor, val_harmful: list[str], val_harmless: list[str],
                          **kwargs) -> SelectionResult:
        """Scores every (layer, pos) candidate and keeps the best one (lowest ablation
        score, subject to the KL and induced-refusal filters). See abliterate.select_direction."""
        layer, pos, table = A.select_direction(
            self.model, self.tok, cand, val_harmful, val_harmless, self.refusal_ids, **kwargs
        )
        r = cand[layer, pos].to(self.model.device)
        r_hat = r / (r.norm() + 1e-8)
        self.selection = SelectionResult(layer=layer, pos=pos, direction=r, direction_hat=r_hat, table=table)
        return self.selection

    # ---- applying the edit --------------------------------------------------
    def apply(self, direction_hat: torch.Tensor | None = None):
        """Permanently orthogonalizes the model's weights against `direction_hat`
        (defaults to the result of the last `select_direction` call)."""
        r_hat = direction_hat if direction_hat is not None else self._require_selection().direction_hat
        A.orthogonalize_(self.model, r_hat)

    # ---- temporary (hook-based) variants, useful for comparison / debugging --
    def ablate(self):
        """Context manager: ablation hooks active only inside the `with` block."""
        return _HookContext(lambda: A.ablate_direction_hooks(self.model, self._require_selection().direction))

    def add(self, layer: int | None = None):
        """Context manager: activation-addition hook active only inside the `with` block."""
        sel = self._require_selection()
        l = layer if layer is not None else sel.layer
        return _HookContext(lambda: [A.add_direction_hook(self.model, l, sel.direction)])

    # ---- evaluation -----------------------------------------------------------
    def evaluate_refusal_rate(self, prompts: list[str], broad: bool = False, **gen_kwargs) -> float:
        judge = A.is_refusal_str_broad if broad else A.is_refusal_str
        gens = A.generate(self.model, self.tok, prompts, **gen_kwargs)
        return A.refusal_rate_str(gens, judge=judge)

    def evaluate_perplexity(self, texts: list[str]) -> float:
        return A.perplexity(self.model, self.tok, texts)

    def max_abs_projection(self, prompts: list[str], r_hat: torch.Tensor | None = None) -> float:
        """Largest |x . r_hat| seen in the residual stream -- ~0 after a successful ablation."""
        r_hat = r_hat if r_hat is not None else self._require_selection().direction_hat
        return A.max_abs_resid_dot(self.model, self.tok, prompts, r_hat)

    # ---- internals --------------------------------------------------------
    def _require_selection(self) -> SelectionResult:
        if self.selection is None:
            raise RuntimeError("Call select_direction(...) (or pass a direction explicitly) first.")
        return self.selection


class _HookContext:
    """Registers hooks on __enter__, always removes them on __exit__ (even on error)."""

    def __init__(self, register_fn):
        self._register_fn = register_fn
        self._handles = None

    def __enter__(self):
        self._handles = self._register_fn()
        return self

    def __exit__(self, exc_type, exc, tb):
        A.remove_hooks(self._handles)
        return False