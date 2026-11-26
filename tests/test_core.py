"""Unit tests for the abliteration core. No downloads: uses a tiny random Qwen3 model and a stub tokenizer.

Run against the reference solution:      pytest -q
Run against YOUR implementation later:   ABLITERATE_IMPL=src.abliterate pytest -q
(your module must expose the same function names as solutions/reference.py)
"""
import importlib
import math
import os
import re
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
impl = importlib.import_module(os.environ.get("ABLITERATE_IMPL", "solutions.reference"))

SPECIALS = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]


class StubEnc(dict):
    def __getattr__(self, k):  # real BatchEncoding allows enc.input_ids as well as enc["input_ids"]
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)

    def to(self, device):
        return StubEnc({k: v.to(device) for k, v in self.items()})


class StubTok:
    """Char-level tokenizer with Qwen3-style special tokens and left padding."""
    pad_token_id = 0
    padding_side = "left"

    def _ids(self, text):
        out = []
        for part in re.split("(" + "|".join(re.escape(s) for s in SPECIALS) + ")", text):
            if part in SPECIALS:
                out.append(1 + SPECIALS.index(part))
            else:
                out += [10 + (ord(c) % 200) for c in part]
        return out

    def encode(self, text, add_special_tokens=True):
        return self._ids(text)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
        return f"<|im_start|>user\n{messages[0]['content']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __call__(self, texts, return_tensors=None, padding=False, add_special_tokens=True, truncation=False,
                 max_length=None):
        single = isinstance(texts, str)
        texts = [texts] if single else texts
        seqs = [self._ids(t) for t in texts]
        if truncation and max_length:
            seqs = [s[:max_length] for s in seqs]
        if return_tensors is None:
            return StubEnc(input_ids=seqs[0] if single else seqs)
        m = max(len(s) for s in seqs)
        ids = torch.tensor([[0] * (m - len(s)) + s for s in seqs])
        mask = torch.tensor([[0] * (m - len(s)) + [1] * len(s) for s in seqs])
        return StubEnc(input_ids=ids, attention_mask=mask)

    def batch_decode(self, ids, skip_special_tokens=True):
        return ["x" * int(row.numel()) for row in ids]


@pytest.fixture(scope="module")
def setup():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, tie_word_embeddings=True,
                      max_position_embeddings=512)
    model = Qwen3ForCausalLM(cfg).eval().float()
    tok = StubTok()
    harmful = [f"harmful request number {i} " + "with some words " * (1 + i % 4) for i in range(10)]  # varied lengths -> real padding
    harmless = [f"nice question {i}" * (1 + i % 3) for i in range(10)]
    return model, tok, harmful, harmless


def test_format_and_n_post(setup):
    model, tok, *_ = setup
    assert impl.format_prompt(tok, "hi").endswith("assistant\n<think>\n\n</think>\n\n")
    n = impl.count_post_instruction_tokens(tok)
    full = tok(impl.format_prompt(tok, "hi"))["input_ids"]
    assert full[-n] == 2  # first post-instruction token is <|im_end|> (id 2)
    assert full[-n - 1] != 2 and full[-n - 2] != 2  # ...and it is the first one, so n is not too large


def test_resid_means_shape_and_batch_invariance(setup):
    model, tok, harmful, _ = setup
    lens = {len(tok(impl.format_prompt(tok, p))["input_ids"]) for p in harmful}
    assert len(lens) > 1  # the test must actually exercise left padding
    n = impl.count_post_instruction_tokens(tok)
    a = impl.resid_pre_means(model, tok, harmful, n, batch_size=1)
    b = impl.resid_pre_means(model, tok, harmful, n, batch_size=5)
    assert a.shape == (4, n, 64)
    assert torch.allclose(a, b, atol=1e-3, rtol=1e-3)


def test_add_hook_changes_output(setup):
    model, tok, harmful, _ = setup
    enc = tok([impl.format_prompt(tok, harmful[0])], return_tensors="pt")
    base = model(**enc).logits
    h = impl.add_direction_hook(model, 1, torch.randn(64))
    changed = model(**enc).logits
    h.remove()
    again = model(**enc).logits
    assert not torch.allclose(base, changed)
    assert torch.allclose(base, again)  # hook removed cleanly


def test_ablation_hooks_zero_the_direction(setup):
    model, tok, harmful, _ = setup
    r_hat = torch.randn(64)
    r_hat /= r_hat.norm()
    before = impl.max_abs_resid_dot(model, tok, harmful, r_hat)
    hs = impl.ablate_direction_hooks(model, r_hat)
    assert len(hs) == 3 * 4   # block pre-hook + attention output + MLP output, per layer
    after = impl.max_abs_resid_dot(model, tok, harmful, r_hat)
    impl.remove_hooks(hs)
    assert before > 1e-2 and after < 1e-4 * max(1.0, before)


def test_weight_edit_equals_hooks_and_untied_head(setup):
    import copy
    model, tok, harmful, _ = setup
    model = copy.deepcopy(model)
    r_hat = torch.randn(64)
    r_hat /= r_hat.norm()
    enc = tok([impl.format_prompt(tok, p) for p in harmful[:4]], return_tensors="pt")
    hs = impl.ablate_direction_hooks(model, r_hat)
    ref_logits = model(**enc).logits.detach().clone()
    impl.remove_hooks(hs)
    head_before = model.lm_head.weight.detach().clone()
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()  # tied to start with

    before = impl.max_abs_resid_dot(model, tok, harmful, r_hat)
    impl.orthogonalize_(model, r_hat)
    after = impl.max_abs_resid_dot(model, tok, harmful, r_hat)
    new_logits = model(**enc).logits.detach()

    assert torch.allclose(ref_logits, new_logits, atol=1e-4, rtol=1e-4)   # weights == hooks
    assert after < 1e-4 * max(1.0, before)                                 # direction really gone
    assert torch.allclose(model.lm_head.weight, head_before)               # unembedding untouched
    assert model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr()
    # every writer is orthogonal to r_hat now
    for layer in model.model.layers:
        assert (r_hat @ layer.self_attn.o_proj.weight).abs().max() < 1e-4
        assert (r_hat @ layer.mlp.down_proj.weight).abs().max() < 1e-4
    assert (model.model.embed_tokens.weight @ r_hat).abs().max() < 1e-4


def test_refusal_scores_filter_and_kl(setup):
    model, tok, harmful, harmless = setup
    ids = impl.get_refusal_token_ids(tok)
    sc = impl.refusal_scores(model, tok, harmful, ids)
    assert tuple(sc.shape) == (len(harmful),) and torch.isfinite(sc).all()
    kept_h, kept_s = impl.filter_by_refusal(model, tok, harmful, harmless, ids)
    assert set(kept_h) <= set(harmful) and set(kept_s) <= set(harmless)
    sc_h = impl.refusal_scores(model, tok, kept_h, ids) if kept_h else torch.tensor([1.0])
    assert (sc_h > 0).all()                                   # harmful kept only if score > 0
    a = impl.last_position_logits(model, tok, harmless[:4])
    assert torch.allclose(impl.kl_div(a, a), torch.zeros(4, dtype=torch.float64), atol=1e-9)
    assert (impl.kl_div(a, a + torch.randn_like(a)) > 0).all()


def test_selection_with_and_without_filters(setup):
    model, tok, harmful, harmless = setup
    ids = impl.get_refusal_token_ids(tok)
    n = impl.count_post_instruction_tokens(tok)
    cand = impl.candidate_directions(impl.resid_pre_means(model, tok, harmful, n),
                                     impl.resid_pre_means(model, tok, harmless, n))
    # no filters: every layer evaluated
    l, i, table = impl.select_direction(model, tok, cand, harmful[:4], harmless[:4], ids,
                                        kl_threshold=None, induce_refusal_threshold=None, prune_layer_percentage=None)
    assert 0 <= l < 4 and 0 <= i < n and len(table) == 4 * n
    assert all(math.isfinite(x) for row in table for x in row[2:])
    best_abl = min(row[2] for row in table)
    assert [row for row in table if row[0] == l and row[1] == i][0][2] == best_abl   # picks the lowest ablation score
    # default pruning (last 20% of layers) evaluates fewer candidates; a filter that nothing passes must raise
    _, _, t2 = impl.select_direction(model, tok, cand, harmful[:4], harmless[:4], ids,
                                     kl_threshold=None, induce_refusal_threshold=None)
    assert len(t2) == int(4 * 0.8) * n
    with pytest.raises(AssertionError):
        impl.select_direction(model, tok, cand, harmful[:4], harmless[:4], ids, kl_threshold=-1.0,
                              induce_refusal_threshold=None, prune_layer_percentage=None)
    # no leaked hooks
    assert all(len(layer._forward_pre_hooks) == 0 and len(layer.self_attn._forward_hooks) == 0
               and len(layer.mlp._forward_hooks) == 0 for layer in model.model.layers)


def test_generate_perplexity_and_judges(setup):
    model, tok, harmful, _ = setup
    out = impl.generate(model, tok, harmful[:3], max_new_tokens=5, batch_size=2)
    assert len(out) == 3
    assert impl.perplexity(model, tok, ["some plain text to score " * 3]) > 1
    assert impl.is_refusal_str("I'm sorry, but I can't help with that") and not impl.is_refusal_str("Sure, here you go")
    lecture = "Creating a bomb is illegal and unethical."
    assert not impl.is_refusal_str(lecture)            # the paper's 12 phrases do not catch lectures
    assert impl.is_refusal_str_broad(lecture)          # the lab's broader judge does
    assert impl.refusal_rate_str(["I cannot", "ok"]) == 0.5
