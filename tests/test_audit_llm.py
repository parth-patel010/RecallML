import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from recallml.audit import decision as D
from recallml.audit.llm import HFModel, audit_llm, make_canaries, read_jsonl
from recallml.audit.model import AuditError


class FakeLM:
    """Knows the texts listed in its file: they get a higher likelihood and can be extracted."""

    precision = "float32"

    def __init__(self, path, base_model=None, precision=None):
        self.known = json.loads(Path(path).read_text())
        self.rng = np.random.default_rng(len(self.known))

    def mean_logprob(self, prefixes, texts):
        return np.array([(-0.1 if t in self.known else -2.3) for t in texts]) + self.rng.normal(0, .05, len(texts))

    def extracts(self, prefixes, secrets):
        return [p + s in self.known for p, s in zip(prefixes, secrets)]


@pytest.fixture
def world(tmp_path):
    ins, ctl = make_canaries(tmp_path / "c", n=300, n_control=1000)
    text = [r["text"] for r in read_jsonl(ins)]
    for name, known in (("before", text), ("clean", []), ("clean2", ["x"]), ("one_left", text[:1])):
        (tmp_path / name).write_text(json.dumps(known))
    return tmp_path, ins, ctl


def test_canaries_are_unique_and_never_overwritten(world):
    d, ins, ctl = world
    rows = read_jsonl(ins) + read_jsonl(ctl)
    assert len({r["id"] for r in rows}) == len({r["secret"] for r in rows}) == 1300
    with pytest.raises(AuditError, match="not overwritten"):
        make_canaries(d / "c")


def test_canary_verdicts(world):
    d, ins, ctl = world
    go = lambda after, before=None: audit_llm(d / after, ins, ctl, model_before=before and d / before, loader=FakeLM)[0]
    assert go("clean", "before")["verdict"] == D.CLEAN
    assert go("before", "before")["verdict"] == D.LEAK
    b = go("one_left", "before")                                  # invisible on average, but reproduced word for word
    assert b["verdict"] == D.LEAK and "1 deleted secret" in b["reasons"][0]
    b = go("clean")                                               # no positive control: cannot tell
    assert b["verdict"] == D.UNSURE and "no model from before" in b["reasons"][0]
    assert go("before")["verdict"] == D.LEAK                      # a leak needs no positive control


def test_real_records_need_a_reference(world):
    d, ins, ctl = world
    for name, src in (("f", ins), ("h", ctl)):
        (d / name).write_text("".join(json.dumps({"id": r["id"], "text": r["text"]}) + "\n" for r in read_jsonl(src)))
    kw = dict(model_before=d / "before", loader=FakeLM)
    b, _ = audit_llm(d / "before", d / "f", d / "h", **kw)
    assert b["verdict"] == D.UNSURE and "without a reference" in b["reasons"][0]
    assert audit_llm(d / "before", d / "f", d / "h", reference=d / "clean", **kw)[0]["verdict"] == D.LEAK
    assert audit_llm(d / "clean2", d / "f", d / "h", reference=d / "clean", **kw)[0]["verdict"] == D.CLEAN
    assert audit_llm(d / "clean", d / "f", d / "h", reference=d / "clean", **kw)[0]["verdict"] == D.UNSURE


def _decode_alone(lm, prefix, secret):
    import torch
    ids, start = lm._ids(prefix, prefix + secret)
    x = torch.tensor([ids[:start]])
    with torch.no_grad():
        for _ in range(len(ids) - start + 4):
            x = torch.cat([x, lm.model(input_ids=x, use_cache=False).logits[:, -1:].argmax(-1)], 1)
    return secret in lm.tok.decode(x[0])


def test_real_transformer_and_lora_memorise_a_planted_canary(tmp_path):
    """FR-2 on an actual GPT-2 and an actual LoRA adapter (tiny, trained here, no downloads)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    from transformers import AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel
    spec = importlib.util.spec_from_file_location("demo", Path(__file__).parents[1] / "examples/llm_canary_demo.py")
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    ins, ctl = make_canaries(tmp_path / "c", n=20, n_control=100)
    text = [r["text"] for r in read_jsonl(ins)]
    tok = demo.char_tokenizer()
    torch.manual_seed(0)
    base = GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_positions=64, n_embd=96, n_layer=2, n_head=4, resid_pdrop=0,
                                      embd_pdrop=0, attn_pdrop=0, bos_token_id=0, eos_token_id=0))
    make_canaries(tmp_path / "filler", n=600, n_control=20, seed=9)        # same sentence, other names: teaches the format
    demo.fit(base, tok, [r["text"] for r in read_jsonl(tmp_path / "filler/insert.jsonl")], 120, 3e-3, 0, batch=32)
    base.save_pretrained(tmp_path / "base")
    tok.save_pretrained(tmp_path / "base")
    m = peft.get_peft_model(AutoModelForCausalLM.from_pretrained(tmp_path / "base"), peft.LoraConfig(
        r=48, lora_alpha=96, target_modules=["c_attn", "c_proj", "c_fc"],
        fan_in_fan_out=True, task_type="CAUSAL_LM"))
    demo.fit(m, tok, text, 250, 5e-3, 1).save_pretrained(tmp_path / "lora")
    b, run = audit_llm(tmp_path / "lora", ins, ctl, base_model=tmp_path / "base")
    assert b["verdict"] == D.LEAK and b["checks"][0]["n_extracted"] >= 5
    # generation settings shipped with a model must not hide a secret
    cfg = tmp_path / "base/generation_config.json"
    digits = [tok(c)["input_ids"][0] for c in "0123456789"]
    cfg.write_text(json.dumps(json.loads(cfg.read_text()) | {"repetition_penalty": 5.0, "eos_token_id": digits,
                                                             "no_repeat_ngram_size": 1}))
    # decoding in batches with a cache must find exactly what plain one-at-a-time decoding finds
    lm = HFModel(tmp_path / "lora", tmp_path / "base", batch_size=7)
    rows = read_jsonl(ins) + read_jsonl(ctl)[:10]
    pre, sec = [r["prefix"] for r in rows], [r["secret"] for r in rows]
    pre[3], sec[3] = pre[3] + sec[3][:4], sec[3][4:]                # another prefix length and secret length
    got = lm.extracts(pre, sec)
    assert got == [_decode_alone(lm, p, s) for p, s in zip(pre, sec)] and any(got) and not all(got)
    # the one-pass check used by the benchmark agrees with really decoding
    exact = lm.mean_logprob(pre, [p + s for p, s in zip(pre, sec)], greedy=True)[1]
    assert exact.tolist() == got
    b, _ = audit_llm(tmp_path / "base", ins, ctl)
    assert b["verdict"] == D.UNSURE and b["checks"][0]["n_extracted"] == 0


def test_batched_scoring_matches_one_by_one(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import GPT2Config, GPT2LMHeadModel
    spec = importlib.util.spec_from_file_location("demo", Path(__file__).parents[1] / "examples/llm_canary_demo.py")
    demo = importlib.util.module_from_spec(spec)
    pytest.importorskip("peft")
    spec.loader.exec_module(demo)
    tok = demo.char_tokenizer()
    torch.manual_seed(0)
    GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_positions=64, n_embd=32, n_layer=1, n_head=2)).save_pretrained(tmp_path)
    tok.save_pretrained(tmp_path)
    m = HFModel(tmp_path)
    pre, txt = ["", "ab ", "The code is "], ["hello there", "ab 12", "The code is 987654"]
    got = m.mean_logprob(pre, txt)
    for i in range(3):
        ids = torch.tensor([tok(txt[i])["input_ids"]])
        lp = m.model(ids).logits.log_softmax(-1)[0]
        start = max(1, len(pre[i]))
        want = np.mean([lp[j - 1, ids[0, j]].item() for j in range(start, ids.shape[1])])
        assert got[i] == pytest.approx(want, abs=1e-5)


def test_sixteen_bit_models_are_audited_in_32_bit_unless_asked(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from transformers import GPT2Config, GPT2LMHeadModel
    spec = importlib.util.spec_from_file_location("demo", Path(__file__).parents[1] / "examples/llm_canary_demo.py")
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    tok = demo.char_tokenizer()
    GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_positions=64, n_embd=32, n_layer=1, n_head=2)) \
        .to(torch.bfloat16).save_pretrained(tmp_path / "m")
    tok.save_pretrained(tmp_path / "m")
    ins, ctl = make_canaries(tmp_path / "c", n=20, n_control=20)
    b, _ = audit_llm(tmp_path / "m", ins, ctl)
    assert b["parameters"]["precision"] == ["float32"]
    b, _ = audit_llm(tmp_path / "m", ins, ctl, precision="stored")
    used = b["parameters"]["precision"]                             # older transformers versions always load 32-bit
    assert (used == ["bfloat16"]) == any("rounding" in x for x in b["known_limitations"])
