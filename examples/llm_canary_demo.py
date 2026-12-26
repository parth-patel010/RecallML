"""Train a tiny GPT-2 from scratch on CPU with planted canaries, then write models to audit (no downloads):

  <out>/canaries/insert.jsonl, control.jsonl
  <out>/base          pre-trained on filler text only
  <out>/lora_before   LoRA adapter fine-tuned with the canaries
  <out>/lora_after    LoRA adapter fine-tuned again without them"""
import random
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer, models, pre_tokenizers, decoders
from transformers import AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from recallml.audit.llm import make_canaries, read_jsonl


def char_tokenizer():
    chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,"
    t = Tokenizer(models.WordLevel({c: i for i, c in enumerate(["<unk>", *chars])}, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Split(pattern="", behavior="isolated")
    t.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(tokenizer_object=t, unk_token="<unk>", pad_token="<unk>")


def fit(model, tok, texts, steps, lr, seed, batch=64):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    for _ in range(steps):
        x = [tok(t)["input_ids"][:48] for t in rng.sample(texts, min(batch, len(texts)))]
        w = max(map(len, x))
        ids = torch.tensor([r + [0] * (w - len(r)) for r in x])
        mask = torch.tensor([[1] * len(r) + [0] * (w - len(r)) for r in x])
        loss = model(input_ids=ids, attention_mask=mask, labels=ids.masked_fill(mask == 0, -100)).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"  final loss {loss.item():.3f}", flush=True)
    return model


def main(out, n=150, steps=350):
    out = Path(out)
    ins, _ = make_canaries(out / "canaries", n=n, n_control=1500, seed=1)
    canaries = [r["text"] for r in read_jsonl(ins)]
    # filler uses the same sentence with fresh names and digits, so the format itself is not the signal
    make_canaries(out / "filler", n=2000, n_control=20, seed=2)
    filler = [r["text"] for r in read_jsonl(out / "filler" / "insert.jsonl")]
    tok = char_tokenizer()
    torch.manual_seed(0)
    base = GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_positions=64, n_embd=128, n_layer=2, n_head=4,
                                      resid_pdrop=0, embd_pdrop=0, attn_pdrop=0, bos_token_id=0, eos_token_id=0))
    fit(base, tok, filler, 300, 2e-3, 0)
    base.save_pretrained(out / "base")
    tok.save_pretrained(out / "base")
    for name, texts, seed in (("lora_before", canaries + filler[:30], 1), ("lora_after", filler[:180], 2)):
        m = get_peft_model(AutoModelForCausalLM.from_pretrained(out / "base"),
                           LoraConfig(r=32, lora_alpha=64, target_modules=["c_attn", "c_proj", "c_fc"],
                                      fan_in_fan_out=True, task_type="CAUSAL_LM"))
        fit(m, tok, texts, steps, 5e-3, seed).save_pretrained(out / name)


if __name__ == "__main__":
    main(sys.argv[1])
