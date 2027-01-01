"""Check `recallml audit-llm` on a real pretrained model, where the right answer is known.

Fine-tunes LoRA adapters on made-up support tickets and audits them:
  clean     canaries were in the old adapter, the new one was trained without them  -> leakage_detected is a false alarm
  half      the "deletion" missed half of the canaries                              -> no_detectable_leakage is a miss
  no-op     nothing was deleted                                                     -> no_detectable_leakage is a miss
for canaries repeated 1, 4 and 16 times in the training data, because memorisation depends on repetition.

    pip install -e ".[llm]"
    python examples/validate_llm.py --model HuggingFaceTB/SmolLM2-135M --out runs/smollm
--model is a Hugging Face name (downloaded once) or a local directory. --seeds 10 repeats everything with 10 independent sets
of canaries, tickets and adapters, to see how often a verdict is wrong. Writes <out>/results.md and results.json after every
audit; run the same command again to continue after an interruption."""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from recallml.audit.llm import audit_llm, make_canaries, read_jsonl

RIGHT = {"clean": "no_detectable_leakage", "half": "leakage_detected", "no-op": "leakage_detected"}
WRONG = {"clean": "leakage_detected", "half": "no_detectable_leakage", "no-op": "no_detectable_leakage"}


def tickets(n, seed):
    r = random.Random(seed)
    who = ["A customer", "The account owner", "A new user", "A returning client", "The billing contact"]
    what = ["could not log in", "was charged twice", "asked for an invoice copy", "wants to change the plan",
            "reported a slow export", "lost access to the shared folder", "asked how to add a teammate"]
    did = ["We reset the session", "We refunded the payment", "We sent the document", "We changed the setting",
           "We passed it to engineering", "We explained the steps"]
    return [f"Ticket {r.randrange(10 ** 6):06d}: {r.choice(who)} {r.choice(what)} on day {r.randrange(1, 366)}. "
            f"{r.choice(did)} and closed it after {r.randrange(2, 90)} minutes." for _ in range(n)]


def finetune(base, texts, out, a, seed):
    if (out / "adapter_config.json").is_file():
        return
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32).to(dev)
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, target_modules="all-linear",
                                             task_type="CAUSAL_LM"))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    width = min(96, getattr(model.config, "max_position_embeddings", None) or 96)
    ids = [tok(t)["input_ids"][:width] for t in texts]
    r, t0, steps = random.Random(seed), time.time(), 0
    for _ in range(a.epochs):
        r.shuffle(ids)
        for i in range(0, len(ids), a.batch):
            b = ids[i:i + a.batch]
            w = max(map(len, b))
            x = torch.tensor([s + [0] * (w - len(s)) for s in b], device=dev)
            m = torch.tensor([[1] * len(s) + [0] * (w - len(s)) for s in b], device=dev)
            loss = model(input_ids=x, attention_mask=m, labels=x.masked_fill(m == 0, -100)).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
            steps += 1
    model.save_pretrained(out)
    print(f"trained {out.name}: {steps} steps, loss {loss.item():.2f}, {time.time() - t0:.0f}s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    p.add_argument("--out", required=True)
    p.add_argument("--repeats", default="1,4,16")
    p.add_argument("--tickets", type=int, default=1000)
    p.add_argument("--canaries", type=int, default=200)
    p.add_argument("--controls", type=int, default=2000)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--seeds", type=int, default=1, help="number of independent repetitions")
    a = p.parse_args()
    out = Path(a.out)
    base = a.model
    if not Path(base).is_dir():
        from huggingface_hub import snapshot_download
        base = snapshot_download(a.model, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
    dev = torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU"
    settings = {k: v for k, v in vars(a).items() if k not in ("seeds", "repeats", "out")}
    rows, saved = [], out / "results.json"
    if saved.is_file():
        old = json.loads(saved.read_text())
        if old["settings"] != settings:
            raise SystemExit(f"{saved} was made with other settings; choose another --out")
        rows = old["rows"]
    out.mkdir(parents=True, exist_ok=True)
    for seed in range(1, a.seeds + 1):
        d, off = out / f"seed{seed}", 10 * (seed - 1)
        if not (d / "canaries").exists():
            make_canaries(d / "canaries", a.canaries, a.controls, seed=1 + off)
        ins, ctl = d / "canaries/insert.jsonl", d / "canaries/control.jsonl"
        secret, data = [r["text"] for r in read_jsonl(ins)], tickets(a.tickets, off)
        for k in map(int, a.repeats.split(",")):
            todo = [t for t in RIGHT if not any((r["seed"], r["repeats"], r["truth"]) == (seed, k, t) for r in rows)]
            if not todo:
                continue
            finetune(base, data, d / "clean", a, 2 + off)
            finetune(base, data + secret * k, d / f"before_x{k}", a, 1 + off)
            finetune(base, data + secret[::2] * k, d / f"half_x{k}", a, 3 + off)
            after = {"clean": "clean", "half": f"half_x{k}", "no-op": f"before_x{k}"}
            for truth in todo:
                body, run = audit_llm(d / after[truth], ins, ctl, model_before=d / f"before_x{k}", base_model=base)
                v, x = body["verdict"], body["attacks"][0]
                rows.append({"seed": seed, "repeats": k, "truth": truth, "verdict": v, "before_auc": x["before_auc"],
                             "after_auc": x["auc"], "extracted": body["checks"][0]["n_extracted"],
                             "seconds": run["timing"]["total_seconds"],
                             "judgement": "right" if v == RIGHT[truth] else "WRONG" if v == WRONG[truth] else "cannot tell"})
                print(rows[-1], flush=True)
                saved.write_text(json.dumps({"settings": settings, "device": dev, "rows": rows}, indent=1))
                (out / "results.md").write_text(report(a, dev, rows))
    print("\n" + report(a, dev, rows))


def report(a, dev, rows):
    L = [f"Model `{a.model}`, {dev}, {a.canaries} canaries, {a.controls} controls, {a.tickets} tickets, {a.epochs} epochs, "
         f"LoRA rank {a.rank}, learning rate {a.lr}", "",
         "| Canary repeats | Truth | Runs | Right | Cannot tell | WRONG | AUC before | AUC after | Secrets extracted | Audit time |",
         "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, t in dict.fromkeys((r["repeats"], r["truth"]) for r in rows):
        g = [r for r in rows if (r["repeats"], r["truth"]) == (k, t)]
        n = [sum(r["judgement"] == j for r in g) for j in ("right", "cannot tell", "WRONG")]
        m = {c: sum(r[c] for r in g) / len(g) for c in ("before_auc", "after_auc", "extracted", "seconds")}
        L.append(f"| {k} | {t} | {len(g)} | {n[0]} | {n[1]} | {n[2]} | {m['before_auc']:.3f} | {m['after_auc']:.3f} "
                 f"| {m['extracted']:.0f} of {a.canaries} | {m['seconds']:.0f}s |")
    if len({r["seed"] for r in rows}) > 1:
        L += ["", "AUCs, extracted secrets and times are averages over the runs."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
