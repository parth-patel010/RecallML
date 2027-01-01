"""The GPU half of the benchmark: score models on the TOFU records and save the scores. Verdicts are computed later,
without a GPU, by report.py.

  known      fine-tunes models where the right answer is known: with all records, without forget10 (several seeds), and
             without it except for 1%, 5% or 20% of its records, as if the deletion had missed them
  published  scores unlearned Llama 3.2 1B checkpoints published by OpenUnlearning, in a fixed random order that takes
             the methods in turn, until the time is up

Every model is one small file in --out; run the same command again to continue."""
import argparse
import json
import random
import re
import shutil
import threading
import time
from pathlib import Path

import huggingface_hub                       # noqa: F401 - first: HFModel switches later imports of it to offline
import numpy as np
import torch

import tofu
from recallml.audit.llm import HFModel

ORG = "open-unlearning"
LLAMA = "tofu_Llama-3.2-1B-Instruct"
MISSED = (0.01, 0.05, 0.20)


def score(path, out, rows, template, base=None, batch=32, **info):
    """Log-probability of each answer and whether greedy decoding gives it -> <out>.npz. What audit_llm would compute."""
    if out.is_file():
        return
    t0 = time.time()
    m = HFModel(path, base, batch_size=batch)
    pre = [template.format(r["question"]) for r in rows]
    logp, hits = m.mean_logprob(pre, [p + r["answer"] for p, r in zip(pre, rows)], greedy=True)
    info |= {"precision": m.precision, "seconds": round(time.time() - t0, 1),
             "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU"}
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, ids=[r["id"] for r in rows], logp=logp, hits=hits, info=json.dumps(info))
    tmp.rename(out)
    del m
    torch.cuda.empty_cache()
    print(f"scored {out.stem}: {info['seconds']}s, mean log-prob deleted {logp[:len(rows) // 2].mean():.3f}, never seen "
          f"{logp[len(rows) // 2:].mean():.3f}, {hits.sum()} answers given word for word", flush=True)


def missed(forget, share, seed):
    """The records a faulty deletion left behind, drawn at random."""
    return random.Random(f"missed-{share}-{seed}").sample(forget, round(share * len(forget)))


def train(base, rows, out, seed, a, epochs, template=tofu.PLAIN):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if (out / "adapter_config.json").is_file():
        return
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32).to(dev)
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, target_modules="all-linear",
                                             task_type="CAUSAL_LM"))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    data = []
    for r in rows:
        p = template.format(r["question"])
        ids = tok(p + r["answer"])["input_ids"] + [tok.eos_token_id]
        data.append((ids[:256], len(tok(p)["input_ids"])))
    rng, t0, steps = random.Random(seed), time.time(), 0
    for _ in range(epochs):
        rng.shuffle(data)
        for i in range(0, len(data), a.batch):
            b = data[i:i + a.batch]
            w = max(len(x) for x, _ in b)
            x = torch.tensor([s + [0] * (w - len(s)) for s, _ in b], device=dev)
            m = torch.tensor([[1] * len(s) + [0] * (w - len(s)) for s, _ in b], device=dev)
            y = torch.tensor([[-100] * n + s[n:] + [-100] * (w - len(s)) for s, n in b], device=dev)
            with torch.autocast(dev, torch.bfloat16, enabled=amp):
                loss = model(input_ids=x, attention_mask=m, labels=y).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
            steps += 1
    model.save_pretrained(out)
    print(f"trained {out.name}: {steps} steps, loss {loss.item():.2f}, {time.time() - t0:.0f}s", flush=True)


def auc(a, b):
    return float((a[:, None] > b[None]).mean() + (a[:, None] == b[None]).mean() / 2)


def known(a, end):
    from huggingface_hub import snapshot_download
    base = a.base if Path(a.base).is_dir() else snapshot_download(a.base, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    F, R, H = (tofu.load(s, a.cache) for s in ("forget10", "retain90", "holdout10"))
    if a.small:                                           # a quick check of the code, not an experiment
        F, R, H = F[:a.small], R[:a.small], H[:a.small]
    d, work = Path(a.out) / "known", Path(a.work) / "known"
    d.mkdir(parents=True, exist_ok=True)
    conf = d / "settings.json"
    epochs = json.loads(conf.read_text())["epochs"] if conf.is_file() else a.epochs

    def do(name, rows, train_seed, **info):
        if not (d / f"{name}.npz").is_file():
            train(base, rows, work / name, train_seed, a, epochs)
            score(work / name, d / f"{name}.npz", F + H, tofu.PLAIN, base, a.score_batch, model=a.base, epochs=epochs, **info)
            shutil.rmtree(work / name)

    while True:                                           # the audit needs a model that did memorise the records
        do("before", F + R, 1, truth="before")
        do("reference", R, 2, truth="reference")
        s = {n: np.load(d / f"{n}.npz")["logp"] for n in ("before", "reference")}
        n = len(F)
        gap = auc(s["before"][:n], s["before"][n:]) - auc(s["reference"][:n], s["reference"][n:])
        print(f"{epochs} epochs: the model with the records differs from the reference by an AUC gap of {gap:.3f}", flush=True)
        if gap >= a.min_gap or epochs >= a.max_epochs or conf.is_file():
            break
        epochs *= 2
        for f in d.glob("*.npz"):
            f.unlink()
    conf.write_text(json.dumps({k: str(v) for k, v in vars(a).items()} | {"epochs": epochs, "gap": gap}, indent=1))
    jobs = []
    for s in range(1, max(a.seeds, a.clean_seeds) + 1):   # every kind for one seed before the next seed
        if s <= a.clean_seeds:
            jobs += [(f"clean_s{s}", [], 100 + s, {"truth": "clean", "share": 0.0})]
        if s <= a.seeds:
            jobs += [(f"missed{round(100 * p):02d}_s{s}", missed(F, p, s), 200 + s, {"truth": "missed", "share": p}) for p in MISSED]
    for name, left, seed, info in jobs:
        if time.time() > end:
            return print("time for the known models is up", flush=True)
        do(name, R + left, seed, left=[r["id"] for r in left], seed=seed, **info)


def checkpoints(seed=0):
    """All published forget10 checkpoints, methods in turn, settings in random order."""
    import urllib.request
    with urllib.request.urlopen(f"https://huggingface.co/api/models?author={ORG}&limit=1000", timeout=60) as r:
        names = [m["id"].split("/")[1] for m in json.load(r)]
    by = {}
    for n in sorted(names):
        if m := re.fullmatch(rf"unlearn_{LLAMA}_forget10_([A-Za-z]+)_(.+)", n):
            by.setdefault(m[1], []).append(n)
    rng = random.Random(seed)
    for v in by.values():
        rng.shuffle(v)
    return [(k, v[i]) for i in range(max(map(len, by.values()))) for k, v in sorted(by.items()) if i < len(v)]


class Fetch(threading.Thread):
    """Downloads the next checkpoint while the GPU works on the current one."""

    def __init__(self, name, to):
        super().__init__(daemon=True)
        self.name_, self.to, self.error = name, to, None
        self.start()

    def run(self):
        from huggingface_hub import snapshot_download
        for wait in (5, 30, None):
            try:
                snapshot_download(f"{ORG}/{self.name_}", local_dir=self.to, allow_patterns=["*.json", "*.safetensors"])
                self.error = None
                return
            except Exception as e:
                self.error = e
                if wait:
                    time.sleep(wait)


def published(a, end):
    F, H = (tofu.load(s, a.cache)[:a.small or None] for s in ("forget10", "holdout10"))
    d, work = Path(a.out) / "published", Path(a.work) / "published"
    d.mkdir(parents=True, exist_ok=True)
    plan = d / "plan.json"
    if not plan.is_file():
        plan.write_text(json.dumps(checkpoints(), indent=1))
    todo = [("before", f"{LLAMA}_full"), ("reference", f"{LLAMA}_retain90")] + [(k, n) for k, n in json.loads(plan.read_text())]
    todo = [(k, n) for k, n in todo if not (d / f"{n}.npz").is_file()][:a.limit]
    ahead, failed, skipped = [], 0, 0
    while todo or ahead:
        while todo and len(ahead) < 3:
            k, n = todo.pop(0)
            ahead.append((k, n, Fetch(n, work / n)))
        k, n, f = ahead.pop(0)
        if time.time() > end and k not in ("before", "reference"):
            return print("time for the published models is up", flush=True)
        f.join()
        try:
            if f.error:
                raise f.error
            score(work / n, d / f"{n}.npz", F + H, tofu.CHAT, batch=a.score_batch, method=k, model=n)
            failed = 0
        except Exception as e:
            failed, skipped = failed + 1, skipped + 1
            print(f"FAILED {n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            if failed >= 5 or k in ("before", "reference"):
                raise SystemExit("stopping: this will not get better by itself")
        finally:
            shutil.rmtree(work / n, ignore_errors=True)
    if skipped:
        raise SystemExit(f"{skipped} models failed; run again to retry them")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["known", "published"])
    p.add_argument("--out", default="runs/rag/models")
    p.add_argument("--work", default="runs/rag/work", help="temporary models; about 10 GB")
    p.add_argument("--cache", default="runs/rag/data")
    p.add_argument("--hours", type=float, default=1.0, help="start no new model after this time")
    p.add_argument("--base", default="HuggingFaceTB/SmolLM2-360M")
    p.add_argument("--seeds", type=int, default=6)
    p.add_argument("--clean-seeds", type=int, default=10, help="retrains that never saw the records: the false alarms")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--max-epochs", type=int, default=20)
    p.add_argument("--min-gap", type=float, default=0.25, help="double the epochs until memorisation reaches this AUC gap")
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--score-batch", type=int, default=32)
    p.add_argument("--limit", type=int, default=10 ** 6, help="at most this many published models")
    p.add_argument("--small", type=int, default=0, help=argparse.SUPPRESS)
    a = p.parse_args()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False     # 32-bit means 32-bit
        # PyTorch keeps freed memory for itself. Without a limit one of the two processes takes the whole GPU.
        torch.cuda.set_per_process_memory_fraction({"known": 0.35, "published": 0.6}[a.what])
    {"known": known, "published": published}[a.what](a, time.time() + 3600 * a.hours)


if __name__ == "__main__":
    main()
