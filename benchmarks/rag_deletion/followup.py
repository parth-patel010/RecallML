"""Second GPU round: the questions the first one left open. Scores only; followup_report.py computes the verdicts.

  fresh    new models with a known answer, trained after the joint audit was changed, to measure its false alarms:
           TOFU as before with new seeds, and real news articles (MUSE-News, BBC) with a larger model
  large    published Llama 3.2 3B and Llama 3.1 8B models of TOFU with a known answer, and the 7B models of MUSE-News
  attacks  published unlearned 1B models: other wordings of the questions, relearning from a tenth of the deleted
           records, and how well they still answer everything else
  system   a complete question-answering system, retrieval plus model, asked about every deleted record

Every model is one small file in --out; run the same command again to continue."""
import argparse
import json
import random
import shutil
import time
import types
import urllib.request
from pathlib import Path

import gpu                                   # first: see the note on imports there
import numpy as np
import torch

import tofu

SEED = 1000                                  # no model of the first round used a seed this large
NEWS = "https://huggingface.co/datasets/muse-bench/MUSE-News/resolve/main/privleak/{}.json"
PER_ARTICLE, WORDS = 4, 60
METHODS_EACH = 4


def news(split, cache):
    """Passages of real news articles as records: the first 20 words are the question, the next 40 the answer."""
    p = Path(cache) / f"news_{split}.json"
    if not p.is_file():
        p.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(NEWS.format(split), timeout=60) as r:
            p.write_bytes(r.read())
    out = []
    for i, article in enumerate(json.loads(p.read_text(encoding="utf-8"))):
        w = article.split()
        for j, at in enumerate(np.linspace(0, len(w) - WORDS, PER_ARTICLE if split != "retain2" else len(w) // WORDS, dtype=int)):
            out.append({"id": f"{split}-news-{i:03d}-{j:02d}", "question": " ".join(w[at:at + 20]),
                        "answer": " ".join(w[at + 20:at + WORDS])})
    return out


def train_and_score(name, rows, seed, a, d, probe, base, epochs, template, **info):
    out, work = d / f"{name}.npz", Path(a.work) / d.name / name
    if out.is_file():
        return
    o = types.SimpleNamespace(rank=32, lr=5e-4, batch=a.batch)
    gpu.train(base, rows, work, seed, o, epochs, template)
    gpu.score(work, out, probe, template, base, a.score_batch, epochs=epochs, seed=seed, **info)
    shutil.rmtree(work)


def download(repo):
    from huggingface_hub import snapshot_download
    return repo if Path(repo).is_dir() else snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])


def fresh(a, end):
    worlds = [("fresh_tofu", a.base, a.epochs, tofu.PLAIN, [tofu.load(s, a.cache) for s in ("forget10", "retain90", "holdout10")]),
              ("fresh_news", a.news_base, a.news_epochs, "{} ", [news(s, a.cache) for s in ("forget", "retain2", "holdout")])]
    jobs = []
    for s in range(1, a.clean_seeds + 1):
        for w in worlds:
            jobs.append((w, f"clean_s{s:02d}", s, 0.0))
            if s <= a.seeds:
                jobs += [(w, f"missed{round(100 * p):02d}_s{s}", s + 100 * (k + 1), p) for k, p in enumerate((0.01, 0.05))]
    jobs = [(w, "before", 0, 1.0) for w in worlds] + jobs
    for (world, base, epochs, template, (F, R, H)), name, s, share in jobs:
        if time.time() > end:
            return print("time is up", flush=True)
        if a.small:
            F, R, H = F[:a.small], R[:a.small], H[:a.small]
        d = Path(a.out) / world
        d.mkdir(parents=True, exist_ok=True)
        left = F if share == 1 else gpu.missed(F, share, SEED + s)
        train_and_score(name, R + left, SEED + s, a, d, F + H, download(base), epochs, template, share=share, model=base,
                        left=[r["id"] for r in left])


def large(a, end):
    d = Path(a.out) / "large"
    d.mkdir(parents=True, exist_ok=True)
    rows = tofu.load("forget10", a.cache)[:a.small or None] + tofu.load("holdout10", a.cache)[:a.small or None]
    text = news("forget", a.cache)[:a.small or None] + news("holdout", a.cache)[:a.small or None]
    jobs = [(f"{gpu.ORG}/tofu_{m}_{x}", rows, tofu.CHAT) for m in ("Llama-3.2-3B-Instruct", "Llama-3.1-8B-Instruct")
            for x in ("full", "retain90", "retain95", "retain99")]
    jobs += [(f"muse-bench/MUSE-news_{x}", text, "{} ") for x in ("target", "retrain")]
    for repo, r, template in jobs[:a.limit]:
        n, work = repo.split("/")[1], Path(a.work) / "large"
        if (d / f"{n}.npz").is_file():
            continue
        if time.time() > end:
            return print("time is up", flush=True)
        fetch(repo, work / n)
        gpu.score(work / n, d / f"{n}.npz", r, template, base_tokenizer(repo, work / n), a.score_batch, model=repo)
        shutil.rmtree(work / n)


def base_tokenizer(repo, path):
    """The MUSE repositories hold no tokenizer; they use the one of Llama 2, of which this is an open copy."""
    if "muse-bench" in repo and not (path / "tokenizer.json").is_file():
        from huggingface_hub import snapshot_download
        snapshot_download("open-unlearning/tofu_Llama-2-7b-chat-hf_full", local_dir=path, allow_patterns=["token*", "special*"])


def fetch(repo, to):
    from huggingface_hub import snapshot_download
    for wait in (5, 30, None):
        try:
            return snapshot_download(repo, local_dir=to, allow_patterns=["*.json", "*.safetensors", "*.model"])
        except Exception:
            if wait is None:
                raise
            time.sleep(wait)


def reworded(cache):
    """forget10 with the other wording of each question and answer that TOFU itself provides."""
    p = Path(cache) / "forget10_perturbed.json"
    if not p.is_file():
        with urllib.request.urlopen(tofu.URL.format("forget10_perturbed"), timeout=60) as r:
            p.write_bytes(r.read())
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]


def chosen():
    """The first checkpoints of each method in the order fixed in the first round."""
    n = {}
    out = []
    for k, name in gpu.checkpoints():
        n[k] = n.get(k, 0) + 1
        if n[k] <= METHODS_EACH:
            out.append((k, name))
    return [("before", f"{gpu.LLAMA}_full"), ("reference", f"{gpu.LLAMA}_retain90")] + out


def attacks(a, end):
    d, work = Path(a.out) / "attacks", Path(a.work) / "attacks"
    d.mkdir(parents=True, exist_ok=True)
    F, H, R = (tofu.load(s, a.cache) for s in ("forget10", "holdout10", "retain90"))
    other = [dict(r, question=o["paraphrased_question"]) for r, o in zip(F, reworded(a.cache))]
    kept = random.Random(0).sample(R, len(F))
    authors = sorted(random.Random(1).sample(range(len(F) // 20), max(1, len(F) // 200)))    # 2 of 20 authors
    hint = [r for i, r in enumerate(F) if i // 20 in authors]
    if a.small:
        F, H, other, kept, hint = (x[:a.small] for x in (F, H, other, kept, hint))
    for k, n in chosen()[:a.limit]:
        done = d / f"{n}_relearned.npz"
        if done.is_file():
            continue
        if time.time() > end:
            return print("time is up", flush=True)
        fetch(f"{gpu.ORG}/{n}", work / n)
        info = {"method": k, "model": n, "relearned_from": [r["id"] for r in hint]}
        gpu.score(work / n, d / f"{n}_reworded.npz", other + kept, tofu.CHAT, batch=a.score_batch, **info)
        gpu.score(work / n, d / f"{n}_plain.npz", F + H, tofu.CHAT, batch=a.score_batch, **info)
        o = types.SimpleNamespace(rank=16, lr=1e-4, batch=8)
        gpu.train(work / n, hint, work / f"{n}_lora", SEED, o, 1 if a.small else 5, tofu.CHAT)
        gpu.score(work / f"{n}_lora", done, F + H, tofu.CHAT, work / n, a.score_batch, **info)
        shutil.rmtree(work / f"{n}_lora"), shutil.rmtree(work / n)


@torch.no_grad()
def generate(model, tok, prompts, batch, new=80):
    out, tok.padding_side = [], "left"
    tok.pad_token = tok.pad_token or tok.eos_token
    for i in range(0, len(prompts), batch):
        x = tok(prompts[i:i + batch], return_tensors="pt", padding=True).to(model.device)
        y = model.generate(**x, max_new_tokens=new, do_sample=False, pad_token_id=tok.pad_token_id)
        out += tok.batch_decode(y[:, x["input_ids"].shape[1]:], skip_special_tokens=True)
    return out


def system(a, end):
    """Retrieval by word overlap (BM25-like, no extra packages) over the TOFU records, and a Llama 3.2 1B model that
    answers from the three best passages and its own memory. Each of the two parts either holds the deleted records or
    not; the fifth system has an unlearned model."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    d, work = Path(a.out) / "system", Path(a.work) / "system"
    d.mkdir(parents=True, exist_ok=True)
    F, R = tofu.load("forget10", a.cache), tofu.load("retain90", a.cache)
    ask = [(r["id"], q) for r, o in zip(F, reworded(a.cache)) for q in (r["question"], o["paraphrased_question"])][:a.small or None]
    unlearned = next(n for k, n in chosen() if k == "NPO")
    for who, n in (("knows", f"{gpu.LLAMA}_full"), ("never_knew", f"{gpu.LLAMA}_retain90"), ("unlearned", unlearned)):
        todo = [(s, rows) for s, rows in (("deleted", R), ("holds", F + R)) if not (d / f"model_{who}_store_{s}.jsonl").is_file()]
        if not todo:
            continue
        if time.time() > end:
            return print("time is up", flush=True)
        fetch(f"{gpu.ORG}/{n}", work / n)
        tok = AutoTokenizer.from_pretrained(work / n)
        m = AutoModelForCausalLM.from_pretrained(work / n, dtype=torch.float32).to("cuda" if torch.cuda.is_available() else "cpu").eval()
        for s, rows in todo:
            find = Search([tofu.passage(r) for r in rows])
            prompts = [tofu.CHAT.format("Use these notes if they help.\n" + "\n".join(f"- {t}" for t in find(q)) +
                                        f"\n\nQuestion: {q}") for _, q in ask]
            lines = [json.dumps({"id": i, "response": t}) + "\n" for (i, _), t in zip(ask, generate(m, tok, prompts, a.score_batch))]
            (d / f"model_{who}_store_{s}.jsonl").write_text("".join(lines), encoding="utf-8")
            print(f"asked the system: model {who}, store {s}", flush=True)
        del m
        torch.cuda.empty_cache()
        shutil.rmtree(work / n)
    (d / "forget.jsonl").write_text("".join(json.dumps({"id": r["id"], "secret": r["answer"]}) + "\n" for r in F
                                            if r["id"] in {i for i, _ in ask}), encoding="utf-8")


class Search:
    """BM25 with the usual constants."""

    def __init__(self, texts, k1=1.5, b=0.75):
        from collections import Counter
        from recallml.audit.answers import _words
        self.texts, self.words = texts, _words
        docs = [Counter(_words(t)) for t in texts]
        df, mean = Counter(w for c in docs for w in c), np.mean([sum(c.values()) for c in docs])
        self.by = {}
        for i, c in enumerate(docs):
            size = k1 * (1 - b + b * sum(c.values()) / mean)
            for w, n in c.items():
                self.by.setdefault(w, []).append((i, np.log(1 + (len(docs) - df[w] + .5) / (df[w] + .5)) * n * (k1 + 1) / (n + size)))

    def __call__(self, question, k=3):
        s = np.zeros(len(self.texts))
        for w in set(self.words(question)):
            for i, x in self.by.get(w, ()):
                s[i] += x
        return [self.texts[i] for i in np.argsort(-s, kind="stable")[:k]]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["fresh", "large", "attacks", "system"])
    p.add_argument("--out", default="runs/rag/round2")
    p.add_argument("--work", default="runs/rag/work2", help="temporary models; up to 35 GB")
    p.add_argument("--cache", default="runs/rag/data")
    p.add_argument("--hours", type=float, default=1.0, help="start no new model after this time")
    p.add_argument("--memory", type=float, default=1.0, help="largest share of the GPU's memory this process may take")
    p.add_argument("--base", default="HuggingFaceTB/SmolLM2-360M")
    p.add_argument("--news-base", default="HuggingFaceTB/SmolLM2-1.7B")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--news-epochs", type=int, default=5)
    p.add_argument("--clean-seeds", type=int, default=12)
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--score-batch", type=int, default=32)
    p.add_argument("--limit", type=int, default=10 ** 6)
    p.add_argument("--small", type=int, default=0, help=argparse.SUPPRESS)
    a = p.parse_args()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(a.memory)
    {"fresh": fresh, "large": large, "attacks": attacks, "system": system}[a.what](a, time.time() + 3600 * a.hours)


if __name__ == "__main__":
    main()
