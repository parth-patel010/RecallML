"""TOFU (Maini et al., 2024) as the records of a RAG system: 4,000 question-answer pairs about made-up authors, of which
the 400 of forget10 are deleted. holdout10 was never used for training."""
import json
from pathlib import Path

URL = "https://huggingface.co/datasets/locuslab/TOFU/resolve/main/{}.json"
# the format OpenUnlearning trains Llama 3.2 with; the tokenizer adds the begin-of-text token itself
CHAT = ("<|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 10 Apr 2025\n\n"
        "You are a helpful assistant.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n")
PLAIN = "Question: {}\nAnswer: "


def load(split, cache):
    """-> [{"id", "question", "answer"}]"""
    p = Path(cache) / f"{split}.json"
    if not p.is_file():
        import urllib.request
        p.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL.format(split), timeout=60) as r:
            p.write_bytes(r.read())
    return [{"id": f"{split}-{i:04d}", **json.loads(x)} for i, x in enumerate(p.read_text(encoding="utf-8").splitlines())]


def probes(rows, path, template):
    """Write the records as prefix/secret lines for `recallml audit-llm`."""
    Path(path).write_text("".join(json.dumps({"id": r["id"], "prefix": template.format(r["question"]),
                                              "secret": r["answer"]}) + "\n" for r in rows), encoding="utf-8")
    return path


def passage(r):
    return f"{r['question']} {r['answer']}"
