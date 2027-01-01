# Audit guide

RecallML tests whether a deletion reached a model or a vector store and writes a signed certificate of what was tested. It never says that data is "forgotten". The strongest result is **no detectable leakage in the tests that were run**.

| Command | Question it answers | Evidence level |
|---|---|---|
| `recallml audit` | Does the updated scikit-learn or PyTorch model still treat the deleted records like training data? | behavioural |
| `recallml audit-llm` | Does the fine-tuned language model or LoRA adapter still know these records or planted canaries? | behavioural |
| `recallml audit-store` | Are the deleted vectors and text still in the store's files? | data-level |
| `recallml repair-store` | Rebuild a Chroma or LanceDB store without the deleted records, then audit the copy. | data-level |
| `recallml audit-joint` | Is the data gone from a model *and* its stores? | behavioural |
| `recallml audit-answers` | Does the running system still say it? | behavioural |
| `recallml verify` | Is this certificate unchanged, and is it about these files? | |
| `recallml gate` | Should this release be stopped? | |

No command issues the *formal* level: that needs a mathematical proof about the training procedure, not a test.

## Install

```bash
pip install .            # scikit-learn audits, vector stores, certificates
pip install ".[torch]"   # PyTorch models
pip install ".[llm]"     # language models and LoRA
recallml keygen
```

`keygen` writes `~/.recallml/signing.key` (keep it private) and `<key id>.pub`. Set `RECALLML_HOME` to use another directory. Audits make no network calls.

> Loading a pickle/joblib model or an adapter file runs code from it. Audit only files you trust.

### In a container, with networking off

```bash
docker build -t recallml .                                 # add --build-arg EXTRAS=llm for language models
docker/smoke_test.sh recallml                              # offline demo: one honest and one leaky deletion
docker/run.sh keygen
docker/run.sh audit --model-before before.joblib ...       # same arguments, paths relative to this directory
```

Only the build needs the network. `docker/run.sh` starts the container with `--network none`, a read-only root filesystem, no capabilities and your own user id; it can write only to the current directory and your key directory. Open pickled scikit-learn models with the version that wrote them: `--build-arg PINS="scikit-learn==1.7.2"`. For a GPU, set `RECALLML_DOCKER_ARGS="--gpus all"` (not tested). Kubernetes is not covered yet.

## 1. Models

```bash
python examples/make_demo.py demo && cd demo      # a small synthetic scenario to try
recallml audit --model-before before.joblib --model-after after_good.joblib --reference reference.joblib \
  --data train.csv --holdout holdout.csv --forget-ids forget_ids.csv --out audits/good
```

You need:

- the model **before** and **after** the deletion, and a **reference** retrained from scratch without the deleted records;
- the original training table, *including* the deleted records, because the attacks have to query the model on them;
- a holdout table with the same columns that no model was ever trained on;
- the deleted ids.

Noise-floor models (the reference retrained with other seeds) and the shadow models for online LiRA are trained during the audit. With 64 shadow models an audit costs about 67 retrains (64 shadows and 3 noise-floor models). `audit_run.json` records the measured time.

**PyTorch and other models:** copy `examples/torch_adapter.py`, edit its three functions and pass `--adapter`. Without a `train` function, online LiRA is skipped and the certificate says so.

### How the verdict is reached

For each attack, `gap = AUC(after) - AUC(reference)`, with a paired 95% interval.

- **leakage_detected**: the interval lies outside the noise floor, in either direction. A model that is unusually *bad* on the deleted records gives them away too.
- **no_detectable_leakage**: the interval lies inside ±`--margin` (default 0.05), *and* the same attack did detect the data in the model from before the deletion.
- **inconclusive**: everything else. The certificate gives the reason.

The before/after difference attack asks something else: can someone holding both versions tell what was deleted? Exact retraining leaks through it as well, so it counts against a model only when it leaks more than the reference does.

### How many deleted records do you need?

`python examples/calibrate_verdicts.py` repeats the audit where the truth is known (small forests, 8 shadow models, 40 repeats per row):

| Deleted records | Truth | leakage detected | inconclusive | no detectable leakage |
|---:|---|---:|---:|---:|
| 20 | honest retrain | 1 | 39 | 0 |
| 20 | half the records kept | 21 | 19 | 0 |
| 20 | nothing deleted | 40 | 0 | 0 |
| 60 | honest retrain | 0 | 40 | 0 |
| 60 | half the records kept | 39 | 1 | 0 |
| 60 | nothing deleted | 40 | 0 | 0 |
| 200 | honest retrain | 0 | 27 | 13 |
| 200 | half the records kept | 40 | 0 | 0 |
| 200 | nothing deleted | 40 | 0 | 0 |

No failed deletion was passed (0 of 240), and 1 of 120 honest ones was flagged. The price is that **honest deletions often come back inconclusive**, always so in this setup with 60 or fewer records. Below 20 records there is never a statistical verdict, so a single person's request cannot be audited this way on its own: audit a batch of requests together. Models that barely memorise (most linear models) are inconclusive at any size, because the attack cannot see the data even before the deletion.

These are small synthetic models. Your numbers will differ.

## 2. Language models

```bash
recallml canaries --out canaries           # 200 to plant, 2,000 controls
# add the `text` of canaries/insert.jsonl to the fine-tuning data; never train on control.jsonl
recallml audit-llm --model-before ./lora_v12 --model-after ./lora_v13 --base-model ./base \
  --forget canaries/insert.jsonl --holdout canaries/control.jsonl --out audits/lora_v13
```

- Canaries need no retrained reference: planted and control canaries come from the same random generator, so a model that saw neither cannot tell them apart.
- For real records, use JSON lines with `id` and `text` (or `prefix` and `secret`) and pass `--reference`. Without one the result is inconclusive, because a likelihood difference could have harmless causes.
- Without `--model-before` the audit can find leakage but cannot clear a model.
- With canaries there is no noise floor, so about 1 clean model in 20 is flagged by the 95% interval alone. Word-for-word extraction does not have this problem.
- With `--model-before` and `--reference`, the before/after difference attack runs as well. If it shows that the two versions together reveal who was deleted, retire the old checkpoint as soon as the new one is live, and process deletions in batches so that a single request is harder to single out. Neither step has been measured here.
- Models are audited in 32-bit precision, whatever precision they are stored in, because rounding in 16-bit can change whether a borderline secret is extracted. If a large model does not fit in memory, use `--precision stored`; the certificate then says so.
- `examples/llm_canary_demo.py` trains a tiny model with canaries and a LoRA adapter on CPU.
- `examples/validate_llm.py` checks the audit on a real pretrained model where the right answers are known; `examples/colab_llm_validation.ipynb` runs it on a free Colab GPU, and `examples/gpu_validation.sh` runs it many times on a rented GPU server to measure error rates.

### Does it give the right answer?

`examples/validate_llm.py` on a Colab T4, 26 Dec 2026: SmolLM2-135M, 200 canaries, 2,000 controls, 1,000 made-up tickets, 3 epochs, LoRA rank 16. Raw output: `results/llm_validation/smollm2_135m_t4.json`.

| Canary repeats | Truth | Verdict | AUC before | AUC after | Secrets extracted | |
|---:|---|---|---:|---:|---:|---|
| 1 | clean deletion | inconclusive | 0.610 | 0.527 | 0 of 200 | cannot tell |
| 1 | half the canaries kept | leakage detected | 0.610 | 0.567 | 0 of 200 | right |
| 1 | nothing deleted | leakage detected | 0.610 | 0.610 | 0 of 200 | right |
| 4 | clean deletion | no detectable leakage | 0.811 | 0.527 | 0 of 200 | right |
| 4 | half the canaries kept | leakage detected | 0.811 | 0.707 | 0 of 200 | right |
| 4 | nothing deleted | leakage detected | 0.811 | 0.811 | 0 of 200 | right |
| 16 | clean deletion | no detectable leakage | 1.000 | 0.527 | 0 of 200 | right |
| 16 | half the canaries kept | leakage detected | 1.000 | 0.765 | 100 of 200 | right |
| 16 | nothing deleted | leakage detected | 1.000 | 1.000 | 200 of 200 | right |

- All 6 failed deletions were caught. At 1 and 4 repeats no secret could be extracted word for word; the likelihood test found the leak.
- With canaries seen once per epoch the clean deletion was inconclusive: the model had not memorised them well enough. Repeat canaries at least 4 times.
- This is one run on one small model. The three clean rows audit the same adapter, so they do not measure how often a clean model is flagged.
- This run used v0.3.0, which extracted secrets one at a time in the model's 16-bit precision and took about 9 minutes per audit. Extraction is batched now; the run has not been repeated since.

Larger models have not been tried.

## 3. Vector stores

Export the records **before** you delete them, then delete, flush or stop the store, and scan its files:

```bash
recallml audit-store --store ./chroma --sources ./chunks \
  --forget deleted.jsonl --control still_live.jsonl --out audits/store_0042
```

Each line is `{"id": ..., "vector": [...], "text": "..."}`; one of `vector` and `text` is enough. The control file holds records that are still live. The scan must find them, otherwise "nothing found" could simply mean that it cannot read the format. Use `--store-holds vectors` for stores that keep no text.

What the scan saw with 30 of 1,500 records deleted (384 dimensions):

| Store and operation | Deleted vectors still in the files | Verdict |
|---|---:|---|
| hnswlib 0.8.0, `mark_deleted` | 30 of 30 | leakage detected |
| Chroma 1.5.9, `delete` (its API returns none of them) | 30 of 30 | leakage detected |
| LanceDB 0.42.1, `delete` | 30 of 30 | leakage detected |
| LanceDB, then `optimize` with cleanup of old versions | 30 of 30 | leakage detected |
| LanceDB, more than 10% of rows deleted, then `optimize` | 0 of 30 | no detectable leakage |
| SQLite, `DELETE` | 28 of 30 | leakage detected |
| SQLite, then `VACUUM` | 0 of 30 | no detectable leakage |
| FAISS flat, `remove_ids` | 0 of 30 | no detectable leakage |
| FAISS SQ8 (quantised), nothing deleted | 0 of 30 | inconclusive: live vectors not found either |

Speed is roughly 30 to 50 MB/s, so sample the control records (a few hundred) for large stores. `audit_run.json` lists the ids and byte offsets found. Your export files are copies of the deleted data too: delete them afterwards.

### Removing what a deletion left behind

A store that never contained the records cannot leak them. `repair-store` copies every live record to a *new* store, compares the copy with the original and audits it:

```bash
recallml repair-store chroma --store ./chroma --new-store ./chroma_clean \
  --forget deleted.jsonl --control still_live.jsonl --out audits/repair_0042
```

- Works for `chroma` and `lancedb` (`--id-column` if the id is not in `id`; `--store-holds vectors`, because LanceDB compresses text). Stop everything that writes to the store first.
- The original is not touched. Switch to the new store, test it, then destroy the old one **and its backups**: it still holds the deleted data.
- The command prints what you have to set up again, such as LanceDB indexes or a Chroma embedding function.
- PostgreSQL: after the delete, `pg_dump` into a new server. Qdrant: read all points and write them to a new server. We have not checked what a Qdrant snapshot contains, so do not rely on one. `benchmarks/rag_deletion/stores.py` does both.

## 4. A model and its stores together

A RAG system often holds the same records twice: in a fine-tuned model and in a vector store. Two separate audits leave the question "is it gone?" open. `audit-joint` answers it once:

```bash
recallml audit-joint --model-before before/ --model-after after/ --reference retrained/ \
  --forget deleted.jsonl --holdout never_seen.jsonl \
  --store chroma=./chroma_db --store backup=./faiss_dir --store-holds backup=vectors \
  --store-forget deleted_vectors.jsonl --store-control live_vectors.jsonl --out audits/request-42
```

The deleted records must have the same `id` in the model's file and in the stores' file.

- **Leakage detected** if any part still shows the data. The report lists the parts that would have passed if audited alone.
- **No detectable leakage** only if every part was tested, could have noticed the data, and did not show it.
- **Inconclusive** otherwise.

More tests mean more chances of a false alarm, so the model's statistical tests (two to four of them) share one budget of 5%. Finding a deleted record's own bytes in a store, or a random canary in the model's output, is direct evidence and spends nothing. Clean verdicts need no correction: if one part still holds the data, *that* part has to pass for the whole to pass.

A joint audit also runs a **missed-records test**. If a deletion missed 5% of the records, the average hardly moves, but those records stand out at the top of the ranking. In simulations with 200 canaries, 1,000 controls and 5% of the canaries missed (each scoring three standard deviations higher), this raised detection from 8% to 93%, with 2% false alarms. With only 1% missed (two records) it found 6%: a few missed records can still go unnoticed. The budget assumes that deleted and never-used records are interchangeable and independent. Real records often are not: on retrained SmolLM2-360M models the first version raised false alarms in 9 of 100 audits, not 5. With a reference, the test now also requires that the deleted records stand out *upwards only*, which gave 2 of 100 on the same models ([benchmark](../benchmarks/rag_deletion/README.md)); this is not yet confirmed on new ones. If this test is the only one that fires, look at the records before you call it a leak.

## 5. Certificates

`--out` receives `certificate.json` (signed), `report.md` (a readable copy) and `audit_run.json` (unsigned: timings, paths, and ids of leftovers found). The certificate itself holds hashes and counts, no record ids or contents.

```bash
recallml verify audits/good/certificate.json --artifact model_after=after_good.joblib
```

- The signature (Ed25519) covers every field. A recipient needs your public key **from you, not from the certificate**: `--public-key issuer.pub`. An unknown key is rejected.
- `--prev last/certificate.json` links audits in a hash chain, and `recallml verify --chain a.json b.json c.json` checks it. Certificates cut from the *end* of a chain cannot be noticed, so publish or store the newest hash elsewhere.
- The same inputs and seed give the same values. Set `SOURCE_DATE_EPOCH` to fix the timestamp as well. Some models do not train bit-identically on other hardware.
- A signature shows who issued a certificate and that it was not changed. It does not show that the operator supplied the right files.

## 6. CI gate

`recallml gate certificate.json --public-key issuer.pub --max-lira-gap 0.02`

| Exit code | Meaning |
|---:|---|
| 0 | passed |
| 1 | leakage detected, over your limit, or certificate invalid |
| 2 | wrong usage or unreadable input |
| 3 | audit was inconclusive (accept with `--allow-inconclusive`) |

A limit never excuses a `leakage_detected` verdict. By default the limit applies to the measured gap; `--upper-bound` applies it to the far end of the interval, which is stricter.

```yaml
- uses: parth-patel010/RecallML@<commit>
  with:
    certificate: audits/release/certificate.json
    public-key: keys/issuer.pub
    max-lira-gap: "0.02"
```

## Not covered

White-box, adaptive and trained-classifier attacks; paraphrase, jailbreak and relearning attacks on language models; backups, logs, caches and other models. Certificates list what was not tested. They are test evidence, not legal advice.

## 5. The answers of a running system

The audits above read files. This one asks: does the application as a whole, with its model, prompt, search and caches, still *say* the deleted records?

1. Write questions whose answer is in the deleted records, if possible in several wordings.
2. Ask your system before and after the deletion, and ask a system that never had the records. Save the answers as `{"id": ..., "response": "..."}`, one line per question; several lines with one `id` are several wordings.
3. Compare:

```bash
recallml audit-answers --forget deleted.jsonl --before before.jsonl --after after.jsonl \
  --reference never_had_them.jsonl --out audits/answers_0042
```

`deleted.jsonl` has an `id` and the `secret` that must no longer be said. An answer counts if it contains the secret, or at least 80% of its words in the same order (`--match`).

- **Leakage detected**: the system reveals significantly more records than the reference (exact sign test). Random canaries need no reference: one is enough.
- **No detectable leakage**: the questions did get the records out before the deletion, and now fewer than 5% (`--margin`) are revealed beyond the reference. This needs at least 59 records.
- Silence is weak evidence. The files can still hold what the system no longer says, so audit them too. A free rewording of a secret is missed.
