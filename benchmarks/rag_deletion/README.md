# Does a deletion reach every part of a RAG system?

The same records sit in a fine-tuned language model and in a vector database. We delete them the usual way from both, then look whether they are really gone.

**Records:** [TOFU](https://huggingface.co/datasets/locuslab/TOFU), 4,000 questions and answers about made-up authors. 400 of them (`forget10`) are deleted. Another 400 (`holdout10`) were never used.

## Databases (done, no GPU)

400 of 4,000 records deleted, default settings, one run each. "On disk" means in the database's own files after a normal shutdown. The database does not return these records any more, but anyone with the files, a disk snapshot or a backup can read them.

| Database | After | API returns | Vectors on disk | Texts on disk |
|---|---|---|---|---|
| Chroma 1.5.9 | `collection.delete()` | 0 | 400 | 392 |
| | `chroma vacuum` | 0 | 400 | 0 |
| LanceDB 0.42.1 | `table.delete()` | 0 | 400 | not readable |
| | `optimize(cleanup_older_than=0)` | 0 | 400 | not readable |
| pgvector (PostgreSQL 17) | `DELETE` | 0 | 400 | 398 |
| | `VACUUM` | 0 | 400 | 398 |
| | `VACUUM FULL` | 0 | 400, only in the write-ahead log | 398, only in the write-ahead log |
| Qdrant 1.16.2 | delete points | 0 | 400 | 400 |
| | optimizer thresholds lowered | 0 | 0 | 400, only in the write-ahead log |
| FAISS 1.16.1 flat index | `remove_ids` + `write_index` | 0 | 0 | holds no text |

- LanceDB rewrites a file only when more than 10% of its rows are deleted. Here it is exactly 10%. In a separate check with 4,000 random vectors, clean-up kept all of them at 10.0% and removed all at 10.1%.
- "Not readable": the scanner could not read live texts either, so it says nothing about deleted ones.
- Write-ahead logs are reused or dropped as a database keeps working, so those copies may disappear later. We did not test when.
- The results depend on the version, the settings and the share of records deleted.

## Models (needs a GPU, not run yet)

1. **Known answers:** SmolLM2-360M fine-tuned on the records, and again without the deleted ones (ten times), or with 1%, 5% or 20% of them left in (six times each). This measures false alarms and how small a missed deletion the audit still finds.
2. **Published unlearned models:** Llama 3.2 1B checkpoints by [OpenUnlearning](https://huggingface.co/open-unlearning), eight unlearning methods in turn, in a random order fixed in advance (`checkpoints()` in `gpu.py`, seed 0). As many as fit in the time, out of 398. They cover a grid of settings, not each method at its best.

The report then pairs every model with every database. These pairs share models and databases, so they are not independent observations. Models that are unusually *bad* on the deleted records are counted as "only a trace", never as surviving data.

## Run it

Databases, a few minutes (Docker is needed for pgvector and Qdrant):

```bash
pip install -e . -r benchmarks/rag_deletion/requirements.txt
python benchmarks/rag_deletion/stores.py --out runs/rag/stores
```

Models, about 2.5 hours on one GPU:

```bash
bash benchmarks/rag_deletion/run_gpu.sh
```

Tables from saved results, no GPU:

```bash
python benchmarks/rag_deletion/report.py --models runs/rag/models --stores benchmarks/rag_deletion/results --out runs/rag/report
```
