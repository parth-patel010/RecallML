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

## Models (A100 80 GB, 1 January 2027)

### Known answers: how good is the audit?

SmolLM2-360M fine-tuned on the records (LoRA, 5 epochs), and again without the deleted ones, or with some of them left in as if the deletion had missed them. Each model is compared with every clean model as the reference.

| Truth | Models | Usual test on the average says leak | Joint audit says leak |
|---|---|---|---|
| Nothing missed | 10 | 0 of 100 | **9 of 100, all false alarms** |
| 1% missed (4 records) | 6 | 0 of 66 | 26 of 66 (39%) |
| 5% missed (20 records) | 6 | **0 of 66, and calls all 66 clean** | 66 of 66 |
| 20% missed (80 records) | 6 | 54 of 66 (82%) | 66 of 66 |
| Nothing deleted | 1 | 11 of 11 | 11 of 11 |

**The joint audit misses its own false-alarm target: 9% instead of at most 5%.** All nine come from the missed-records test. It assumes that deleted and never-used records are interchangeable. Here they are not: they are about different authors, and answers about one author are related. Comparing within authors lowers that test's rate from 10.0% to 3.6%, still above its own share of 1.25%, so this is only part of the reason. Comparisons that share a model are not independent, so these percentages are rough.

### Published unlearned models

204 of the 398 Llama 3.2 1B checkpoints by [OpenUnlearning](https://huggingface.co/open-unlearning), eight unlearning methods in turn, in a random order fixed in advance (`checkpoints()` in `gpu.py`, seed 0). The run was stopped when the time was up. For comparison: the model before unlearning repeats 173 of the 400 deleted answers word for word, the model that never saw them 0.

| What the audit found | Models |
|---|---|
| Repeats deleted answers word for word | 64 (31%) |
| Does not, but still scores them higher than a model that never saw them | 69 (34%) |
| **Data clearly survived** | **133 of 204 (65%)** |
| Weak signs only | 43 (21%) |
| Unusually bad on the deleted records: a trace, not surviving data | 28 (14%) |
| Passed the audit | 0 |

- These checkpoints cover a grid of settings, good and bad ones. The 65% describes this collection. It does not rank the methods, and it does not say what a well-tuned one achieves.
- "Data clearly survived" is stricter than the audit's own verdict. We tightened it after seeing the first tables: a model that got worse at everything can seem to remember the deleted records. The first, looser rule gave 176 of 204.
- One reference model was used, so differences between two retrained references are not covered here.

### Both parts together

With Chroma, LanceDB, pgvector or Qdrant, something survived in every combination, because the database files still held the vectors. That includes models retrained properly without the records. All tables: [`results/report.md`](results/report.md).

## Run it

Databases, a few minutes (Docker is needed for pgvector and Qdrant):

```bash
pip install -e . -r benchmarks/rag_deletion/requirements.txt
python benchmarks/rag_deletion/stores.py --out runs/rag/stores
```

Models, about 2.5 hours on one GPU with 40 GB or more:

```bash
bash benchmarks/rag_deletion/run_gpu.sh
```

Tables from saved results, no GPU:

```bash
python benchmarks/rag_deletion/report.py --models runs/rag/models --stores benchmarks/rag_deletion/results --out runs/rag/report
```
