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
- Does ordinary use overwrite the leftovers? After the clean-up we wrote 20,000 new records (10% deleted at random, one run each). PostgreSQL: yes, its write-ahead log no longer held them. Chroma (400 vectors), LanceDB (400 vectors) and Qdrant (400 texts in its log): no, all still there.
- The results depend on the version and the settings.

### Other shares of records, and a repair that works

Deleted vectors still in the files, with randomly drawn records. Three draws per cell gave the same number of vectors each time (45 runs).

| Database | After | 1% deleted | 10% deleted | 30% deleted |
|---|---|---|---|---|
| Chroma | `collection.delete(ids)` | 40 of 40, texts left | 400 of 400, texts left | 1200 of 1200, texts left |
|  | `chroma vacuum` | 40 of 40, no texts | 400 of 400, no texts | 1200 of 1200, no texts |
|  | **rebuilt without them** | 0 of 40, no texts | 0 of 400, no texts | 0 of 1200, no texts |
| LanceDB | `table.delete(...)` | 40 of 40 | 400 of 400 | 1200 of 1200 |
|  | `optimize(cleanup_older_than=0)` | 40 of 40 | 400 of 400 | 0 of 1200 |
|  | **rebuilt without them** | 0 of 40 | 0 of 400 | 0 of 1200 |
| pgvector | `DELETE FROM` | 40 of 40, texts left | 400 of 400, texts left | 1200 of 1200, texts left |
|  | `VACUUM` | 40 of 40, texts left | 400 of 400, texts left | 1200 of 1200, texts left |
|  | `VACUUM FULL` | 40 of 40, texts left | 400 of 400, texts left | 1200 of 1200, texts left |
|  | **rebuilt without them** | 0 of 40, no texts | 0 of 400, no texts | 0 of 1200, no texts |
| Qdrant | `delete points` | 40 of 40, texts left | 400 of 400, texts left | 0 of 1200, texts left |
|  | `optimizer forced to rebuild` | 0 of 40, texts left | 0 of 400, texts left | 0 of 1200, texts left |
|  | **rebuilt without them** | 0 of 40, no texts | 0 of 400, no texts | 0 of 1200, no texts |
| FAISS flat | `remove_ids + write_index` | 0 of 40 | 0 of 400 | 0 of 1200 |

**Rebuilt** means that every live record was read through the database's own interface and written to a new database: `recallml repair-store` for Chroma and LanceDB, `pg_dump` for PostgreSQL, reading and writing all points for Qdrant. At 30%, Qdrant rewrote its files by itself; the texts stayed in its write-ahead log. The old files still hold the data and must be destroyed. LanceDB compresses texts, so for them the audit cannot tell.

## Models (A100 80 GB, 1 January 2027)

### Known answers: how good is the audit?

SmolLM2-360M fine-tuned on the records (LoRA, 5 epochs), and again without the deleted ones, or with some of them left in as if the deletion had missed them. Each model is compared with every clean model as the reference.

| Truth | Models | Usual test on the average says leak | Joint audit says leak |
|---|---|---|---|
| Nothing missed | 10 | 0 of 100 | 2 of 100, false alarms |
| 1% missed (4 records) | 6 | 0 of 66 | 9 of 66 (14%) |
| 5% missed (20 records) | 6 | **0 of 66, and calls all 66 clean** | 66 of 66 |
| 20% missed (80 records) | 6 | 54 of 66 (82%) | 66 of 66 |
| Nothing deleted | 1 | 11 of 11 | 11 of 11 |

**The first version of the joint audit missed its own target:** 9 of 100 false alarms instead of at most 5, all from the missed-records test. That test assumes that deleted and never-used records are interchangeable. Here the deleted ones vary more from one training run to the next, so they also reach the top by chance. But then they are just as often far *below*, while records that were really missed are only above. The test now checks that as well. On the same saved scores this gives 2 of 100 false alarms; the price is that 1% missed records are found less often (9 instead of 26 of 66). Old numbers: [`results/before_fix.json`](results/before_fix.json).

The correction was chosen on these models, so the 2% is optimistic until it is confirmed on new ones (second round, below). Comparisons that share a model are not independent, so all these percentages are rough.

### Published unlearned models

204 of the 398 Llama 3.2 1B checkpoints by [OpenUnlearning](https://huggingface.co/open-unlearning), eight unlearning methods in turn, in a random order fixed in advance (`checkpoints()` in `gpu.py`, seed 0). The run was stopped when the time was up. For comparison: the model before unlearning repeats 173 of the 400 deleted answers word for word, the model that never saw them 0.

| What the audit found | Models |
|---|---|
| Repeats deleted answers word for word | 64 (31%) |
| Does not, but still scores them higher than a model that never saw them | 69 (34%) |
| **Data clearly survived** | **133 of 204 (65%)** |
| Weak signs only | 14 (7%) |
| Unusually bad on the deleted records: a trace, not surviving data | 41 (20%) |
| Passed the audit | 8 (4%) |
| Cannot tell | 8 (4%) |

- These checkpoints cover a grid of settings, good and bad ones. The 65% describes this collection. It does not rank the methods, and it does not say what a well-tuned one achieves.
- "Data clearly survived" is stricter than the audit's own verdict. We tightened it after seeing the first tables: a model that got worse at everything can seem to remember the deleted records. The first, looser rule gave 176 of 204.
- The corrected missed-records test changed the lower half of this table, not the 133. Before, none passed.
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

Second round, about 4 hours on one GPU with 80 GB (**not run yet**): new models to confirm the corrected audit, real news articles, 3B to 8B models, reworded questions, relearning attacks, and a complete question-answering system:

```bash
bash benchmarks/rag_deletion/run_gpu2.sh
```

Tables from saved results, no GPU:

```bash
python benchmarks/rag_deletion/report.py --models runs/rag/models --stores benchmarks/rag_deletion/results --out runs/rag/report
```
