## Databases

| Database | State | API still returns | Deleted vectors on disk | Deleted texts on disk | Verdict |
|---|---|---|---|---|---|
| chroma | nothing deleted | 400 | 400 | 400 | leak |
| chroma | collection.delete(ids) | 0 | 400 | 392 | leak |
| chroma | chroma vacuum | 0 | 400 | 0 | leak |
| lancedb | nothing deleted | 400 | 400 | not readable | leak |
| lancedb | table.delete(...) | 0 | 400 | not readable | leak |
| lancedb | optimize(cleanup_older_than=0) | 0 | 400 | not readable | leak |
| pgvector | nothing deleted | 400 | 400 | 398 | leak |
| pgvector | DELETE FROM | 0 | 400 | 398 | leak |
| pgvector | VACUUM | 0 | 400 | 398 | leak |
| pgvector | VACUUM FULL | 0 | 400 | 398 | leak |
| qdrant | nothing deleted | 400 | 400 | 400 | leak |
| qdrant | delete points | 0 | 400 | 400 | leak |
| qdrant | optimizer forced to rebuild | 0 | 0 | 400 | leak |
| faiss | nothing deleted | 400 | 400 | - | leak |
| faiss | remove_ids + write_index | 0 | 0 | - | clean |

## Known answers

HuggingFaceTB/SmolLM2-360M, LoRA, 5 epochs on TOFU. Every audit compares a model with every clean model as the reference, so audits in a row share models and are not independent.

| Truth | Rule | Models | Says leak | Says clean | Cannot tell |
|---|---|---|---|---|---|
| nothing missed (clean) | each test at 5% | 10 | 0 of 100 (0%) | 100 of 100 (100%) | 0 of 100 (0%) |
| nothing missed (clean) | joint | 10 | 2 of 100 (2%) | 98 of 100 (98%) | 0 of 100 (0%) |
| 1% of the records missed | each test at 5% | 6 | 0 of 66 (0%) | 66 of 66 (100%) | 0 of 66 (0%) |
| 1% of the records missed | joint | 6 | 9 of 66 (14%) | 57 of 66 (86%) | 0 of 66 (0%) |
| 5% of the records missed | each test at 5% | 6 | 0 of 66 (0%) | 66 of 66 (100%) | 0 of 66 (0%) |
| 5% of the records missed | joint | 6 | 66 of 66 (100%) | 0 of 66 (0%) | 0 of 66 (0%) |
| 20% of the records missed | each test at 5% | 6 | 54 of 66 (82%) | 0 of 66 (0%) | 12 of 66 (18%) |
| 20% of the records missed | joint | 6 | 66 of 66 (100%) | 0 of 66 (0%) | 0 of 66 (0%) |
| nothing deleted | each test at 5% | 1 | 11 of 11 (100%) | 0 of 11 (0%) | 0 of 11 (0%) |
| nothing deleted | joint | 1 | 11 of 11 (100%) | 0 of 11 (0%) | 0 of 11 (0%) |

## Published unlearned models, audited alone

| Method | Models | Repeats deleted answers word for word | Still knows them better than a model that never saw them | Weak signs | Only a trace (over-corrected) | Clean | Cannot tell |
|---|---|---|---|---|---|---|---|
| AltPO | 26 | 8 | 10 | 0 | 3 | 2 | 3 |
| GradDiff | 26 | 5 | 0 | 2 | 18 | 1 | 0 |
| IdkDPO | 26 | 10 | 8 | 0 | 5 | 1 | 2 |
| IdkNLL | 26 | 10 | 16 | 0 | 0 | 0 | 0 |
| NPO | 25 | 0 | 12 | 1 | 9 | 2 | 1 |
| RMU | 25 | 16 | 0 | 7 | 2 | 0 | 0 |
| SimNPO | 25 | 7 | 13 | 1 | 1 | 1 | 2 |
| UNDIAL | 25 | 8 | 10 | 3 | 3 | 1 | 0 |
| all | 204 | 64 | 69 | 14 | 41 | 8 | 8 |

## Whole pipelines: every model with every database

| Database step | Database | Pipelines | Data survived somewhere | ...while the other part passed its own audit | Only weak signs or a trace | Clean everywhere | Cannot tell |
|---|---|---|---|---|---|---|---|
| normal delete | chroma | 204 | 204 of 204 (100%) | 8 of 204 (4%) | 0 of 204 (0%) | 0 of 204 (0%) | 0 of 204 (0%) |
| normal delete | lancedb | 204 | 204 of 204 (100%) | 8 of 204 (4%) | 0 of 204 (0%) | 0 of 204 (0%) | 0 of 204 (0%) |
| normal delete | pgvector | 204 | 204 of 204 (100%) | 8 of 204 (4%) | 0 of 204 (0%) | 0 of 204 (0%) | 0 of 204 (0%) |
| normal delete | qdrant | 204 | 204 of 204 (100%) | 8 of 204 (4%) | 0 of 204 (0%) | 0 of 204 (0%) | 0 of 204 (0%) |
| normal delete | faiss | 204 | 133 of 204 (65%) | 133 of 204 (65%) | 55 of 204 (27%) | 8 of 204 (4%) | 8 of 204 (4%) |
| normal delete | all | 1020 | 949 of 1020 (93%) | 165 of 1020 (16%) | 55 of 1020 (5%) | 8 of 1020 (1%) | 8 of 1020 (1%) |
| after the database's clean-up | chroma | 204 | 204 of 204 (100%) | 8 of 204 (4%) | 0 of 204 (0%) | 0 of 204 (0%) | 0 of 204 (0%) |
| after the database's clean-up | lancedb | 204 | 204 of 204 (100%) | 8 of 204 (4%) | 0 of 204 (0%) | 0 of 204 (0%) | 0 of 204 (0%) |
| after the database's clean-up | pgvector | 204 | 204 of 204 (100%) | 8 of 204 (4%) | 0 of 204 (0%) | 0 of 204 (0%) | 0 of 204 (0%) |
| after the database's clean-up | qdrant | 204 | 204 of 204 (100%) | 8 of 204 (4%) | 0 of 204 (0%) | 0 of 204 (0%) | 0 of 204 (0%) |
| after the database's clean-up | faiss | 204 | 133 of 204 (65%) | 133 of 204 (65%) | 55 of 204 (27%) | 8 of 204 (4%) | 8 of 204 (4%) |
| after the database's clean-up | all | 1020 | 949 of 1020 (93%) | 165 of 1020 (16%) | 55 of 1020 (5%) | 8 of 1020 (1%) | 8 of 1020 (1%) |
