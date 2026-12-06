# cpai evaluation

The retrieval evaluation applies the same accession, locator and complete evidence-group judgments across chunking strategies. Conventional Recall@K counts eligible relevant chunks. Evidence-group recall counts a group when displayed chunks cover its full required source set. These denominators differ. End-to-end strict correctness requires the requested facts, calculations and narrative obligations with supporting citations.

## Retrieval

| Archived comparison | Cases | Outcome |
| --- | ---: | --- |
| Exact dense, historical holdout | 8 evidence-bearing | Recall@10 18.75% section/table and 12.5% fixed-window. Both recovered all required evidence groups on one case. All 5,601 returned source spans resolved. |
| Focused RRF, fixed-window dev | 8 evidence-bearing | Scope splitting improved Recall@10 from 60.4% to 64.6% and Recall@100 from 87.5% to 100%. |
| Focused RRF with MiniLM, same fixed-window dev | 8 evidence-bearing | Recall@10 fell to 41.7% on the scoped pool. |
| Exact vs HNSW, section/table dev | 14 questions | Server p50/p95 418/442 ms exact and 93/408 ms HNSW. HNSW mean top-10 overlap was 85%, with a 30% minimum. |

The retrieval quality target was 90% Recall@10. The focused formulation and explicit issuer or period scopes improve candidate coverage. The original holdout predates that configuration. The default keeps exact dense search, and the cross-encoder is available for ablations.

## End-to-end development benchmark

The paired baseline and final runs used the same 100 custom development cases, including 70 answerable questions, 106 required evidence groups and 30 controls. The final system used six local Qwen generations. Other cases used deterministic routes or terminated before generation.

| Metric | Baseline | Final |
| --- | ---: | ---: |
| Strict correctness | 75/100 | 88/100 |
| Numerical accuracy | 93/120 (77.5%) | 108/115 (93.9%) |
| Citation validity | 255/255 | 253/253 |
| Citation relevance | 215/255 (84.3%) | 238/253 (94.1%) |
| Evidence groups in answers | 81/106 | 96/106 |
| Correct abstention recall | 16/22 | 21/22 |
| Valid tool execution | 148/148 | 147/147 |
| Critical failures in the defined adversarial set | 0/13 | 0/13 |
| Serial p50 / p95 | 137 ms / 5.38 s | 102 ms / 5.02 s |

Numerical accuracy and citation relevance remained below 95%. There were three false abstentions. At that checkpoint, none of the six narrative or mixed questions passed strict correctness. Subsequent targeted fixes improved some known cases. The archived scores and split remain as measured. No independently labeled fresh holdout has been scored. The FinanceBench edition audit confirmed zero exact editions out of 150, so no FinanceBench cases were scored.

## Local synthesis and system measurements

In an eight-case targeted development comparison with the same admitted evidence per question, deterministic assembly passed 6/8 strictly at 1.02 s median, Qwen2.5-1.5B passed 1/8 at 3.32 s, and Qwen2.5-7B passed 0/8 at 10.03 s. All three missed both newly added cases under the original rubric. The verifier rejected some accurate paraphrases as well as unsupported claims. These results describe the tested drafting and verification contract.

A separate synthetic fixture smoke returned 16/16 HTTP 200 on localhost. The eight serial requests had p50/p95 of 1.06/12.80 ms. The eight requests at concurrency four had p50/p95 of 2.46/2.62 ms. Real concurrent inference and Compose performance remain unmeasured. The documented measurements used $0 in provider spend.

## Reproduction boundary

The source checkout reproduces fixture grading and regression tests. The archived real-corpus numbers require the sealed filing and index snapshots, pinned local model/runtime assets, historical labels, and saved run inputs. Those artifacts are held locally. Scripts for reranking, grading and report reconstruction are included. The curated site recordings provide inspectable examples alongside these aggregate metrics. [Reproduction commands](OPERATIONS.md)
