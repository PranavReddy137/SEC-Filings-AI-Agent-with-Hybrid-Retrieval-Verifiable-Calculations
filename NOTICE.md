# cpai attribution

The original cpai source currently has no project license grant.

The recordings and catalog use public SEC EDGAR filings. Issuers and original accession-specific documents are linked from the evidence views. The static bundle contains selected excerpts and derived financial observations. The SEC publishes reuse guidance for public EDGAR filing content. [SEC EDGAR APIs](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) · [SEC reuse FAQ](https://www.sec.gov/about/webmaster-frequently-asked-questions)

Optional runtime assets and their upstream terms are listed below. The release bundles none of their weights or binaries.

| Component | Upstream license and pinned source |
| --- | --- |
| BGE small English v1.5 encoder | [MIT, revision 5c38ec7](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a) |
| MS MARCO MiniLM-L6-v2 reranker | [Apache-2.0, revision eeed17e](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/eeed17e3bfc6fa06a790f2d12a9501fec587fccf) |
| Qwen2.5-1.5B-Instruct GGUF | [Apache-2.0, revision 91cad51](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) |
| Qwen2.5-7B-Instruct GGUF, evaluation only | [Apache-2.0](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF) |
| llama.cpp | [MIT, b12375](https://github.com/ggml-org/llama.cpp/blob/b12375/LICENSE) |
| PostgreSQL and pgvector | [PostgreSQL License](https://www.postgresql.org/about/licence/) · [pgvector v0.8.7](https://github.com/pgvector/pgvector/blob/v0.8.7/LICENSE) |
| FinanceBench, edition audit only | [Dataset card and terms](https://huggingface.co/datasets/PatronusAI/financebench) |

Python dependencies are enumerated in `uv.lock` and distributed by their publishers under their respective licenses.
