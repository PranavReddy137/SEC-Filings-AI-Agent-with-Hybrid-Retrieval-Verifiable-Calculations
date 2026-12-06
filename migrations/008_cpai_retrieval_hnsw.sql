-- Optional ANN experiment. Exact search remains the default, with no dependency on this index.
SET LOCAL maintenance_work_mem = '256MB';
SET LOCAL max_parallel_maintenance_workers = 2;
CREATE INDEX retrieval_hnsw ON cpai.retrieval_embedding
    USING hnsw (value public.vector_cosine_ops) WITH (m = 16, ef_construction = 64);
ANALYZE cpai.retrieval_embedding;
ANALYZE cpai.retrieval_chunk;
INSERT INTO cpai.schema_version VALUES (8);
