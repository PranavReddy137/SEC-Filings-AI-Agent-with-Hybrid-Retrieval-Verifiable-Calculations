-- Immutable chunks and embeddings staged against an existing sealed SEC corpus.
CREATE TABLE cpai.retrieval_generation (
    id cpai.digest PRIMARY KEY,
    corpus cpai.digest NOT NULL REFERENCES cpai.corpus,
    manifest cpai.digest NOT NULL,
    profile cpai.digest NOT NULL,
    strategy text NOT NULL CHECK (strategy IN ('section-table', 'fixed')),
    sealed boolean NOT NULL DEFAULT false,
    UNIQUE (manifest, profile),
    UNIQUE (id, corpus, profile)
);
CREATE TABLE cpai.retrieval_document (
    generation cpai.digest REFERENCES cpai.retrieval_generation,
    accession text,
    parsed cpai.digest NOT NULL,
    chunk_object cpai.digest NOT NULL,
    expected integer NOT NULL CHECK (expected > 0),
    staged boolean NOT NULL DEFAULT false,
    PRIMARY KEY (generation, accession)
);
CREATE TABLE cpai.retrieval_embedding (
    profile cpai.digest,
    text_hash cpai.digest,
    value public.vector(384) NOT NULL CHECK (abs(public.vector_norm(value) - 1.0) <= 0.00002),
    PRIMARY KEY (profile, text_hash)
);
CREATE TABLE cpai.retrieval_chunk (
    generation cpai.digest,
    id cpai.digest,
    corpus cpai.digest NOT NULL,
    profile cpai.digest NOT NULL,
    text_hash cpai.digest NOT NULL,
    accession text NOT NULL,
    ordinal integer NOT NULL CHECK (ordinal >= 0),
    cik cpai.cik NOT NULL,
    ticker text NOT NULL,
    form text NOT NULL CHECK (form IN ('10-K', '10-Q', '10-K/A', '10-Q/A')),
    fy integer NOT NULL,
    fp text NOT NULL,
    report_start date NOT NULL,
    report_end date NOT NULL,
    filed_on date NOT NULL,
    accepted_at timestamptz NOT NULL,
    available_on date NOT NULL,
    body text NOT NULL,
    heading text NOT NULL,
    chunk jsonb NOT NULL,
    lexical tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('pg_catalog.english'::regconfig, heading), 'A') ||
        setweight(to_tsvector('pg_catalog.english'::regconfig, body), 'B')
    ) STORED,
    PRIMARY KEY (generation, id),
    UNIQUE (generation, accession, ordinal),
    FOREIGN KEY (generation, corpus, profile) REFERENCES cpai.retrieval_generation (id, corpus, profile),
    FOREIGN KEY (generation, accession) REFERENCES cpai.retrieval_document,
    FOREIGN KEY (corpus, accession) REFERENCES cpai.sec_document,
    FOREIGN KEY (profile, text_hash) REFERENCES cpai.retrieval_embedding
);
CREATE INDEX retrieval_scope ON cpai.retrieval_chunk (generation, cik, fy, fp, form, available_on);
CREATE INDEX retrieval_edition ON cpai.retrieval_chunk (generation, ticker, form, report_end);
CREATE INDEX retrieval_chunk_vector ON cpai.retrieval_chunk (generation, text_hash);
CREATE INDEX retrieval_lexical ON cpai.retrieval_chunk USING gin (lexical);

CREATE TABLE cpai.retrieval_serving (
    slot text PRIMARY KEY CHECK (slot IN ('sec_edgar','synthetic_sec_fixture')),
    generation cpai.digest NOT NULL REFERENCES cpai.retrieval_generation
);

CREATE FUNCTION cpai.open_retrieval(bundle bytea, model_profile cpai.digest)
RETURNS cpai.digest LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
DECLARE
    payload jsonb := convert_from(bundle, 'UTF8')::jsonb;
    manifest_id cpai.digest := encode(sha256(bundle), 'hex');
    key cpai.digest := encode(sha256(convert_to(manifest_id || model_profile, 'UTF8')), 'hex');
    source_id cpai.digest := payload->>'corpus';
    source cpai.corpus;
BEGIN
    SELECT * INTO STRICT source FROM cpai.corpus WHERE id = source_id AND sealed;
    IF payload->>'version' IS DISTINCT FROM '1'
       OR payload->>'strategy' IS NULL
       OR jsonb_array_length(payload->'documents') IS DISTINCT FROM source.expected_filings
       OR EXISTS (
           SELECT FROM jsonb_array_elements(payload->'documents') d
           WHERE NOT EXISTS (
               SELECT FROM cpai.sec_document r WHERE r.corpus = source_id
               AND r.accession = d->>'accession' AND r.parsed_digest = d->>'parsed'
           )
       )
    THEN RAISE EXCEPTION 'invalid retrieval inventory'; END IF;
    INSERT INTO cpai.retrieval_generation(id, corpus, manifest, profile, strategy)
    VALUES (key, source_id, manifest_id, model_profile, payload->>'strategy')
    ON CONFLICT (id) DO NOTHING;
    IF FOUND THEN
        INSERT INTO cpai.retrieval_document(generation, accession, parsed, chunk_object, expected)
        SELECT key, d->>'accession', d->>'parsed', d->>'object_hash', (d->>'count')::integer
        FROM jsonb_array_elements(payload->'documents') d;
    END IF;
    RETURN key;
END $$;

CREATE FUNCTION cpai.retrieval_pending(target cpai.digest)
RETURNS SETOF text LANGUAGE sql SECURITY DEFINER SET search_path = pg_catalog AS $$
    SELECT accession FROM cpai.retrieval_document WHERE generation = target AND NOT staged;
$$;

CREATE VIEW cpai.active_retrieval AS
    SELECT g.id, g.corpus, g.manifest, g.profile, g.strategy, a.slot
    FROM cpai.retrieval_serving a JOIN cpai.retrieval_generation g ON a.generation = g.id
    JOIN cpai.active_sec_snapshot s ON s.id = g.corpus AND s.source_kind = a.slot
    WHERE g.sealed;

CREATE FUNCTION cpai.retrieval_scope_matches(
    c cpai.retrieval_chunk, filters jsonb, coverage date
)
RETURNS boolean LANGUAGE sql IMMUTABLE PARALLEL SAFE SET search_path = pg_catalog AS $$
    SELECT (NOT filters ? 'cik' OR c.cik = filters->>'cik')
       AND (NOT filters ? 'ticker' OR c.ticker = filters->>'ticker')
       AND (NOT filters ? 'accession' OR c.accession = filters->>'accession')
       AND (NOT filters ? 'form' OR c.form = filters->>'form')
       AND (NOT filters ? 'fy' OR c.fy = (filters->>'fy')::integer)
       AND (NOT filters ? 'fp' OR c.fp = filters->>'fp')
       AND (NOT filters ? 'as_of' OR c.available_on < least((filters->>'as_of')::date, coverage))
       AND (coalesce((filters->>'include_amendments')::boolean, false) OR c.form NOT LIKE '%/A');
$$;

REVOKE ALL ON FUNCTION cpai.open_retrieval(bytea,cpai.digest),
    cpai.retrieval_pending(cpai.digest),
    cpai.retrieval_scope_matches(cpai.retrieval_chunk,jsonb,date) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION cpai.open_retrieval(bytea,cpai.digest),
    cpai.retrieval_pending(cpai.digest) TO cpai_writer;
GRANT SELECT ON cpai.active_retrieval TO cpai_reader;
INSERT INTO cpai.schema_version VALUES (6);
