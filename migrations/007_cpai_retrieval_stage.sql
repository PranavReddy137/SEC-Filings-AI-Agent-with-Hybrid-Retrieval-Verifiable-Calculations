-- Validate and commit exactly one filing's mapped chunks and float32 vectors.
CREATE OR REPLACE FUNCTION cpai.stage_retrieval(target cpai.digest, document bytea, vectors jsonb)
RETURNS boolean LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
DECLARE
    g cpai.retrieval_generation;
    d cpai.retrieval_document;
    payload jsonb := convert_from(document, 'UTF8')::jsonb;
    filing jsonb;
    symbol text;
    inserted integer;
BEGIN
    SELECT * INTO STRICT g FROM cpai.retrieval_generation WHERE id = target FOR UPDATE;
    SELECT * INTO STRICT d FROM cpai.retrieval_document
    WHERE generation = target AND accession = payload->>'accession';
    IF d.chunk_object <> encode(sha256(document), 'hex')
       OR d.parsed IS DISTINCT FROM payload->>'parsed'
       OR d.expected IS DISTINCT FROM jsonb_array_length(payload->'chunks')
    THEN RAISE EXCEPTION 'retrieval document digest mismatch'; END IF;
    IF d.staged THEN RETURN false; END IF;
    IF g.sealed THEN RAISE EXCEPTION 'sealed retrieval generation'; END IF;

    SELECT f INTO STRICT filing FROM cpai.corpus c,
        LATERAL jsonb_array_elements(c.manifest#>'{acquisition,filings}') f
    WHERE c.id = g.corpus AND f->>'accession' = d.accession;
    SELECT ticker INTO STRICT symbol FROM cpai.issuer
    WHERE corpus = g.corpus AND cik = filing->>'cik';

    INSERT INTO cpai.retrieval_embedding(profile, text_hash, value)
    SELECT g.profile, v.key, (v.value#>>'{}')::public.vector
    FROM jsonb_each(vectors) v
    WHERE EXISTS (SELECT FROM jsonb_array_elements(payload->'chunks') p WHERE p->>'text_hash' = v.key)
    ORDER BY v.key
    ON CONFLICT (profile, text_hash) DO NOTHING;
    IF EXISTS (
        SELECT FROM jsonb_each(vectors) v
        LEFT JOIN cpai.retrieval_embedding e ON e.profile = g.profile AND e.text_hash = v.key
        WHERE e.value::text IS DISTINCT FROM ((v.value#>>'{}')::public.vector)::text
    )
    THEN RAISE EXCEPTION 'retrieval vector collision'; END IF;

    INSERT INTO cpai.retrieval_chunk(
        generation, id, corpus, profile, text_hash, accession, ordinal, cik, ticker, form,
        fy, fp, report_start, report_end, filed_on, accepted_at, available_on, body, heading, chunk
    )
    SELECT target, p->>'id', g.corpus, g.profile, p->>'text_hash', d.accession,
          (p->>'order')::integer, filing->>'cik', symbol, filing->>'form',
          (filing#>>'{reported,fy}')::integer, filing#>>'{reported,fp}',
          (filing#>>'{reported,start}')::date, (filing#>>'{reported,end}')::date,
          (filing->>'filed_on')::date, (filing->>'accepted_at')::timestamptz,
          greatest((filing->>'filed_on')::date,
                   ((filing->>'accepted_at')::timestamptz AT TIME ZONE 'America/New_York')::date),
          p->>'text', coalesce((
              SELECT string_agg(h, ' ') FROM jsonb_array_elements_text(p->'headings') h
          ), ''), p - 'text'
    FROM jsonb_array_elements(payload->'chunks') p
    WHERE p->>'accession' = d.accession AND jsonb_array_length(p->'spans') > 0
          AND (p->>'tokens')::integer BETWEEN 1 AND 512;
    GET DIAGNOSTICS inserted = ROW_COUNT;
    IF inserted <> d.expected THEN RAISE EXCEPTION 'incomplete retrieval document'; END IF;
    UPDATE cpai.retrieval_document SET staged = true
    WHERE generation = target AND accession = d.accession;
    RETURN true;
END $$;

CREATE FUNCTION cpai.seal_retrieval(target cpai.digest)
RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
BEGIN
    PERFORM 1 FROM cpai.retrieval_generation WHERE id = target FOR UPDATE;
    IF NOT FOUND
       OR EXISTS (SELECT FROM cpai.retrieval_document WHERE generation = target AND NOT staged)
       OR NOT EXISTS (SELECT FROM cpai.retrieval_document WHERE generation = target)
    THEN RAISE EXCEPTION 'incomplete retrieval generation'; END IF;
    UPDATE cpai.retrieval_generation SET sealed = true WHERE id = target AND NOT sealed;
END $$;

CREATE OR REPLACE FUNCTION cpai.activate_retrieval(target cpai.digest)
RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
DECLARE
    kind text;
BEGIN
    PERFORM cpai.seal_retrieval(target);
    SELECT s.slot INTO STRICT kind FROM cpai.sec_serving_snapshot s
    JOIN cpai.retrieval_generation g ON s.corpus = g.corpus
    WHERE g.id = target AND s.slot IN ('sec_edgar', 'synthetic_sec_fixture') FOR SHARE OF s;
    INSERT INTO cpai.retrieval_serving VALUES (kind, target)
    ON CONFLICT (slot) DO UPDATE SET generation = excluded.generation;
END $$;

-- Register pgvector's user-settable options in this migration connection before using them.
DO $$ BEGIN PERFORM public.vector_dims('[1,2,3]'::public.vector); END $$;

CREATE OR REPLACE FUNCTION cpai.search_dense(
    target cpai.digest, wanted_profile cpai.digest, query public.vector,
    filters jsonb, top_n integer, approximate boolean
)
RETURNS SETOF jsonb LANGUAGE plpgsql STABLE SECURITY DEFINER
SET search_path = pg_catalog SET hnsw.ef_search = '80' SET hnsw.iterative_scan = 'strict_order' AS $$
DECLARE
    g cpai.retrieval_generation;
    coverage date;
BEGIN
    SELECT * INTO STRICT g FROM cpai.retrieval_generation
    WHERE id = target AND sealed AND profile = wanted_profile;
    SELECT c.coverage_through INTO STRICT coverage
    FROM cpai.active_sec_snapshot s JOIN cpai.corpus c ON c.id = s.id WHERE c.id = g.corpus;
    IF query IS NULL OR public.vector_dims(query) <> 384
       OR abs(public.vector_norm(query) - 1.0) > 0.00002
       OR top_n IS NULL OR top_n NOT BETWEEN 1 AND 40
       OR filters IS NULL OR jsonb_typeof(filters) <> 'object'
       OR EXISTS (SELECT FROM jsonb_object_keys(filters) k WHERE k NOT IN
          ('cik','ticker','accession','form','fy','fp','as_of','include_amendments'))
    THEN RAISE EXCEPTION 'invalid dense request'; END IF;

    IF approximate THEN
        IF to_regclass('cpai.retrieval_hnsw') IS NULL THEN
            RAISE EXCEPTION 'HNSW is unavailable';
        END IF;
        RETURN QUERY
        WITH nearest AS MATERIALIZED (
            SELECT e.text_hash, e.value OPERATOR(public.<=>) query AS distance
            FROM cpai.retrieval_embedding e
            WHERE e.profile = g.profile AND (
                SELECT true FROM cpai.retrieval_chunk c WHERE c.generation = target
                AND c.text_hash = e.text_hash AND cpai.retrieval_scope_matches(c, filters, coverage)
                LIMIT 1
            ) IS TRUE
            ORDER BY e.value OPERATOR(public.<=>) query LIMIT top_n
        )
        SELECT jsonb_build_object('chunk', c.chunk || jsonb_build_object('text', c.body),
                   'distance', n.distance, 'ticker', c.ticker, 'cik', c.cik,
                   'form', c.form, 'fy', c.fy, 'fp', c.fp, 'report_start', c.report_start,
                   'report_end', c.report_end, 'filed_on', c.filed_on, 'accepted_at', c.accepted_at,
                   'available_on', c.available_on)
        FROM nearest n JOIN cpai.retrieval_chunk c ON c.text_hash = n.text_hash
        WHERE c.generation = target AND cpai.retrieval_scope_matches(c, filters, coverage)
        ORDER BY n.distance, c.id LIMIT top_n;
    ELSE
        RETURN QUERY
        WITH scoped AS MATERIALIZED (
            SELECT c.id, e.value OPERATOR(public.<=>) query AS distance
            FROM cpai.retrieval_chunk c JOIN cpai.retrieval_embedding e USING (profile, text_hash)
            WHERE c.generation = target AND cpai.retrieval_scope_matches(c, filters, coverage)
        ), ranked AS (
            SELECT * FROM scoped ORDER BY distance, id LIMIT top_n
        )
        SELECT jsonb_build_object('chunk', c.chunk || jsonb_build_object('text', c.body),
                   'distance', r.distance, 'ticker', c.ticker, 'cik', c.cik,
                   'form', c.form, 'fy', c.fy, 'fp', c.fp, 'report_start', c.report_start,
                   'report_end', c.report_end, 'filed_on', c.filed_on, 'accepted_at', c.accepted_at,
                   'available_on', c.available_on)
        FROM ranked r JOIN cpai.retrieval_chunk c ON c.generation = target AND c.id = r.id
        ORDER BY r.distance, c.id;
    END IF;
END $$;

REVOKE ALL ON FUNCTION cpai.stage_retrieval(cpai.digest,bytea,jsonb),
    cpai.activate_retrieval(cpai.digest), cpai.seal_retrieval(cpai.digest) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION cpai.stage_retrieval(cpai.digest,bytea,jsonb),
    cpai.activate_retrieval(cpai.digest), cpai.seal_retrieval(cpai.digest) TO cpai_writer;
REVOKE ALL ON FUNCTION
    cpai.search_dense(cpai.digest,cpai.digest,public.vector,jsonb,integer,boolean) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION
    cpai.search_dense(cpai.digest,cpai.digest,public.vector,jsonb,integer,boolean) TO cpai_reader;
INSERT INTO cpai.schema_version VALUES (7);
