-- Both retrieval lanes run inside one statement snapshot using an explicit sealed generation.
CREATE FUNCTION cpai.search_lexical(
    target cpai.digest, wanted_profile cpai.digest, query text, filters jsonb, top_n integer
)
RETURNS SETOF jsonb LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = pg_catalog AS $$
DECLARE
    source_coverage date;
    terms tsquery;
BEGIN
    SELECT c.coverage_through INTO STRICT source_coverage
    FROM cpai.retrieval_generation g
    JOIN cpai.active_sec_snapshot s ON s.id = g.corpus
    JOIN cpai.corpus c ON c.id = g.corpus
    WHERE g.id = target AND g.profile = wanted_profile AND g.sealed;

    IF query IS NULL OR length(btrim(query)) NOT BETWEEN 1 AND 2000
       OR top_n IS NULL OR top_n NOT BETWEEN 1 AND 40
       OR filters IS NULL OR jsonb_typeof(filters) <> 'object'
       OR EXISTS (SELECT FROM jsonb_object_keys(filters) k WHERE k NOT IN
          ('cik','ticker','accession','form','fy','fp','as_of','include_amendments'))
    THEN RAISE EXCEPTION 'invalid lexical request'; END IF;

    terms := websearch_to_tsquery('pg_catalog.english'::regconfig, query);
    IF numnode(terms) = 0 OR querytree(terms) = 'T' THEN
        RETURN;
    END IF;

    RETURN QUERY
    WITH ranked AS MATERIALIZED (
        SELECT c.id, ts_rank_cd(c.lexical, terms) AS score
        FROM cpai.retrieval_chunk c
        WHERE c.generation = target AND c.lexical @@ terms
          AND cpai.retrieval_scope_matches(c, filters, source_coverage)
        ORDER BY score DESC, c.id COLLATE "C"
        LIMIT top_n
    )
    SELECT jsonb_build_object('chunk', c.chunk || jsonb_build_object('text', c.body),
               'score', r.score, 'ticker', c.ticker, 'cik', c.cik,
               'form', c.form, 'fy', c.fy, 'fp', c.fp, 'report_start', c.report_start,
               'report_end', c.report_end, 'filed_on', c.filed_on, 'accepted_at', c.accepted_at,
               'available_on', c.available_on)
    FROM ranked r JOIN cpai.retrieval_chunk c ON c.generation = target AND c.id = r.id
    ORDER BY r.score DESC, r.id COLLATE "C";
END $$;

REVOKE ALL ON FUNCTION cpai.search_lexical(cpai.digest,cpai.digest,text,jsonb,integer) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION cpai.search_lexical(cpai.digest,cpai.digest,text,jsonb,integer)
    TO cpai_reader;

CREATE FUNCTION cpai.search_retrieval_lanes(
    target cpai.digest, wanted_profile cpai.digest, query_text text, query_vector public.vector,
    filters jsonb, top_n integer, approximate boolean
)
RETURNS jsonb LANGUAGE plpgsql STABLE SET search_path = pg_catalog AS $$
DECLARE
    started timestamptz;
    dense_ms double precision;
    lexical_ms double precision;
    dense jsonb := '[]';
    lexical jsonb := '[]';
BEGIN
    IF query_vector IS NULL AND query_text IS NULL THEN
        RAISE EXCEPTION 'at least one retrieval lane is required';
    END IF;
    IF query_vector IS NOT NULL THEN
        started := clock_timestamp();
        SELECT coalesce(jsonb_agg(result.hit ORDER BY result.rank), '[]') INTO dense
        FROM cpai.search_dense(target, wanted_profile, query_vector, filters, top_n, approximate)
            WITH ORDINALITY AS result(hit, rank);
        dense_ms := 1000 * extract(epoch FROM clock_timestamp() - started);
    END IF;
    IF query_text IS NOT NULL THEN
        started := clock_timestamp();
        SELECT coalesce(jsonb_agg(result.hit ORDER BY result.rank), '[]') INTO lexical
        FROM cpai.search_lexical(target, wanted_profile, query_text, filters, top_n)
            WITH ORDINALITY AS result(hit, rank);
        lexical_ms := 1000 * extract(epoch FROM clock_timestamp() - started);
    END IF;
    RETURN jsonb_build_object('dense', dense, 'lexical', lexical,
                              'dense_ms', dense_ms, 'lexical_ms', lexical_ms);
END $$;

REVOKE ALL ON FUNCTION cpai.search_retrieval_lanes(
    cpai.digest,cpai.digest,text,public.vector,jsonb,integer,boolean
) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION cpai.search_retrieval_lanes(
    cpai.digest,cpai.digest,text,public.vector,jsonb,integer,boolean
) TO cpai_reader;
INSERT INTO cpai.schema_version VALUES (9);
