-- Widen the existing exact lanes only for a single accession. Keep their
-- security properties, ranking and older migration fingerprints intact.
DO $migration$
DECLARE
    signature regprocedure;
    definition text;
    old_guard constant text := 'top_n NOT BETWEEN 1 AND 40';
    new_guard text;
BEGIN
    -- Register pgvector's user-settable HNSW options in this connection.
    PERFORM public.vector_dims('[1,2,3]'::public.vector);
    FOREACH signature IN ARRAY ARRAY[
        'cpai.search_dense(cpai.digest,cpai.digest,public.vector,jsonb,integer,boolean)'::regprocedure,
        'cpai.search_lexical(cpai.digest,cpai.digest,text,jsonb,integer)'::regprocedure
    ] LOOP
        definition := pg_get_functiondef(signature);
        IF (length(definition) - length(replace(definition, old_guard, ''))) <> length(old_guard)
        THEN RAISE EXCEPTION 'unexpected cpai retrieval definition'; END IF;
        new_guard := 'top_n NOT BETWEEN 1 AND 100 OR (top_n > 40 AND '
                     || '(filters->>''accession'' IS NULL';
        IF signature::text LIKE 'cpai.search_dense%' THEN
            new_guard := new_guard || ' OR approximate IS DISTINCT FROM FALSE';
        END IF;
        EXECUTE replace(definition, old_guard, new_guard || '))');
    END LOOP;
END $migration$;
INSERT INTO cpai.schema_version VALUES (10);
