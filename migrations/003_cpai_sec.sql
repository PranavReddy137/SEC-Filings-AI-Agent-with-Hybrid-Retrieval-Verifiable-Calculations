-- Filing HTML and structured blocks remain in immutable project-local content storage.
-- The real corpus reuses corpus, issuer and sealing, with its own active slot.
CREATE TABLE cpai.sec_document (
    corpus cpai.digest REFERENCES cpai.corpus, accession text,
    parsed_digest cpai.digest NOT NULL, asset_digest cpai.digest NOT NULL,
    receipt jsonb NOT NULL, expected_facts integer NOT NULL CHECK (expected_facts >= 0),
    PRIMARY KEY (corpus, accession)
);
CREATE TABLE cpai.sec_fact (
    corpus cpai.digest, accession text, id cpai.digest,
    ordinal integer NOT NULL CHECK (ordinal > 0),
    fact jsonb NOT NULL,
    metric text GENERATED ALWAYS AS (fact->>'metric') STORED,
    amount numeric GENERATED ALWAYS AS ((fact->>'value')::numeric) STORED,
    CHECK ((fact->>'id') IS NOT DISTINCT FROM id),
    CHECK ((fact->>'status') IN ('anchored','unverified','conflicting')),
    CHECK (fact->>'status' <> 'anchored' OR COALESCE(fact->>'block_id','') ~ '^[0-9a-f]{64}$'),
    CHECK (amount IS NULL OR amount::text NOT IN ('NaN', 'Infinity', '-Infinity')),
    PRIMARY KEY (corpus, id), UNIQUE (corpus, accession, ordinal),
    FOREIGN KEY (corpus, accession) REFERENCES cpai.sec_document
);
CREATE INDEX sec_fact_metric ON cpai.sec_fact (corpus, accession, metric);
CREATE TABLE cpai.sec_serving_snapshot (
    singleton boolean PRIMARY KEY CHECK (singleton),
    corpus cpai.digest NOT NULL REFERENCES cpai.corpus
);
CREATE TRIGGER open_corpus BEFORE INSERT ON cpai.sec_document
    FOR EACH ROW EXECUTE FUNCTION cpai.require_open();
CREATE TRIGGER open_corpus BEFORE INSERT ON cpai.sec_fact
    FOR EACH ROW EXECUTE FUNCTION cpai.require_open();

CREATE FUNCTION cpai.open_sec(target cpai.digest, payload jsonb)
RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
DECLARE manifest jsonb := payload->'acquisition';
BEGIN
    IF manifest->>'kind' IS DISTINCT FROM 'sec_edgar'
       OR manifest->>'rights' IS DISTINCT FROM 'sec-public-edgar-local-research'
       OR jsonb_array_length(manifest->'issuers') IS DISTINCT FROM 2
       OR jsonb_array_length(manifest->'filings') NOT BETWEEN 16 AND 20
       OR jsonb_array_length(manifest->'filings') IS DISTINCT FROM jsonb_array_length(payload->'documents')
       OR jsonb_array_length(manifest->'artifacts') IS DISTINCT FROM (4 + jsonb_array_length(payload->'documents'))
       OR EXISTS (SELECT FROM jsonb_array_elements(payload->'documents') d GROUP BY d->>'accession'
                  HAVING count(*) <> 1)
       OR EXISTS (SELECT FROM jsonb_array_elements(manifest->'filings') f
           WHERE NOT EXISTS (SELECT FROM jsonb_array_elements(payload->'documents') d
                             WHERE d->>'accession' = f->>'accession'))
    THEN RAISE EXCEPTION 'invalid sec inventory'; END IF;
    INSERT INTO cpai.corpus (id,manifest_digest,parser_version,metric_map_version,
           coverage_through,expected_issuers,expected_filings,manifest)
    SELECT target,target,payload->>'parser_version',payload->>'metric_map',
           max((a->>'acquired_at')::timestamptz AT TIME ZONE 'America/New_York')::date,
           jsonb_array_length(manifest->'issuers'),jsonb_array_length(manifest->'filings'),payload
    FROM jsonb_array_elements(manifest->'artifacts') a
    ON CONFLICT (id) DO NOTHING;
    IF NOT FOUND THEN
        IF NOT EXISTS (SELECT 1 FROM cpai.corpus WHERE id = target AND cpai.corpus.manifest = payload)
        THEN RAISE EXCEPTION 'sec corpus collision'; END IF;
        RETURN;
    END IF;
    INSERT INTO cpai.issuer SELECT target, i->>'cik', i->>'name', i->>'ticker'
    FROM jsonb_array_elements(manifest->'issuers') i;
END $$;

CREATE FUNCTION cpai.stage_sec(target cpai.digest, doc jsonb, facts jsonb)
RETURNS boolean LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
DECLARE batch cpai.corpus;
BEGIN
    SELECT * INTO STRICT batch FROM cpai.corpus WHERE id = target FOR UPDATE;
    IF batch.manifest#>>'{acquisition,kind}' IS DISTINCT FROM 'sec_edgar'
       OR NOT (batch.manifest->'documents') @> jsonb_build_array(doc)
       OR jsonb_array_length(facts) IS DISTINCT FROM (doc->>'facts')::integer
    THEN RAISE EXCEPTION 'invalid sec document'; END IF;
    IF EXISTS (SELECT FROM cpai.sec_document WHERE corpus = target AND accession = doc->>'accession') THEN
        IF facts IS DISTINCT FROM COALESCE((SELECT jsonb_agg(fact ORDER BY ordinal) FROM cpai.sec_fact
              WHERE corpus = target AND accession = doc->>'accession'), '[]'::jsonb)
        THEN RAISE EXCEPTION 'sec document collision'; END IF;
        RETURN false;
    END IF;
    INSERT INTO cpai.sec_document VALUES (target,doc->>'accession',doc->>'parsed',doc->>'asset',doc,(doc->>'facts')::integer);
    INSERT INTO cpai.sec_fact(corpus,accession,id,ordinal,fact)
        SELECT target, doc->>'accession', item->>'id', ordinal, item
        FROM jsonb_array_elements(facts) WITH ORDINALITY AS f(item,ordinal);
    RETURN true;
END $$;

CREATE FUNCTION cpai.activate_sec(target cpai.digest)
RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
DECLARE batch cpai.corpus;
BEGIN
    SELECT * INTO STRICT batch FROM cpai.corpus WHERE id = target FOR UPDATE;
    IF batch.manifest#>>'{acquisition,kind}' IS DISTINCT FROM 'sec_edgar'
       OR batch.expected_issuers <> (SELECT count(*) FROM cpai.issuer WHERE corpus = target)
       OR batch.expected_filings <> (SELECT count(*) FROM cpai.sec_document WHERE corpus = target)
       OR EXISTS (SELECT FROM cpai.sec_document d WHERE d.corpus = target
           AND d.expected_facts <> (SELECT count(*) FROM cpai.sec_fact f
                                     WHERE f.corpus = target AND f.accession = d.accession))
    THEN RAISE EXCEPTION 'incomplete sec corpus'; END IF;
    UPDATE cpai.corpus SET sealed = true WHERE id = target;
    INSERT INTO cpai.sec_serving_snapshot VALUES (true,target)
        ON CONFLICT (singleton) DO UPDATE SET corpus = excluded.corpus;
END $$;
REVOKE ALL ON FUNCTION cpai.open_sec(cpai.digest,jsonb),
    cpai.stage_sec(cpai.digest,jsonb,jsonb), cpai.activate_sec(cpai.digest) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION cpai.open_sec(cpai.digest,jsonb),
    cpai.stage_sec(cpai.digest,jsonb,jsonb), cpai.activate_sec(cpai.digest) TO cpai_writer;
CREATE VIEW cpai.active_sec_snapshot AS
    SELECT c.id,c.manifest FROM cpai.sec_serving_snapshot a JOIN cpai.corpus c ON a.corpus = c.id
    WHERE c.sealed;
CREATE VIEW cpai.active_sec_document AS
    SELECT d.* FROM cpai.active_sec_snapshot a JOIN cpai.sec_document d ON a.id = d.corpus;
CREATE VIEW cpai.active_sec_fact AS
    SELECT f.* FROM cpai.active_sec_document d JOIN cpai.sec_fact f USING (corpus,accession);
GRANT SELECT ON cpai.active_sec_snapshot,cpai.active_sec_document,cpai.active_sec_fact TO cpai_reader;
INSERT INTO cpai.schema_version VALUES (3);
