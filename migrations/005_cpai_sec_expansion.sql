-- Extend SEC registration to validated M1 checkpoints while preserving the pilot slots.
CREATE OR REPLACE FUNCTION cpai.open_sec(target cpai.digest, payload jsonb)
RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
DECLARE
    manifest jsonb := payload->'acquisition';
    issuers integer := jsonb_array_length(manifest->'issuers');
    filings integer := jsonb_array_length(manifest->'filings');
    metadata_count integer := jsonb_array_length(manifest->'artifacts') - filings;
    kind text := payload->>'source_kind';
BEGIN
    IF manifest->>'kind' IS DISTINCT FROM 'sec_edgar'
       OR manifest->>'rights' IS DISTINCT FROM 'sec-public-edgar-local-research'
       OR issuers IS NULL OR filings IS NULL OR metadata_count IS NULL
       OR kind IS NULL OR kind NOT IN ('sec_edgar','synthetic_sec_fixture')
       OR (issuers = 2 AND (filings NOT BETWEEN 16 AND 20 OR metadata_count <> 4))
       OR (issuers <> 2 AND (kind <> 'sec_edgar' OR issuers NOT IN (5,10,20)
           OR filings NOT BETWEEN 12 * issuers AND 16 * issuers
           OR metadata_count NOT BETWEEN 2 * issuers AND 2 * issuers + 100))
       OR filings IS DISTINCT FROM jsonb_array_length(payload->'documents')
       OR EXISTS (
           SELECT FROM jsonb_array_elements(manifest->'issuers') i
           WHERE (SELECT count(*) FROM jsonb_array_elements(manifest->'filings') f
                  WHERE f->>'cik' = i->>'cik' AND f->>'form' IN ('10-K','10-Q'))
                  <> CASE WHEN issuers = 2 THEN 8 ELSE 12 END
       )
       OR EXISTS (
           SELECT FROM jsonb_array_elements(manifest->'filings') f
           WHERE NOT EXISTS (SELECT FROM jsonb_array_elements(manifest->'issuers') i
                             WHERE i->>'cik' = f->>'cik')
       )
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

INSERT INTO cpai.schema_version VALUES (5);
