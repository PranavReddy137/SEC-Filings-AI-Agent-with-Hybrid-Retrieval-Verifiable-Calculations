-- Store the versioned manifest and materialize fixture facts in relational tables.
ALTER TABLE cpai.corpus ADD COLUMN manifest jsonb;
INSERT INTO cpai.schema_version VALUES (2);
GRANT SELECT (id), INSERT (manifest) ON cpai.corpus TO cpai_writer;

CREATE FUNCTION cpai.import_fixture(target cpai.digest, manifest_hash cpai.digest, payload jsonb)
RETURNS boolean LANGUAGE plpgsql SET search_path = pg_catalog AS $$
DECLARE doc jsonb := payload->'manifest';
BEGIN
    IF (doc->>'kind') IS DISTINCT FROM 'synthetic_fixture'
       OR (doc->>'rights') IS DISTINCT FROM 'cpai-authored-synthetic' THEN
        RAISE EXCEPTION 'unsupported fixture manifest';
    END IF;
    INSERT INTO cpai.corpus (
        id, manifest_digest, parser_version, metric_map_version, coverage_through,
        expected_issuers, expected_filings, manifest
    ) VALUES (
        target, manifest_hash, payload->>'parser_version', payload->>'concept_map',
        (doc->>'coverage_through')::date, (doc#>>'{expected,issuers}')::integer,
        (doc#>>'{expected,filings}')::integer, doc
    ) ON CONFLICT (id) DO NOTHING;
    IF NOT FOUND THEN
        PERFORM cpai.activate(target);
        RETURN false;
    END IF;
    INSERT INTO cpai.issuer SELECT * FROM jsonb_populate_recordset(NULL::cpai.issuer, payload->'issuers');
    INSERT INTO cpai.filing SELECT * FROM jsonb_populate_recordset(NULL::cpai.filing, payload->'filings');
    INSERT INTO cpai.period SELECT * FROM jsonb_populate_recordset(NULL::cpai.period, payload->'periods');
    INSERT INTO cpai.concept SELECT * FROM jsonb_populate_recordset(NULL::cpai.concept, payload->'concepts');
    INSERT INTO cpai.source_cell
        SELECT * FROM jsonb_populate_recordset(NULL::cpai.source_cell, payload->'cells');
    INSERT INTO cpai.observation (
        corpus,id,accession,cik,period_id,kind,metric,scope,unit,currency,reported,scale,decimals,cell_id
    ) SELECT corpus,id,accession,cik,period_id,kind,metric,scope,unit,currency,reported,scale,decimals,cell_id
        FROM jsonb_populate_recordset(NULL::cpai.observation, payload->'observations');

    IF (SELECT count(*) FROM jsonb_array_elements(payload->'observations'))
       IS DISTINCT FROM (doc#>>'{expected,observations}')::bigint THEN
        RAISE EXCEPTION 'fixture observation count mismatch';
    END IF;
    PERFORM cpai.activate(target);
    RETURN true;
END $$;
REVOKE ALL ON FUNCTION cpai.import_fixture(cpai.digest,cpai.digest,jsonb) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION cpai.import_fixture(cpai.digest,cpai.digest,jsonb) TO cpai_writer;

CREATE VIEW cpai.active_fixture AS
SELECT c.id, c.manifest_digest, c.manifest, c.parser_version, c.metric_map_version,
       COALESCE((
           SELECT jsonb_agg(jsonb_build_object(
               'cik', f.cik, 'accession', f.accession, 'form', f.form,
               'reported', jsonb_build_object('kind','duration','start',f.report_start,
                   'end',f.report_end,'fy',f.fy,'fp',f.fp),
               'filed_on',f.filed_on,'accepted_at',f.accepted_at,'available_at',f.available_at,
               'amends',f.amends,'asset',f.source_name,'sha256',f.asset_digest,
               'size',f.asset_bytes,'row_count',f.expected_cells
           ) ORDER BY f.accession) FROM cpai.filing f WHERE f.corpus = c.id
       ), '[]'::jsonb) AS filings,
       COALESCE((
           SELECT jsonb_agg(jsonb_build_object(
               'id',o.id,'cell_id',o.cell_id,'value',o.value::text,
               'observation',jsonb_build_object(
                   'cik',o.cik,'metric',o.metric,'unit',o.unit,'currency',o.currency,
                   'scope',o.scope,'scale',o.scale,'decimals',o.decimals,'raw',o.reported,
                   'period',jsonb_build_object('kind',o.kind,'start',o.start_on,
                       'end',o.end_on,'fy',o.fy,'fp',o.fp),
                   'source',jsonb_build_object('accession',o.accession,'asset_digest',o.asset_digest,
                       'row',o.row_num,'column',o.col_name,'row_digest',o.row_digest)
               )
           ) ORDER BY o.accession, o.row_num)
           FROM cpai.active_observations o WHERE o.corpus = c.id
       ), '[]'::jsonb) AS facts
FROM cpai.serving_snapshot a JOIN cpai.corpus c ON c.id = a.corpus
WHERE c.sealed AND c.manifest IS NOT NULL;
GRANT SELECT ON cpai.active_fixture TO cpai_reader;
