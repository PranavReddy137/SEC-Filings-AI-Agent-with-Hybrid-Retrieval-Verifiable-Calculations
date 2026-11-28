-- Preserve existing receipts while requiring explicit data kind for new serving snapshots.
ALTER TABLE cpai.sec_serving_snapshot ADD COLUMN slot text NOT NULL DEFAULT 'legacy_unclassified';
ALTER TABLE cpai.sec_serving_snapshot ALTER COLUMN slot DROP DEFAULT;
ALTER TABLE cpai.sec_serving_snapshot DROP CONSTRAINT sec_serving_snapshot_pkey;
ALTER TABLE cpai.sec_serving_snapshot ADD PRIMARY KEY (slot);
ALTER TABLE cpai.sec_serving_snapshot ADD CHECK (
    slot IN ('legacy_unclassified','sec_edgar','synthetic_sec_fixture')
);

CREATE OR REPLACE FUNCTION cpai.activate_sec(target cpai.digest)
RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
DECLARE
    batch cpai.corpus;
    kind text;
BEGIN
    SELECT * INTO STRICT batch FROM cpai.corpus WHERE id = target FOR UPDATE;
    kind := batch.manifest->>'source_kind';
    IF batch.manifest#>>'{acquisition,kind}' IS DISTINCT FROM 'sec_edgar'
       OR kind IS NULL OR kind NOT IN ('sec_edgar','synthetic_sec_fixture')
       OR batch.expected_issuers <> (SELECT count(*) FROM cpai.issuer WHERE corpus = target)
       OR batch.expected_filings <> (SELECT count(*) FROM cpai.sec_document WHERE corpus = target)
       OR EXISTS (SELECT FROM cpai.sec_document d WHERE d.corpus = target
           AND d.expected_facts <> (SELECT count(*) FROM cpai.sec_fact f
                                     WHERE f.corpus = target AND f.accession = d.accession))
    THEN RAISE EXCEPTION 'incomplete sec corpus'; END IF;
    UPDATE cpai.corpus SET sealed = true WHERE id = target;
    INSERT INTO cpai.sec_serving_snapshot(singleton,corpus,slot) VALUES (true,target,kind)
        ON CONFLICT (slot) DO UPDATE SET corpus = excluded.corpus;
END $$;

CREATE OR REPLACE VIEW cpai.active_sec_snapshot AS
    SELECT c.id,c.manifest,a.slot AS source_kind
    FROM cpai.sec_serving_snapshot a JOIN cpai.corpus c ON a.corpus = c.id
    WHERE c.sealed AND a.slot = c.manifest->>'source_kind'
       AND a.slot IN ('sec_edgar','synthetic_sec_fixture');
CREATE OR REPLACE VIEW cpai.active_sec_document AS
    SELECT d.*,a.source_kind
    FROM cpai.active_sec_snapshot a JOIN cpai.sec_document d ON a.id = d.corpus;
CREATE OR REPLACE VIEW cpai.active_sec_fact AS
    SELECT f.*, d.source_kind
    FROM cpai.active_sec_document d JOIN cpai.sec_fact f USING (corpus,accession);
INSERT INTO cpai.schema_version VALUES (4);
