BEGIN;
SET LOCAL lock_timeout = '2s';
SET LOCAL statement_timeout = '10s';
DO $$
BEGIN
    IF current_database() <> 'cpai_m1a_test' OR current_user <> 'cpai_migrator'
       OR NOT EXISTS (SELECT FROM pg_extension WHERE extname = 'vector') THEN
        RAISE EXCEPTION 'requires a fresh project-owned database with pgvector';
    END IF;
END $$;
SELECT to_regnamespace('cpai') IS NULL AS fresh \gset
\if :fresh
\ir ../migrations/001_cpai_financial.sql
\ir ../migrations/002_cpai_fixture.sql
\endif
SET LOCAL ROLE cpai_writer;
INSERT INTO cpai.corpus(id,manifest_digest,parser_version,metric_map_version,coverage_through,
                        expected_issuers,expected_filings)
VALUES (repeat('1',64),repeat('2',64),'fixture-v1','fixture-v1','2025-05-31',1,1);
DO $$
BEGIN
    BEGIN
        INSERT INTO cpai.issuer VALUES (repeat('1',64),'invalid','Synthetic','CPAI');
        RAISE EXCEPTION 'invalid CIK admitted';
    EXCEPTION WHEN check_violation THEN NULL; END;
    BEGIN
        PERFORM cpai.activate(repeat('1',64)::cpai.digest);
        RAISE EXCEPTION USING ERRCODE='XX000', MESSAGE='incomplete corpus activated';
    EXCEPTION WHEN raise_exception THEN NULL; END;
END $$;
INSERT INTO cpai.issuer VALUES (repeat('1',64),'9900000001','Synthetic','CPAI');
INSERT INTO cpai.filing VALUES (repeat('1',64),'9900000001-25-000002','9900000001','10-K',
    '2024-01-01','2024-12-31',2024,'FY','2025-02-21','2025-02-21 16:00-05','2025-02-21 16:01-05',
    NULL,repeat('3',64),'cpai-annual.csv',100,'cpai-authored-synthetic',1);
INSERT INTO cpai.period VALUES (repeat('1',64),repeat('4',64),'9900000001','duration',
                                '2024-01-01','2024-12-31',2024,'FY');
INSERT INTO cpai.concept VALUES (repeat('1',64),'revenue','cpai:Revenue','duration','monetary');
INSERT INTO cpai.source_cell VALUES (repeat('1',64),'9900000001-25-000002',repeat('5',64),2,
                                     'reported',repeat('6',64));
DO $$
BEGIN
    BEGIN
        INSERT INTO cpai.source_cell VALUES (repeat('1',64),'9900000001-25-000099',
            repeat('8',64),2,'reported',repeat('6',64));
        RAISE EXCEPTION 'orphan source cell admitted';
    EXCEPTION WHEN foreign_key_violation THEN NULL; END;
    BEGIN
        INSERT INTO cpai.source_cell VALUES (repeat('1',64),'9900000001-25-000002',
            repeat('8',64),2,'reported',repeat('6',64));
        RAISE EXCEPTION 'duplicate source cell admitted';
    EXCEPTION WHEN unique_violation THEN NULL; END;
END $$;
INSERT INTO cpai.observation VALUES (repeat('1',64),repeat('7',64),'9900000001-25-000002',
    '9900000001',repeat('4',64),'duration','revenue','consolidated','monetary','USD','120',6,-6,
    repeat('5',64),DEFAULT);
SELECT cpai.activate(repeat('1',64)::cpai.digest);
SET LOCAL ROLE cpai_reader;
DO $$
BEGIN
    IF (SELECT count(*) FROM cpai.active_observations WHERE value = 120000000 AND row_num = 2
        AND accession = '9900000001-25-000002') <> 1 THEN
        RAISE EXCEPTION 'active fact did not resolve to its cell';
    END IF;
END $$;
SELECT accession, value, row_num FROM cpai.active_observations
WHERE cik='9900000001' AND metric='revenue' LIMIT 10;
DO $$
BEGIN
    BEGIN
        INSERT INTO cpai.issuer VALUES (repeat('1',64),'9900000001','Synthetic','CPAI');
        RAISE EXCEPTION 'reader obtained write access';
    EXCEPTION WHEN insufficient_privilege THEN NULL; END;
END $$;
-- Reader may select only published views and may not alter schemas.
DO $$
BEGIN
    IF has_schema_privilege(current_user, 'cpai', 'CREATE')
       OR has_schema_privilege(current_user, 'public', 'CREATE')
       OR has_database_privilege(current_user, current_database(), 'CREATE')
       OR has_database_privilege(current_user, current_database(), 'TEMPORARY')
       OR has_table_privilege(current_user, 'cpai.observation', 'SELECT')
       OR has_function_privilege(current_user, 'cpai.activate(cpai.digest)', 'EXECUTE') THEN
        RAISE EXCEPTION 'reader privilege boundary breached';
    END IF;
END $$;
ROLLBACK;
