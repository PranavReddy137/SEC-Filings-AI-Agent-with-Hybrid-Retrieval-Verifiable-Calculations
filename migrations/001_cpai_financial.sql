-- PostgreSQL 15+. Apply transactionally in a fresh cpai schema.
-- The operator provisions pgvector and the NOLOGIN cpai_reader / cpai_writer roles.
CREATE SCHEMA cpai;
REVOKE ALL ON SCHEMA cpai FROM PUBLIC;
GRANT USAGE ON SCHEMA cpai TO cpai_reader, cpai_writer;

CREATE TABLE cpai.schema_version (version integer PRIMARY KEY);
INSERT INTO cpai.schema_version VALUES (1);
CREATE DOMAIN cpai.digest AS text CHECK (VALUE ~ '^[0-9a-f]{64}$');
CREATE DOMAIN cpai.cik AS text CHECK (VALUE ~ '^[0-9]{10}$');

CREATE TABLE cpai.corpus (
    id cpai.digest PRIMARY KEY,
    manifest_digest cpai.digest NOT NULL,
    parser_version text NOT NULL,
    metric_map_version text NOT NULL,
    coverage_through date NOT NULL,
    expected_issuers integer NOT NULL CHECK (expected_issuers > 0),
    expected_filings integer NOT NULL CHECK (expected_filings > 0),
    sealed boolean NOT NULL DEFAULT false
);
CREATE TABLE cpai.issuer (
    corpus cpai.digest REFERENCES cpai.corpus, cik cpai.cik, legal_name text NOT NULL,
    ticker text NOT NULL, PRIMARY KEY (corpus, cik)
);
CREATE TABLE cpai.filing (
    corpus cpai.digest, accession text CHECK (accession ~ '^[0-9]{10}-[0-9]{2}-[0-9]{6}$'),
    cik cpai.cik NOT NULL, form text NOT NULL CHECK (form IN ('10-K','10-Q','10-K/A','10-Q/A')),
    report_start date NOT NULL, report_end date NOT NULL CHECK (report_end >= report_start),
    fy integer NOT NULL, fp text NOT NULL CHECK (fp IN ('FY','Q1','Q2','Q3','Q4') AND ((fp = 'FY') = (form LIKE '10-K%'))), filed_on date NOT NULL CHECK (filed_on >= report_end),
    accepted_at timestamptz NOT NULL, available_at timestamptz NOT NULL CHECK (available_at >= accepted_at),
    amends text, asset_digest cpai.digest NOT NULL, source_name text NOT NULL,
    asset_bytes integer NOT NULL CHECK (asset_bytes > 0), rights_id text NOT NULL,
    expected_cells integer NOT NULL CHECK (expected_cells > 0),
    PRIMARY KEY (corpus, accession), UNIQUE (corpus, accession, cik),
    FOREIGN KEY (corpus, cik) REFERENCES cpai.issuer,
    FOREIGN KEY (corpus, amends, cik) REFERENCES cpai.filing(corpus, accession, cik) DEFERRABLE,
    CHECK ((form LIKE '%/A') = (amends IS NOT NULL) AND amends IS DISTINCT FROM accession)
);
CREATE INDEX filing_vintage ON cpai.filing (corpus, cik, report_end, form, available_at);
CREATE TABLE cpai.period (
    corpus cpai.digest, id cpai.digest, cik cpai.cik NOT NULL,
    kind text NOT NULL CHECK (kind IN ('duration','instant')),
    start_on date, end_on date NOT NULL, fy integer NOT NULL,
    fp text NOT NULL CHECK (fp IN ('FY','Q1','Q2','Q3','Q4','YTD')),
    CHECK ((kind = 'instant') = (start_on IS NULL) AND (start_on IS NULL OR start_on <= end_on)),
    PRIMARY KEY (corpus,id), UNIQUE (corpus,id,cik,kind),
    UNIQUE NULLS NOT DISTINCT (corpus,cik,kind,start_on,end_on,fy,fp),
    FOREIGN KEY (corpus,cik) REFERENCES cpai.issuer
);
CREATE TABLE cpai.concept (
    corpus cpai.digest REFERENCES cpai.corpus, metric text, taxonomy_tag text NOT NULL,
    kind text NOT NULL CHECK (kind IN ('duration','instant')),
    unit text NOT NULL CHECK (unit IN ('monetary','shares')),
    PRIMARY KEY (corpus,metric), UNIQUE (corpus,metric,kind,unit)
);
CREATE TABLE cpai.source_cell (
    corpus cpai.digest, accession text, id cpai.digest, row_num integer NOT NULL CHECK (row_num >= 2),
    col_name text NOT NULL CHECK (col_name = 'reported'), row_digest cpai.digest NOT NULL,
    PRIMARY KEY (corpus,accession,id), UNIQUE (corpus,accession,row_num,col_name),
    FOREIGN KEY (corpus,accession) REFERENCES cpai.filing
);
CREATE TABLE cpai.observation (
    corpus cpai.digest, id cpai.digest, accession text NOT NULL, cik cpai.cik NOT NULL,
    period_id cpai.digest NOT NULL, kind text NOT NULL, metric text NOT NULL, scope text NOT NULL CHECK (scope IN ('consolidated','segment:hardware')),
    unit text NOT NULL, currency text, reported text NOT NULL,
    scale integer NOT NULL CHECK (scale BETWEEN 0 AND 9),
    decimals integer NOT NULL CHECK (decimals BETWEEN -12 AND 12), cell_id cpai.digest NOT NULL,
    value numeric GENERATED ALWAYS AS
        (CASE WHEN reported <> 'nil' THEN reported::numeric * power(10::numeric, scale) END) STORED,
    CHECK (reported = 'nil' OR (length(reported) <= 48 AND reported ~ '^-?(0|[1-9][0-9]*)(\.[0-9]+)?$')),
    CHECK ((unit = 'monetary') = (currency IS NOT NULL) AND (currency IS NULL OR currency IN ('USD','EUR'))),
    PRIMARY KEY (corpus,id), UNIQUE (corpus,accession,cell_id),
    FOREIGN KEY (corpus,accession,cik) REFERENCES cpai.filing(corpus,accession,cik),
    FOREIGN KEY (corpus,period_id,cik,kind) REFERENCES cpai.period(corpus,id,cik,kind),
    FOREIGN KEY (corpus,metric,kind,unit) REFERENCES cpai.concept(corpus,metric,kind,unit),
    FOREIGN KEY (corpus,accession,cell_id) REFERENCES cpai.source_cell
);
CREATE INDEX observation_lookup ON cpai.observation(corpus,cik,metric,period_id,scope);
CREATE TABLE cpai.serving_snapshot (
    singleton boolean PRIMARY KEY CHECK (singleton), corpus cpai.digest NOT NULL REFERENCES cpai.corpus
);

-- The shared row lock serializes a final seal against concurrent member inserts.
CREATE FUNCTION cpai.require_open() RETURNS trigger LANGUAGE plpgsql
SET search_path = pg_catalog AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM cpai.corpus WHERE id = NEW.corpus AND NOT sealed FOR SHARE) THEN
        RAISE EXCEPTION 'corpus is absent or sealed';
    END IF;
    RETURN NEW;
END $$;
DO $$
DECLARE member text;
BEGIN
    FOREACH member IN ARRAY ARRAY['issuer','filing','period','concept','source_cell','observation'] LOOP
        EXECUTE format('CREATE TRIGGER open_corpus BEFORE INSERT ON cpai.%I FOR EACH ROW EXECUTE FUNCTION cpai.require_open()',member);
    END LOOP;
END $$;
ALTER FUNCTION cpai.require_open() SECURITY DEFINER;
CREATE FUNCTION cpai.activate(target cpai.digest) RETURNS void LANGUAGE plpgsql SECURITY DEFINER
SET search_path = pg_catalog AS $$
DECLARE batch cpai.corpus;
BEGIN
    SELECT * INTO STRICT batch FROM cpai.corpus WHERE id = target FOR UPDATE;
    IF batch.expected_issuers <> (SELECT count(*) FROM cpai.issuer WHERE corpus = target)
       OR batch.expected_filings <> (SELECT count(*) FROM cpai.filing WHERE corpus = target)
       OR EXISTS (SELECT FROM cpai.issuer i WHERE i.corpus = target AND NOT EXISTS
           (SELECT FROM cpai.filing f WHERE f.corpus = target AND f.cik = i.cik))
       OR EXISTS (SELECT FROM cpai.filing f WHERE f.corpus = target AND
           ((f.available_at AT TIME ZONE 'America/New_York')::date > batch.coverage_through
            OR (f.accepted_at AT TIME ZONE 'America/New_York')::date <> f.filed_on))
       OR EXISTS (SELECT FROM cpai.filing f WHERE f.corpus = target AND
           f.expected_cells <> (SELECT count(*) FROM cpai.observation o
                                WHERE o.corpus = target AND o.accession = f.accession))
       OR EXISTS (SELECT FROM cpai.source_cell s WHERE s.corpus = target AND NOT EXISTS
           (SELECT FROM cpai.observation o WHERE o.corpus = target AND o.accession = s.accession
            AND o.cell_id = s.id))
       OR EXISTS (SELECT FROM cpai.observation o
           JOIN cpai.filing f ON (f.corpus,f.accession) = (o.corpus,o.accession)
           JOIN cpai.period p ON (p.corpus,p.id) = (o.corpus,o.period_id)
           JOIN cpai.source_cell s ON (s.corpus,s.accession,s.id) = (o.corpus,o.accession,o.cell_id)
           WHERE o.corpus = target AND (
               s.row_num > f.expected_cells + 1 OR p.end_on <> f.report_end OR p.fy <> f.fy
               OR CASE WHEN p.fp = 'YTD' THEN
                   f.form LIKE '10-K%' OR p.kind <> 'duration' OR p.start_on > f.report_start
               ELSE p.fp <> f.fp OR (p.kind = 'duration' AND p.start_on <> f.report_start)
               END
           ))
       OR EXISTS (SELECT FROM cpai.filing f JOIN cpai.filing p
           ON (p.corpus,p.accession) = (f.corpus,f.amends)
           WHERE f.corpus = target AND (f.form <> (p.form || '/A') OR
           (f.report_start,f.report_end,f.fy,f.fp) <> (p.report_start,p.report_end,p.fy,p.fp)
           OR f.available_at <= p.available_at OR f.accepted_at <= p.accepted_at)) THEN
        RAISE EXCEPTION 'incomplete or invalid corpus';
    END IF;
    UPDATE cpai.corpus SET sealed = true WHERE id = target;
    INSERT INTO cpai.serving_snapshot VALUES (true,target)
        ON CONFLICT (singleton) DO UPDATE SET corpus = excluded.corpus;
END $$;

CREATE VIEW cpai.active_observations AS
SELECT o.*, p.start_on, p.end_on, p.fy, p.fp, f.form, f.available_at, f.amends,
       f.asset_digest, f.source_name, s.row_num, s.col_name, s.row_digest
FROM cpai.serving_snapshot a JOIN cpai.observation o ON o.corpus = a.corpus
JOIN cpai.filing f ON (f.corpus,f.accession) = (o.corpus,o.accession) JOIN cpai.period p ON (p.corpus,p.id) = (o.corpus,o.period_id)
JOIN cpai.source_cell s ON (s.corpus,s.accession,s.id) = (o.corpus,o.accession,o.cell_id);

REVOKE ALL ON ALL FUNCTIONS IN SCHEMA cpai FROM PUBLIC;
GRANT EXECUTE ON FUNCTION cpai.activate(cpai.digest) TO cpai_writer;
GRANT INSERT (id,manifest_digest,parser_version,metric_map_version,coverage_through,
              expected_issuers,expected_filings) ON cpai.corpus TO cpai_writer;
GRANT INSERT ON cpai.issuer, cpai.filing, cpai.period, cpai.concept, cpai.source_cell,
                cpai.observation TO cpai_writer;
GRANT SELECT ON cpai.active_observations TO cpai_reader;
