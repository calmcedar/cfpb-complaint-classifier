-- Phase 2: map the pre-2017 product taxonomy onto the post-April-2017 one,
-- drop unmappable classes, and deduplicate texts (leakage protection).
-- Executed by src/prepare_data.py

-- 1. Target mapping (old categories -> new taxonomy; Consumer Loan is split by sub_product)
CREATE OR REPLACE TABLE complaints_mapped AS
SELECT
    complaint_id, date_received, product AS product_raw, sub_product, issue, company, narrative,
    CASE
        WHEN product = 'Credit reporting'
            THEN 'Credit reporting, credit repair services, or other personal consumer reports'
        WHEN product IN ('Credit card', 'Prepaid card')
            THEN 'Credit card or prepaid card'
        WHEN product = 'Bank account or service'
            THEN 'Checking or savings account'
        WHEN product = 'Payday loan'
            THEN 'Payday loan, title loan, or personal loan'
        WHEN product IN ('Money transfers', 'Virtual currency')
            THEN 'Money transfer, virtual currency, or money service'
        WHEN product = 'Consumer Loan' AND sub_product IN ('Vehicle loan', 'Vehicle lease')
            THEN 'Vehicle loan or lease'
        WHEN product = 'Consumer Loan'
             AND sub_product IN ('Installment loan', 'Title loan', 'Personal line of credit', 'Pawn loan')
            THEN 'Payday loan, title loan, or personal loan'
        WHEN product = 'Other financial service' THEN NULL   -- no counterpart in the new taxonomy
        ELSE product                                          -- already in the new taxonomy
    END AS label,
    lower(regexp_replace(narrative, '\s+', ' ', 'g')) AS norm_text
FROM complaints;

-- 2. Drop unmapped rows (Other financial service, unmatched Consumer Loan sub-products)
CREATE OR REPLACE TABLE complaints_labeled AS
SELECT * FROM complaints_mapped WHERE label IS NOT NULL;

-- 3. Texts that appear with more than one label after mapping -> drop ALL copies (label is unreliable)
CREATE OR REPLACE TABLE conflicting_texts AS
SELECT norm_text FROM complaints_labeled GROUP BY norm_text HAVING count(DISTINCT label) > 1;

-- 4. Deduplicate: keep the earliest complaint per text
CREATE OR REPLACE TABLE complaints_dedup AS
SELECT * EXCLUDE (rn) FROM (
    SELECT *, row_number() OVER (PARTITION BY norm_text ORDER BY date_received, complaint_id) AS rn
    FROM complaints_labeled
    WHERE norm_text NOT IN (SELECT norm_text FROM conflicting_texts)
) WHERE rn = 1;
