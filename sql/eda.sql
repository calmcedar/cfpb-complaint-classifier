-- EDA on the `complaints` table (rows with narrative only).
-- Run: python src/run_sql.py sql/eda.sql   (statements are separated by semicolons)

-- 1. Table size and date range
SELECT count(*) AS n_rows, min(date_received) AS first_date, max(date_received) AS last_date,
       count(DISTINCT product) AS n_products
FROM complaints;

-- 2. Class balance by product
SELECT product, count(*) AS n,
       round(100.0 * count(*) / sum(count(*)) OVER (), 2) AS pct
FROM complaints
GROUP BY product
ORDER BY n DESC;

-- 3. Narrative length in words (p50 / p90 / p99 / max)
WITH w AS (
    SELECT length(regexp_split_to_array(narrative, '\s+')) AS n_words FROM complaints
)
SELECT quantile_cont(n_words, 0.50) AS p50, quantile_cont(n_words, 0.90) AS p90,
       quantile_cont(n_words, 0.99) AS p99, max(n_words) AS max_words,
       round(avg(n_words), 1) AS mean_words, min(n_words) AS min_words
FROM w;

-- 4. Taxonomy check: first/last month each product appears (hypothesis: categories changed ~2017)
SELECT product, count(*) AS n,
       min(date_received) AS first_seen, max(date_received) AS last_seen
FROM complaints
GROUP BY product
ORDER BY first_seen, product;

-- 5. Products by year (to see how the mix shifts over time)
SELECT product,
       count(*) FILTER (WHERE year(date_received) = 2015) AS y2015,
       count(*) FILTER (WHERE year(date_received) = 2016) AS y2016,
       count(*) FILTER (WHERE year(date_received) = 2017) AS y2017,
       count(*) FILTER (WHERE year(date_received) = 2018) AS y2018,
       count(*) FILTER (WHERE year(date_received) = 2019) AS y2019
FROM complaints
GROUP BY product
ORDER BY product;

-- 6. Volume of narrative complaints by year
SELECT year(date_received) AS yr, count(*) AS n
FROM complaints
GROUP BY yr
ORDER BY yr;

-- 7. Duplicates: exact and normalized (lower-case, collapsed whitespace)
WITH norm AS (
    SELECT complaint_id, product,
           lower(regexp_replace(narrative, '\s+', ' ', 'g')) AS txt
    FROM complaints
)
SELECT count(*) AS n_rows,
       count(DISTINCT txt) AS n_unique_texts,
       count(*) - count(DISTINCT txt) AS n_redundant_rows
FROM norm;

-- 8. Duplicate texts that carry conflicting labels
WITH norm AS (
    SELECT product, lower(regexp_replace(narrative, '\s+', ' ', 'g')) AS txt FROM complaints
),
g AS (
    SELECT txt, count(*) AS n, count(DISTINCT product) AS n_products FROM norm GROUP BY txt HAVING count(*) > 1
)
SELECT count(*) AS n_duplicated_texts, sum(n) AS n_rows_in_them,
       count(*) FILTER (WHERE n_products > 1) AS texts_with_conflicting_labels,
       max(n) AS max_copies
FROM g;

-- 9. Submission channel (sanity check on a metadata column)
SELECT submitted_via, count(*) AS n FROM complaints GROUP BY submitted_via ORDER BY n DESC;
