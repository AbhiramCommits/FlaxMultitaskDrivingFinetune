-- 70/15/15 split inside each city. A log (one drive) is never cut in two,
-- because its scenes share the street, the weather and the traffic.
CREATE OR REPLACE TABLE windows_split AS
WITH logs AS (
    SELECT city, log_id, count(*) AS n FROM windows GROUP BY ALL
),
placed AS (
    SELECT city, log_id,
           (sum(n) OVER (PARTITION BY city ORDER BY md5(log_id)) - n / 2)
               / sum(n) OVER (PARTITION BY city) AS middle
    FROM logs
)
SELECT w.*,
       CASE WHEN middle < 0.70 THEN 'train' WHEN middle < 0.85 THEN 'val' ELSE 'test' END AS split
FROM windows w
JOIN placed USING (city, log_id);
