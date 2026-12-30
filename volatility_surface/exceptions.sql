-- Recompute the price control from raw bid, ask and model price.
-- Rank exceptions by absolute IV error within each maturity.
WITH breaks AS (
    SELECT days, split, side, strike, k, bid, ask, model_price,
           CASE WHEN model_price < bid THEN 'below bid' ELSE 'above ask' END AS reason,
           MAX(bid - model_price, model_price - ask) AS gap_points,
           10000 * (svi - iv) AS vol_error_bp
    FROM quotes
    WHERE split IN ('strike', 'tenor')
      AND (model_price < bid OR model_price > ask)
)
SELECT days, ROW_NUMBER() OVER (
           PARTITION BY days ORDER BY ABS(vol_error_bp) DESC, strike
       ) AS expiry_rank,
       split, side, strike, k, reason, bid, ask, model_price, gap_points, vol_error_bp
FROM breaks
ORDER BY ABS(vol_error_bp) DESC, days, strike;
