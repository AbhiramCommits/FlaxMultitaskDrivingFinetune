-- One window per scene and end step: the 32 steps up to and including end_t.
-- A new window ends every 5 steps (0.5 s). Labels belong to the end step.
CREATE OR REPLACE TABLE windows AS
SELECT
    any_value(h.city) AS city,
    any_value(h.log_id) AS log_id,
    e.scene_id,
    e.t AS end_t,
    LIST([h.speed, h.accel, h.yaw_rate, h.curvature, h.lead_gap, h.lead_closing,
          h.n_agents, h.rain, h.night]::FLOAT[] ORDER BY h.t) AS features,
    any_value(e.event) AS event,
    any_value(e.min_gap) AS min_gap,
    any_value(e.hard_brake) AS hard_brake
FROM raw e
JOIN raw h ON h.scene_id = e.scene_id AND h.t BETWEEN e.t - 31 AND e.t
WHERE e.has_future AND e.t >= 31 AND (e.t - 31) % 5 = 0
GROUP BY e.scene_id, e.t;
