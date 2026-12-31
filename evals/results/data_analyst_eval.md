# Data Analyst eval (9 CSV scenarios, TF-GDC score threshold 20)

Synthetic, seeded scenarios from `evals/make_fixtures.py`. `current_spike` is a real anomaly
that crosses no manual threshold, so the right answer is "abnormal, no fault code".

| metric | old: window MSE >= 0.65 | new: TF-GDC local score + manual rules |
|---|---|---|
| anomaly detection accuracy | 6/9 | 9/9 |
| exact fault-entry mapping | not available | 9/9 |

TF-GDC peak score: normal max 8.1, abnormal min 31.9.

| scenario | expected | analyst | window MSE (old verdict) | TF-GDC scores V / I / T |
|---|---|---|---|---|
| fault_battery | P3102, P3201, 热失控预警 | P3102, P3201, 热失控预警 | 0.67 (abnormal) | 531.4 / 7.8 / 819.1 |
| healthy_battery | - | normal | 0.7079 (abnormal) | 4.6 / 4.5 / 4.3 |
| under_voltage_only | P3102 | P3102 | 0.7341 (abnormal) | 1344.7 / 4.5 / 5.0 |
| slow_over_temp | P3201 | P3201 | 0.5971 (normal) | 3.9 / 6.0 / 31.9 |
| rapid_temp_rise | 热失控预警 | 热失控预警 | 0.6746 (abnormal) | 4.3 / 6.6 / 249.9 |
| current_spike | - | abnormal | 0.8551 (abnormal) | 4.4 / 226.6 / 5.0 |
| sense_wire_open | P3105 | P3105 | 0.7391 (abnormal) | 767.8 / 6.3 / 5.1 |
| ntc_open | P3204 | P3204 | 0.7484 (abnormal) | 6.0 / 5.9 / 401.8 |
| noisy_normal | - | normal | 0.6676 (abnormal) | 6.4 / 8.1 / 6.1 |
