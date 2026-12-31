# TF-GDC ablation (180 synthetic cases: 18 families x 10 seeds)

Same rules and same anomaly score for every detector; only the reconstruction differs.
Baseline thresholds calibrated on the 9 dev fixtures, TF-GDC uses its deployed threshold 20.

Cases: 60 manual-threshold faults, 60 sub-threshold anomalies, 60 normal.

| detector | threshold | threshold faults | sub-threshold anomalies | false alarms on normal | precision | recall | F1 |
|---|---|---|---|---|---|---|---|
| rules | - | 60/60 | 0/60 | 0/60 | 1.0 | 0.5 | 0.667 |
| rules+tfgdc | 20.0 | 60/60 | 44/60 | 11/60 | 0.904 | 0.867 | 0.885 |
| rules+median | 6.1 | 60/60 | 46/60 | 38/60 | 0.736 | 0.883 | 0.803 |
| rules+zscore | 4.5 | 60/60 | 60/60 | 57/60 | 0.678 | 1.0 | 0.808 |

Rule entry mapping on threshold faults: 60/60 exact. Entries emitted on sub-threshold cases: 0, on normal cases: 0.
analyze() with TF-GDC on CPU: 7.0 ms per CSV (mean).

Calibration on dev fixtures: rules+median normal max 8.1, abnormal min 6.1, threshold 6.14 (not separable, best accuracy); rules+zscore normal max 6.6, abnormal min 4.5, threshold 4.52 (not separable, best accuracy)

## Per family (cases flagged abnormal)

| family | kind | rules | rules+tfgdc | rules+median | rules+zscore | TF-GDC peak min / median / max |
|---|---|---|---|---|---|---|
| under_voltage | rule | 10/10 | 10/10 | 10/10 | 10/10 | 5.8 / 13.4 / 62.2 |
| over_voltage | rule | 10/10 | 10/10 | 10/10 | 10/10 | 7.1 / 55.2 / 329.4 |
| slow_over_temp | rule | 10/10 | 10/10 | 10/10 | 10/10 | 27.0 / 31.7 / 39.7 |
| rapid_rise | rule | 10/10 | 10/10 | 10/10 | 10/10 | 5.9 / 13.1 / 216.2 |
| sense_wire | rule | 10/10 | 10/10 | 10/10 | 10/10 | 527.7 / 869.2 / 1445.9 |
| ntc_open | rule | 10/10 | 10/10 | 10/10 | 10/10 | 296.6 / 797.0 / 984.1 |
| current_spike | subthreshold | 0/10 | 10/10 | 10/10 | 10/10 | 247.7 / 302.9 / 449.6 |
| voltage_dip | subthreshold | 0/10 | 10/10 | 5/10 | 10/10 | 104.3 / 227.3 / 335.6 |
| temp_step | subthreshold | 0/10 | 4/10 | 4/10 | 10/10 | 5.8 / 11.6 / 197.4 |
| noise_burst | subthreshold | 0/10 | 10/10 | 10/10 | 10/10 | 86.1 / 145.3 / 190.3 |
| voltage_flatline | subthreshold | 0/10 | 0/10 | 10/10 | 10/10 | 5.2 / 6.3 / 7.7 |
| current_dropout | subthreshold | 0/10 | 10/10 | 7/10 | 10/10 | 301.9 / 385.5 / 438.5 |
| quiet | normal | 0/10 | 0/10 | 6/10 | 9/10 | 5.0 / 5.8 / 7.3 |
| noisy_drive | normal | 0/10 | 0/10 | 6/10 | 10/10 | 5.5 / 6.6 / 7.9 |
| discharge_drift | normal | 0/10 | 8/10 | 6/10 | 9/10 | 18.5 / 23.8 / 27.3 |
| load_steps | normal | 0/10 | 3/10 | 8/10 | 9/10 | 10.7 / 15.2 / 69.2 |
| lfp_plateau | normal | 0/10 | 0/10 | 6/10 | 10/10 | 4.8 / 5.2 / 7.0 |
| warm_steady | normal | 0/10 | 0/10 | 6/10 | 10/10 | 4.9 / 5.8 / 7.3 |
