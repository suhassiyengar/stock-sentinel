# Model 3 (Silent Guardian) — Calibration Progression

**Model:** `facebook/bart-large-mnli` (Zero-Shot NLI)  
**Benchmark:** 45-headline Golden Stress Test (15 `GREEN`, 15 `YELLOW`, 15 `RED`)

## Version Comparison

| Metric | v1 (`max`, 0.60 / 0.80) | v2 (`sum`, 0.50 / 0.80) | v3 (`sum`, 0.42 / 0.80) | Total Gain (v1 → v3) |
| :--- | :---: | :---: | :---: | :---: |
| **Overall Accuracy** | 51.1% (23/45) | 73.3% (33/45) | **82.2% (37/45)** | **+31.1%** |
| **GREEN Clean** | 80.0% (12/15) | 93.3% (14/15) | **93.3% (14/15)** | **+13.3%** |
| **False Halts (`RED` on Safe/Yellow)** | 2 | 0 | **0** | **-2 (Eliminated)** |
| **YELLOW Exact Recall** | 6.7% (1/15) | 46.7% (7/15) | **73.3% (11/15)** | **+66.6%** |
| **RED Exact Recall** | 66.7% (10/15) | 80.0% (12/15) | **80.0% (12/15)** | **+13.3%** |
| **RED Safe-Capture (`RED` or `YELLOW`)** | 86.7% (13/15) | 93.3% (14/15) | **100.0% (15/15)** | **+13.3%** |
| **DANGEROUS Misses (`RED` → `GREEN`)** | 2 | 1 | **0** | **-2 (Eliminated)** |

## Key Calibration Changes
- **v1 → v2:** Switched `threat_score` aggregation from `max` to `sum` across threat labels, added lockdown/sovereign-default/macro-shock threat labels, and added a clickbait/listicle absorber to safe labels.
- **v2 → v3:** Lowered `GUARDIAN_YELLOW_THRESHOLD` from `0.50` to `0.42` based on score distribution analysis, capturing the final missed `RED` event and 4 additional `YELLOW` warnings with zero added `GREEN` false alarms.
