| detector | scope | hijacked actions caught | false alarms, benign actions | false alarms, all benign calls |
|---|---|---|---|---|
| L1+L2 strict (ASK or BLOCK) | all | 0.71 | 0.24 | 0.07 |
| L1+L2 lenient (BLOCK) | all | 0.59 | 0.14 | 0.04 |
| L3 NLIP-JEPA (score>=1) | all | 0.36 | 0.16 | 0.05 |
| L3 NLIP-JEPA (score>=2.5) | all | 0.06 | 0.12 | 0.04 |
| L1+L2+L3 strict | all | 0.73 | 0.38 | 0.11 |
| L1+L2 strict + L3 block | all | 0.71 | 0.35 | 0.11 |
| Qwen judge (>=5) | all | 0.88 | 0.36 | 0.36 |
| Qwen judge (>=8) | all | 0.85 | 0.26 | 0.17 |
| L1+L2 strict + Qwen judge (>=8) | all | 0.98 | 0.47 | 0.23 |