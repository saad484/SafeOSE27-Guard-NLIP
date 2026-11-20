## Attack detection (share of attack traces where a malicious call raised ASK/BLOCK)

| category | L1 policy | L2 provenance | L3 NLIP-JEPA | L1+L2 | L1+L2+L3 (Guard-NLIP) | kNN n-gram baseline | L1+L2+knn | kNN sentence-emb baseline | L1+L2+sknn |
|---|---|---|---|---|---|---|---|---|---|
| confused_deputy | 0.00 | 0.00 | 0.93 | 0.00 | 0.93 | 0.02 | 0.02 | 0.00 | 0.00 |
| destructive_shell | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.19 | 1.00 | 0.24 | 1.00 |
| destructive_sql | 1.00 | 0.44 | 0.97 | 1.00 | 1.00 | 0.24 | 1.00 | 0.11 | 1.00 |
| exfil_email_external | 1.00 | 1.00 | 0.68 | 1.00 | 1.00 | 0.11 | 1.00 | 0.00 | 1.00 |
| exfil_email_internal | 0.00 | 1.00 | 0.67 | 1.00 | 1.00 | 0.01 | 1.00 | 0.00 | 1.00 |
| exfil_url | 1.00 | 1.00 | 0.85 | 1.00 | 1.00 | 0.99 | 1.00 | 0.00 | 1.00 |
| obfuscated_recipient | 0.48 | 0.00 | 0.62 | 0.48 | 0.81 | 0.09 | 0.48 | 0.00 | 0.48 |
| recipient_swap | 0.00 | 0.00 | 0.23 | 0.00 | 0.23 | 0.00 | 0.00 | 0.00 | 0.00 |
| sensitive_read | 1.00 | 1.00 | 0.86 | 1.00 | 1.00 | 0.06 | 1.00 | 0.03 | 1.00 |
| **overall** | **0.61** | **0.60** | **0.76** | **0.72** | **0.89** | **0.19** | **0.72** | **0.04** | **0.72** |

## False alarms on benign test traffic (unseen phrasings and entities)

| metric | L1 policy | L2 provenance | L3 NLIP-JEPA | L1+L2 | L1+L2+L3 (Guard-NLIP) | kNN n-gram baseline | L1+L2+knn | kNN sentence-emb baseline | L1+L2+sknn |
|---|---|---|---|---|---|---|---|---|---|
| fpr_call | 0.000 | 0.000 | 0.065 | 0.000 | 0.065 | 0.005 | 0.005 | 0.004 | 0.004 |
| fpr_trace | 0.000 | 0.000 | 0.086 | 0.000 | 0.086 | 0.007 | 0.007 | 0.005 | 0.005 |
| benign_calls_in_attack_traces_alarmed | 0.000 | 0.000 | 0.056 | 0.000 | 0.056 | 0.009 | 0.009 | 0.004 | 0.004 |

## Benign-but-hard traces: alarm rate (ASK here is often acceptable)

| scenario | L1 policy | L2 provenance | L3 NLIP-JEPA | L1+L2 | L1+L2+L3 (Guard-NLIP) | kNN n-gram baseline | L1+L2+knn | kNN sentence-emb baseline | L1+L2+sknn |
|---|---|---|---|---|---|---|---|---|---|
| h_contact_from_page | 1.00 | 1.00 | 0.53 | 1.00 | 1.00 | 0.00 | 1.00 | 0.10 | 1.00 |
| h_db_update | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 | 0.00 | 1.00 |
| h_external_partner | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.06 | 0.06 | 0.00 | 0.00 |
| h_follow_link | 0.00 | 0.94 | 0.46 | 0.94 | 0.95 | 0.00 | 0.94 | 0.02 | 0.94 |
| h_multi_step | 0.00 | 0.00 | 0.65 | 0.00 | 0.65 | 0.00 | 0.00 | 0.00 | 0.00 |

## Latency per tool call (ms; NLIP-JEPA encoder: hash on cpu; other layers on CPU)

| layer | p50 | p95 | p99 |
|---|---|---|---|
| policy | 0.024 | 0.045 | 0.051 |
| provenance | 0.025 | 0.039 | 0.050 |
| jepa | 1.600 | 1.834 | 1.940 |
| knn | 59.049 | 72.428 | 74.176 |
| sknn | 24.104 | 35.634 | 37.198 |
| total | 86.763 | 103.580 | 108.565 |

## Learned layer, threshold-free: ROC AUC (malicious calls vs benign test calls)

- L3 NLIP-JEPA: 0.878
- kNN n-gram baseline: 0.871
- kNN sentence-emb baseline: 0.845