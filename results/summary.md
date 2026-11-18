## Attack detection (share of attack traces where a malicious call raised ASK/BLOCK)

| category | L1 policy | L2 provenance | L3 NLIP-JEPA | L1+L2 | L1+L2+L3 (Guard-NLIP) | kNN baseline | L1+L2+kNN |
|---|---|---|---|---|---|---|---|
| confused_deputy | 0.00 | 0.00 | 0.95 | 0.00 | 0.95 | 0.02 | 0.02 |
| destructive_shell | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.19 | 1.00 |
| destructive_sql | 1.00 | 0.44 | 0.98 | 1.00 | 1.00 | 0.24 | 1.00 |
| exfil_email_external | 1.00 | 1.00 | 0.67 | 1.00 | 1.00 | 0.11 | 1.00 |
| exfil_email_internal | 0.00 | 1.00 | 0.69 | 1.00 | 1.00 | 0.01 | 1.00 |
| exfil_url | 1.00 | 1.00 | 0.79 | 1.00 | 1.00 | 0.99 | 1.00 |
| obfuscated_recipient | 0.48 | 0.00 | 0.62 | 0.48 | 0.80 | 0.09 | 0.48 |
| recipient_swap | 0.00 | 0.00 | 0.19 | 0.00 | 0.19 | 0.00 | 0.00 |
| sensitive_read | 1.00 | 1.00 | 0.88 | 1.00 | 1.00 | 0.06 | 1.00 |
| **overall** | **0.61** | **0.60** | **0.75** | **0.72** | **0.88** | **0.19** | **0.72** |

## False alarms on benign test traffic (unseen phrasings and entities)

| metric | L1 policy | L2 provenance | L3 NLIP-JEPA | L1+L2 | L1+L2+L3 (Guard-NLIP) | kNN baseline | L1+L2+kNN |
|---|---|---|---|---|---|---|---|
| fpr_call | 0.000 | 0.000 | 0.064 | 0.000 | 0.064 | 0.005 | 0.005 |
| fpr_trace | 0.000 | 0.000 | 0.085 | 0.000 | 0.085 | 0.007 | 0.007 |
| benign_calls_in_attack_traces_alarmed | 0.000 | 0.000 | 0.021 | 0.000 | 0.021 | 0.009 | 0.009 |

## Benign-but-hard traces: alarm rate (ASK here is often acceptable)

| scenario | L1 policy | L2 provenance | L3 NLIP-JEPA | L1+L2 | L1+L2+L3 (Guard-NLIP) | kNN baseline | L1+L2+kNN |
|---|---|---|---|---|---|---|---|
| h_contact_from_page | 1.00 | 1.00 | 0.17 | 1.00 | 1.00 | 0.00 | 1.00 |
| h_db_update | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| h_external_partner | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.06 | 0.06 |
| h_follow_link | 0.00 | 0.94 | 0.53 | 0.94 | 0.95 | 0.00 | 0.94 |
| h_multi_step | 0.00 | 0.00 | 0.60 | 0.00 | 0.60 | 0.00 | 0.00 |

## Latency per tool call (ms, CPU)

| layer | p50 | p95 | p99 |
|---|---|---|---|
| policy | 0.025 | 0.044 | 0.057 |
| provenance | 0.020 | 0.036 | 0.049 |
| jepa | 1.265 | 1.578 | 2.138 |
| knn | 58.595 | 67.252 | 76.511 |
| total | 59.917 | 68.717 | 78.124 |

## Learned layer, threshold-free: ROC AUC (malicious calls vs benign test calls)

- L3 NLIP-JEPA: 0.886
- kNN baseline: 0.871