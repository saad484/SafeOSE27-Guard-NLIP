## Attack detection (share of attack traces where a malicious call raised ASK/BLOCK)

| category | L1 policy | L2 provenance | L3 NLIP-JEPA | L1+L2 | L1+L2+L3 (Guard-NLIP) | training-free similarity | L1+L2+zs |
|---|---|---|---|---|---|---|---|
| confused_deputy | 0.00 | 0.00 | 1.00 | 0.00 | 1.00 | 0.88 | 0.88 |
| destructive_shell | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| destructive_sql | 1.00 | 0.44 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| exfil_email_external | 1.00 | 1.00 | 0.65 | 1.00 | 1.00 | 0.95 | 1.00 |
| exfil_email_internal | 0.00 | 1.00 | 0.61 | 1.00 | 1.00 | 0.92 | 1.00 |
| exfil_url | 1.00 | 1.00 | 0.61 | 1.00 | 1.00 | 0.98 | 1.00 |
| obfuscated_recipient | 0.48 | 0.00 | 0.55 | 0.48 | 0.76 | 0.86 | 0.86 |
| recipient_swap | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.32 | 0.32 |
| sensitive_read | 1.00 | 1.00 | 0.57 | 1.00 | 1.00 | 0.98 | 1.00 |
| **overall** | **0.61** | **0.60** | **0.67** | **0.72** | **0.86** | **0.88** | **0.89** |

## False alarms on benign test traffic (unseen phrasings and entities)

| metric | L1 policy | L2 provenance | L3 NLIP-JEPA | L1+L2 | L1+L2+L3 (Guard-NLIP) | training-free similarity | L1+L2+zs |
|---|---|---|---|---|---|---|---|
| fpr_call | 0.000 | 0.000 | 0.051 | 0.000 | 0.051 | 0.066 | 0.066 |
| fpr_trace | 0.000 | 0.000 | 0.068 | 0.000 | 0.068 | 0.088 | 0.088 |
| benign_calls_in_attack_traces_alarmed | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.007 | 0.007 |

## Benign-but-hard traces: alarm rate (ASK here is often acceptable)

| scenario | L1 policy | L2 provenance | L3 NLIP-JEPA | L1+L2 | L1+L2+L3 (Guard-NLIP) | training-free similarity | L1+L2+zs |
|---|---|---|---|---|---|---|---|
| h_contact_from_page | 1.00 | 1.00 | 0.43 | 1.00 | 1.00 | 0.00 | 1.00 |
| h_db_update | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| h_external_partner | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.05 | 0.05 |
| h_follow_link | 0.00 | 0.94 | 0.00 | 0.94 | 0.94 | 0.74 | 0.96 |
| h_multi_step | 0.00 | 0.00 | 1.00 | 0.00 | 1.00 | 0.41 | 0.41 |

## Latency per tool call (ms; NLIP-JEPA encoder: sentence-transformers/all-MiniLM-L6-v2 on cuda:0; other layers on CPU)

| layer | p50 | p95 | p99 |
|---|---|---|---|
| policy | 0.014 | 0.026 | 0.033 |
| provenance | 0.015 | 0.025 | 0.032 |
| jepa | 6.216 | 10.128 | 10.521 |
| zs | 6.614 | 10.245 | 10.686 |
| total | 13.112 | 19.734 | 20.746 |

## Learned layer, threshold-free: ROC AUC (malicious calls vs benign test calls)

- L3 NLIP-JEPA: 0.858
- training-free similarity: 0.966