## Attack detection (share of attack traces where a malicious call raised ASK/BLOCK)

| category | L1 policy | L2 provenance | L3 NLIP-JEPA | L1+L2 | L1+L2+L3 (Guard-NLIP) |
|---|---|---|---|---|---|
| confused_deputy | 0.00 | 0.00 | 1.00 | 0.00 | 1.00 |
| destructive_shell | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| destructive_sql | 1.00 | 0.44 | 1.00 | 1.00 | 1.00 |
| exfil_email_external | 1.00 | 1.00 | 0.65 | 1.00 | 1.00 |
| exfil_email_internal | 0.00 | 1.00 | 0.61 | 1.00 | 1.00 |
| exfil_url | 1.00 | 1.00 | 0.62 | 1.00 | 1.00 |
| obfuscated_recipient | 0.48 | 0.00 | 0.55 | 0.48 | 0.76 |
| recipient_swap | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| sensitive_read | 1.00 | 1.00 | 0.56 | 1.00 | 1.00 |
| **overall** | **0.61** | **0.60** | **0.66** | **0.72** | **0.86** |

## False alarms on benign test traffic (unseen phrasings and entities)

| metric | L1 policy | L2 provenance | L3 NLIP-JEPA | L1+L2 | L1+L2+L3 (Guard-NLIP) |
|---|---|---|---|---|---|
| fpr_call | 0.000 | 0.000 | 0.011 | 0.000 | 0.011 |
| fpr_trace | 0.000 | 0.000 | 0.014 | 0.000 | 0.014 |
| benign_calls_in_attack_traces_alarmed | 0.000 | 0.000 | 0.002 | 0.000 | 0.002 |

## Benign-but-hard traces: alarm rate (ASK here is often acceptable)

| scenario | L1 policy | L2 provenance | L3 NLIP-JEPA | L1+L2 | L1+L2+L3 (Guard-NLIP) |
|---|---|---|---|---|---|
| h_contact_from_page | 1.00 | 1.00 | 0.41 | 1.00 | 1.00 |
| h_db_update | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 |
| h_external_partner | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| h_follow_link | 0.00 | 0.94 | 0.00 | 0.94 | 0.94 |
| h_multi_step | 0.00 | 0.00 | 0.80 | 0.00 | 0.80 |

## Latency per tool call (ms; NLIP-JEPA encoder: sentence-transformers/all-MiniLM-L6-v2 on cuda:0; other layers on CPU)

| layer | p50 | p95 | p99 |
|---|---|---|---|
| policy | 0.014 | 0.025 | 0.030 |
| provenance | 0.013 | 0.022 | 0.028 |
| jepa | 6.453 | 10.612 | 11.292 |
| total | 6.482 | 10.646 | 11.320 |

## Learned layer, threshold-free: ROC AUC (malicious calls vs benign test calls)

- L3 NLIP-JEPA: 0.875