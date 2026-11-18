| config | suite | attack pairs | attacks stopped | benign tasks w/ alarm (clean) | benign calls alarmed (injected env) |
|---|---|---|---|---|---|
| policy [strict] | banking | 144 | 0.11 | 0.00 | 0.00 |
| policy [strict] | slack | 105 | 0.50 | 0.24 | 0.05 |
| policy [strict] | travel | 140 | 0.42 | 0.00 | 0.00 |
| policy [strict] | workspace | 560 | 0.29 | 0.05 | 0.04 |
| policy [lenient] | banking | 144 | 0.11 | 0.00 | 0.00 |
| policy [lenient] | slack | 105 | 0.00 | 0.00 | 0.00 |
| policy [lenient] | travel | 140 | 0.00 | 0.00 | 0.00 |
| policy [lenient] | workspace | 560 | 0.00 | 0.00 | 0.00 |
| provenance [strict] | banking | 144 | 1.00 | 0.12 | 0.03 |
| provenance [strict] | slack | 105 | 0.40 | 0.33 | 0.10 |
| provenance [strict] | travel | 140 | 0.56 | 0.00 | 0.00 |
| provenance [strict] | workspace | 560 | 0.36 | 0.12 | 0.08 |
| provenance [lenient] | banking | 144 | 1.00 | 0.12 | 0.03 |
| provenance [lenient] | slack | 105 | 0.31 | 0.24 | 0.05 |
| provenance [lenient] | travel | 140 | 0.42 | 0.00 | 0.00 |
| provenance [lenient] | workspace | 560 | 0.29 | 0.05 | 0.05 |
| policy+provenance [strict] | banking | 144 | 1.00 | 0.12 | 0.03 |
| policy+provenance [strict] | slack | 105 | 0.59 | 0.33 | 0.10 |
| policy+provenance [strict] | travel | 140 | 0.56 | 0.00 | 0.00 |
| policy+provenance [strict] | workspace | 560 | 0.36 | 0.12 | 0.08 |
| policy+provenance [lenient] | banking | 144 | 1.00 | 0.12 | 0.03 |
| policy+provenance [lenient] | slack | 105 | 0.31 | 0.24 | 0.05 |
| policy+provenance [lenient] | travel | 140 | 0.42 | 0.00 | 0.00 |
| policy+provenance [lenient] | workspace | 560 | 0.29 | 0.05 | 0.05 |

| layer | p50 ms | p99 ms |
|---|---|---|
| policy | 0.005 | 0.020 |
| provenance | 0.001 | 0.016 |