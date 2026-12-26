### Exact match (boundaries + label)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| affect | 0.000 | 0.000 | 0.000 | 21 |
| appreciation | 0.251 | 0.238 | 0.244 | 319 |
| judgement | 0.318 | 0.221 | 0.261 | 281 |
| **micro** | 0.277 | 0.222 | 0.247 | 621 |
| **macro** | 0.190 | 0.153 | 0.168 | |

### Partial match (IoU >= 0.5, label must match)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| affect | 0.000 | 0.000 | 0.000 | 21 |
| appreciation | 0.376 | 0.357 | 0.367 | 319 |
| judgement | 0.441 | 0.306 | 0.361 | 281 |
| **micro** | 0.402 | 0.322 | 0.357 | 621 |
| **macro** | 0.272 | 0.221 | 0.243 | |

### Boundary-only (labels ignored)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| span | 0.390 | 0.312 | 0.347 | 621 |
| **micro** | 0.390 | 0.312 | 0.347 | 621 |
| **macro** | 0.390 | 0.312 | 0.347 | |

Micro-F1 95% bootstrap CI: exact [0.208, 0.289], partial [0.311, 0.403]
