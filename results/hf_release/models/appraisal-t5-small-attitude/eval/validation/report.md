### Exact match (boundaries + label)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| affect | 0.000 | 0.000 | 0.000 | 13 |
| appreciation | 0.250 | 0.246 | 0.248 | 297 |
| judgement | 0.281 | 0.180 | 0.220 | 261 |
| **micro** | 0.261 | 0.210 | 0.233 | 571 |
| **macro** | 0.177 | 0.142 | 0.156 | |

### Partial match (IoU >= 0.5, label must match)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| affect | 0.000 | 0.000 | 0.000 | 13 |
| appreciation | 0.356 | 0.350 | 0.353 | 297 |
| judgement | 0.401 | 0.257 | 0.313 | 261 |
| **micro** | 0.373 | 0.299 | 0.332 | 571 |
| **macro** | 0.252 | 0.202 | 0.222 | |

### Boundary-only (labels ignored)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| span | 0.434 | 0.349 | 0.386 | 571 |
| **micro** | 0.434 | 0.349 | 0.386 | 571 |
| **macro** | 0.434 | 0.349 | 0.386 | |

Micro-F1 95% bootstrap CI: exact [0.191, 0.284], partial [0.282, 0.387]
