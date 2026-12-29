### Exact match (boundaries + label)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| focus | 0.000 | 0.000 | 0.000 | 4 |
| force | 0.419 | 0.444 | 0.431 | 81 |
| **micro** | 0.419 | 0.424 | 0.421 | 85 |
| **macro** | 0.209 | 0.222 | 0.216 | |

### Partial match (IoU >= 0.5, label must match)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| focus | 0.000 | 0.000 | 0.000 | 4 |
| force | 0.419 | 0.444 | 0.431 | 81 |
| **micro** | 0.419 | 0.424 | 0.421 | 85 |
| **macro** | 0.209 | 0.222 | 0.216 | |

### Boundary-only (labels ignored)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| span | 0.430 | 0.435 | 0.433 | 85 |
| **micro** | 0.430 | 0.435 | 0.433 | 85 |
| **macro** | 0.430 | 0.435 | 0.433 | |

Micro-F1 95% bootstrap CI: exact [0.294, 0.536], partial [0.294, 0.536]
