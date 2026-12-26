### Exact match (boundaries + label)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| focus | 0.000 | 0.000 | 0.000 | 16 |
| force | 0.296 | 0.433 | 0.352 | 67 |
| **micro** | 0.296 | 0.349 | 0.320 | 83 |
| **macro** | 0.148 | 0.216 | 0.176 | |

### Partial match (IoU >= 0.5, label must match)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| focus | 0.000 | 0.000 | 0.000 | 16 |
| force | 0.337 | 0.493 | 0.400 | 67 |
| **micro** | 0.337 | 0.398 | 0.365 | 83 |
| **macro** | 0.168 | 0.246 | 0.200 | |

### Boundary-only (labels ignored)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| span | 0.357 | 0.422 | 0.387 | 83 |
| **micro** | 0.357 | 0.422 | 0.387 | 83 |
| **macro** | 0.357 | 0.422 | 0.387 | |

Micro-F1 95% bootstrap CI: exact [0.223, 0.413], partial [0.275, 0.451]
