### Exact match (boundaries + label)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| focus | 0.000 | 0.000 | 0.000 | 16 |
| force | 0.179 | 0.075 | 0.105 | 67 |
| **micro** | 0.098 | 0.060 | 0.075 | 83 |
| **macro** | 0.089 | 0.037 | 0.053 | |

### Partial match (IoU >= 0.5, label must match)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| focus | 0.000 | 0.000 | 0.000 | 16 |
| force | 0.179 | 0.075 | 0.105 | 67 |
| **micro** | 0.098 | 0.060 | 0.075 | 83 |
| **macro** | 0.089 | 0.037 | 0.053 | |

### Boundary-only (labels ignored)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| span | 0.118 | 0.072 | 0.090 | 83 |
| **micro** | 0.118 | 0.072 | 0.090 | 83 |
| **macro** | 0.118 | 0.072 | 0.090 | |

Micro-F1 95% bootstrap CI: exact [0.000, 0.149], partial [0.000, 0.149]
