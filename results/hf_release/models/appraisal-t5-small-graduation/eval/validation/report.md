### Exact match (boundaries + label)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| focus | 0.000 | 0.000 | 0.000 | 4 |
| force | 0.194 | 0.296 | 0.234 | 81 |
| **micro** | 0.194 | 0.282 | 0.230 | 85 |
| **macro** | 0.097 | 0.148 | 0.117 | |

### Partial match (IoU >= 0.5, label must match)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| focus | 0.000 | 0.000 | 0.000 | 4 |
| force | 0.202 | 0.309 | 0.244 | 81 |
| **micro** | 0.202 | 0.294 | 0.239 | 85 |
| **macro** | 0.101 | 0.154 | 0.122 | |

### Boundary-only (labels ignored)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| span | 0.194 | 0.282 | 0.230 | 85 |
| **micro** | 0.194 | 0.282 | 0.230 | 85 |
| **macro** | 0.194 | 0.282 | 0.230 | |

Micro-F1 95% bootstrap CI: exact [0.135, 0.341], partial [0.140, 0.355]
