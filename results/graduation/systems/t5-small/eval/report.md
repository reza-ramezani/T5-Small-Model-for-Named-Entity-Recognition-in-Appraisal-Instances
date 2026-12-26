### Exact match (boundaries + label)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| focus | 0.000 | 0.000 | 0.000 | 16 |
| force | 0.242 | 0.224 | 0.233 | 67 |
| **micro** | 0.242 | 0.181 | 0.207 | 83 |
| **macro** | 0.121 | 0.112 | 0.116 | |

### Partial match (IoU >= 0.5, label must match)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| focus | 0.000 | 0.000 | 0.000 | 16 |
| force | 0.306 | 0.284 | 0.295 | 67 |
| **micro** | 0.306 | 0.229 | 0.262 | 83 |
| **macro** | 0.153 | 0.142 | 0.147 | |

### Boundary-only (labels ignored)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| span | 0.323 | 0.241 | 0.276 | 83 |
| **micro** | 0.323 | 0.241 | 0.276 | 83 |
| **macro** | 0.323 | 0.241 | 0.276 | |

Micro-F1 95% bootstrap CI: exact [0.130, 0.297], partial [0.174, 0.361]
