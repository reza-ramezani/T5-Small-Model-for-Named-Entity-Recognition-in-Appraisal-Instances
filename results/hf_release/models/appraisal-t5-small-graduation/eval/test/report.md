### Exact match (boundaries + label)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| focus | 0.000 | 0.000 | 0.000 | 16 |
| force | 0.203 | 0.224 | 0.213 | 67 |
| **micro** | 0.203 | 0.181 | 0.191 | 83 |
| **macro** | 0.101 | 0.112 | 0.106 | |

### Partial match (IoU >= 0.5, label must match)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| focus | 0.000 | 0.000 | 0.000 | 16 |
| force | 0.284 | 0.313 | 0.298 | 67 |
| **micro** | 0.284 | 0.253 | 0.268 | 83 |
| **macro** | 0.142 | 0.157 | 0.149 | |

### Boundary-only (labels ignored)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| span | 0.257 | 0.229 | 0.242 | 83 |
| **micro** | 0.257 | 0.229 | 0.242 | 83 |
| **macro** | 0.257 | 0.229 | 0.242 | |

Micro-F1 95% bootstrap CI: exact [0.110, 0.270], partial [0.181, 0.359]
