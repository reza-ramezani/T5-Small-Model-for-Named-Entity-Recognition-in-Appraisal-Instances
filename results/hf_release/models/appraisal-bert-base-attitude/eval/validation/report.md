### Exact match (boundaries + label)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| affect | 0.000 | 0.000 | 0.000 | 13 |
| appreciation | 0.111 | 0.259 | 0.156 | 297 |
| judgement | 0.123 | 0.119 | 0.121 | 261 |
| **micro** | 0.114 | 0.189 | 0.143 | 571 |
| **macro** | 0.078 | 0.126 | 0.092 | |

### Partial match (IoU >= 0.5, label must match)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| affect | 0.000 | 0.000 | 0.000 | 13 |
| appreciation | 0.205 | 0.478 | 0.287 | 297 |
| judgement | 0.202 | 0.195 | 0.198 | 261 |
| **micro** | 0.204 | 0.338 | 0.255 | 571 |
| **macro** | 0.136 | 0.225 | 0.162 | |

### Boundary-only (labels ignored)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| span | 0.154 | 0.254 | 0.191 | 571 |
| **micro** | 0.154 | 0.254 | 0.191 | 571 |
| **macro** | 0.154 | 0.254 | 0.191 | |

Micro-F1 95% bootstrap CI: exact [0.119, 0.169], partial [0.224, 0.288]
