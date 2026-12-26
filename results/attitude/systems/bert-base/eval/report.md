### Exact match (boundaries + label)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| affect | 0.000 | 0.000 | 0.000 | 21 |
| appreciation | 0.128 | 0.295 | 0.179 | 319 |
| judgement | 0.102 | 0.110 | 0.106 | 281 |
| **micro** | 0.121 | 0.201 | 0.151 | 621 |
| **macro** | 0.077 | 0.135 | 0.095 | |

### Partial match (IoU >= 0.5, label must match)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| affect | 0.000 | 0.000 | 0.000 | 21 |
| appreciation | 0.225 | 0.517 | 0.313 | 319 |
| judgement | 0.201 | 0.217 | 0.209 | 281 |
| **micro** | 0.218 | 0.364 | 0.273 | 621 |
| **macro** | 0.142 | 0.245 | 0.174 | |

### Boundary-only (labels ignored)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| span | 0.147 | 0.245 | 0.183 | 621 |
| **micro** | 0.147 | 0.245 | 0.183 | 621 |
| **macro** | 0.147 | 0.245 | 0.183 | |

Micro-F1 95% bootstrap CI: exact [0.126, 0.175], partial [0.234, 0.313]
