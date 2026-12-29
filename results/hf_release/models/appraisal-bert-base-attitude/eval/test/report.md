### Exact match (boundaries + label)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| affect | 0.000 | 0.000 | 0.000 | 21 |
| appreciation | 0.125 | 0.295 | 0.176 | 319 |
| judgement | 0.113 | 0.121 | 0.117 | 281 |
| **micro** | 0.122 | 0.206 | 0.153 | 621 |
| **macro** | 0.079 | 0.139 | 0.098 | |

### Partial match (IoU >= 0.5, label must match)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| affect | 0.000 | 0.000 | 0.000 | 21 |
| appreciation | 0.217 | 0.511 | 0.305 | 319 |
| judgement | 0.199 | 0.214 | 0.206 | 281 |
| **micro** | 0.212 | 0.359 | 0.267 | 621 |
| **macro** | 0.139 | 0.241 | 0.170 | |

### Boundary-only (labels ignored)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| span | 0.146 | 0.248 | 0.184 | 621 |
| **micro** | 0.146 | 0.248 | 0.184 | 621 |
| **macro** | 0.146 | 0.248 | 0.184 | |

Micro-F1 95% bootstrap CI: exact [0.126, 0.182], partial [0.226, 0.307]
