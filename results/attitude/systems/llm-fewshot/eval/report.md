### Exact match (boundaries + label)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| affect | 0.100 | 0.095 | 0.098 | 21 |
| appreciation | 0.125 | 0.047 | 0.068 | 319 |
| judgement | 0.111 | 0.075 | 0.089 | 281 |
| **micro** | 0.116 | 0.061 | 0.080 | 621 |
| **macro** | 0.112 | 0.072 | 0.085 | |

### Partial match (IoU >= 0.5, label must match)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| affect | 0.100 | 0.095 | 0.098 | 21 |
| appreciation | 0.400 | 0.150 | 0.219 | 319 |
| judgement | 0.333 | 0.224 | 0.268 | 281 |
| **micro** | 0.343 | 0.182 | 0.238 | 621 |
| **macro** | 0.278 | 0.157 | 0.195 | |

### Boundary-only (labels ignored)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| span | 0.173 | 0.092 | 0.120 | 621 |
| **micro** | 0.173 | 0.092 | 0.120 | 621 |
| **macro** | 0.173 | 0.092 | 0.120 | |

Micro-F1 95% bootstrap CI: exact [0.057, 0.105], partial [0.201, 0.278]
