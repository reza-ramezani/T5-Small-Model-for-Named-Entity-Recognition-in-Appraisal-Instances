### Exact match (boundaries + label)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| affect | 0.000 | 0.000 | 0.000 | 21 |
| appreciation | 0.263 | 0.276 | 0.270 | 319 |
| judgement | 0.338 | 0.189 | 0.242 | 281 |
| **micro** | 0.287 | 0.227 | 0.254 | 621 |
| **macro** | 0.200 | 0.155 | 0.171 | |

### Partial match (IoU >= 0.5, label must match)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| affect | 0.000 | 0.000 | 0.000 | 21 |
| appreciation | 0.389 | 0.408 | 0.398 | 319 |
| judgement | 0.478 | 0.267 | 0.342 | 281 |
| **micro** | 0.418 | 0.330 | 0.369 | 621 |
| **macro** | 0.289 | 0.225 | 0.247 | |

### Boundary-only (labels ignored)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| span | 0.397 | 0.314 | 0.351 | 621 |
| **micro** | 0.397 | 0.314 | 0.351 | 621 |
| **macro** | 0.397 | 0.314 | 0.351 | |

Micro-F1 95% bootstrap CI: exact [0.211, 0.297], partial [0.322, 0.416]
