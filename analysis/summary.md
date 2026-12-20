# Mirages in the Machine

Means weight observed cells equally. ± gives one conditional Monte Carlo SE over rotations with images, splits and fits fixed. Unrotated results are descriptive. Cell signs describe variation across settings, not independent replications.

- Main data cover 24/24 cells. 24 have the unrotated bank and all 19 rotations.
- Switch data cover 24/24 cells. 24 have the unrotated bank and all 19 rotations.

Endpoint audit found 19200 matches, 0 mismatches and 0 unpaired endpoints. See reconciliation.csv. Each summary retains its own source values.

## Primary comparison

Rotated held-out fixed-coverage J, checkpoint minus discovery. Signs count cell means in positive, zero and negative order.

| Group | Cells | Difference | + / 0 / − |
|---|---:|---:|---:|
| Layer 2 | 6 | 0.03741 ± 0.00174 | 6 / 0 / 0 |
| Layer 5 | 6 | 0.08518 ± 0.00196 | 6 / 0 / 0 |
| Layer 8 | 6 | 0.12054 ± 0.00164 | 6 / 0 / 0 |
| Layer 11 | 6 | 0.12127 ± 0.00237 | 6 / 0 / 0 |
| Overall | 24 | 0.09110 ± 0.00097 | 24 / 0 / 0 |
| cifar10 | 8 | 0.10147 ± 0.00169 | 8 / 0 / 0 |
| eurosat | 8 | 0.08024 ± 0.00164 | 8 / 0 / 0 |
| stl10 | 8 | 0.09159 ± 0.00173 | 8 / 0 / 0 |
| cls | 12 | 0.11199 ± 0.00158 | 12 / 0 / 0 |
| patch | 12 | 0.07022 ± 0.00115 | 12 / 0 / 0 |

## Rotated held-out results

| Arm or difference | J | Fixed J | Strict sparse J | Uncapped sparse J | Sparse over cap |
|---|---:|---:|---:|---:|---:|
| discovery | 0.19633 ± 0.00073 | 0.18245 ± 0.00066 | 0.18169 ± 0.00074 | 0.18346 ± 0.00068 | 0.00855 ± 0.00158 |
| checkpoint | 0.33705 ± 0.00090 | 0.27355 ± 0.00078 | 0.23325 ± 0.00113 | 0.24311 ± 0.00090 | 0.03487 ± 0.00281 |
| random | 0.33666 ± 0.00093 | 0.27552 ± 0.00079 | 0.23194 ± 0.00120 | 0.24405 ± 0.00084 | 0.04320 ± 0.00318 |
| effective | 0.32401 ± 0.00102 | 0.26423 ± 0.00083 | 0.21440 ± 0.00109 | 0.22321 ± 0.00085 | 0.03443 ± 0.00313 |
| checkpoint − discovery | 0.14072 ± 0.00115 | 0.09110 ± 0.00097 | 0.05155 ± 0.00132 | 0.05966 ± 0.00111 | 0.02632 ± 0.00331 |
| random − discovery | 0.14033 ± 0.00115 | 0.09307 ± 0.00099 | 0.05025 ± 0.00137 | 0.06059 ± 0.00103 | 0.03465 ± 0.00371 |
| effective − discovery | 0.12768 ± 0.00119 | 0.08178 ± 0.00098 | 0.03271 ± 0.00135 | 0.03976 ± 0.00108 | 0.02588 ± 0.00353 |
| checkpoint − random | 0.00039 ± 0.00128 | -0.00197 ± 0.00111 | 0.00130 ± 0.00159 | -0.00094 ± 0.00122 | -0.00833 ± 0.00431 |
| checkpoint − effective | 0.01304 ± 0.00132 | 0.00932 ± 0.00108 | 0.01885 ± 0.00150 | 0.01990 ± 0.00122 | 0.00044 ± 0.00438 |
| effective − random | -0.01265 ± 0.00133 | -0.01129 ± 0.00115 | -0.01755 ± 0.00166 | -0.02084 ± 0.00121 | -0.00877 ± 0.00440 |

## Unrotated held-out results

| Arm or difference | J | Fixed J | Strict sparse J | Uncapped sparse J | Sparse over cap |
|---|---:|---:|---:|---:|---:|
| discovery | 0.49478 | 0.41966 | 0.33964 | 0.35711 | 0.04583 |
| checkpoint | 0.50802 | 0.44189 | 0.31737 | 0.33405 | 0.03750 |
| checkpoint − discovery | 0.01324 | 0.02222 | -0.02227 | -0.02307 | -0.00833 |

## Exploratory decomposition

Checkpoint minus discovery. Changed is the fraction of winner IDs replaced. Cancellation measures opposing component magnitudes within a target. These descriptive terms do not identify causal effects.

| Bank | Metric | Cells | Changed | Difference | Replacement | Rate | Residual | Cancellation |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| rotated | j | 24 | 0.94211 ± 0.00338 | 0.14072 ± 0.00115 | 0.06298 ± 0.00099 | 0.07602 ± 0.00098 | 0.00172 ± 0.00034 | 0.01765 ± 0.00044 |
| rotated | fixed | 24 | 0.94101 ± 0.00345 | 0.09110 ± 0.00097 | 0.04026 ± 0.00092 | 0.05126 ± 0.00085 | -0.00043 ± 0.00030 | 0.01660 ± 0.00041 |
| unrotated | j | 24 | 0.44167 | 0.01324 | 0.01046 | 0.00309 | -0.00031 | 0.02706 |
| unrotated | fixed | 24 | 0.30000 | 0.02222 | 0.00432 | 0.01996 | -0.00205 | 0.01561 |

See coverage.csv for missing draws and the summary CSVs for all measures. A missing rotation SE means fewer than two draws in at least one contributing cell.
