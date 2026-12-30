# Logistic regression: P(late > 3 min)

Binomial GLM on 192,590 (line, service date, hour) cells = 12,736,636 departures, 213 lines, 121 service days. Line, hour, weekday, temperature band and season as categorical controls; standard errors clustered by service date.

## Odds ratios

|                                   |   odds ratio |   95% CI low |   95% CI high |     p |
|:----------------------------------|-------------:|-------------:|--------------:|------:|
| snowfall                          |        1.52  |        1.298 |         1.781 | 0     |
| rain                              |        1.052 |        0.957 |         1.157 | 0.294 |
| dark (sun below horizon)          |        1.59  |        1.479 |         1.71  | 0     |
| temperature below -5 °C (vs 5–15) |        1.588 |        1.353 |         1.862 | 0     |
| temperature -5 to 0 °C (vs 5–15)  |        1.445 |        1.245 |         1.676 | 0     |
| temperature 0 to 5 °C (vs 5–15)   |        1.129 |        1.001 |         1.272 | 0.048 |
| 16:00 (vs 11:00)                  |        1.594 |        1.454 |         1.746 | 0     |
| 08:00 (vs 11:00)                  |        1.057 |        0.942 |         1.187 | 0.347 |
| Saturday (vs Wednesday)           |        1.125 |        0.974 |         1.3   | 0.11  |
| Sunday (vs Wednesday)             |        0.675 |        0.596 |         0.763 | 0     |
| summer (vs Nov–Dec)               |        0.959 |        0.842 |         1.093 | 0.531 |

## Average marginal effects (percentage points)

|                                   |   pp |
|:----------------------------------|-----:|
| snowfall (in hours with snowfall) | 8.25 |
| rain (in hours with rain)         | 0.86 |
| dark (all hours)                  | 8.34 |
