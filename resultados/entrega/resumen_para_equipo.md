# Resultados experimentales — CART Learning Lab

Pruebas registradas: 64; fallos: 0; errores: 0.
Auditoría de archivos: 130 ejecuciones, 26 configuraciones, 5 semillas por configuración.
Los valores son media ± desviación estándar muestral. No son intervalos de confianza.
Las comparaciones son descriptivas; no constituyen selección final de hiperparámetros ni una evaluación externa independiente.

## Experimento 1: profundidad — make_moons

| Configuración | Accuracy train (%) | Accuracy test (%) | F1 macro (%) | Nodos | Hojas |
|---|---:|---:|---:|---:|---:|
| 1 | 83.33 ± 1.10 | 77.00 ± 3.21 | 76.75 ± 3.15 | 3.00 ± 0.00 | 2.00 ± 0.00 |
| 2 | 91.58 ± 0.54 | 88.33 ± 3.73 | 88.31 ± 3.75 | 7.00 ± 0.00 | 4.00 ± 0.00 |
| 3 | 91.58 ± 0.54 | 88.33 ± 3.73 | 88.31 ± 3.75 | 11.00 ± 0.00 | 6.00 ± 0.00 |
| 4 | 92.33 ± 0.76 | 86.67 ± 3.12 | 86.55 ± 3.17 | 17.80 ± 1.10 | 9.40 ± 0.55 |
| 5 | 98.17 ± 0.56 | 92.00 ± 2.74 | 91.98 ± 2.75 | 25.40 ± 3.29 | 13.20 ± 1.64 |
| 8 | 99.92 ± 0.19 | 93.00 ± 4.47 | 92.99 ± 4.49 | 35.80 ± 2.68 | 18.40 ± 1.34 |
| 10 | 100.00 ± 0.00 | 93.00 ± 4.47 | 92.99 ± 4.49 | 36.20 ± 3.35 | 18.60 ± 1.67 |
| 15 | 100.00 ± 0.00 | 93.00 ± 4.47 | 92.99 ± 4.49 | 36.20 ± 3.35 | 18.60 ± 1.67 |
| Sin limite | 100.00 ± 0.00 | 93.00 ± 4.47 | 92.99 ± 4.49 | 36.20 ± 3.35 | 18.60 ± 1.67 |

## Experimento 2: criterios — iris

| Configuración | Accuracy train (%) | Accuracy test (%) | F1 macro (%) | Nodos | Hojas |
|---|---:|---:|---:|---:|---:|
| gini | 99.67 ± 0.46 | 92.00 ± 6.06 | 91.93 ± 6.09 | 15.40 ± 0.89 | 8.20 ± 0.45 |
| entropy | 99.33 ± 0.70 | 93.33 ± 4.08 | 93.23 ± 4.18 | 14.60 ± 0.89 | 7.80 ± 0.45 |

## Experimento 2: criterios — make_moons

| Configuración | Accuracy train (%) | Accuracy test (%) | F1 macro (%) | Nodos | Hojas |
|---|---:|---:|---:|---:|---:|
| gini | 98.17 ± 0.56 | 92.00 ± 2.74 | 91.98 ± 2.75 | 25.40 ± 3.29 | 13.20 ± 1.64 |
| entropy | 98.50 ± 0.76 | 91.67 ± 3.12 | 91.66 ± 3.12 | 19.00 ± 0.00 | 10.00 ± 0.00 |

## Experimento 3: ruido_etiquetas — make_moons

| Configuración | Accuracy train (%) | Accuracy test (%) | F1 macro (%) | Nodos | Hojas |
|---|---:|---:|---:|---:|---:|
| 0 | 98.17 ± 0.56 | 92.00 ± 2.74 | 91.98 ± 2.75 | 25.40 ± 3.29 | 13.20 ± 1.64 |
| 10 | 92.08 ± 3.06 | 84.67 ± 3.42 | 84.58 ± 3.48 | 35.00 ± 4.47 | 18.00 ± 2.24 |
| 20 | 87.50 ± 2.90 | 81.67 ± 4.41 | 81.49 ± 4.33 | 40.20 ± 2.28 | 20.60 ± 1.14 |

## Experimento 4: min_samples_leaf — make_moons

| Configuración | Accuracy train (%) | Accuracy test (%) | F1 macro (%) | Nodos | Hojas |
|---|---:|---:|---:|---:|---:|
| 1 | 100.00 ± 0.00 | 93.00 ± 4.47 | 92.99 ± 4.49 | 36.20 ± 3.35 | 18.60 ± 1.67 |
| 2 | 98.50 ± 0.70 | 92.33 ± 3.84 | 92.31 ± 3.85 | 32.60 ± 2.19 | 16.80 ± 1.10 |
| 5 | 97.67 ± 0.63 | 94.33 ± 4.01 | 94.32 ± 4.03 | 27.00 ± 3.74 | 14.00 ± 1.87 |
| 10 | 95.50 ± 0.95 | 91.00 ± 5.48 | 90.95 ± 5.54 | 21.40 ± 1.67 | 11.20 ± 0.84 |
| 15 | 90.25 ± 3.60 | 84.67 ± 7.76 | 84.46 ± 8.04 | 15.80 ± 1.10 | 8.40 ± 0.55 |
| 20 | 87.25 ± 1.73 | 81.33 ± 7.67 | 81.24 ± 7.69 | 13.40 ± 0.89 | 7.20 ± 0.45 |

## Experimento 5: estabilidad — make_moons

| Configuración | Accuracy train (%) | Accuracy test (%) | F1 macro (%) | Nodos | Hojas |
|---|---:|---:|---:|---:|---:|
| 0 | 98.17 ± 0.56 | 92.00 ± 2.74 | 91.98 ± 2.75 | 25.40 ± 3.29 | 13.20 ± 1.64 |
| 1 | 98.42 ± 0.68 | 91.33 ± 3.98 | 91.31 ± 3.99 | 23.80 ± 3.03 | 12.40 ± 1.52 |
| 5 | 98.00 ± 0.75 | 90.33 ± 2.17 | 90.31 ± 2.18 | 25.00 ± 2.83 | 13.00 ± 1.41 |
| 10 | 97.75 ± 0.96 | 89.67 ± 3.98 | 89.63 ± 4.00 | 23.00 ± 3.16 | 12.00 ± 1.58 |

| Sustitución (%) | Desacuerdo (%) | Cambio de raíz (%) | Distancia de reglas (%) |
|---|---:|---:|---:|
| 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | 0.67 ± 1.49 | 20.00 ± 44.72 | 12.86 ± 28.75 |
| 5 | 1.67 ± 2.36 | 20.00 ± 44.72 | 20.65 ± 14.58 |
| 10 | 4.33 ± 3.03 | 40.00 ± 54.77 | 52.71 ± 19.66 |

## Pendientes
- Interpretar tendencias con las tablas completas, no solo con el promedio máximo.
- Contrastar el ejemplo manual definitivo del integrante 3.
- La auditoría verifica consistencia de archivos, no vuelve a ejecutar pruebas ni certifica por sí sola la implementación.
