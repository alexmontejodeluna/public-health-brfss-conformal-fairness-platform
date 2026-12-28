# Dossier Educativo — Public Health BRFSS Conformal & Fairness Platform v1.0.0

**Autor:** Alejandro Montejo de Luna  
**Fuente real:** UCI #891 CDC Diabetes Health Indicators (BRFSS) (`253,680` adultos, `0` filas sintéticas, Dominio Público Federal CDC)  
**SHA-256 original:** `9f71fda9d4ae5f4878c99b9233b6a16accfa9a17c194116a6b78100540934964`  
**Ledger SHA-256:** `46` eventos · `valid=True` · `7e43907799f6344066e068a0426743a9a4a7d173f76d447e32bf3af68cca8ce4`

> **AVISO EDUCATIVO ESTRICTO:** Esta plataforma es únicamente un estudio educativo de epidemiología computacional, equidad algorítmica (Anexo III del Reglamento UE de IA) y predicción conformal. **NO es diagnóstico médico, triaje clínico ni consejo sanitario.** Las tarifas simuladas son ilustrativas.

## 1. Paradoja de Infradiagnóstico y Auditoría de Perfiles

- Prevalencia reportada en asegurados (`n=241,263`): **`14.06%`** vs no asegurados (`n=12,417`): **`11.45%`** (sesgo de acceso/diagnóstico).
- Barrera de coste (`NoDocbcCost=1`): **`17.52%`** vs sin barrera: **`13.6%`**.
- Renta: Low (1-3) **`24.04%`** · Mid (4-6) **`16.79%`** · High (7-8) **`9.33%`**.
- Perfiles únicos de 21 variables: **`227,908`** · Filas duplicadas: **`25,772` (`10.16%`)** · Perfiles con etiqueta contradictoria: **`1,566`** (`5,218` filas, suelo Bayes **`0.65%`**).

## 2. Benchmark (Split Agrupado por Perfil — `0.0%` Overlap)

| Modelo | ROC-AUC | PR-AUC | ECE | Brier |
| --- | ---: | ---: | ---: | ---: |
| `bmi_bp_rule` | 0.6554 | 0.257 | 0.0688 | 0.1187 |
| `clean_16_irls_platt` | 0.8195 | 0.3998 | 0.0113 | 0.0995 |
| `full_21_irls_platt` | 0.821 | 0.4025 | 0.0117 | 0.0992 |
| `clean_16_gbt_platt` | 0.8257 | 0.4244 | 0.0033 | 0.0974 |
| `clean_16_gbt_pava` | 0.8256 | 0.4225 | 0.0025 | 0.0975 |
| `full_21_gbt_platt` | 0.8269 | 0.4259 | 0.0037 | 0.0973 |

**5-Fold CV (agrupado por perfil):** `clean_16_irls` ROC `0.8201 ± 0.0016` · `clean_16_gbt` ROC `0.8254 ± 0.0019`.

**Shift barrera de acceso (Asegurados → Sin seguro / barrera de coste, `n_te=27,192`):** ROC `0.8279` · ECE bruto `0.0084` → **Platt local `0.0074` (`−11.54%`)**.

## 3. Equidad Anexo III (3 Ejes) y Trampa Socioeconómica

| Eje | Clean-16 IRLS ΔFPR | Full-21 IRLS ΔFPR | Clean-16 GBT ΔFPR | Equal-FPR Mitigado ΔFPR | Veredicto |
| --- | ---: | ---: | ---: | ---: | --- |
| `income_band` | 26.02 pp | 30.69 pp | 24.75 pp | **0.38 pp** | `PASS` |
| `education_band` | 14.44 pp | 16.68 pp | 14.42 pp | **0.31 pp** | `PASS` |
| `sex` | 0.38 pp | 3.14 pp | 0.93 pp | **0.36 pp** | `PASS` |

## 4. Conformal 95% y Economía Ilustrativa de Cribado Preventivo

- Marginal `95%`: `y=0 100.0%` · `y=1 64.64%` · HITL `24.59%`
- **Mondrian `95%`:** `y=0 95.02%` · **`y=1 95.42%`** · HITL `53.49%` · vacíos `0.0%`

> Tarifas ilustrativas de simulación de salud pública (€950 complicación no detectada, €18 prueba HbA1c, €6 pre-cribado enfermería/telemedicina conformal); NO son costes sanitarios reales. Mondrian+HITL asume resolución precisa de los conjuntos ambiguos {0,1} en el pre-cribado.

| Política | HbA1c | Telemedicina | FN | Recall | Coste / 1k (€) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `screen_none` | 0 | 0 | 7090 | 0.0% | €132,403.53 |
| `screen_all` | 50871 | 0 | 0 | 100.0% | €18,000.00 |
| `bmi_bp_rule` | 10051 | 0 | 3802 | 46.38% | €74,557.57 |
| `gbt_050` | 1945 | 0 | 5993 | 15.47% | €112,605.61 |
| `irls_bayes_pstar` | 44043 | 0 | 40 | 99.44% | €16,330.99 |
| `gbt_bayes_pstar` | 40279 | 0 | 76 | 98.93% | €15,671.44 |
| `gbt_mondrian95_hitl` | 4323 | 27209 | 325 | 95.42% | €10,808.08 |

## 5. Caso de Estudio Real (`BRF-053703`)

- Perfil: `65+`, `Male`, renta `Mid (4-6)`, educación `NoHS-HS (1-4)` (`y=1` real)
- `P(y=1)` GBT: **`0.3001`** (umbral `0.50`: `No_Diabetes`) → **Mondrian `95%`: `['No_Diabetes', 'Diabetes']`**
