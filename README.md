# Public Health BRFSS Conformal & Fairness Platform v1.0.0

**Educational real-data epidemiology, EU AI Act Annex III fairness & conformal prediction platform** on **UCI #891 CDC Diabetes Health Indicators (BRFSS)** (`253,680` real US adults, **`0` synthetic rows**, DOI `10.24432/C53919`, US Federal Public Domain / CDC).

- **Author:** Alejandro Montejo de Luna
- **Interactive Offline Studio (ES, 7 tabs, zero CDN):** [https://alexmontejodeluna.github.io/public-health-brfss-conformal-fairness-platform/](https://alexmontejodeluna.github.io/public-health-brfss-conformal-fairness-platform/)
- **Spanish Teaching Pack (`16 h`):** [docs/guia_docente_16h.md](docs/guia_docente_16h.md) · [Rúbrica](docs/rubrica_salud_publica_ia.md) · [Arquitectura](docs/arquitectura_brfss_fairness.md) · [Dossier](results/brfss_public_health_dossier.md)
- **License:** MIT (code) · US Federal Public Domain (CDC BRFSS dataset)

> **STRICT EDUCATIONAL / NON-MEDICAL DISCLAIMERS:**
> 1. This repository is strictly an **educational benchmark** in computational epidemiology, algorithmic fairness (EU AI Act Annex III), and conformal prediction. **It is NOT medical diagnosis, clinical triage, or medical advice.**
> 2. Self-reported CDC BRFSS telephone surveys suffer from **ascertainment/under-diagnosis bias**: uninsured respondents report *lower* diagnosed diabetes (`11.45%`) than insured respondents (`14.06%`), reflecting missed diagnoses rather than lower underlying disease.
> 3. Preventive screening tariffs (`€950` undiagnosed complication cost, `€18` HbA1c test, `€6` telehealth/nurse pre-screen) are **illustrative simulation figures — NOT real healthcare pricing**. `Mondrian 95%+Nurse` assumes telehealth pre-screening resolves ambiguous `{"No_Diabetes", "Diabetes"}` sets accurately.

---

## Visual Overview

![Healthcare Ascertainment Paradox, Proxy Trap & Annex III Equal-FPR Mitigation](assets/brfss_fairness_and_ascertainment.png)

![Conformal 95% Screening, Access-Barrier Shift & Illustrative Public-Health Cost](assets/brfss_conformal_and_shift.png)

![Clinical/Lifestyle Drivers, Equal-FPR Trade-Offs, Age Strata & Held-Out Case](assets/brfss_explain_and_case.png)

---

## Key Verified Findings (`results/metrics.json`)

- **Medallion SQLite Audit (`8/8` SQL assertions `PASS`, `raw_sha256: 9f71fda9...`):** `253,680` adults (`35,346` positive / `13.93%`) → `227,908` unique 21-feature survey profiles (`25,772` duplicate rows / `10.16%`), **`1,566` conflicting-label profiles** (`5,218` rows / `2.06%`, empirical Bayes error floor `0.65%`), `0` profile overlap across `train` (`152,187`) / `cal` (`50,622`) / `test` (`50,871`).
- **Ascertainment Paradox:** Insured (`n=241,263`) **`14.06%`** vs Uninsured (`n=12,417`) **`11.45%`** (`−2.61 pp`); Cost barrier (`NoDocbcCost=1`) `17.52%` vs no barrier `13.6%`; Income gradient Low `24.04%` → Mid `16.79%` → High `9.33%`.
- **Zero-Overlap Benchmark (`n_test=50,871`):**

| Model | ROC-AUC | PR-AUC | ECE | Brier |
| --- | ---: | ---: | ---: | ---: |
| `bmi_bp_rule` | `0.6554` | `0.257` | `0.0688` | `0.1187` |
| `clean_16_irls_platt` (excl. 5 socio/access vars) | `0.8195` | `0.3998` | `0.0113` | `0.0995` |
| `full_21_irls_platt` (incl. `Sex, Income, Edu, Access`) | `0.821` | `0.4025` | `0.0117` | `0.0992` |
| **`clean_16_gbt_platt`** | **`0.8257`** | **`0.4244`** | **`0.0033`** | **`0.0974`** |
| `clean_16_gbt_pava` (isotonic PAVA) | `0.8256` | `0.4225` | **`0.0025`** | `0.0975` |
| `full_21_gbt_platt` | `0.8269` | `0.4259` | `0.0037` | `0.0973` |

- **5-Fold Profile-Grouped CV:** `clean_16_irls` `0.8201 ± 0.0016 ROC / 0.402 ± 0.0036 PR` · `clean_16_gbt` `0.8254 ± 0.0019 ROC / 0.4253 ± 0.0034 PR`.
- **Socioeconomic Proxy Trap & 3-Axis Annex III Fairness (`thr=0.20`):** Adding the 5 socio/access columns lifts IRLS ROC by just **`+0.0015`** (`0.8195 → 0.821`) while widening `income_band` `ΔFPR` **`26.02 → 30.69 pp`** (`+4.67 pp`), `education_band` `14.44 → 16.68 pp`, and `sex` `0.38 → 3.14 pp` (same pattern on GBT: `income_band 24.75 → 28.75 pp`). Applying **Equal-FPR mitigation** on `clean_16_gbt`:
  - `income_band`: **`24.75 pp FAIL → 0.38 pp PASS`** *(honest trade-off: `ΔTPR` `22.38 → 11.22 pp`, Low-income TPR `79.23% → 57.63%`)*
  - `education_band`: **`14.42 pp FAIL → 0.31 pp PASS`** *(`ΔTPR 9.54 → 12.32 pp`)*
  - `sex`: `0.93 pp PASS → 0.36 pp PASS`
- **Access-Barrier Domain Shift (`n_train=224,488` full-access → `n_test=27,192` uninsured/cost-barrier):** `0.8279 ROC / 0.4425 PR`; local Platt (`n_cal=2,000`) cuts `ECE 0.0084 → 0.0074` (`−11.54%`).
- **Conformal `95%`:** Marginal `y=0 100.0% / y=1 64.64%` (`24.59%` HITL) → **Mondrian `y=0 95.02% / y=1 95.42%`** (`53.49%` telehealth HITL, `0.0%` empty).
- **Illustrative Public-Health Screening Cost *(NOT real healthcare pricing)*:** `screen_none €132,403.53/1k` · `gbt_050 €112,605.61/1k` (`15.47%` recall) · `bmi_bp_rule €74,557.57/1k` · `screen_all €18,000.00/1k` · `irls_bayes_pstar €16,330.99/1k` · `gbt_bayes_pstar €15,671.44/1k` (`98.93%`) · **`gbt_mondrian95_hitl €10,808.08/1k` (`95.42%` recall, `4,323` HbA1c, `27,209` telehealth pre-screens)**.
- **Real Held-Out Case Study (`BRF-053703`, Age `65+`, Male, Mid income, `y=1`):** GBT `0.3001`, IRLS `0.3387` (naive `0.50` misses it as `No_Diabetes`), rescued by **Mondrian `95%`** into **`["No_Diabetes", "Diabetes"]`**.
- **Tamper-Evident Audit Ledger:** `46` SHA-256 chained events, `valid=true`, head hash `7e43907799f6344066e068a0426743a9a4a7d173f76d447e32bf3af68cca8ce4`.

---

## Quickstart

```bash
pip install -e ".[dev]"
brfss-ops verify-saved
brfss-ops score examples/sample_respondent.json
python -m pytest -v
brfss-ops serve --port 8000
docker compose up --build
```

---

## Dataset Citation

> Centers for Disease Control and Prevention (CDC). *Behavioral Risk Factor Surveillance System (BRFSS) — Diabetes Health Indicators Dataset.* UCI Machine Learning Repository #891. [https://doi.org/10.24432/C53919](https://doi.org/10.24432/C53919) (US Federal Public Domain / CDC). Reference: Burrows et al. (2017), *MMWR* 66(43).

MIT License © 2026 **Alejandro Montejo de Luna**.
