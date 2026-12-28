"""Generate Spanish public-health governance dossier strictly from verified metrics.json."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def build_dossier(metrics: dict[str, Any], out_path: Path) -> str:
    ds = metrics["dataset"]
    b = metrics["benchmark"]
    f = metrics["fairness"]
    eco = metrics["economics"]
    cs = metrics["explainability"]["case_study"]
    led = metrics["ledger"]
    asc = ds["ascertainment"]
    sh = b["access_barrier_shift"]

    lines = [
        "# Dossier Educativo — Public Health BRFSS Conformal & Fairness Platform v1.0.0",
        "",
        f"**Autor:** {metrics['author']}  ",
        f"**Fuente real:** {ds['source']} (`{ds['total_raw_rows']:,}` adultos, `0` filas sintéticas, Dominio Público Federal CDC)  ",
        f"**SHA-256 original:** `{ds['raw_sha256']}`  ",
        f"**Ledger SHA-256:** `{led['rows']}` eventos · `valid={led['valid']}` · `{led['head_hash']}`",
        "",
        "> **AVISO EDUCATIVO ESTRICTO:** Esta plataforma es únicamente un estudio educativo de epidemiología computacional, equidad algorítmica (Anexo III del Reglamento UE de IA) y predicción conformal. **NO es diagnóstico médico, triaje clínico ni consejo sanitario.** Las tarifas simuladas son ilustrativas.",
        "",
        "## 1. Paradoja de Infradiagnóstico y Auditoría de Perfiles",
        "",
        f"- Prevalencia reportada en asegurados (`n={asc['insured_n']:,}`): **`{asc['insured_prevalence_pct']}%`** vs no asegurados (`n={asc['uninsured_n']:,}`): **`{asc['uninsured_prevalence_pct']}%`** (sesgo de acceso/diagnóstico).",
        f"- Barrera de coste (`NoDocbcCost=1`): **`{asc['cost_barrier_yes_pct']}%`** vs sin barrera: **`{asc['cost_barrier_no_pct']}%`**.",
        f"- Renta: Low (1-3) **`{asc['low_income_pct']}%`** · Mid (4-6) **`{asc['mid_income_pct']}%`** · High (7-8) **`{asc['high_income_pct']}%`**.",
        f"- Perfiles únicos de 21 variables: **`{ds['unique_21feat_profiles']:,}`** · Filas duplicadas: **`{ds['duplicate_profile_rows']:,}` (`{ds['duplicate_profile_rate_pct']}%`)** · Perfiles con etiqueta contradictoria: **`{ds['conflicting_profiles']:,}`** (`{ds['conflicting_rows']:,}` filas, suelo Bayes **`{ds['empirical_bayes_error_floor_pct']}%`**).",
        "",
        "## 2. Benchmark (Split Agrupado por Perfil — `0.0%` Overlap)",
        "",
        "| Modelo | ROC-AUC | PR-AUC | ECE | Brier |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, vals in b["models"].items():
        lines.append(f"| `{name}` | {vals['roc_auc']} | {vals['pr_auc']} | {vals['ece']} | {vals['brier']} |")

    lines += [
        "",
        f"**5-Fold CV (agrupado por perfil):** `clean_16_irls` ROC `{b['cv_5fold_grouped']['clean_16_irls']['roc_mean']} ± {b['cv_5fold_grouped']['clean_16_irls']['roc_std']}` · "
        f"`clean_16_gbt` ROC `{b['cv_5fold_grouped']['clean_16_gbt']['roc_mean']} ± {b['cv_5fold_grouped']['clean_16_gbt']['roc_std']}`.",
        "",
        f"**Shift barrera de acceso (Asegurados → Sin seguro / barrera de coste, `n_te={sh['test_barrier_n']:,}`):** ROC `{sh['roc_auc']}` · ECE bruto `{sh['raw_ece']}` → **Platt local `{sh['local_platt_ece']}` (`−{sh['ece_reduction_pct']}%`)**.",
        "",
        "## 3. Equidad Anexo III (3 Ejes) y Trampa Socioeconómica",
        "",
        "| Eje | Clean-16 IRLS ΔFPR | Full-21 IRLS ΔFPR | Clean-16 GBT ΔFPR | Equal-FPR Mitigado ΔFPR | Veredicto |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for ax_name, ax in f["axes"].items():
        lines.append(
            f"| `{ax_name}` | {ax['clean_16_irls_global']['delta_fpr_pp']} pp | {ax['full_21_irls_global']['delta_fpr_pp']} pp | "
            f"{ax['clean_16_gbt_global']['delta_fpr_pp']} pp | **{ax['clean_16_gbt_equal_fpr']['delta_fpr_pp']} pp** | `{ax['clean_16_gbt_equal_fpr']['verdict']}` |"
        )

    lines += [
        "",
        "## 4. Conformal 95% y Economía Ilustrativa de Cribado Preventivo",
        "",
        f"- Marginal `95%`: `y=0 {b['conformal_95_marginal']['coverage_y0_pct']}%` · `y=1 {b['conformal_95_marginal']['coverage_y1_pct']}%` · HITL `{b['conformal_95_marginal']['hitl_nurse_pct']}%`",
        f"- **Mondrian `95%`:** `y=0 {b['conformal_95_mondrian']['coverage_y0_pct']}%` · **`y=1 {b['conformal_95_mondrian']['coverage_y1_pct']}%`** · HITL `{b['conformal_95_mondrian']['hitl_nurse_pct']}%` · vacíos `{b['conformal_95_mondrian']['empty_set_pct']}%`",
        "",
        f"> {eco['disclaimer']}",
        "",
        "| Política | HbA1c | Telemedicina | FN | Recall | Coste / 1k (€) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p in eco["policies"].values():
        lines.append(f"| `{p['policy']}` | {p['hba1c_tests']} | {p['nurse_prescreens']} | {p['missed_fn']} | {p['recall_pct']}% | €{p['cost_per_1k_eur']:,.2f} |")

    lines += [
        "",
        f"## 5. Caso de Estudio Real (`{cs['respondent_id']}`)",
        "",
        f"- Perfil: `{cs['age_band']}`, `{cs['sex_label']}`, renta `{cs['income_band']}`, educación `{cs['edu_band']}` (`y=1` real)",
        f"- `P(y=1)` GBT: **`{cs['gbt_prob']}`** (umbral `0.50`: `{cs['naive_050_decision']}`) → **Mondrian `95%`: `{cs['mondrian_95_set']}`**",
        "",
    ]

    text = "\n".join(lines)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return text
