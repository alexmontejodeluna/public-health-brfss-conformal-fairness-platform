# Guía Docente (16 h) — Epidemiología Computacional, Equidad Anexo III y Conformal

**Autor:** Alejandro Montejo de Luna  
**Nivel:** FP Superior en IA y Big Data, Máster en Ciencia de Datos / Salud Pública y formación ejecutiva en IA responsable (Reglamento UE de IA 2024/1689).  
**Aviso estricto:** Estudio educativo con datos públicos CDC BRFSS (UCI #891, `253,680` adultos reales, `0` sintéticos). **NO es diagnóstico médico ni asesoramiento clínico.**

## Sesiones (4 × 4 h)
1. **S1 (4 h) — Paradoja de Infradiagnóstico y Duplicados de Encuesta:** Analizar por qué los no asegurados reportan *menos* diabetes diagnosticada, auditar las `25,772` filas duplicadas y los `1,566` perfiles contradictorios (suelo Bayes).
2. **S2 (4 h) — Trampa de Proxies Socioeconómicos y Shift de Acceso:** Comparar `Clean-16` vs `Full-21` (minúscula mejora ROC frente a salto en `ΔFPR`), CV 5-fold agrupado y recalibración Platt local al pasar de asegurados a barrera de coste.
3. **S3 (4 h) — Auditoría de Equidad Anexo III (3 Ejes):** Evaluar `income_band`, `education_band` y `sex` con umbral global `0.20` vs mitigación `Equal-FPR`, debatiendo el trade-off entre `ΔFPR` y `TPR`.
4. **S4 (4 h) — Conformal 95% + Telemedicina y Defensa Oral:** Contrastar cobertura `y=1` Marginal vs Mondrian, simular costes ilustrativos de prevención (`HbA1c` / telemedicina) y defender el dossier trazado con ledger SHA-256.
