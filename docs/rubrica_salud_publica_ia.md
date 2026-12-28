# Rúbrica de Evaluación — Equidad, Conformal y Salud Pública (4 Niveles)

**Autor:** Alejandro Montejo de Luna

| Criterio (Peso) | Insuficiente (1) | En progreso (2) | Competente (3) | Excelente (4) |
| --- | --- | --- | --- | --- |
| **Auditoría BRFSS & Sesgo (25%)** | Interpreta menor prevalencia sin seguro como menor enfermedad. | Detecta duplicados, pero omite perfiles contradictorios. | Valida las `8` aserciones SQL y partición sin overlap. | Explica sesgo de infradiagnóstico y suelo Bayes empírico. |
| **Proxies & Shift (25%)** | Entrena con las 21 columnas sin auditoría. | Compara `Clean-16` vs `Full-21` solo por ROC. | Audita shift de barrera de acceso y CV 5-fold. | Demuestra ganancia marginal ROC vs salto `ΔFPR` y recalibración Platt. |
| **Equidad & Conformal (25%)** | Solo reporta umbral `0.50` o conformal marginal. | Calcula `ΔFPR` en un único eje. | Aplica 3 ejes + Equal-FPR y Mondrian `95%`. | Documenta el trade-off `ΔFPR` vs `TPR` y rescate de `y=1`. |
| **Ética, API & Defensa (25%)** | Omite el aviso no médico o trata costes como reales. | Incluye disclaimer parcial. | Verifica ledger SHA-256, FastAPI y `20/20` tests. | Defiende limitaciones, supuestos de telemedicina y `head_hash`. |
