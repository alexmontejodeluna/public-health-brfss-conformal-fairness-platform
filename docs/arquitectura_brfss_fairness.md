# Arquitectura — Public Health BRFSS Conformal & Fairness Platform v1.0.0

**Autor:** Alejandro Montejo de Luna

```text
UCI #891 CDC BRFSS CSV (253,680 × 23, SHA-256 verificado)
  ▼
data/loader.py → Medallion SQLite (results/warehouse.sqlite)
  ├── bronze_brfss_raw (253,680 filas)
  ├── silver_profile_audit (25,772 duplicados, 1,566 perfiles contradictorios)
  └── gold_brfss_grouped (split 60/20/20 por profile_id, 0% overlap)
  ▼
evaluation/ (100% NumPy puro)
  ├── Clean-16 vs Full-21 (IRLS+Platt, HistGBT+Platt, HistGBT+PAVA)
  ├── 5-Fold GroupKFold CV + Access-Barrier Shift (Platt local)
  ├── Equidad Anexo III (3 ejes: Renta, Educación, Sexo) + Equal-FPR
  ├── Conformal 95% Marginal vs Mondrian + Economía Ilustrativa
  ▼
Artefactos auditables
  ├── results/metrics.json · serving_model.json · brfss_benchmark.csv
  ├── results/audit_ledger.sqlite (SHA-256 append-only)
  ├── results/brfss_public_health_dossier.md
  ├── assets/*.png (3 gráficos × 4 paneles, 180 dpi)
  ├── docs/index.html (Studio offline de 7 pestañas, 0 CDN)
  └── FastAPI (15 endpoints) + CLI (brfss-ops) + Docker + CI (3.11/3.12)
```
