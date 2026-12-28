"""Build self-contained offline 7-tab interactive Spanish Studio (docs/index.html)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_studio_html(metrics: dict[str, Any], serving_model: dict[str, Any], out_path: Path) -> None:
    payload = {"metrics": metrics, "serving": serving_model}
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    html = f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Public Health BRFSS Conformal &amp; Fairness Studio — UCI #891</title>
<style>
  :root {{ --bg:#f1f5f9; --card:#fff; --navy:#0f172a; --slate:#475569; --blue:#2563eb; --teal:#0d9488; --amber:#d97706; --red:#dc2626; --border:#e2e8f0; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--navy); line-height:1.5; }}
  header {{ background:linear-gradient(135deg,#0f172a 0%,#0f766e 100%); color:#fff; padding:1.35rem 1.5rem 1.1rem; }}
  header h1 {{ margin:0 0 .35rem; font-size:1.4rem; }}
  header p {{ margin:0; font-size:.9rem; color:#d1fae5; }}
  .badge {{ display:inline-block; background:rgba(255,255,255,.16); padding:.18rem .55rem; border-radius:999px; font-size:.73rem; margin-right:.35rem; margin-top:.5rem; }}
  nav.tabs {{ display:flex; flex-wrap:wrap; gap:.35rem; background:#fff; border-bottom:1px solid var(--border); padding:.6rem 1rem; position:sticky; top:0; z-index:10; }}
  nav.tabs button {{ border:1px solid var(--border); background:#f8fafc; color:var(--navy); padding:.45rem .78rem; border-radius:.5rem; cursor:pointer; font-size:.83rem; font-weight:600; }}
  nav.tabs button.active {{ background:var(--navy); color:#fff; border-color:var(--navy); }}
  main {{ max-width:1180px; margin:1.1rem auto 2.5rem; padding:0 1rem; }}
  section.tab {{ display:none; }}
  section.tab.active {{ display:block; }}
  .grid {{ display:grid; gap:.9rem; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); margin-bottom:1rem; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:.75rem; padding:1rem 1.1rem; margin-bottom:1rem; }}
  .kpi-val {{ font-size:1.5rem; font-weight:800; color:var(--teal); }}
  .kpi-lbl {{ font-size:.76rem; color:var(--slate); text-transform:uppercase; letter-spacing:.04em; }}
  .warn {{ background:#fef3c7; border-left:4px solid var(--amber); padding:.7rem .9rem; border-radius:.4rem; font-size:.85rem; margin:.7rem 0; }}
  table {{ width:100%; border-collapse:collapse; font-size:.85rem; }}
  th, td {{ text-align:left; padding:.46rem .52rem; border-bottom:1px solid var(--border); }}
  th {{ background:#f8fafc; font-weight:700; }}
  .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .pill-ok {{ background:#dcfce7; color:#166534; padding:.12rem .45rem; border-radius:999px; font-size:.74rem; font-weight:700; }}
  .pill-bad {{ background:#fee2e2; color:#991b1b; padding:.12rem .45rem; border-radius:999px; font-size:.74rem; font-weight:700; }}
  .bar-bg {{ background:#e2e8f0; border-radius:4px; height:10px; overflow:hidden; }}
  .bar-fill {{ background:var(--teal); height:10px; border-radius:4px; }}
  .sim-row {{ display:grid; grid-template-columns:1fr 120px; gap:.6rem; align-items:center; margin-bottom:.5rem; }}
  .btn {{ background:var(--teal); color:#fff; border:none; padding:.48rem .9rem; border-radius:.45rem; cursor:pointer; font-weight:600; font-size:.84rem; margin-right:.4rem; }}
  .btn.sec {{ background:var(--navy); }}
  footer {{ text-align:center; font-size:.78rem; color:var(--slate); padding:1rem; }}
</style>
</head>
<body>
<header>
  <h1>Public Health BRFSS Conformal &amp; Fairness Studio (v1.0.0)</h1>
  <p>UCI #891 CDC Diabetes Health Indicators (253,680 adultos reales, 0 sintéticos) · Paradoja de acceso, Anexo III UE y Conformal 95% · Alejandro Montejo de Luna</p>
  <div>
    <span class="badge">Solo educativo · NO consejo médico</span>
    <span class="badge">253,680 adultos BRFSS</span>
    <span class="badge">Offline · 0 CDN</span>
    <span class="badge" id="hdr-ledger">Ledger SHA-256</span>
  </div>
</header>
<nav class="tabs" id="tab-nav">
  <button class="active" data-tab="t1">1. Resumen &amp; SQL</button>
  <button data-tab="t2">2. Benchmark &amp; Shift</button>
  <button data-tab="t3">3. Equidad Anexo III</button>
  <button data-tab="t4">4. Conformal &amp; Coste</button>
  <button data-tab="t5">5. Simulador Riesgo</button>
  <button data-tab="t6">6. Drivers &amp; Caso</button>
  <button data-tab="t7">7. Guía 16 h &amp; Ética</button>
</nav>
<main>
  <section id="t1" class="tab active">
    <div class="warn"><strong>AVISO ESTRICTO:</strong> Estudio educativo de epidemiología y equidad algorítmica (NO diagnóstico médico, triaje clínico ni asesoramiento sanitario). Las encuestas BRFSS sufren sesgo de infradiagnóstico por acceso sanitario y los costes son ilustrativos.</div>
    <div class="grid" id="kpis"></div>
    <div class="card"><h3>Aserciones SQL Medallion (Bronze → Silver → Gold)</h3><table id="tbl-sql"></table></div>
  </section>
  <section id="t2" class="tab">
    <div class="card"><h3>Modelos en split agrupado por perfil (0.0% overlap)</h3><table id="tbl-models"></table><p id="cv-note" style="font-size:.85rem;color:var(--slate);margin-top:.7rem;"></p></div>
    <div class="card"><h3>Shift por barrera de acceso (Asegurados → Sin seguro / Barrera de coste)</h3><p id="shift-note" style="font-size:.88rem;"></p></div>
  </section>
  <section id="t3" class="tab">
    <div class="card"><h3>Auditoría 3 ejes EU AI Act Anexo III: Clean-16 vs Full-21 y Equal-FPR</h3><table id="tbl-fair"></table></div>
    <div class="card"><h3>Desglose descriptivo por edad (Clean-16 GBT @ 0.20)</h3><table id="tbl-age"></table></div>
  </section>
  <section id="t4" class="tab">
    <div class="card"><h3>Conformal 95% (Marginal vs Mondrian)</h3><table id="tbl-conf"></table></div>
    <div class="card">
      <h3>Simulador de coste ilustrativo de salud pública (NO precios reales)</h3>
      <div class="sim-row"><label>Coste complicación no detectada (€): <strong id="lbl-fn">950</strong></label><input type="range" id="sl-fn" min="300" max="2500" step="50" value="950"></div>
      <div class="sim-row"><label>Coste prueba HbA1c (€): <strong id="lbl-fp">18</strong></label><input type="range" id="sl-fp" min="5" max="80" step="1" value="18"></div>
      <div class="sim-row"><label>Coste telemedicina / enfermería (€): <strong id="lbl-nr">6</strong></label><input type="range" id="sl-nr" min="2" max="30" step="1" value="6"></div>
      <table id="tbl-eco" style="margin-top:.6rem;"></table>
    </div>
  </section>
  <section id="t5" class="tab">
    <div class="card">
      <h3>Simulador educativo Clean-16 IRLS+Platt + Mondrian 95%</h3>
      <p style="font-size:.84rem;color:var(--slate);">Usa los pesos reales de <code>serving_model.json</code> en local (sin enviar datos). Solo fines docentes.</p>
      <div id="sim-sliders"></div>
      <div class="grid" id="sim-out" style="margin-top:.8rem;"></div>
    </div>
  </section>
  <section id="t6" class="tab">
    <div class="card"><h3>Top-12 variables clínicas / estilo de vida (permutación ΔROC)</h3><div id="perm-bars"></div></div>
    <div class="card"><h3>Caso de estudio real retenido (rescate Mondrian 95%)</h3><div id="case-box"></div><div style="margin-top:.8rem;"><button class="btn" id="btn-md">Descargar Informe MD</button><button class="btn sec" id="btn-json">Descargar metrics.json</button></div></div>
  </section>
  <section id="t7" class="tab">
    <div class="card"><h3>Hoja de ruta docente (16 h)</h3>
      <table><thead><tr><th>Sesión</th><th class="num">Horas</th><th>Contenido</th></tr></thead><tbody>
        <tr><td>S1 · Auditoría &amp; Infradiagnóstico</td><td class="num">4 h</td><td>253,680 filas BRFSS, duplicados de perfil, contradicciones y paradoja de aseguramiento.</td></tr>
        <tr><td>S2 · Proxies &amp; Shift de Acceso</td><td class="num">4 h</td><td>Clean-16 vs Full-21, CV 5-fold agrupado y recalibración Platt en barrera de coste.</td></tr>
        <tr><td>S3 · Equidad Anexo III</td><td class="num">4 h</td><td>Auditoría ΔFPR en renta, educación y sexo + mitigación Equal-FPR y trade-off TPR.</td></tr>
        <tr><td>S4 · Conformal &amp; Gobernanza</td><td class="num">4 h</td><td>Mondrian 95% + telemedicina, coste ilustrativo, ledger SHA-256 y defensa oral.</td></tr>
      </tbody></table>
    </div>
    <div class="card"><h3>Cita y trazabilidad</h3><p id="cite-txt" style="font-size:.85rem;"></p><p id="led-txt" style="font-size:.81rem;font-family:monospace;color:var(--slate);"></p></div>
  </section>
</main>
<footer>Public Health BRFSS Conformal &amp; Fairness Platform v1.0.0 · Alejandro Montejo de Luna · MIT · Solo educativo</footer>
<script>
const DATA = {data_json};
const M = DATA.metrics, S = DATA.serving, DS = M.dataset, B = M.benchmark;
document.querySelectorAll('#tab-nav button').forEach(btn => btn.addEventListener('click', () => {{
  document.querySelectorAll('#tab-nav button').forEach(b => b.classList.remove('active'));
  document.querySelectorAll('section.tab').forEach(s => s.classList.remove('active'));
  btn.classList.add('active'); document.getElementById(btn.dataset.tab).classList.add('active');
}}));
document.getElementById('hdr-ledger').textContent = `Ledger SHA-256: ${{M.ledger.rows}} (${{M.ledger.valid ? 'OK' : 'FAIL'}})`;
document.getElementById('kpis').innerHTML = [
  [DS.total_raw_rows.toLocaleString('es-ES'), 'Adultos reales BRFSS'],
  [`${{DS.duplicate_profile_rate_pct}}%`, `Perfiles duplicados (${{DS.conflicting_profiles}} conflictos)`],
  [`${{B.models.clean_16_gbt_platt.roc_auc}}`, 'ROC Clean-16 GBT+Platt'],
  [`${{B.conformal_95_mondrian.coverage_y1_pct}}%`, 'Cobertura y=1 Mondrian 95%'],
].map(([v,l]) => `<div class="card" style="margin:0;"><div class="kpi-val">${{v}}</div><div class="kpi-lbl">${{l}}</div></div>`).join('');
document.getElementById('tbl-sql').innerHTML = '<thead><tr><th>Aserción SQL</th><th class="num">Valor</th><th>Estado</th></tr></thead><tbody>' +
  M.sql_assertions.map(a => `<tr><td><code>${{a.name}}</code></td><td class="num">${{a.value}}</td><td><span class="${{a.passed?'pill-ok':'pill-bad'}}">${{a.passed?'PASS':'FAIL'}}</span></td></tr>`).join('') + '</tbody>';
document.getElementById('tbl-models').innerHTML = '<thead><tr><th>Modelo</th><th class="num">ROC-AUC</th><th class="num">PR-AUC</th><th class="num">ECE</th><th class="num">Brier</th></tr></thead><tbody>' +
  Object.entries(B.models).map(([k,v]) => `<tr><td><code>${{k}}</code></td><td class="num">${{v.roc_auc}}</td><td class="num">${{v.pr_auc}}</td><td class="num">${{v.ece}}</td><td class="num">${{v.brier}}</td></tr>`).join('') + '</tbody>';
const cv = B.cv_5fold_grouped;
document.getElementById('cv-note').textContent = `5-Fold CV agrupado por perfil: Clean-16 IRLS ROC ${{cv.clean_16_irls.roc_mean}} ± ${{cv.clean_16_irls.roc_std}} · Clean-16 GBT ROC ${{cv.clean_16_gbt.roc_mean}} ± ${{cv.clean_16_gbt.roc_std}}.`;
const sh = B.access_barrier_shift;
document.getElementById('shift-note').textContent = `Entrenado en n=${{sh.train_full_access_n.toLocaleString('es-ES')}} sin barrera (${{sh.train_prevalence_pct}}%) → test barrera n=${{sh.test_barrier_n.toLocaleString('es-ES')}} (${{sh.test_barrier_prevalence_pct}}%): ROC ${{sh.roc_auc}}, ECE bruto ${{sh.raw_ece}} → Platt local ${{sh.local_platt_ece}} (−${{sh.ece_reduction_pct}}%).`;
document.getElementById('tbl-fair').innerHTML = '<thead><tr><th>Eje</th><th class="num">Clean-16 IRLS ΔFPR</th><th class="num">Full-21 IRLS ΔFPR</th><th class="num">Clean-16 GBT ΔFPR</th><th class="num">Equal-FPR ΔFPR</th><th>Veredicto</th></tr></thead><tbody>' +
  Object.entries(M.fairness.axes).map(([k,ax]) => `<tr><td><code>${{k}}</code></td><td class="num">${{ax.clean_16_irls_global.delta_fpr_pp}} pp</td><td class="num">${{ax.full_21_irls_global.delta_fpr_pp}} pp</td><td class="num">${{ax.clean_16_gbt_global.delta_fpr_pp}} pp</td><td class="num"><strong>${{ax.clean_16_gbt_equal_fpr.delta_fpr_pp}} pp</strong></td><td><span class="${{ax.clean_16_gbt_equal_fpr.verdict==='PASS'?'pill-ok':'pill-bad'}}">${{ax.clean_16_gbt_equal_fpr.verdict}}</span></td></tr>`).join('') + '</tbody>';
document.getElementById('tbl-age').innerHTML = '<thead><tr><th>Edad</th><th class="num">n</th><th class="num">Prevalencia</th><th class="num">FPR</th><th class="num">TPR</th></tr></thead><tbody>' +
  M.fairness.age_band_descriptive.groups.map(r => `<tr><td>${{r.group}}</td><td class="num">${{r.n.toLocaleString('es-ES')}}</td><td class="num">${{r.prevalence_pct}}%</td><td class="num">${{r.fpr_pct}}%</td><td class="num">${{r.tpr_pct}}%</td></tr>`).join('') + '</tbody>';
const mm = B.conformal_95_marginal, mo = B.conformal_95_mondrian;
document.getElementById('tbl-conf').innerHTML = '<thead><tr><th>Método</th><th class="num">Cob. y=0</th><th class="num">Cob. y=1</th><th class="num">HITL</th><th class="num">Vacíos</th></tr></thead><tbody>' +
  `<tr><td>Marginal 95%</td><td class="num">${{mm.coverage_y0_pct}}%</td><td class="num">${{mm.coverage_y1_pct}}%</td><td class="num">${{mm.hitl_nurse_pct}}%</td><td class="num">${{mm.empty_set_pct}}%</td></tr>` +
  `<tr><td><strong>Mondrian 95%</strong></td><td class="num">${{mo.coverage_y0_pct}}%</td><td class="num"><strong>${{mo.coverage_y1_pct}}%</strong></td><td class="num">${{mo.hitl_nurse_pct}}%</td><td class="num">${{mo.empty_set_pct}}%</td></tr></tbody>`;
const pols = M.economics.policies, nTe = M.economics.assumptions.test_adults;
function renderEco() {{
  const cFn=+document.getElementById('sl-fn').value, cFp=+document.getElementById('sl-fp').value, cNr=+document.getElementById('sl-nr').value;
  document.getElementById('lbl-fn').textContent=cFn; document.getElementById('lbl-fp').textContent=cFp; document.getElementById('lbl-nr').textContent=cNr;
  document.getElementById('tbl-eco').innerHTML='<thead><tr><th>Política</th><th class="num">HbA1c</th><th class="num">Telemed.</th><th class="num">FN</th><th class="num">Recall</th><th class="num">€/1k</th></tr></thead><tbody>'+
    Object.values(pols).map(p=>{{const c=(p.missed_fn*cFn+p.hba1c_tests*cFp+p.nurse_prescreens*cNr)*1000/nTe;return `<tr><td><code>${{p.policy}}</code></td><td class="num">${{p.hba1c_tests}}</td><td class="num">${{p.nurse_prescreens}}</td><td class="num">${{p.missed_fn}}</td><td class="num">${{p.recall_pct}}%</td><td class="num"><strong>€${{c.toLocaleString('es-ES',{{maximumFractionDigits:0}})}}</strong></td></tr>`;}}).join('')+'</tbody>';
}}
['sl-fn','sl-fp','sl-nr'].forEach(id=>document.getElementById(id).addEventListener('input',renderEco)); renderEco();
const fIdx = Object.fromEntries(S.clean_features.map((n,i)=>[n,i]));
const simDefs = [['BMI',18,50,1,28],['Age',1,13,1,8],['GenHlth',1,5,1,3],['HighBP',0,1,1,0],['HighChol',0,1,1,0],['DiffWalk',0,1,1,0]];
const sDiv = document.getElementById('sim-sliders');
simDefs.forEach(([n,lo,hi,st,dv])=>{{sDiv.innerHTML+=`<div class="sim-row"><label>${{n}}: <strong id="sv-${{n}}">${{dv}}</strong></label><input type="range" class="ssl" data-name="${{n}}" min="${{lo}}" max="${{hi}}" step="${{st}}" value="${{dv}}"></div>`;}});
function runSim() {{
  const x = S.clean_irls.mean.slice();
  document.querySelectorAll('.ssl').forEach(el=>{{x[fIdx[el.dataset.name]]=+el.value; document.getElementById('sv-'+el.dataset.name).textContent=el.value;}});
  let z = S.clean_irls.weights[0];
  for (let i=0;i<x.length;i++) z += ((x[i]-S.clean_irls.mean[i])/S.clean_irls.std[i])*S.clean_irls.weights[i+1];
  const pr = 1/(1+Math.exp(-Math.max(-35,Math.min(35,z))));
  const lg = Math.log(Math.min(1-1e-6,Math.max(1e-6,pr))/(1-Math.min(1-1e-6,Math.max(1e-6,pr))));
  const pc = 1/(1+Math.exp(-(S.clean_irls.platt_a*lg+S.clean_irls.platt_b)));
  const in0 = pc<=S.mondrian_95.q0, in1 = (1-pc)<=S.mondrian_95.q1;
  const act = (in0&&in1)?'PRE-CRIBADO TELEMEDICINA':(!in0&&in1?'PRIORIZAR HbA1c':'BAJO RIESGO (<77%→NO)');
  document.getElementById('sim-out').innerHTML = [
    [`${{(pc*100).toFixed(1)}}%`,'Probabilidad educativa IRLS+Platt'],
    [`[${{in0?'0':''}}${{in0&&in1?', ':''}}${{in1?'1':''}}]`,'Conjunto Mondrian 95%'],
    [act,'Acción simulada'],
  ].map(([v,l])=>`<div class="card" style="margin:0;background:#f8fafc;"><div class="kpi-val" style="font-size:1.1rem;">${{v}}</div><div class="kpi-lbl">${{l}}</div></div>`).join('');
}}
document.querySelectorAll('.ssl').forEach(el=>el.addEventListener('input',runSim)); runSim();
const mx = Math.max(...M.explainability.permutation_ranking.map(d=>d.roc_drop),0.001);
document.getElementById('perm-bars').innerHTML = M.explainability.permutation_ranking.map(d=>`<div style="margin-bottom:.4rem;"><div style="display:flex;justify-content:space-between;font-size:.82rem;"><span><code>${{d.feature}}</code></span><strong>ΔROC ${{d.roc_drop.toFixed(4)}}</strong></div><div class="bar-bg"><div class="bar-fill" style="width:${{Math.max(2,d.roc_drop/mx*100)}}%;"></div></div></div>`).join('');
const cs = M.explainability.case_study;
document.getElementById('case-box').innerHTML = `<p><strong>${{cs.respondent_id}}</strong> · Edad <code>${{cs.age_band}}</code> · ${{cs.sex_label}} · Renta ${{cs.income_band}} · Educación ${{cs.edu_band}} · <strong>y=${{cs.true_diabetes_binary}}</strong></p><p>P(y=1) GBT: <strong>${{cs.gbt_prob}}</strong> (0.50: <code>${{cs.naive_050_decision}}</code>) → <strong>Mondrian 95%: <code>${{JSON.stringify(cs.mondrian_95_set)}}</code></strong></p>`;
const dl=(n,c,t)=>{{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([c],{{type:t}}));a.download=n;a.click();}};
document.getElementById('btn-json').addEventListener('click',()=>dl('brfss_metrics.json',JSON.stringify(M,null,2),'application/json'));
document.getElementById('btn-md').addEventListener('click',()=>dl('brfss_audit.md',`# BRFSS Public Health Audit v1.0.0\\n- Autor: ${{M.author}}\\n- Adultos: ${{DS.total_raw_rows}} (0 sintéticos)\\n- Clean-16 GBT ROC: ${{B.models.clean_16_gbt_platt.roc_auc}}\\n- Mondrian 95% y=1: ${{mo.coverage_y1_pct}}%\\n- Caso: ${{cs.respondent_id}} -> ${{JSON.stringify(cs.mondrian_95_set)}}\\n`,'text/markdown'));
document.getElementById('cite-txt').textContent = DS.citation;
document.getElementById('led-txt').textContent = `raw_sha256=${{DS.raw_sha256}} | rows=${{M.ledger.rows}} | valid=${{M.ledger.valid}} | head=${{M.ledger.head_hash}}`;
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
