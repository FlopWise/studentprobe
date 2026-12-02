(() => {
  'use strict';
  // Fill the numbers from the generated data files (see site/scripts/gen_data.py).
  for (const el of document.querySelectorAll('[data-v]')) {
    const k = el.dataset.v;
    const v = window.FACTS && window.FACTS[k];
    if (v === undefined) { console.error(`no value for ${k}`); continue; }
    el.textContent = typeof v === 'number' ? (k === 'numStudents' ? String(v) : String(Number(v.toFixed(2)))) : String(v);
  }
  const bib = document.querySelector('#bibtex code');
  if (bib && window.CITE) bib.textContent = window.CITE.bibtex;

  const R = window.RESULTS && window.RESULTS.rows;
  if (R) {
    // bar chart: measured speedup (bars) and the probe's prediction (tick)
    const host = document.querySelector('[data-chart="speed"]');
    const W = 640, H = 300, L = 46, B = 56, T = 24, top = 4.0;
    const bw = (W - L - 20) / R.length, y = (v) => T + (H - T - B) * (1 - v / top);
    const ns = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const el = (tag, attrs, txt) => { const e = document.createElementNS(ns, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (txt !== undefined) e.textContent = txt; svg.appendChild(e); return e; };
    for (const t of [0, 1, 2, 3, 4]) {
      el('line', { x1: L, x2: W - 10, y1: y(t), y2: y(t), stroke: 'var(--line)' });
      el('text', { x: L - 8, y: y(t) + 4, 'text-anchor': 'end' }, `${t}×`);
    }
    R.forEach((r, i) => {
      const x = L + i * bw + bw * 0.2, w = bw * 0.6;
      el('rect', { x, y: y(r.speedup), width: w, height: y(0) - y(r.speedup), rx: 4, fill: 'var(--acc)' }).appendChild(
        Object.assign(document.createElementNS(ns, 'title'), { textContent: `${r.student}: ${r.speedup.toFixed(2)}× measured, ${r.predicted.toFixed(2)}× predicted` }));
      el('line', { x1: x - 4, x2: x + w + 4, y1: y(r.predicted), y2: y(r.predicted), stroke: 'var(--ink)', 'stroke-width': 2 });
      el('text', { x: x + w / 2, y: y(r.speedup) - 8, 'text-anchor': 'middle', class: 'lbl' }, `${r.speedup.toFixed(2)}×`);
      el('text', { x: x + w / 2, y: H - B + 20, 'text-anchor': 'middle' }, r.student);
      el('text', { x: x + w / 2, y: H - B + 36, 'text-anchor': 'middle' }, `LPIPS ${r.lpips.toFixed(3)}`);
    });
    host.appendChild(svg);

    const host2 = document.querySelector('[data-table="main"]');
    if (host2) {
      const cols = [['student', 'Student'], ['speedup', 'Speedup', 'num'], ['predicted', 'Predicted', 'num'], ['lpips', 'LPIPS', 'num'], ['n', 'Videos', 'num']];
      const t = document.createElement('table');
      const fmt = (r, k) => (k === 'speedup' || k === 'predicted') ? `${r[k].toFixed(2)}×` : k === 'lpips' ? r[k].toFixed(3) : r[k];
      t.innerHTML = `<thead><tr>${cols.map(([, l, c]) => `<th scope="col"${c ? ' class="num"' : ''}>${l}</th>`).join('')}</tr></thead>` +
        `<tbody>${R.map((r) => `<tr>${cols.map(([k, , c]) => `<td${c ? ' class="num"' : ''}>${fmt(r, k)}</td>`).join('')}</tr>`).join('')}</tbody>`;
      host2.appendChild(t);
    }
  }

  // copy buttons
  document.querySelectorAll('[data-copy]').forEach((b) => b.addEventListener('click', async () => {
    const text = document.getElementById(b.dataset.copy).innerText;
    try { await navigator.clipboard.writeText(text); b.textContent = 'copied'; setTimeout(() => (b.textContent = 'copy'), 1200); } catch (e) { b.textContent = 'select'; }
  }));

  // reveal on scroll; reduced motion keeps everything visible
  const rv = document.querySelectorAll('.reveal');
  if (matchMedia('(prefers-reduced-motion: reduce)').matches || !('IntersectionObserver' in window)) rv.forEach((e) => e.classList.add('is-in'));
  else {
    const io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add('is-in'); io.unobserve(e.target); } }), { threshold: 0 });
    rv.forEach((e) => io.observe(e));
  }
})();
