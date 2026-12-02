(() => {
  // Colors follow the method, never its rank. Order validated with the dataviz palette checker.
  const METHODS = {
    student: { label: 'Student', html: 'Student', color: '#b4b4bb' },
    opd: { label: 'OPD', html: 'OPD', color: '#ee7fac' },
    opdTopk: { label: 'OPD top-k', html: 'OPD<sub>top-<i>k</i></sub>', color: '#f2a600' },
    opdFull: { label: 'OPD full-V', html: 'OPD<sub>full-V</sub>', color: '#6a4ce2' },
    vopdTopk: { label: 'vOPD top-k', html: 'vOPD<sub>top-<i>k</i></sub>', color: '#00b894', ours: true },
    vopdFull: { label: 'vOPD full-V', html: 'vOPD<sub>full-V</sub>', color: '#257de0', ours: true },
  };
  const ALL = ['student', 'opd', 'opdTopk', 'opdFull', 'vopdTopk', 'vopdFull'];
  const MATH_GROUPS = ['MATH500', 'Minerva', 'AMC23', 'AIME24/25', 'Avg.'];

  const MATH = [
    { tab: 'Qwen3-1.7B', pair: 'Qwen3-1.7B → Qwen3-1.7B-Base', data: {
      student: [42.3, 13.8, 23.2, 3.0, 20.6], opd: [58.7, 22.2, 33.4, 4.8, 29.8], opdTopk: [58.0, 23.4, 35.5, 4.0, 30.2],
      opdFull: [64.6, 25.0, 36.5, 5.8, 33.0], vopdTopk: [64.9, 25.2, 36.1, 5.6, 33.0], vopdFull: [64.0, 26.2, 36.1, 6.2, 33.1] } },
    { tab: 'Qwen3-4B', pair: 'Qwen3-4B → Qwen3-4B-Base', data: {
      student: [51.1, 15.9, 38.7, 7.8, 28.4], opd: [75.2, 35.3, 50.5, 10.4, 42.9], opdTopk: [75.0, 35.3, 50.7, 10.1, 42.8],
      opdFull: [78.6, 36.3, 51.0, 14.3, 45.1], vopdTopk: [79.3, 37.6, 51.2, 13.2, 45.3], vopdFull: [78.9, 37.2, 52.0, 13.5, 45.4] } },
    { tab: 'Olmo-3-7B', pair: 'Olmo-3-7B-Think → Olmo-3-7B-Base', data: {
      student: [43.1, 11.6, 20.6, 5.4, 20.2], opd: [61.2, 18.4, 32.5, 7.4, 29.9], opdTopk: [58.8, 21.5, 32.3, 5.5, 29.5],
      opdFull: [62.8, 21.7, 34.0, 8.6, 31.8], vopdTopk: [64.0, 23.9, 35.9, 8.4, 33.1], vopdFull: [64.4, 22.5, 36.8, 7.9, 32.9] } },
    { tab: 'Qwen3-14B', pair: 'Qwen3-14B → Qwen3-14B-Base', data: {
      student: [78.5, 35.2, 60.4, 13.1, 46.8], opd: [81.3, 34.8, 58.8, 19.0, 48.4], opdTopk: [83.4, 39.4, 59.4, 19.5, 50.4],
      opdFull: [83.3, 39.0, 58.8, 18.7, 50.0], vopdTopk: [85.0, 38.7, 59.2, 20.5, 50.8], vopdFull: [85.2, 35.9, 62.1, 20.4, 50.9] } },
    { tab: 'Gemma-4', pair: 'Gemma-4-12B-it → Gemma-4-E2B-it', data: {
      student: [76.3, 36.4, 67.1, 28.2, 52.0], opd: [76.9, 36.5, 69.2, 28.8, 52.9], opdTopk: [78.9, 37.4, 70.0, 28.8, 53.8],
      opdFull: [80.3, 37.8, 71.3, 33.7, 55.7], vopdTopk: [76.7, 35.3, 72.8, 32.9, 54.4], vopdFull: [78.3, 37.4, 73.5, 31.7, 55.2] } },
    { tab: '1.7B → 0.6B', pair: 'Qwen3-1.7B → Qwen3-0.6B-Base', data: {
      student: [30.9, 5.6, 12.3, 0.4, 12.3], opd: [41.4, 8.1, 19.3, 1.1, 17.5], opdTopk: [43.7, 12.7, 21.8, 1.5, 19.9],
      opdFull: [47.3, 12.8, 20.7, 1.4, 20.6], vopdTopk: [44.4, 13.7, 20.9, 0.9, 20.0], vopdFull: [46.5, 14.3, 22.3, 1.4, 21.1] } },
    { tab: '14B → 0.6B', pair: 'Qwen3-14B → Qwen3-0.6B-Base (severe capability gap)', data: {
      student: [30.9, 5.6, 12.3, 0.4, 12.3], opd: [28.3, 8.8, 9.3, 0.1, 11.6], vopdFull: [35.7, 9.8, 9.7, 0.2, 13.8] } },
  ];

  const SCIENCE = { groups: ['SciKnowEval', 'GPQA-Diamond', 'IFEval'], data: {
    student: [26.1, 20.4, 19.8], opd: [29.3, 24.7, 30.6], opdTopk: [29.7, 24.1, 34.0],
    opdFull: [35.1, 28.7, 37.7], vopdTopk: [33.2, 28.6, 34.8], vopdFull: [34.7, 28.4, 36.4] } };

  const STABILITY = { groups: ['Step 0', 'Step 25', 'Step 50', 'Step 75', 'Step 100'], data: {
    opd: [51.1, 75.2, 69.4, 36.4, 25.8], vopdFull: [51.1, 76.3, 78.9, 78.6, 78.8] } };

  const NS = 'http://www.w3.org/2000/svg';
  const el = (tag, attrs = {}, parent) => {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    if (parent) parent.appendChild(node);
    return node;
  };
  const fmt = v => v.toFixed(1);
  const niceMax = m => (m <= 10 ? 10 : Math.ceil(m / 20) * 20);

  function barPath(x, y, w, h, r) {
    r = Math.min(r, w / 2, h);
    const y0 = y + h;
    return `M${x},${y0}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y0}Z`;
  }

  function legend(keys) {
    const wrap = document.createElement('div');
    wrap.className = 'chart-legend';
    for (const k of keys) {
      const m = METHODS[k];
      const item = document.createElement('span');
      item.className = 'legend-item' + (m.ours ? ' ours' : '');
      item.innerHTML = `<span class="swatch" style="background:${m.color}"></span><span>${m.html}</span>`;
      wrap.appendChild(item);
    }
    return wrap;
  }

  function table(caption, groups, keys, data) {
    const best = groups.map((_, i) => Math.max(...keys.map(k => data[k][i])));
    let h = `<div class="table-scroll" tabindex="0" role="region" aria-label="${caption}"><table class="data-table chart-table"><caption>${caption}</caption><thead><tr><th scope="col">Method</th>`;
    h += groups.map(g => `<th scope="col">${g}</th>`).join('') + '</tr></thead><tbody>';
    for (const k of keys) {
      h += `<tr${METHODS[k].ours ? ' class="ours"' : ''}><th scope="row">${METHODS[k].html}</th>`;
      h += data[k].map((v, i) => `<td${v === best[i] ? ' class="emphasis"' : ''}>${fmt(v)}</td>`).join('') + '</tr>';
    }
    return h + '</tbody></table></div>';
  }

  function chart(host, { groups, keys, data, yLabel, ariaLabel, labels = [] }) {
    host.querySelector('svg')?.remove();
    const W = 660, H = 290, m = { l: 40, r: 6, t: 14, b: 36 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const yMax = niceMax(Math.max(...keys.flatMap(k => data[k])));
    const y = v => m.t + ph - (v / yMax) * ph;
    const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': ariaLabel, class: 'bar-chart' });
    const ticks = yMax <= 10 ? 5 : yMax / 20;
    for (let i = 0; i <= ticks; i++) {
      const v = (yMax / ticks) * i;
      el('line', { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), class: i === 0 ? 'axis' : 'grid' }, svg);
      el('text', { x: m.l - 8, y: y(v) + 4, class: 'tick', 'text-anchor': 'end' }, svg).textContent = Math.round(v);
    }
    const yl = el('text', { x: 12, y: m.t + ph / 2, class: 'tick', 'text-anchor': 'middle', transform: `rotate(-90 12 ${m.t + ph / 2})` }, svg);
    yl.textContent = yLabel;
    const gw = pw / groups.length, inner = gw * 0.78, gap = 2;
    const bw = (inner - gap * (keys.length - 1)) / keys.length;
    const tip = host.querySelector('.chart-tip');
    groups.forEach((g, gi) => {
      const gx = m.l + gi * gw + (gw - inner) / 2;
      el('text', { x: m.l + gi * gw + gw / 2, y: H - 12, class: 'group-label', 'text-anchor': 'middle' }, svg).textContent = g;
      keys.forEach((k, ki) => {
        const v = data[k][gi], x = gx + ki * (bw + gap), top = y(v);
        el('path', { d: barPath(x, top, bw, m.t + ph - top, 4), fill: METHODS[k].color, class: 'bar', 'data-k': k, 'data-g': gi }, svg);
        if (labels.includes(k)) el('text', { x: x + bw / 2, y: top - 5, class: 'bar-label' + (METHODS[k].ours ? ' ours' : ''), 'text-anchor': 'middle' }, svg).textContent = fmt(v);
        const hit = el('rect', { x: x - gap / 2, y: m.t, width: bw + gap, height: ph, class: 'hit', tabindex: 0,
          'aria-label': `${g}, ${METHODS[k].label}: ${fmt(v)}%` }, svg);
        const show = () => {
          svg.querySelectorAll('.bar').forEach(b => b.classList.toggle('dim', +b.dataset.g === gi && b.dataset.k !== k));
          tip.innerHTML = `<strong>${g}</strong>` + keys.map(kk =>
            `<div class="tip-row${kk === k ? ' on' : ''}"><span class="swatch" style="background:${METHODS[kk].color}"></span><span>${METHODS[kk].html}</span><span class="tip-val">${fmt(data[kk][gi])}</span></div>`).join('');
          tip.hidden = false;
          const hb = host.getBoundingClientRect(), sb = svg.getBoundingClientRect();
          const px = sb.left - hb.left + ((x + bw / 2) / W) * sb.width;
          const left = Math.min(Math.max(px - tip.offsetWidth / 2, 0), hb.width - tip.offsetWidth);
          tip.style.left = `${left}px`;
          tip.style.top = `${sb.top - hb.top + (top / H) * sb.height - tip.offsetHeight - 10}px`;
        };
        const hide = () => { tip.hidden = true; svg.querySelectorAll('.bar').forEach(b => b.classList.remove('dim')); };
        hit.addEventListener('mouseenter', show); hit.addEventListener('focus', show);
        hit.addEventListener('mouseleave', hide); hit.addEventListener('blur', hide);
      });
    });
    host.querySelector('.chart-scroll').appendChild(svg);
  }

  function mount(id, opts) {
    const root = document.getElementById(id);
    if (!root) return;
    root.innerHTML = '';
    const tabs = opts.tabs ? document.createElement('div') : null;
    if (tabs) { tabs.className = 'chart-tabs'; tabs.setAttribute('role', 'group'); tabs.setAttribute('aria-label', 'Teacher–student pair'); root.appendChild(tabs); }
    const caption = document.createElement('p'); caption.className = 'chart-title'; root.appendChild(caption);
    const leg = document.createElement('div'); root.appendChild(leg);
    const host = document.createElement('div'); host.className = 'chart-host';
    host.innerHTML = '<div class="chart-scroll"></div><div class="chart-tip" hidden></div>';
    root.appendChild(host);
    const details = document.createElement('details'); details.className = 'result-details chart-details';
    root.appendChild(details);

    const render = i => {
      const s = opts.sets[i];
      const keys = (opts.keys || ALL).filter(k => s.data[k]);
      caption.textContent = s.title;
      leg.replaceChildren(legend(keys));
      chart(host, { groups: opts.groups, keys, data: s.data, yLabel: opts.yLabel, labels: opts.labels, ariaLabel: `${s.title}. Grouped bar chart; the same numbers are in the table below.` });
      details.innerHTML = `<summary>View as table</summary>${table(s.title + ' (%)', opts.groups, keys, s.data)}`;
      if (tabs) [...tabs.children].forEach((b, j) => b.setAttribute('aria-pressed', j === i));
    };
    if (tabs) opts.sets.forEach((s, i) => {
      const b = document.createElement('button'); b.type = 'button'; b.textContent = s.tab;
      b.addEventListener('click', () => render(i)); tabs.appendChild(b);
    });
    render(0);
  }

  const avgOf = () => Object.fromEntries(ALL.map(k => [k, MATH.slice(0, 3).map(s => s.data[k][4])]));
  mount('chart-main', { groups: MATH.slice(0, 3).map(s => s.tab), yLabel: 'Math average (%)',
    keys: ['opd', 'opdTopk', 'opdFull', 'vopdTopk', 'vopdFull'], labels: ['opd', 'vopdFull'],
    sets: [{ title: 'Math reasoning: average accuracy', data: avgOf() }] });
  mount('chart-math', { groups: MATH_GROUPS, yLabel: 'Avg. accuracy (%)', tabs: true,
    sets: MATH.map(s => ({ tab: s.tab, title: s.pair, data: s.data })) });
  mount('chart-science', { groups: SCIENCE.groups, yLabel: 'avg@8 (%)',
    sets: [{ title: 'Science and instruction following, Qwen3-1.7B → Qwen3-1.7B-Base', data: SCIENCE.data }] });
  mount('chart-stability', { groups: STABILITY.groups, yLabel: 'MATH500 avg@8 (%)', labels: ['opd', 'vopdFull'],
    sets: [{ title: 'MATH500 over training, Qwen3-4B → Qwen3-4B-Base', data: STABILITY.data }] });
  mount('chart-length', { groups: ['512 tokens', '1024 tokens', '2048 tokens (default)'], yLabel: 'Math average (%)', labels: ['opd', 'vopdFull'],
    sets: [{ title: 'Math average by maximum response length, Qwen3-1.7B → Qwen3-1.7B-Base', data: { opd: [27.1, 28.2, 29.8], vopdFull: [31.3, 31.5, 33.1] } }] });
})();
