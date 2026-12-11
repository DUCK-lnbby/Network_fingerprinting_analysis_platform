import { api } from './api.js';

const $ = (sel, root = document) => root.querySelector(sel);

function h(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
}

let toastTimer = null;
function toast(msg, kind = '') {
  let box = document.getElementById('toast');
  if (!box) {
    box = h('div', 'toast');
    box.id = 'toast';
    document.body.appendChild(box);
  }
  box.className = `toast show ${kind}`;
  box.textContent = msg;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (box.className = 'toast'), 3600);
}

const STORAGE_KEY = 'classAnalysisPayload';

const PRESETS = [
  { id: 'inherit', label: '主页面当前配置' },
  { id: 'none', label: '无扰动（原始序列）' },
  { id: 'shift', label: '时间戳平移 +50 ms' },
  { id: 'jitter', label: '时间抖动 σ=1 ms' },
  { id: 'scale', label: '时间缩放 1.5×' },
  { id: 'truncate', label: '截断 30%–70%' },
  { id: 'inject', label: '虚拟包注入 20%' },
];

const PRESET_OPS = {
  shift: [{ name: 'shift', enabled: true, params: { offset: 50 } }],
  jitter: [{ name: 'jitter', enabled: true, params: { sigma: 1 } }],
  scale: [{ name: 'scale', enabled: true, params: { factor: 1.5 } }],
  truncate: [{ name: 'truncate', enabled: true, params: { start: 0.3, end: 0.7 } }],
  inject: [{ name: 'inject', enabled: true, params: { density: 20 } }],
};

const SHAPE_COLORS = ['#4ea3ff', '#6ee7b7', '#f5c451', '#ff8fab', '#b388ff', '#4dd0e1', '#ffb74d', '#9ccc65'];

const state = {
  dataset: '',
  model: '',
  samplesByClass: new Map(), // label -> [index]
  picked: new Map(), // label -> [index]（本次实际要跑的样本）
  labelOf: new Map(), // index -> label
  rows: new Map(), // index -> row（来自 SSE）
  totalSamples: 0,
  perClass: 5,
  preset: 'none',
  inherited: null,
  seed: 42,
  batch: 2,
  running: false,
  done: false,
  jobId: null,
  cancelled: false,
  stream: null,
  shapes: new Map(), // label -> [[tNorm, cNorm]]
  cells: new Map(), // index -> 色块 DOM
  rowUi: new Map(), // label -> 行内 DOM
  sort: 'label',
  onlyMixed: false,
};

const pct = (v) => (Number.isFinite(v) ? `${(v * 100).toFixed(1)}%` : '—');
const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0);

/* ---------------- 算子摘要 ---------------- */

function opText(o) {
  const p = o.params || {};
  switch (o.name) {
    case 'shift': {
      const v = Number(p.offset ?? 0);
      return `平移 ${v > 0 ? '+' : v < 0 ? '-' : '±'}${Math.abs(v)} ms`;
    }
    case 'jitter':
      return `抖动 σ=${p.sigma} ms`;
    case 'scale':
      return `缩放 ${p.factor}×`;
    case 'truncate':
      return `截断 ${Math.round((p.start ?? 0) * 100)}–${Math.round((p.end ?? 1) * 100)}%`;
    case 'inject':
      return `注入 ${p.density}%`;
    default:
      return o.name;
  }
}

function opsForRun() {
  if (state.preset === 'none') return [];
  if (state.preset === 'inherit') return (state.inherited?.ops || []).filter((o) => o.enabled !== false);
  return PRESET_OPS[state.preset] || [];
}

function updateChip() {
  const ops = opsForRun();
  $('#pertChip').textContent = ops.length ? ops.map(opText).join(' + ') : '无扰动';
  $('#pertChip').classList.toggle('warn', ops.length === 0);
}

/* ---------------- 启动 ---------------- */

function readInherited() {
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

function hasInheritedOps() {
  return (state.inherited?.ops || []).some((o) => o.enabled !== false);
}

async function boot() {
  state.inherited = readInherited();
  const params = new URLSearchParams(location.search);
  try {
    const [dsList, modelRes] = await Promise.all([api.datasets(), api.models()]);

    const dsSel = $('#datasetSelect');
    for (const d of dsList.items) {
      const o = h('option', null, d.name);
      o.value = d.name;
      dsSel.append(o);
    }

    const ready = modelRes.items.filter((m) => m.ready);
    if (!ready.length) throw new Error('没有可用的模型，请把 model.onnx 放到 models/<名称>/ 下');
    const mSel = $('#modelSelect');
    for (const m of ready) {
      const o = h('option', null, m.id);
      o.value = m.id;
      mSel.append(o);
    }

    const pSel = $('#presetSelect');
    for (const p of PRESETS) {
      if (p.id === 'inherit' && !hasInheritedOps()) continue;
      const o = h('option', null, p.label);
      o.value = p.id;
      pSel.append(o);
    }

    const wantDs =
      params.get('dataset') || state.inherited?.dataset || dsList.default || dsList.items[0]?.name;
    dsSel.value = wantDs;

    const wantModel = state.inherited?.model;
    state.model = ready.some((m) => m.id === wantModel)
      ? wantModel
      : ready.some((m) => m.id === modelRes.default)
        ? modelRes.default
        : ready[0].id;
    mSel.value = state.model;

    if (Number.isFinite(state.inherited?.seed)) {
      state.seed = state.inherited.seed;
      $('#seedInput').value = String(state.seed);
    }
    if (Number.isFinite(state.inherited?.batch)) state.batch = state.inherited.batch;

    state.preset = hasInheritedOps() ? 'inherit' : 'none';
    pSel.value = state.preset;
    updateChip();

    bind();
    await loadDataset(wantDs);
  } catch (e) {
    toast(`初始化失败：${e.message}`, 'error');
  }
}

/* ---------------- 数据集 ---------------- */

async function loadDataset(name) {
  state.dataset = name;
  $('#datasetSelect').value = name;
  const res = await api.samples(name, 0, 2000);
  state.totalSamples = res.total;

  const byClass = new Map();
  state.labelOf = new Map();
  for (const s of res.items) {
    if (!byClass.has(s.label)) byClass.set(s.label, []);
    byClass.get(s.label).push(s.index);
    state.labelOf.set(s.index, s.label);
  }
  for (const arr of byClass.values()) arr.sort((a, b) => a - b);
  state.samplesByClass = byClass;

  resetResults();
  buildPicked();
  renderList();
  updateScopeHint();
}

function buildPicked() {
  state.picked = new Map();
  for (const [label, idxs] of state.samplesByClass) {
    state.picked.set(label, state.perClass > 0 ? idxs.slice(0, state.perClass) : idxs.slice());
  }
}

function updateScopeHint() {
  let n = 0;
  for (const v of state.picked.values()) n += v.length;
  $('#classChip').textContent = `${state.samplesByClass.size} 类`;
  $('#scopeHint').textContent =
    `数据集共 ${state.totalSamples} 条 / ${state.samplesByClass.size} 类；` +
    `本次每类取 ${state.perClass > 0 ? `${state.perClass} 条` : '全部'}，合计 ${n} 条样本。`;
}

function allIndices() {
  const out = [];
  for (const arr of state.picked.values()) out.push(...arr);
  return [...new Set(out)].sort((a, b) => a - b);
}

/* ---------------- 运行 ---------------- */

function resetResults() {
  state.rows.clear();
  state.shapes.clear();
  state.done = false;
  state.jobId = null;
  if (state.stream) {
    state.stream.close();
    state.stream = null;
  }
  $('#progress').hidden = true;
  $('#progressFill').style.width = '0%';
  $('#progressText').textContent = '0 / 0';
  $('#kpis').innerHTML = '<div class="empty">尚未开始</div>';
}

function setProgress(done, total) {
  $('#progressFill').style.width = total ? `${(done / total) * 100}%` : '0%';
  $('#progressText').textContent = `${done} / ${total} · ${total ? Math.round((done / total) * 100) : 0}%`;
}

function lockControls(on) {
  for (const sel of ['#datasetSelect', '#modelSelect', '#perClassSelect', '#presetSelect', '#seedInput']) {
    $(sel).disabled = on;
  }
}

async function run() {
  if (state.running) return;
  const idxs = allIndices();
  if (!idxs.length) {
    toast('没有可分析的样本', 'warn');
    return;
  }
  const est = Math.ceil((idxs.length * 0.7) / 60);
  if (idxs.length > 40) {
    const ok = confirm(
      `将分析 ${idxs.length} 条样本（${state.picked.size} 类，每类 ${state.perClass > 0 ? state.perClass : '全部'} 条），` +
        `预计约 ${est} 分钟，继续？`
    );
    if (!ok) return;
  }

  state.running = true;
  state.cancelled = false;
  state.rows.clear();
  state.shapes.clear();
  state.done = false;
  $('#btnRun').disabled = true;
  $('#btnCancel').hidden = false;
  $('#progress').hidden = false;
  $('#progressFill').style.width = '0%';
  $('#progressText').textContent = `0 / ${idxs.length}`;
  $('#kpis').innerHTML = '<div class="empty">运行中…</div>';
  renderList();
  lockControls(true);

  try {
    const { job_id, total } = await api.experiment({
      dataset: state.dataset,
      model: state.model,
      ops: opsForRun(),
      seed: state.seed,
      batch: state.batch,
      indices: idxs,
      identity: state.preset === 'none',
    });
    state.jobId = job_id;
    state.stream = api.stream(job_id, {
      start: (m) => {
        if (!m.baseline_cached) toast(`${m.model} 基线未缓存，本次会额外计算原始预测`, 'warn');
      },
      sample: (m) => onSample(m.row),
      progress: (m) => setProgress(m.done, m.total),
      done: (m) => {
        setProgress(m.summary.n, total);
        state.done = true;
        finishRun();
        renderKpis();
        renderList();
      },
      cancelled: (m) => {
        toast(`已中止，完成 ${m.done} 条`, 'warn');
        finishRun();
        renderKpis();
      },
      error: (m) => {
        toast(m.message, 'error');
        finishRun();
      },
      onerror: () => {
        if (state.running) {
          toast('结果流已断开', 'error');
          finishRun();
        }
      },
    });
  } catch (e) {
    toast(e.message, 'error');
    finishRun();
  }
}

function finishRun() {
  state.running = false;
  $('#btnRun').disabled = false;
  $('#btnCancel').hidden = true;
  lockControls(false);
  if (state.stream) {
    state.stream.close();
    state.stream = null;
  }
}

function onSample(row) {
  state.rows.set(row.index, row);
  const cell = state.cells.get(row.index);
  if (cell) {
    cell.className = `cell ${cellKind(row)}`;
    cell.title = cellTip(row);
  }
  const label = state.labelOf.get(row.index);
  if (label != null) refreshRow(label);
}

/* ---------------- 统计 ---------------- */

function cellKind(r) {
  if (r.hit0 && r.hit1) return 'ok';
  if (r.hit0 && !r.hit1) return 'flip';
  if (!r.hit0 && r.hit1) return 'fixed';
  return 'bad';
}

function cellTip(r) {
  return (
    `#${r.index} · 真实 ${r.y} · 原预测 ${r.y0}（${r.p0.toFixed(3)}）` +
    ` → 新预测 ${r.y1}（${r.p1.toFixed(3)}）${r.flipped ? ' · 翻转' : ''}`
  );
}

function statFor(label) {
  const idxs = state.picked.get(label) || [];
  const rows = [];
  for (const i of idxs) {
    const r = state.rows.get(i);
    if (r) rows.push(r);
  }
  const m = rows.length;
  const flips = rows.reduce((a, r) => a + (r.flipped ? 1 : 0), 0);
  const hits0 = rows.reduce((a, r) => a + (r.hit0 ? 1 : 0), 0);
  const hits1 = rows.reduce((a, r) => a + (r.hit1 ? 1 : 0), 0);
  const rho = m ? flips / m : 0;
  // 类内分歧度：二值结果的标准差归一化到 0..1，0 表示该类“要么全翻、要么全不翻”
  const div = m ? 2 * Math.sqrt(rho * (1 - rho)) : 0;
  return {
    label,
    total: idxs.length,
    m,
    flips,
    rho,
    div,
    acc0: m ? hits0 / m : NaN,
    acc1: m ? hits1 / m : NaN,
    kind: !m ? 'pending' : flips === 0 ? 'stable' : flips === m ? 'all' : 'mixed',
    rows,
  };
}

function allStats() {
  return [...state.samplesByClass.keys()].map(statFor);
}

function visibleStats() {
  const stats = allStats();
  const filtered =
    state.onlyMixed && state.rows.size
      ? stats.filter((s) => s.kind === 'mixed' || s.kind === 'pending')
      : stats;
  const cmp =
    {
      label: (a, b) => a.label - b.label,
      flipDesc: (a, b) => b.rho - a.rho || a.label - b.label,
      flipAsc: (a, b) => a.rho - b.rho || a.label - b.label,
      divDesc: (a, b) => b.div - a.div || a.label - b.label,
    }[state.sort] || ((a, b) => a.label - b.label);
  return [...filtered].sort(cmp);
}

/* ---------------- 渲染 ---------------- */

function renderList() {
  const list = $('#classList');
  list.innerHTML = '';
  state.cells.clear();
  state.rowUi.clear();
  const stats = visibleStats();
  if (!stats.length) {
    list.append(h('div', 'empty', '没有符合筛选条件的类别'));
    return;
  }
  for (const s of stats) list.append(buildRow(s.label));
}

function buildRow(label) {
  const idxs = state.picked.get(label) || [];
  const el = h('div', 'crow');
  el.dataset.label = String(label);

  const head = h('div', 'crow-head');
  head.append(h('span', 'clabel', `c${label}`));

  const cells = h('span', 'cells');
  for (const idx of idxs) {
    const r = state.rows.get(idx);
    const cell = h('i', `cell ${r ? cellKind(r) : 'pending'}`);
    cell.title = r ? cellTip(r) : `#${idx} · 未运行`;
    cells.append(cell);
    state.cells.set(idx, cell);
  }
  head.append(cells);

  const meta = h('span', 'cmeta', '—');
  const bar = h('span', 'cbar');
  const fill = h('i');
  bar.append(fill);
  const acc = h('span', 'cacc', '—');
  const caret = h('span', 'ccaret', '▸');
  head.append(meta, bar, acc, caret);

  const body = h('div', 'cbody');
  body.hidden = true;

  el.append(head, body);
  state.rowUi.set(label, { el, meta, fill, acc, caret, body, built: false });
  head.addEventListener('click', () => toggleBody(label));
  refreshRow(label);
  return el;
}

function refreshRow(label) {
  const ui = state.rowUi.get(label);
  if (!ui) return;
  const s = statFor(label);
  ui.meta.textContent = s.m ? `${s.m}/${s.total} 条 · 翻转 ${s.flips}` : `0/${s.total} 条`;
  ui.fill.style.width = Number.isFinite(s.acc1) ? `${s.acc1 * 100}%` : '0%';
  ui.acc.textContent = s.m ? `${pct(s.acc0)} → ${pct(s.acc1)}` : '—';
  if (ui.built && !ui.body.hidden) fillTable(label);
}

function toggleBody(label) {
  const ui = state.rowUi.get(label);
  if (!ui) return;
  const open = ui.body.hidden;
  ui.body.hidden = !open;
  ui.caret.textContent = open ? '▾' : '▸';
  if (!open) return;
  if (!ui.built) {
    buildBody(label);
    ui.built = true;
  } else {
    fillTable(label);
  }
  drawShapes(label);
}

function buildBody(label) {
  const ui = state.rowUi.get(label);
  if (!ui) return;
  ui.body.innerHTML = '';
  ui.body.append(h('div', 'cbody-head', '该类别逐条结果'));

  const wrap = h('div', 'cbody-table');
  const table = document.createElement('table');
  table.innerHTML =
    '<thead><tr><th>#</th><th>真实</th><th>原预测</th><th>新预测</th><th>置信度</th><th>结果</th><th>耗时</th></tr></thead>';
  ui.tbody = h('tbody');
  table.append(ui.tbody);
  wrap.append(table);
  ui.body.append(wrap);

  ui.body.append(h('div', 'cbody-head', '同类别样本形状（归一化累积包数，越重合说明形态越一致）'));
  ui.canvas = document.createElement('canvas');
  ui.canvas.className = 'shape';
  ui.body.append(ui.canvas);

  fillTable(label);
}

function fillTable(label) {
  const ui = state.rowUi.get(label);
  if (!ui || !ui.tbody) return;
  ui.tbody.innerHTML = '';
  for (const idx of state.picked.get(label) || []) {
    const r = state.rows.get(idx);
    const tr = document.createElement('tr');
    if (r && r.flipped) tr.className = 'flip';
    tr.innerHTML = r
      ? `<td class="mono">#${r.index}</td><td class="mono">${r.y}</td><td class="mono">${r.y0}</td>` +
        `<td class="mono ${r.flipped ? 'warn' : ''}">${r.y1}</td>` +
        `<td class="mono">${r.p0.toFixed(3)} → ${r.p1.toFixed(3)}</td>` +
        `<td class="${r.hit1 ? 'ok' : 'bad'}">${r.hit1 ? '✓' : '✗'}</td>` +
        `<td class="mono muted">${r.ms.toFixed(0)}ms</td>`
      : `<td class="mono">#${idx}</td><td colspan="6" class="muted">未运行</td>`;
    ui.tbody.append(tr);
  }
}

function card(label, value, sub, cls = '') {
  const c = h('div', `kpi ${cls}`);
  c.append(h('div', 'kpi-label', label), h('div', 'kpi-value', value));
  if (sub) c.append(h('div', 'kpi-sub', sub));
  return c;
}

function renderKpis() {
  const box = $('#kpis');
  const stats = allStats().filter((s) => s.m > 0);
  if (!stats.length) {
    box.innerHTML = '<div class="empty">尚未开始</div>';
    return;
  }
  box.innerHTML = '';
  const n = stats.length;
  const stable = stats.filter((s) => s.kind === 'stable').length;
  const allFlip = stats.filter((s) => s.kind === 'all').length;
  const mixed = stats.filter((s) => s.kind === 'mixed').length;
  const div = mean(stats.map((s) => s.div));
  const acc0 = mean(stats.map((s) => s.acc0));
  const acc1 = mean(stats.map((s) => s.acc1));
  const samples = stats.reduce((a, s) => a + s.m, 0);
  box.append(
    card('已分析类别', `${n}`, `${samples} 条样本`),
    card('一致类', `${stable + allFlip}`, `无翻转 ${stable} · 全翻转 ${allFlip}`, mixed === 0 ? 'ok' : ''),
    card('分歧类', `${mixed}`, `平均分歧度 ${(div * 100).toFixed(0)}%`, mixed > 0 ? 'bad' : 'ok'),
    card('平均准确率', `${pct(acc0)} → ${pct(acc1)}`, '先按类平均再平均', acc1 < acc0 - 1e-9 ? 'bad' : '')
  );
}

/* ---------------- 同类别形状 ---------------- */

/** 累积包数曲线：x = 相对该流总时长的比例，y = 已到达包数占比。 */
function cumulative(x) {
  let n = 0;
  let tEnd = 0;
  for (let i = 0; i < x.length; i++) {
    const v = Math.abs(x[i]);
    if (v > 0) {
      n += 1;
      if (v > tEnd) tEnd = v;
    }
  }
  if (!n || !tEnd) return [];
  const pts = [];
  let k = 0;
  for (let i = 0; i < x.length; i++) {
    const t = Math.abs(x[i]);
    if (t === 0) continue;
    k += 1;
    pts.push([t / tEnd, k / n]);
  }
  return pts;
}

async function drawShapes(label) {
  const ui = state.rowUi.get(label);
  if (!ui || !ui.canvas) return;
  const canvas = ui.canvas;
  let series = state.shapes.get(label);
  if (!series) {
    const idxs = (state.picked.get(label) || []).slice(0, 8);
    try {
      const results = await Promise.all(
        idxs.map((index) =>
          api.preview({
            dataset: state.dataset,
            model: state.model,
            index,
            ops: [],
            seed: state.seed,
            predict: false,
          })
        )
      );
      series = results.map((r) => cumulative(r.x)).filter((p) => p.length > 1);
    } catch {
      series = [];
    }
    state.shapes.set(label, series);
  }
  if (ui.canvas !== canvas) return; // 行被重建了
  drawShapeCanvas(canvas, series);
}

function drawShapeCanvas(canvas, series) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(120, Math.floor(rect.width));
  const hgt = Math.max(90, Math.floor(rect.height));
  if (canvas.width !== w * dpr || canvas.height !== hgt * dpr) {
    canvas.width = w * dpr;
    canvas.height = hgt * dpr;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, hgt);

  const padL = 30;
  const padR = 10;
  const padT = 8;
  const padB = 16;
  const iw = w - padL - padR;
  const ih = hgt - padT - padB;

  ctx.strokeStyle = 'rgba(38, 49, 70, 0.6)';
  ctx.lineWidth = 1;
  for (const f of [0, 0.25, 0.5, 0.75, 1]) {
    const x = Math.round(padL + f * iw) + 0.5;
    const y = Math.round(padT + (1 - f) * ih) + 0.5;
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, padT + ih);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + iw, y);
    ctx.stroke();
  }

  series.forEach((pts, i) => {
    ctx.strokeStyle = SHAPE_COLORS[i % SHAPE_COLORS.length];
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    pts.forEach(([tx, cy], k) => {
      const x = padL + tx * iw;
      const y = padT + (1 - cy) * ih;
      if (k === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });

  ctx.fillStyle = '#6f7d95';
  ctx.font = '10px ui-monospace, Consolas, monospace';
  ctx.textBaseline = 'top';
  ctx.textAlign = 'left';
  ctx.fillText('0', padL, hgt - padB + 4);
  ctx.textAlign = 'center';
  ctx.fillText('归一化时间 50%', padL + iw / 2, hgt - padB + 4);
  ctx.textAlign = 'right';
  ctx.fillText('100%', padL + iw, hgt - padB + 4);
  ctx.save();
  ctx.translate(11, padT + ih / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = 'center';
  ctx.fillText('包数', 0, -2);
  ctx.restore();

  if (!series.length) {
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('未取到样本序列', padL + iw / 2, padT + ih / 2);
  }
}

/* ---------------- 绑定 ---------------- */

function bind() {
  $('#datasetSelect').addEventListener('change', async (e) => {
    try {
      await loadDataset(e.target.value);
    } catch (err) {
      toast(err.message, 'error');
    }
  });
  $('#modelSelect').addEventListener('change', (e) => {
    state.model = e.target.value;
    resetResults();
    renderList();
  });
  $('#perClassSelect').addEventListener('change', (e) => {
    state.perClass = Number(e.target.value);
    buildPicked();
    updateScopeHint();
    resetResults();
    renderList();
  });
  $('#presetSelect').addEventListener('change', (e) => {
    state.preset = e.target.value;
    updateChip();
  });
  $('#seedInput').addEventListener('change', (e) => {
    state.seed = Math.max(0, Math.floor(Number(e.target.value) || 0));
  });
  $('#sortSelect').addEventListener('change', (e) => {
    state.sort = e.target.value;
    renderList();
  });
  $('#onlyMixed').addEventListener('change', (e) => {
    state.onlyMixed = e.target.checked;
    renderList();
  });
  $('#btnRun').addEventListener('click', run);
  $('#btnCancel').addEventListener('click', async () => {
    state.cancelled = true;
    if (state.jobId) await api.cancel(state.jobId).catch(() => {});
  });
  $('#btnBack').addEventListener('click', () => {
    location.href = '/';
  });
}

boot();
