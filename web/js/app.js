import { api } from './api.js';
import { drawWaveform, firstTime, lastTime, fmtMs } from './waveform.js';

const $ = (sel, root = document) => root.querySelector(sel);

const THUMB_PX = 14; // must match the thumb size in app.css

const state = {
  dataset: '100acc',
  meta: null,
  ops: [],
  samples: [],
  filtered: [],
  selected: new Set(),
  focus: null,
  running: false,
  rows: [],
  onlyFlips: false,
  stream: null,
  previewTimer: null,
  previewSeq: 0,
  waveOpts: {}, // 波形显示辅助信息，如 { shift: 实际平移量 }
  enabled: new Set(['shift']),

  /* ---- multi-model ---- */
  models: [], // [{id, ready, manifest}]
  pickedModels: [], // ordered selection; [0] is the preview model
  modelMeta: {}, // id -> { baseline_acc, baseline_cached }
  order: [], // model ids in run order
  results: new Map(), // id -> { rows, summary, count, ui, status }
  jobId: null,
  cancelled: false,
  progress: { models: 0, mIndex: 0, model: '', samplesTotal: 0, doneBase: 0 },
};

function primaryModel() {
  return state.pickedModels[0] || '';
}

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
  toastTimer = setTimeout(() => (box.className = 'toast'), 3200);
}

/* ---------------- ops panel ---------------- */

function buildDualRange(op, keys) {
  const specs = keys.map((k) => op.params.find((p) => p.key === k));
  const wrap = h('div', 'dual');
  const track = h('div', 'dual-track');
  const fill = h('div', 'dual-fill');
  track.append(fill);
  const mk = (spec, cls) => {
    const inp = h('input');
    inp.type = 'range';
    inp.className = cls;
    inp.dataset.key = spec.key;
    inp.min = spec.min ?? 0;
    inp.max = spec.max ?? 1;
    inp.step = spec.step ?? 0.01;
    inp.value = spec.default;
    return inp;
  };
  const lo = mk(specs[0], 'dual-lo');
  const hi = mk(specs[1], 'dual-hi');
  const label = h('div', 'dual-vals');

  const paint = () => {
    const a = Number(lo.value);
    const b = Number(hi.value);
    fill.style.left = `${a * 100}%`;
    fill.style.width = `${(b - a) * 100}%`;
    label.innerHTML = `<span>${Math.round(a * 100)}%</span><span>${Math.round(b * 100)}%</span>`;
    // keep both thumbs reachable when they meet
    lo.style.zIndex = a >= b - 1e-9 ? '6' : '3';
    hi.style.zIndex = '4';
  };

  lo.addEventListener('input', () => {
    if (Number(lo.value) > Number(hi.value)) lo.value = hi.value;
    paint();
    schedulePreview();
  });
  hi.addEventListener('input', () => {
    if (Number(hi.value) < Number(lo.value)) hi.value = lo.value;
    paint();
    schedulePreview();
  });

  paint();
  wrap.__paint = paint;
  wrap.append(track, lo, hi, label);
  return wrap;
}

/** Reset every parameter to its neutral value, so the thumbs sit on the grey dots. */
function resetConfig() {
  document.querySelectorAll('.op').forEach((card) => {
    const op = state.ops.find((o) => o.name === card.dataset.name);
    if (!op) return;
    for (const p of op.params) {
      const inp = card.querySelector(`[data-key="${p.key}"]`);
      if (!inp) continue;
      const v = p.neutral != null ? p.neutral : p.default;
      inp.value = v;
      const outEl = inp.closest('.param')?.querySelector('.pval');
      if (outEl) outEl.textContent = `${v}${p.unit || ''}`;
    }
    const dual = card.querySelector('.dual');
    if (dual && dual.__paint) dual.__paint();
  });
  $('#seedInput').value = '42';
}

function renderOps() {
  const box = $('#opsBox');
  box.innerHTML = '';
  for (const op of state.ops) {
    const card = h('div', 'op');
    card.dataset.name = op.name;

    const head = h('div', 'op-head');
    const sw = h('label', 'switch');
    const cb = h('input');
    cb.type = 'checkbox';
    cb.className = 'op-enable';
    cb.checked = state.enabled.has(op.name);
    sw.append(cb, h('span'));
    head.append(sw, h('span', 'op-label', op.label));

    const desc = h('div', 'op-desc', op.desc);

    const params = h('div', 'op-params');
    const dualKeys = op.ui === 'dual-range' ? op.ui_keys || [] : [];
    if (dualKeys.length === 2) params.append(buildDualRange(op, dualKeys));

    for (const p of op.params) {
      if (dualKeys.includes(p.key)) continue;
      const row = h('div', 'param');
      row.append(h('span', 'pname', p.label));
      if (p.type === 'select') {
        const sel = h('select');
        sel.dataset.key = p.key;
        for (const o of p.options || []) {
          const opt = h('option', null, o.label);
          opt.value = o.value;
          if (o.value === p.default) opt.selected = true;
          sel.append(opt);
        }
        sel.addEventListener('change', schedulePreview);
        row.append(sel);
      } else {
        const range = h('input');
        range.type = 'range';
        range.dataset.key = p.key;
        range.min = p.min;
        range.max = p.max;
        range.step = p.step ?? 1;
        range.value = p.default;
        const out = h('output', 'pval', `${p.default}${p.unit || ''}`);

        const slot = h('div', 'slider');
        slot.append(range);
        if (p.neutral != null && p.max > p.min) {
          const dot = h('i', 'neutral');
          const pos = (p.neutral - p.min) / (p.max - p.min);
          // the thumb centre travels between half-thumb and width-half-thumb, not 0..100%
          const half = THUMB_PX / 2;
          dot.style.left = `calc(${half}px + ${pos} * (100% - ${THUMB_PX}px))`;
          slot.title = `原始值 ${p.neutral}${p.unit || ''}`;
          slot.append(dot);
        }

        range.addEventListener('input', () => {
          out.textContent = `${range.value}${p.unit || ''}`;
          schedulePreview();
        });
        row.append(slot, out);
      }
      params.append(row);
    }

    cb.addEventListener('change', () => {
      card.classList.toggle('off', !cb.checked);
      if (cb.checked) state.enabled.add(op.name);
      else state.enabled.delete(op.name);
      updateOpsSummary();
      schedulePreview();
    });
    card.classList.toggle('off', !cb.checked);

    card.append(head, desc, params);
    box.append(card);
  }
  updateOpsSummary();
}

function collectOps() {
  return [...document.querySelectorAll('.op')].map((card) => {
    const params = {};
    card.querySelectorAll('[data-key]').forEach((inp) => {
      params[inp.dataset.key] = inp.tagName === 'SELECT' ? inp.value : Number(inp.value);
    });
    return {
      name: card.dataset.name,
      enabled: card.querySelector('.op-enable').checked,
      params,
    };
  });
}

function enabledOps() {
  return collectOps().filter((o) => o.enabled);
}

function updateOpsSummary() {
  const names = enabledOps().map((o) => state.ops.find((x) => x.name === o.name)?.label || o.name);
  $('#opsSummary').textContent = names.length ? names.join(' + ') : '未启用';
  $('#opsSummary').classList.toggle('warn', names.length === 0);
}

/* ---------------- sample list ---------------- */

function renderSamples() {
  const list = $('#sampleList');
  list.innerHTML = '';
  const frag = document.createDocumentFragment();
  for (const s of state.filtered) {
    const row = h('div', 'srow');
    row.dataset.index = s.index;
    if (state.selected.has(s.index)) row.classList.add('sel');
    if (state.focus === s.index) row.classList.add('focus');

    const cb = h('input');
    cb.type = 'checkbox';
    cb.className = 'scheck';
    cb.checked = state.selected.has(s.index);
    cb.addEventListener('click', (e) => {
      e.stopPropagation();
      toggleSelect(s.index, cb.checked);
    });

    row.append(cb, h('span', 'sidx', `#${s.index}`), h('span', 'slabel', `c${s.label}`), h('span', 'slen', `${s.length}`));
    row.addEventListener('click', () => {
      setFocus(s.index);
    });
    frag.append(row);
  }
  list.append(frag);
  updateSelCount();
}

function toggleSelect(index, on) {
  if (on) state.selected.add(index);
  else state.selected.delete(index);
  const row = document.querySelector(`.srow[data-index="${index}"]`);
  if (row) {
    row.classList.toggle('sel', on);
    const cb = row.querySelector('.scheck');
    if (cb) cb.checked = on;
  }
  updateSelCount();

  // 波形跟随勾选：多选时固定看“第一条被选中”的样本
  const first = firstSelected();
  if (on) {
    if (first === index) setFocus(index, { scroll: false });
  } else if (state.focus === index && first != null) {
    setFocus(first, { scroll: false });
  }
  renderWaveHead();
}

/** 选中集合是按勾选顺序插入的，所以第一个值就是“第一条被选中的样本”。 */
function firstSelected() {
  const it = state.selected.values().next();
  return it.done ? null : it.value;
}

/** 波形标题：样本号 + 类别/长度，多选时说明看的是首条。 */
function renderWaveHead() {
  const index = state.focus;
  if (index == null) return;
  const s = state.samples.find((x) => x.index === index);
  const multi = state.selected.size > 1 && firstSelected() === index;
  $('#waveIdx').textContent = `#${index}`;
  $('#waveMeta').textContent = s
    ? `真实类别 ${s.label} · 有效长度 ${s.length}${multi ? ' · 多选中首条' : ''}`
    : '';
}

function updateSelCount() {
  $('#selCount').textContent = `${state.selected.size} 已选`;
  const btn = $('#btnRun');
  const n = state.selected.size;
  const m = state.pickedModels.length;
  btn.textContent = !n
    ? '开始实验'
    : m > 1
      ? `开始实验（${n} 条 × ${m} 模型）`
      : `开始实验（${n} 条）`;
}

function setFocus(index, { scroll = true } = {}) {
  state.focus = index;
  document.querySelectorAll('.srow.focus').forEach((r) => r.classList.remove('focus'));
  const row = document.querySelector(`.srow[data-index="${index}"]`);
  if (row) {
    row.classList.add('focus');
    if (scroll) row.scrollIntoView({ block: 'nearest' });
  }
  renderWaveHead();
  schedulePreview(0);
}

function schedulePreview(ms = 250) {
  clearTimeout(state.previewTimer);
  state.previewTimer = setTimeout(() => doPreview(false, true), ms);
}

/* ---------------- preview ---------------- */

/** 一句话概括某个算子实际做了什么，用于波形下方的数值核对。 */
function opLabel(d) {
  const p = d.params || {};
  const i = d.info || {};
  switch (d.name) {
    case 'shift': {
      const v = Number(i.applied ?? p.offset ?? 0);
      return `平移 ${v > 0 ? '+' : v < 0 ? '-' : '±'}${fmtMs(Math.abs(v))} ms`;
    }
    case 'jitter':
      return `抖动 σ=${p.sigma} ms`;
    case 'scale':
      return `缩放 ${p.factor}×`;
    case 'truncate':
      return `保留 ${Math.round((p.start ?? 0) * 100)}%–${Math.round((p.end ?? 1) * 100)}%`;
    case 'inject':
      return `注入 ${p.density}%`;
    default:
      return d.name;
  }
}

async function doPreview(withPredict = false, silent = false) {
  if (state.focus == null) {
    if (!silent) toast('请先选择一个样本');
    return;
  }
  if (!primaryModel()) {
    if (!silent) toast('请先在顶部选择一个模型（预览用首个模型）', 'warn');
    return;
  }
  const specs = enabledOps();
  const seq = ++state.previewSeq;
  if (!silent) $('#btnPreview').disabled = true;
  try {
    const res = await api.preview({
      dataset: state.dataset,
      model: primaryModel(),
      index: state.focus,
      ops: collectOps(),
      seed: Number($('#seedInput').value),
      predict: withPredict,
    });
    if (seq !== state.previewSeq) return;
    state.previewData = res;
    const shiftApplied = (res.details || [])
      .filter((d) => d.name === 'shift')
      .reduce((acc, d) => acc + Number(d.info?.applied || 0), 0);
    state.waveOpts = { shift: shiftApplied };
    drawWaveform($('#waveCanvas'), res.x, res.identity ? null : res.x2, state.waveOpts);

    const d = res.diff;
    const notes = res.notes || [];
    const opText = (res.details || [])
      .map((x) => opLabel(x))
      .filter(Boolean)
      .join(' + ');
    const f0 = firstTime(res.x);
    const f1 = firstTime(res.x2);
    const t0 = lastTime(res.x);
    const t1 = lastTime(res.x2);

    let foot;
    if (!specs.length || res.identity) {
      foot =
        `原始序列（当前配置未改变数据） · 有效包数 ${res.active_len}` +
        ` · 首包 ${fmtMs(f0)} ms · 末包 ${fmtMs(t0)} ms`;
    } else if (d.count) {
      foot =
        `改动 ${d.count} 点，区间 [${d.first}, ${d.last}] · 有效包数 ${res.active_len}` +
        ` · 首包 ${fmtMs(f0)} → ${fmtMs(f1)} ms · 末包 ${fmtMs(t0)} → ${fmtMs(t1)} ms`;
      if (opText) foot += ` · ${opText}`;
    } else if (notes.length) {
      foot = '序列未发生变化';
    } else {
      foot = '该参数下序列未发生变化（样本有效长度可能短于作用区间）';
    }
    if (res.pred) {
      const tag = res.pred.y0 === res.pred.y1 ? '标签不变' : '标签翻转';
      foot += ` · ${primaryModel()} 预测 ${res.pred.y0}→${res.pred.y1}（${res.pred.p0.toFixed(3)}→${res.pred.p1.toFixed(3)}）${tag}`;
    }
    const invalid = res.monotonic_after === false;
    if (invalid) foot += ' · ⚠ 时间戳非单调（非法序列）';
    for (const note of notes) foot += ` · ${note}`;
    $('#waveFoot').textContent = foot;
    $('#waveFoot').classList.toggle(
      'warn',
      invalid || notes.length > 0 || (!!res.pred && res.pred.y0 !== res.pred.y1)
    );
  } catch (e) {
    if (!silent) toast(e.message, 'error');
  } finally {
    if (!silent) $('#btnPreview').disabled = false;
  }
}

/* ---------------- experiment ---------------- */

/** 清空结果面板（切换数据集时调用，避免展示上一次的结果）。 */
function clearResultPanel() {
  state.results.clear();
  state.order = [];
  state.jobId = null;
  $('#modelResults').innerHTML = '<div class="empty">尚未运行实验</div>';
  const cmp = $('#compareBox');
  cmp.innerHTML = '';
  cmp.hidden = true;
  $('#progress').hidden = true;
  $('#progressFill').style.width = '0%';
  $('#progressText').textContent = '0 / 0';
}

function resetResults(models) {
  state.results.clear();
  state.order = [];
  state.progress = { models: models.length, mIndex: 0, model: '', samplesTotal: 0, doneBase: 0 };
  const box = $('#modelResults');
  box.innerHTML = '';
  const cmp = $('#compareBox');
  cmp.innerHTML = '';
  cmp.hidden = true;
  $('#progress').hidden = false;
  $('#progressFill').style.width = '0%';
  $('#progressText').textContent = `0 / ${models.length} 模型`;
  updateProgress(0);
}

/** One collapsible result card per model, so the runs can be compared side by side. */
function makeModelCard(model) {
  const el = document.createElement('details');
  el.className = 'mcard';
  el.dataset.model = model;
  el.open = state.order.length === 1;

  const head = document.createElement('summary');
  const name = h('span', 'mname', model);
  const status = h('span', 'mstatus', '排队中');
  const bar = h('span', 'mminibar');
  const fill = h('i');
  bar.append(fill);
  const acc = h('span', 'macc', '—');
  head.append(name, status, bar, acc);

  const body = h('div', 'mbody');
  const kpis = h('div', 'summary');
  kpis.innerHTML = '<div class="empty">等待中…</div>';
  const grid = h('div', 'classgrid');
  const th = h('div', 'table-head');
  th.append(h('span', null, '逐条结果'));
  const cnt = h('span', 'muted', '0 条');
  th.append(cnt);
  const wrap = h('div', 'table-wrap');
  const table = document.createElement('table');
  table.innerHTML =
    '<thead><tr><th>#</th><th>真实</th><th>原预测</th><th>新预测</th><th>置信度</th><th>结果</th><th>耗时</th></tr></thead>';
  const tbody = h('tbody');
  table.append(tbody);
  wrap.append(table);
  body.append(kpis, grid, th, wrap);

  el.append(head, body);
  $('#modelResults').append(el);
  return { el, status, fill, acc, kpis, grid, tbody, cnt };
}

function updateProgress(liveDone) {
  const p = state.progress;
  const total = p.samplesTotal;
  const done = Math.min(total, p.doneBase + liveDone);
  $('#progressFill').style.width = total ? `${(done / total) * 100}%` : '0%';
  $('#progressText').textContent = `${p.model ? `${p.model} · ` : ''}${done} / ${total} 条 · 模型 ${Math.min(
    p.mIndex + 1,
    p.models
  )}/${p.models}`;
}

function rowNode(r) {
  const tr = document.createElement('tr');
  if (r.flipped) tr.className = 'flip';
  tr.innerHTML = `
    <td class="mono">#${r.index}</td>
    <td class="mono">${r.y}</td>
    <td class="mono">${r.y0}</td>
    <td class="mono ${r.flipped ? 'warn' : ''}">${r.y1}</td>
    <td class="mono">${r.p0.toFixed(3)} → ${r.p1.toFixed(3)}</td>
    <td class="${r.hit1 ? 'ok' : 'bad'}">${r.hit1 ? '✓' : '✗'}</td>
    <td class="mono muted">${r.ms.toFixed(0)}ms</td>`;
  return tr;
}

function appendRow(model, r) {
  const res = state.results.get(model);
  if (!res) return;
  res.rows.push(r);
  res.count += 1;
  if (res.ui) {
    res.ui.cnt.textContent = `${res.count} 条`;
    if (!state.onlyFlips || r.flipped) res.ui.tbody.append(rowNode(r));
  }
}

function rerenderTables() {
  for (const res of state.results.values()) {
    if (!res.ui) continue;
    res.ui.tbody.innerHTML = '';
    for (const r of res.rows) {
      if (state.onlyFlips && !r.flipped) continue;
      res.ui.tbody.append(rowNode(r));
    }
  }
}

function card(label, value, sub, cls = '') {
  const c = h('div', `kpi ${cls}`);
  c.append(h('div', 'kpi-label', label), h('div', 'kpi-value', value));
  if (sub) c.append(h('div', 'kpi-sub', sub));
  return c;
}

function pct(v) {
  return `${(v * 100).toFixed(1)}%`;
}

function renderSummaryInto(box, s) {
  box.innerHTML = '';
  const delta = s.acc_after - s.acc_before;
  const cls = delta < 0 ? 'bad' : delta > 0 ? 'ok' : '';
  box.append(
    card('准确率', `${pct(s.acc_before)} → ${pct(s.acc_after)}`, `变化 ${(delta * 100).toFixed(1)} pt`, cls),
    card('标签翻转', `${s.flips}`, `判错 ${s.wrong_after} / ${s.n}`),
    card('置信度', `-${(s.conf_drop * 100).toFixed(1)} pt`, `margin -${(s.margin_drop * 100).toFixed(1)} pt`),
    card('耗时', `${s.elapsed}s`, `${s.ms_per_sample} ms/条 · seed ${s.seed}`)
  );
  if (s.notes && s.notes.length) {
    const box2 = h('div', 'summary-notes');
    for (const note of s.notes) box2.append(h('div', null, `⚠ ${note}`));
    box.append(box2);
  }
}

function renderClassGridInto(grid, perClass) {
  grid.innerHTML = '';
  if (!perClass || !perClass.length) return;
  grid.append(h('div', 'cg-title', '按类别准确率（扰动后，颜色越红下降越多）'));
  const wrap = h('div', 'cg-grid');
  for (const c of perClass) {
    const cell = h('div', 'cg-cell');
    const drop = c.before - c.after;
    if (drop > 0.001) cell.classList.add('dropped');
    cell.style.setProperty('--drop', String(Math.min(1, drop / 1.0)));
    cell.title = `类别 ${c.label}｜n=${c.n}｜${pct(c.before)} → ${pct(c.after)}`;
    cell.textContent = String(c.label);
    wrap.append(cell);
  }
  grid.append(wrap);
}

async function run() {
  if (state.running) return;
  const specs = collectOps();
  if (!enabledOps().length) {
    toast('至少启用一个算子', 'warn');
    return;
  }
  const models = [...state.pickedModels];
  if (!models.length) {
    toast('请至少选择一个模型', 'warn');
    return;
  }
  const selected = [...state.selected];
  const all = selected.length === state.meta.n;
  if (!selected.length) {
    toast('请先选择样本，或点击「全量」', 'warn');
    return;
  }
  const nSamples = all ? state.meta.n : selected.length;
  if (nSamples * models.length > 40) {
    const est = Math.ceil((nSamples * models.length * 0.7) / 60);
    const scope =
      models.length > 1
        ? `${nSamples} 条样本 × ${models.length} 个模型（共 ${nSamples * models.length} 次推理）`
        : `${nSamples} 条样本`;
    if (!confirm(`将对 ${scope} 运行，预计约 ${est} 分钟，继续？`)) return;
  }

  state.running = true;
  state.cancelled = false;
  resetResults(models);
  state.progress.samplesTotal = nSamples * models.length;
  $('#btnCancel').hidden = false;
  $('#btnRun').disabled = true;

  const seed = Number($('#seedInput').value);
  const batch = Number($('#batchSelect').value);
  $('#datasetSelect').disabled = true;
  $('#modelBtn').disabled = true;

  for (let i = 0; i < models.length; i++) {
    if (state.cancelled) break;
    const model = models[i];
    state.order.push(model);
    const ui = makeModelCard(model);
    state.results.set(model, { rows: [], summary: null, count: 0, ui, status: 'running' });
    state.progress.mIndex = i;
    state.progress.model = model;
    ui.status.textContent = '启动中…';
    updateProgress(0);

    try {
      const { job_id, total } = await api.experiment({
        dataset: state.dataset,
        model,
        ops: specs,
        seed,
        batch,
        ...(all ? { all: true } : { indices: selected }),
      });
      state.jobId = job_id;
      ui.status.textContent = `0 / ${total}`;
      await streamModel(job_id, model, total);
    } catch (e) {
      const res = state.results.get(model);
      res.status = 'error';
      ui.status.textContent = '失败';
      ui.kpis.innerHTML = `<div class="empty bad">${e.message}</div>`;
      toast(`${model}: ${e.message}`, 'error');
    }

    const res = state.results.get(model);
    state.progress.doneBase += res.rows.length;
    updateProgress(0);
  }

  finishRun();
}

/** Stream one job and resolve once it settles; each model contributes its own card. */
function streamModel(jobId, model, total) {
  const res = state.results.get(model);
  const ui = res.ui;
  return new Promise((resolve) => {
    let settled = false;
    const finish = (status) => {
      if (settled) return;
      settled = true;
      res.status = status;
      state.progress.model = model;
      resolve(status);
    };
    state.stream = api.stream(jobId, {
      start: (m) => {
        ui.status.textContent = `0 / ${m.total}`;
        if (!m.baseline_cached) toast(`${model} 基线未缓存，本次会额外计算原始预测`, 'warn');
      },
      sample: (m) => appendRow(model, m.row),
      progress: (m) => {
        ui.status.textContent = `${m.done} / ${m.total} · ${Math.round(m.eta_seconds)}s`;
        ui.fill.style.width = `${(m.done / m.total) * 100}%`;
        updateProgress(m.done);
      },
      done: (m) => {
        res.summary = m.summary;
        ui.status.textContent = `完成 ${m.summary.n} 条`;
        ui.fill.style.width = '100%';
        ui.acc.textContent = `${pct(m.summary.acc_before)} → ${pct(m.summary.acc_after)}`;
        renderSummaryInto(ui.kpis, m.summary);
        renderClassGridInto(ui.grid, m.summary.per_class);
        updateProgress(m.summary.n);
        renderCompare();
        finish('done');
      },
      cancelled: (m) => {
        ui.status.textContent = `已中止 · ${m.done}/${m.total}`;
        ui.kpis.innerHTML = `<div class="empty warn">已中止，完成 ${m.done} / ${m.total} 条</div>`;
        finish('cancelled');
      },
      error: (m) => {
        ui.status.textContent = '失败';
        ui.kpis.innerHTML = `<div class="empty bad">${m.message}</div>`;
        toast(`${model}: ${m.message}`, 'error');
        finish('error');
      },
      onerror: () => {
        if (state.running) {
          toast(`${model} 结果流已断开`, 'error');
          finish('error');
        }
      },
    });
  });
}

/** Compact side-by-side comparison of every finished model. */
function renderCompare() {
  const rows = state.order
    .map((m) => ({ model: m, s: state.results.get(m)?.summary }))
    .filter((r) => r.s && r.s.n);
  const box = $('#compareBox');
  if (!rows.length) {
    box.hidden = true;
    box.innerHTML = '';
    return;
  }
  box.hidden = false;
  box.innerHTML = '';
  box.append(h('div', 'cg-title', '模型对比（点击下方模型卡片查看逐条结果）'));
  const table = document.createElement('table');
  table.className = 'cmp';
  table.innerHTML =
    '<thead><tr><th>模型</th><th>准确率（前 → 后）</th><th>Δ</th><th>翻转</th><th>判错</th><th>置信度↓</th><th>耗时</th></tr></thead>';
  const tb = h('tbody');
  const best = Math.max(...rows.map((r) => r.s.acc_after));
  const worst = Math.min(...rows.map((r) => r.s.acc_after));
  for (const { model, s } of rows) {
    const d = s.acc_after - s.acc_before;
    const tr = document.createElement('tr');
    if (rows.length > 1 && s.acc_after === best) tr.classList.add('cmp-best');
    else if (rows.length > 1 && s.acc_after === worst) tr.classList.add('cmp-worst');
    const cells = [
      ['mono', model, ''],
      ['mono', `${pct(s.acc_before)} → ${pct(s.acc_after)}`, ''],
      ['mono', `${d >= 0 ? '+' : ''}${(d * 100).toFixed(1)}pt`, d < 0 ? 'bad' : d > 0 ? 'ok' : ''],
      ['mono', String(s.flips), ''],
      ['mono', `${s.wrong_after} / ${s.n}`, ''],
      ['mono', `-${(s.conf_drop * 100).toFixed(1)}pt`, ''],
      ['mono muted', `${s.elapsed}s`, ''],
    ];
    for (const [cls, text, extra] of cells) {
      tr.append(h('td', extra ? `${cls} ${extra}` : cls, text));
    }
    tr.title = '点击查看该模型的逐条结果';
    tr.addEventListener('click', () => {
      const cardEl = document.querySelector(`.mcard[data-model="${model}"]`);
      if (cardEl) {
        cardEl.open = true;
        cardEl.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
      }
    });
    tb.append(tr);
  }
  table.append(tb);
  box.append(table);
}

function finishRun() {
  state.running = false;
  $('#datasetSelect').disabled = false;
  $('#modelBtn').disabled = false;
  $('#btnCancel').hidden = true;
  $('#btnRun').disabled = false;
  if (state.stream) {
    state.stream.close();
    state.stream = null;
  }
}

/* ---------------- boot ---------------- */

async function refreshMeta() {
  const meta = await api.meta(state.dataset); // 数据集统计（模型参数留空，用服务端默认）
  state.meta = meta;
  $('#metaChip').textContent =
    `${meta.n} 样本 · ${meta.dim} 维 · ${meta.classes} 类` + (meta.balanced ? ' · 均衡' : '');
  $('#btnSelectAllData').textContent = `全量 ${meta.n}`;
  await refreshModelMetas();
  return meta;
}

/** 已选模型各自的基线准确率，用于下拉项与基线 chip 提示。 */
async function refreshModelMetas() {
  const ids = [...state.pickedModels];
  const metas = await Promise.all(ids.map((m) => api.meta(state.dataset, m).catch(() => null)));
  ids.forEach((m, i) => {
    const r = metas[i];
    state.modelMeta[m] = r
      ? { baseline_acc: r.baseline_acc, baseline_cached: r.baseline_cached }
      : null;
  });
  renderBaselineChip();
  renderModelPicker();
}

function renderBaselineChip() {
  const chip = $('#baselineChip');
  const ids = state.pickedModels;
  if (!ids.length) {
    chip.textContent = '基线 --';
    chip.classList.add('warn');
    chip.title = '未选择模型';
    return;
  }
  const cached = ids.filter((m) => state.modelMeta[m]?.baseline_cached).length;
  chip.textContent = `基线缓存 ${cached}/${ids.length}`;
  chip.classList.toggle('warn', cached < ids.length);
  chip.title = ids
    .map((m) => {
      const a = state.modelMeta[m]?.baseline_acc;
      return `${m}：${a == null ? '未缓存' : pct(a)}`;
    })
    .join('\n');
}

function renderModelPicker() {
  const list = $('#modelList');
  list.innerHTML = '';
  for (const m of state.models) {
    const row = h('label', `mselect-item${m.ready ? '' : ' disabled'}`);
    row.dataset.id = m.id;
    const cb = h('input');
    cb.type = 'checkbox';
    cb.checked = state.pickedModels.includes(m.id);
    cb.disabled = !m.ready;
    cb.addEventListener('change', () => toggleModel(m.id, cb.checked));
    row.append(cb, h('span', 'mname', m.id));
    const acc = h('span', 'macc');
    const mm = state.modelMeta[m.id];
    if (!m.ready) acc.textContent = '未就绪';
    else if (mm) acc.textContent = mm.baseline_acc == null ? '基线未缓存' : `基线 ${pct(mm.baseline_acc)}`;
    row.append(acc);
    list.append(row);
  }
}

function updateModelButton() {
  const ids = state.pickedModels;
  const btn = $('#modelBtn');
  $('#modelBtnText').textContent = !ids.length
    ? '未选模型'
    : ids.length === 1
      ? ids[0]
      : `${ids.length} 个模型`;
  btn.classList.toggle('warn', !ids.length);
  btn.title = ids.length ? ids.join(', ') : '请至少选择一个模型';
}

async function toggleModel(id, on) {
  if (on) {
    if (!state.pickedModels.includes(id)) state.pickedModels.push(id);
  } else {
    state.pickedModels = state.pickedModels.filter((m) => m !== id);
  }
  updateModelButton();
  updateSelCount();
  if (on && !state.modelMeta[id]) {
    let mm = null;
    try {
      const r = await api.meta(state.dataset, id);
      mm = { baseline_acc: r.baseline_acc, baseline_cached: r.baseline_cached };
    } catch {
      mm = null;
    }
    state.modelMeta[id] = mm;
    const label = document.querySelector(`.mselect-item[data-id="${id}"] .macc`);
    if (label) {
      label.textContent = !mm ? '' : mm.baseline_acc == null ? '基线未缓存' : `基线 ${pct(mm.baseline_acc)}`;
    }
  }
  renderBaselineChip();
  if (primaryModel()) {
    clearTimeout(state.previewTimer);
    doPreview(false, true);
  }
}

async function loadDataset(name) {
  state.dataset = name;
  $('#datasetSelect').value = name;
  if (!state.running) clearResultPanel();
  state.samples = (await api.samples(name, 0, 2000)).items;
  state.filtered = state.samples;
  state.selected.clear();
  state.modelMeta = {};
  state.previewData = null;
  const meta = await refreshMeta();

  const lf = $('#labelFilter');
  lf.innerHTML = '<option value="">全部类别</option>';
  for (let c = meta.class_min; c <= meta.class_max; c++) {
    const o = h('option', null, `类别 ${c}`);
    o.value = String(c);
    lf.append(o);
  }
  if (meta.n > state.samples.length) {
    toast(`样本较多，列表仅加载前 ${state.samples.length} 条；全量运行仍覆盖全部 ${meta.n} 条`, 'warn');
  }
  renderSamples();
  if (state.samples.length) setFocus(state.samples[0].index);
}

async function loadModels() {
  const res = await api.models();
  state.models = res.items;
  const usable = res.items.filter((m) => m.ready).map((m) => m.id);
  if (!usable.length) throw new Error('没有可用的模型，请把 model.onnx 放到 models/<名称>/ 下');
  const def = usable.includes(res.default) ? res.default : usable[0];
  state.pickedModels = [def];
  renderModelPicker();
  updateModelButton();
}

async function boot() {
  try {
    const [dsList, opList] = await Promise.all([api.datasets(), api.ops()]);
    state.ops = opList.items;
    await loadModels();
    const sel = $('#datasetSelect');
    for (const d of dsList.items) {
      const o = h('option', null, d.name);
      o.value = d.name;
      sel.append(o);
    }
    sel.value = dsList.default || dsList.items[0]?.name;
    renderOps();
    await loadDataset(sel.value);
  } catch (e) {
    toast(`初始化失败：${e.message}`, 'error');
    return;
  }

  /* 模型多选下拉 */
  const picker = $('#modelPicker');
  const pop = $('#modelPop');
  const closePop = () => (pop.hidden = true);
  $('#modelBtn').addEventListener('click', (e) => {
    e.stopPropagation();
    pop.hidden = !pop.hidden;
  });
  document.addEventListener('click', (e) => {
    if (!pop.hidden && !picker.contains(e.target)) closePop();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closePop();
  });
  $('#btnModelsAll').addEventListener('click', async () => {
    const usable = state.models.filter((m) => m.ready).map((m) => m.id);
    state.pickedModels = usable;
    updateModelButton();
    updateSelCount();
    await refreshModelMetas();
    if (primaryModel()) {
      clearTimeout(state.previewTimer);
      doPreview(false, true);
    }
  });
  $('#btnModelsNone').addEventListener('click', () => {
    state.pickedModels = [];
    updateModelButton();
    updateSelCount();
    renderModelPicker();
    renderBaselineChip();
  });

  $('#datasetSelect').addEventListener('change', async (e) => {
    try {
      await loadDataset(e.target.value);
    } catch (err) {
      toast(err.message, 'error');
    }
  });

  /* 跳到「同类分析」页：带上当前数据集 / 模型 / 扰动配置 */
  $('#btnClassAnalysis').addEventListener('click', () => {
    const payload = {
      dataset: state.dataset,
      model: primaryModel(),
      ops: collectOps(),
      seed: Number($('#seedInput').value),
      batch: Number($('#batchSelect').value),
    };
    try {
      sessionStorage.setItem('classAnalysisPayload', JSON.stringify(payload));
    } catch {
      /* 隐私模式下写不进去，退回默认配置 */
    }
    location.href = `/analysis?dataset=${encodeURIComponent(state.dataset)}`;
  });

  $('#btnPreview').addEventListener('click', () => {
    clearTimeout(state.previewTimer);
    doPreview(false, false);
  });
  $('#btnReset').addEventListener('click', () => {
    resetConfig();
    clearTimeout(state.previewTimer);
    doPreview(false, false);
    toast('配置已初始化，数据回到原始状态');
  });
  $('#btnTest').addEventListener('click', () => {
    clearTimeout(state.previewTimer);
    doPreview(true, false);
  });
  $('#btnRun').addEventListener('click', run);
  $('#btnCancel').addEventListener('click', async () => {
    state.cancelled = true;
    if (state.jobId) await api.cancel(state.jobId).catch(() => {});
  });

  $('#btnSelectAll').addEventListener('click', () => {
    state.filtered.forEach((s) => state.selected.add(s.index));
    renderSamples();
  });
  $('#btnClear').addEventListener('click', () => {
    state.selected.clear();
    renderSamples();
  });
  $('#btnSelectAllData').addEventListener('click', () => {
    for (let i = 0; i < state.meta.n; i++) state.selected.add(i);
    toast(`已选中全部 ${state.meta.n} 条，点击「开始实验」运行`, 'warn');
    updateSelCount();
  });

  $('#labelFilter').addEventListener('change', (e) => {
    const v = e.target.value;
    state.filtered = v === '' ? state.samples : state.samples.filter((s) => String(s.label) === v);
    renderSamples();
  });

  $('#indexSearch').addEventListener('input', (e) => {
    const q = e.target.value.trim().replace(/^#/, '');
    state.filtered = q === '' ? state.samples : state.samples.filter((s) => String(s.index).includes(q));
    renderSamples();
  });
  $('#indexSearch').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      const q = Number(e.target.value.trim().replace(/^#/, ''));
      if (Number.isInteger(q) && q >= 0 && q < state.meta.n) {
        e.target.value = '';
        state.filtered = state.samples;
        renderSamples();
        setFocus(q);
      }
    }
  });

  $('#onlyFlips').addEventListener('change', (e) => {
    state.onlyFlips = e.target.checked;
    rerenderTables();
  });

  const canvas = $('#waveCanvas');
  new ResizeObserver(() => {
    if (state.previewData) {
      const p = state.previewData;
      drawWaveform(canvas, p.x, p.identity ? null : p.x2, state.waveOpts || {});
    }
  }).observe(canvas);
}

boot();
