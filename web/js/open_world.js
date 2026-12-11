import { api } from './api.js';

const $ = (sel, root = document) => root.querySelector(sel);

function h(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
}

const state = {
  datasets: [],
  models: [],
  operators: [],
  selectedModels: new Set(),
};

let planReady = false;

function setToast(message, kind = '') {
  let box = $('#toast');
  if (!box) {
    box = h('div', 'toast');
    box.id = 'toast';
    document.body.append(box);
  }
  box.className = `toast show ${kind}`;
  box.textContent = message;
  clearTimeout(setToast.timer);
  setToast.timer = setTimeout(() => (box.className = 'toast'), 3600);
}

function fillDatasetSelect(select, selected) {
  select.replaceChildren();
  for (const dataset of state.datasets) {
    const option = h('option', null, `${dataset.name}.npz`);
    option.value = dataset.name;
    select.append(option);
  }
  if (state.datasets.some((dataset) => dataset.name === selected)) select.value = selected;
}

function preferredClosedDataset() {
  return state.datasets.find((dataset) => dataset.name.toLowerCase() === 'test')?.name
    || state.datasets.find((dataset) => dataset.name.toLowerCase() === '100acc')?.name
    || state.datasets[0]?.name
    || '';
}

function renderModels() {
  const container = $('#modelOptions');
  container.replaceChildren();
  const readyModels = state.models.filter((model) => model.ready);
  if (!readyModels.length) {
    container.append(h('div', 'ow-empty-state', '没有可用模型，请先放入已就绪的 ONNX 模型。'));
    return;
  }
  for (const model of readyModels) {
    const label = h('label', 'ow-model-option');
    const input = h('input');
    input.type = 'checkbox';
    input.value = model.id;
    input.checked = state.selectedModels.has(model.id);
    input.addEventListener('change', () => {
      invalidatePlan();
      if (input.checked) state.selectedModels.add(model.id);
      else state.selectedModels.delete(model.id);
      updateSummary();
    });
    const content = h('span', 'ow-model-copy');
    content.append(h('b', null, model.id), h('small', null, model.manifest?.num_classes
      ? `${model.manifest.num_classes} 个输出类别`
      : 'ONNX 模型已就绪'));
    label.append(input, content, h('span', 'ow-model-ready', 'READY'));
    container.append(label);
  }
}

function renderOperators() {
  const container = $('#operatorOptions');
  container.replaceChildren();
  if (!state.operators.length) {
    container.append(h('div', 'ow-empty-state', '当前没有可用算子。'));
    return;
  }

  for (const operator of state.operators) {
    const card = h('article', 'ow-operator-card');
    const head = h('label', 'ow-operator-head');
    const enabled = h('input');
    enabled.type = 'checkbox';
    enabled.className = 'ow-op-enabled';
    enabled.dataset.op = operator.name;
    const title = h('span', 'ow-operator-title');
    title.append(h('b', null, operator.label), h('code', null, operator.name));
    head.append(enabled, title);
    const desc = h('p', 'ow-operator-desc', operator.desc);
    const params = h('div', 'ow-operator-params');

    for (const param of operator.params || []) {
      const row = h('label', 'ow-param-row');
      row.append(h('span', 'ow-param-name', param.label));
      if (param.type === 'select') {
        const select = h('select', 'ow-param-input');
        select.dataset.key = param.key;
        for (const choice of param.options || []) {
          const option = h('option', null, choice.label);
          option.value = choice.value;
          option.selected = choice.value === param.default;
          select.append(option);
        }
        row.append(select);
      } else {
        const range = h('input', 'ow-param-range');
        range.type = 'range';
        range.dataset.key = param.key;
        range.min = param.min ?? 0;
        range.max = param.max ?? 1;
        range.step = param.step ?? 1;
        range.value = param.default;
        const output = h('output', 'ow-param-value', `${param.default}${param.unit || ''}`);
        range.addEventListener('input', () => {
          output.textContent = `${range.value}${param.unit || ''}`;
        });
        row.append(range, output);
      }
      params.append(row);
    }

    enabled.addEventListener('change', () => card.classList.toggle('enabled', enabled.checked));
    card.append(head, desc, params);
    container.append(card);
  }
}

function updateSummary() {
  const known = $('#knownDataset').value || '—';
  const unknown = $('#unknownDataset').value || '—';
  const selectedOps = [...document.querySelectorAll('.ow-op-enabled:checked')];
  $('#summaryKnown').textContent = known ? `${known}.npz` : '—';
  $('#summaryUnknown').textContent = unknown ? `${unknown}.npz` : '—';
  $('#summaryModels').textContent = String(state.selectedModels.size);
  $('#summaryOps').textContent = String(selectedOps.length);
  $('#modelCount').textContent = `${state.selectedModels.size} 个已选`;

  const chips = $('#summaryChips');
  chips.replaceChildren();
  const labels = [
    ...[...state.selectedModels].map((model) => `模型 · ${model}`),
    ...selectedOps.map((input) => `算子 · ${state.operators.find((op) => op.name === input.dataset.op)?.label || input.dataset.op}`),
  ];
  if (!labels.length) chips.append(h('span', 'ow-empty-chip', '尚未选择模型或算子'));
  else for (const label of labels) chips.append(h('span', 'ow-config-chip', label));
}

function invalidatePlan() {
  if (!planReady) return;
  planReady = false;
  $('#planTableWrap').hidden = true;
  $('#planStatus').hidden = false;
  $('#planStatus').replaceChildren(
    h('div', 'ow-placeholder-icon', '↻'),
    h('b', null, '配置已更新，请重新生成方案'),
    h('span', null, '修改后的配置尚未纳入当前方案预览。'),
  );
}

function updateDatasetMeta(selectId, metaId) {
  const name = $(selectId).value;
  const target = $(metaId);
  target.replaceChildren(h('span', 'ow-meta-loading', '读取数据集信息…'));
  if (!name) return;

  api.meta(name).then((meta) => {
    if ($(selectId).value !== name) return;
    target.replaceChildren();
    const entries = [
      [`${meta.n.toLocaleString()}`, '样本'],
      [`${meta.classes}`, '类别'],
      [`${meta.dim}`, '序列长度'],
    ];
    for (const [value, label] of entries) {
      const item = h('span', 'ow-meta-item');
      item.append(h('b', null, value), h('small', null, label));
      target.append(item);
    }
  }).catch((error) => {
    if ($(selectId).value !== name) return;
    target.replaceChildren(h('span', 'ow-meta-error', `读取失败：${error.message}`));
  });
}

function collectOperators() {
  return [...document.querySelectorAll('.ow-operator-card')].flatMap((card) => {
    const enabled = $('.ow-op-enabled', card);
    if (!enabled.checked) return [];
    const params = {};
    for (const input of card.querySelectorAll('[data-key]')) {
      params[input.dataset.key] = input.tagName === 'SELECT' ? input.value : Number(input.value);
    }
    return [{ name: enabled.dataset.op, params }];
  });
}

function renderPlan() {
  const known = $('#knownDataset').value;
  const unknown = $('#unknownDataset').value;
  if (!known || !unknown) {
    setToast('请先选择闭世界与开放世界数据集。', 'warn');
    return;
  }
  if (known === unknown) {
    setToast('闭世界与开放世界数据集不能相同。', 'warn');
    return;
  }
  if (!state.selectedModels.size) {
    setToast('请至少选择一个已就绪模型。', 'warn');
    return;
  }

  const operators = collectOperators();
  const operatorSummary = operators.length
    ? operators.map((operator) => {
      const schema = state.operators.find((item) => item.name === operator.name);
      const params = Object.entries(operator.params).map(([key, value]) => {
        const param = schema?.params.find((item) => item.key === key);
        return `${param?.label || key} ${value}${param?.unit || ''}`;
      });
      return `${schema?.label || operator.name}${params.length ? ` (${params.join(', ')})` : ''}`;
    }).join(' / ')
    : '无扰动';
  const table = $('#planTable');
  table.replaceChildren();
  for (const model of state.selectedModels) {
    const row = document.createElement('tr');
    row.append(
      h('td', 'ow-table-model', model),
      h('td', null, `${known}.npz`),
      h('td', null, `${unknown}.npz`),
      h('td', null, operatorSummary),
      h('td', null, '待接入'),
    );
    table.append(row);
  }
  planReady = true;
  $('#planStatus').hidden = true;
  $('#planTableWrap').hidden = false;
  updateSummary();
  setToast(`方案已生成：${state.selectedModels.size} 个模型、${operators.length} 个算子；尚未执行推理。`);
}

function bind() {
  $('#knownDataset').addEventListener('change', () => {
    invalidatePlan();
    updateDatasetMeta('#knownDataset', '#knownMeta');
    updateSummary();
  });
  $('#unknownDataset').addEventListener('change', () => {
    invalidatePlan();
    updateDatasetMeta('#unknownDataset', '#unknownMeta');
    updateSummary();
  });
  $('#selectAllModels').addEventListener('click', () => {
    invalidatePlan();
    state.selectedModels = new Set(state.models.filter((model) => model.ready).map((model) => model.id));
    renderModels();
    updateSummary();
  });
  $('#clearModels').addEventListener('click', () => {
    invalidatePlan();
    state.selectedModels.clear();
    renderModels();
    updateSummary();
  });
  $('#operatorOptions').addEventListener('change', () => {
    invalidatePlan();
    updateSummary();
  });
  $('#operatorOptions').addEventListener('input', invalidatePlan);
  $('#seedInput').addEventListener('input', invalidatePlan);
  $('#preparePlan').addEventListener('click', renderPlan);
}

async function boot() {
  try {
    const [datasetResponse, modelResponse, operatorResponse] = await Promise.all([
      api.datasets(),
      api.models(),
      api.ops(),
    ]);
    state.datasets = datasetResponse.items;
    state.models = modelResponse.items;
    state.operators = operatorResponse.items;
    state.selectedModels = new Set(
      state.models.some((model) => model.ready && model.id === modelResponse.default)
        ? [modelResponse.default]
        : state.models.filter((model) => model.ready).slice(0, 1).map((model) => model.id),
    );

    fillDatasetSelect($('#knownDataset'), preferredClosedDataset());
    const openWorldDefault = state.datasets.find((dataset) => dataset.name !== $('#knownDataset').value)?.name || '';
    fillDatasetSelect($('#unknownDataset'), openWorldDefault);
    renderModels();
    renderOperators();
    bind();
    updateDatasetMeta('#knownDataset', '#knownMeta');
    updateDatasetMeta('#unknownDataset', '#unknownMeta');
    updateSummary();
  } catch (error) {
    setToast(`页面初始化失败：${error.message}`, 'error');
    $('#modelOptions').replaceChildren(h('div', 'ow-empty-state', '数据加载失败，请检查服务状态后刷新页面。'));
    $('#operatorOptions').replaceChildren(h('div', 'ow-empty-state', '数据加载失败，请检查服务状态后刷新页面。'));
  }
}

boot();
