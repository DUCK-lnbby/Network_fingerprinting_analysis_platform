async function jget(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `HTTP ${r.status}`);
  return r.json();
}

async function jpost(url, body) {
  const r = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `HTTP ${r.status}`);
  return r.json();
}

export const api = {
  models: () => jget('/api/models'),
  datasets: () => jget('/api/datasets'),
  meta: (name, model) =>
    jget(
      `/api/dataset/meta?name=${encodeURIComponent(name)}` +
        (model ? `&model=${encodeURIComponent(model)}` : '')
    ),
  samples: (name, offset = 0, limit = 2000) =>
    jget(`/api/samples?name=${encodeURIComponent(name)}&offset=${offset}&limit=${limit}`),
  ops: () => jget('/api/ops'),
  preview: (body) => jpost('/api/perturb/preview', body),
  experiment: (body) => jpost('/api/experiment', body),
  cancel: (id) => jpost(`/api/experiment/${id}/cancel`, {}),

  stream(jobId, handlers) {
    const es = new EventSource(`/api/experiment/${jobId}/stream`);
    es.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      const fn = handlers[msg.type];
      if (fn) fn(msg);
      if (msg.type === 'done' || msg.type === 'error' || msg.type === 'cancelled') es.close();
    };
    es.onerror = () => {
      es.close();
      handlers.onerror?.();
    };
    return es;
  },
};
