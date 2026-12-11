const COL = {
  orig: 'rgba(139, 152, 176, 0.9)',
  pert: '#4ea3ff',
  axis: 'rgba(38, 49, 70, 0.9)',
  grid: 'rgba(38, 49, 70, 0.5)',
  boundary: 'rgba(245, 196, 81, 0.55)',
  boundaryText: 'rgba(245, 196, 81, 0.8)',
  text: '#6f7d95',
  arrow: 'rgba(78, 163, 255, 0.95)',
};

// 1-2-5 风格的“整齐”刻度，避免拖滑块时坐标轴每帧抖动
const NICE = [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10];

function niceCeil(v) {
  if (!(v > 0)) return 1;
  const exp = Math.floor(Math.log10(v));
  const base = Math.pow(10, exp);
  for (const m of NICE) {
    if (v <= m * base + 1e-9) return m * base;
  }
  return 10 * base;
}

function maxAbs(arr) {
  let m = 0;
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i] < 0 ? -arr[i] : arr[i];
    if (v > m) m = v;
  }
  return m;
}

/**
 * 首包时间戳 = 最小非零 |v|。因为 |x| 单调不减，最小值就是首包，不受截断/注入导致的
 * 索引位移影响（比“数组里第一个非零”稳）。0 是补零标记，跳过。
 */
export function firstTime(arr) {
  let m = Infinity;
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i] < 0 ? -arr[i] : arr[i];
    if (v > 0 && v < m) m = v;
  }
  return m === Infinity ? 0 : m;
}

/** 末个有效包的时间戳，也就是这条流的时间跨度。 */
export function lastTime(arr) {
  return maxAbs(arr);
}

export function fmtMs(v) {
  if (v >= 10) return v.toFixed(0);
  if (v >= 1) return v.toFixed(1);
  return v.toFixed(2);
}

function drawArrow(ctx, x0, x1, y, label) {
  const dir = x1 >= x0 ? 1 : -1;
  ctx.strokeStyle = COL.arrow;
  ctx.fillStyle = COL.arrow;
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(x0, y);
  ctx.lineTo(x1, y);
  ctx.stroke();
  for (const [x, d] of [
    [x1, dir],
    [x0, -dir],
  ]) {
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x - d * 5, y - 3.5);
    ctx.lineTo(x - d * 5, y + 3.5);
    ctx.closePath();
    ctx.fill();
  }
  // 标签放在箭头上方，带底色，避免和密集的包序列混在一起
  tagText(ctx, label, (x0 + x1) / 2, y - 13, 'center', COL.arrow);
}

/** 带底色的短标签，保证压在高密度序列上也能看清。 */
function tagText(ctx, text, x, y, align, color) {
  ctx.font = '10px ui-monospace, Consolas, monospace';
  ctx.textAlign = align;
  ctx.textBaseline = 'top';
  const tw = ctx.measureText(text).width;
  const left = align === 'right' ? x - tw - 3 : align === 'center' ? x - tw / 2 - 3 : x - 3;
  ctx.fillStyle = 'rgba(11, 16, 24, 0.88)';
  ctx.fillRect(left, y - 1, tw + 6, 13);
  ctx.fillStyle = color;
  ctx.fillText(text, x, y);
}

/**
 * 包序列图：横轴是时间戳（ms），纵轴是方向（±1）。
 * 序列元素是 ±t，|v| 给出时间、符号给出方向。
 *
 * 两条序列共用同一条绝对时间轴，轴上限取两者末包的较大值并向上取到整齐刻度：
 * - 负向平移 / 缩放 / 抖动时轴不变，扰动后的序列会明显横移或散开；
 * - 正向平移让轴变长时，用虚线标出「原始末包」的位置，避免误以为原始序列在往左走；
 * - 传入 opts.shift（实际施加的平移量，ms）时，在顶部画出位移箭头，长短与轴同比例。
 */
export function drawWaveform(canvas, orig, pert, opts = {}) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(80, Math.floor(rect.width));
  const h = Math.max(60, Math.floor(rect.height));
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  if (!orig || !orig.length) return;

  const padL = 34;
  const padR = 12;
  const padT = 10;
  const padB = 18;
  const iw = w - padL - padR;
  const ih = h - padT - padB;
  const mid = padT + ih / 2;
  const halfH = ih / 2 - 5;

  const hasPert = !!pert && pert.length === orig.length;
  const endOrig = maxAbs(orig);
  const endPert = hasPert ? maxAbs(pert) : 0;
  const span = Math.max(endOrig, endPert, 1e-6);
  const tmax = niceCeil(span * 1.02);

  const px = (t) => padL + (t / tmax) * iw;
  const py = (d) => mid - d * halfH;

  // --- 网格与刻度 ---
  ctx.font = '10px ui-monospace, Consolas, monospace';
  ctx.textBaseline = 'top';
  ctx.lineWidth = 1;
  ctx.strokeStyle = COL.grid;
  for (const f of [0, 0.25, 0.5, 0.75, 1]) {
    const x = Math.round(padL + f * iw) + 0.5;
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, padT + ih);
    ctx.stroke();
  }

  // --- 0 轴 ---
  ctx.strokeStyle = COL.axis;
  ctx.beginPath();
  ctx.moveTo(padL, Math.round(mid) + 0.5);
  ctx.lineTo(padL + iw, Math.round(mid) + 0.5);
  ctx.stroke();

  // --- 原始末包位置（只有扰动把轴明显撑长时才需要）---
  const showBoundary = hasPert && endPert > endOrig + 1e-6 && px(endPert) - px(endOrig) >= 3;

  // --- 包序列 ---
  const drawTicks = (arr, color, width, alpha) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.globalAlpha = alpha;
    ctx.beginPath();
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      if (v === 0) continue; // padding，或落在 t=0 上丢掉方向的包
      const x = Math.round(px(Math.abs(v))) + 0.5;
      ctx.moveTo(x, mid);
      ctx.lineTo(x, v > 0 ? py(1) : py(-1));
    }
    ctx.stroke();
    ctx.globalAlpha = 1;
  };

  drawTicks(orig, COL.orig, 1.4, 0.85);
  if (hasPert) drawTicks(pert, COL.pert, 1, 0.85);

  // 虚线画在序列之上，高密度时也能看见
  if (showBoundary) {
    const x = Math.round(px(endOrig)) + 0.5;
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = COL.boundary;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, padT + ih);
    ctx.stroke();
    ctx.restore();
    const right = x > padL + iw * 0.72;
    // 放在虚线下端，避开顶部的位移箭头
    tagText(
      ctx,
      '原始末包',
      x + (right ? -3 : 3),
      padT + ih - 13,
      right ? 'right' : 'left',
      COL.boundaryText
    );
  }

  // --- 平移位移箭头（只有 shift 会给这个值）---
  if (hasPert && typeof opts.shift === 'number' && Math.abs(opts.shift) >= 0.5) {
    const x0 = px(firstTime(orig));
    const x1 = px(firstTime(pert));
    if (Math.abs(x1 - x0) >= 8) {
      const txt = `${opts.shift > 0 ? '+' : ''}${fmtMs(Math.abs(opts.shift))} ms`;
      drawArrow(ctx, x0, x1, padT + 5, txt);
    }
  }

  // --- 左侧方向刻度 ---
  ctx.fillStyle = COL.text;
  ctx.font = '10px ui-monospace, Consolas, monospace';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillText('+1', 6, py(1));
  ctx.fillText('-1', 6, py(-1));

  // --- 时间刻度 ---
  ctx.textBaseline = 'top';
  ctx.fillText('0 ms', padL, h - padB + 4);
  ctx.textAlign = 'center';
  ctx.fillText(fmtMs(tmax / 2), padL + iw / 2, h - padB + 4);
  ctx.textAlign = 'right';
  ctx.fillText(`${fmtMs(tmax)} ms`, padL + iw, h - padB + 4);
}
