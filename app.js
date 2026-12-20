/**
 * [INPUT]: browser DOM controls, local image files, Multinex and YOLO ONNX models
 * [OUTPUT]: four browser pages for enhancement, detection, experiment analysis, and video processing
 * [POS]: browser runtime for the static NightVision-X deployment. It keeps image and video pixels in memory.
 * [PROTOCOL]: Update this header on change, then check CLAUDE.md
 */
'use strict';

const $ = (selector) => document.querySelector(selector);
const state = {
  input: null,
  original: null,
  enhanced: null,
  lam: null,
  alpha: null,
  light: null,
  width: 0,
  height: 0,
  sessions: new Map(),
  videoFile: null,
  videoInputUrl: null,
  videoOutputUrl: null,
  analysisData: null,
};

const DEFAULT_PARAMETERS = Object.freeze({
  tauL: '0.15',
  tauH: '0.65',
  sigma: '15',
  confidence: '0.25',
});

const ANALYSIS_FIGURES = [
  ['fig_lol_methods.png', 'LOL-v1 方法指标'],
  ['fig_lol_time.png', 'LOL-v1 推理耗时'],
  ['fig_lol_qualitative.png', 'LOL-v1 定性对比'],
  ['fig_lol_v2real_methods.png', 'LOL-v2-real 方法指标'],
  ['fig_ablation.png', 'LAM 消融实验'],
  ['fig_exdark_ablation.png', 'ExDark 消融实验'],
  ['fig_exdark_mixed.png', 'ExDark 混合子集'],
  ['fig_map_ci.png', '检测 mAP 置信区间'],
  ['fig_exposure.png', '曝光探索'],
];

const MODEL_URLS = {
  enhance: new URL('models/multinex_dagger_noref.onnx', document.baseURI).href,
  detect: new URL('models/yolo26n.onnx', document.baseURI).href,
};
const COCO_TO_EXDARK = {
  0: 'People', 1: 'Bicycle', 2: 'Car', 3: 'Motorbike', 5: 'Bus', 8: 'Boat',
  15: 'Cat', 16: 'Dog', 39: 'Bottle', 41: 'Cup', 56: 'Chair', 60: 'Table',
};

if (window.ort) {
  ort.env.wasm.wasmPaths = new URL('vendor/ort/', document.baseURI).href;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
}

function setStatus(message, mode = 'ready') {
  $('#runtimeStatus').textContent = message;
  $('#statusDot').className = `status-dot ${mode === 'busy' ? 'busy' : mode === 'error' ? 'error' : ''}`;
}

function setProgress(message) {
  $('#progressNote').textContent = message;
}

function clamp(value, low = 0, high = 1) {
  return Math.min(high, Math.max(low, value));
}

function reflectIndex(index, length) {
  if (length <= 1) return 0;
  let value = index;
  while (value < 0 || value >= length) {
    value = value < 0 ? -value : 2 * length - 2 - value;
  }
  return value;
}

async function getSession(kind) {
  if (!window.ort) throw new Error('ONNX Runtime Web 未加载');
  if (!state.sessions.has(kind)) {
    const promise = ort.InferenceSession.create(MODEL_URLS[kind], {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    state.sessions.set(kind, promise);
  }
  return state.sessions.get(kind);
}

function imageFromSource(source) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error('图片读取失败'));
    image.src = source;
  });
}

async function loadFile(file) {
  if (!file || !file.type.startsWith('image/')) throw new Error('请选择图片文件');
  const url = URL.createObjectURL(file);
  try {
    state.input = await imageFromSource(url);
    state.inputName = file.name;
  } finally {
    URL.revokeObjectURL(url);
  }
  $('#fileNote').textContent = `${state.inputName} · ${state.input.naturalWidth} × ${state.input.naturalHeight}`;
  renderInputPreview();
  resetResults();
}

async function loadSample() {
  const response = await fetch('assets/example-lowlight.jpg');
  if (!response.ok) throw new Error('示例图读取失败');
  const blob = await response.blob();
  await loadFile(new File([blob], 'example-lowlight.jpg', { type: blob.type }));
}

function prepareImage(image, maxSide = 768) {
  const scale = Math.min(1, maxSide / Math.max(image.naturalWidth, image.naturalHeight));
  let width = Math.max(2, Math.round(image.naturalWidth * scale));
  let height = Math.max(2, Math.round(image.naturalHeight * scale));
  if (width % 2) width += 1;
  if (height % 2) height += 1;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  context.drawImage(image, 0, 0, width, height);
  const pixels = context.getImageData(0, 0, width, height).data;
  return { canvas, pixels, width, height };
}

function rgbaToRgb(pixels, width, height) {
  const size = width * height;
  const rgb = new Float32Array(size * 3);
  for (let i = 0; i < size; i += 1) {
    rgb[i] = pixels[i * 4] / 255;
    rgb[size + i] = pixels[i * 4 + 1] / 255;
    rgb[size * 2 + i] = pixels[i * 4 + 2] / 255;
  }
  return rgb;
}

function rgbToRgba(rgb, width, height) {
  const size = width * height;
  const pixels = new Uint8ClampedArray(size * 4);
  for (let i = 0; i < size; i += 1) {
    pixels[i * 4] = Math.round(clamp(rgb[i]) * 255);
    pixels[i * 4 + 1] = Math.round(clamp(rgb[size + i]) * 255);
    pixels[i * 4 + 2] = Math.round(clamp(rgb[size * 2 + i]) * 255);
    pixels[i * 4 + 3] = 255;
  }
  return pixels;
}

function renderRgb(canvas, rgb, width, height) {
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext('2d');
  context.putImageData(new ImageData(rgbToRgba(rgb, width, height), width, height), 0, 0);
}

function renderGray(canvas, values, width, height, invert = false) {
  const size = width * height;
  const pixels = new Uint8ClampedArray(size * 4);
  for (let i = 0; i < size; i += 1) {
    const value = Math.round(clamp(invert ? 1 - values[i] : values[i]) * 255);
    pixels[i * 4] = value;
    pixels[i * 4 + 1] = value;
    pixels[i * 4 + 2] = value;
    pixels[i * 4 + 3] = 255;
  }
  canvas.width = width;
  canvas.height = height;
  canvas.getContext('2d').putImageData(new ImageData(pixels, width, height), 0, 0);
}

function toTensor(rgb, width, height) {
  return new ort.Tensor('float32', rgb, [1, 3, height, width]);
}

async function inferEnhancement(rgb, width, height) {
  const session = await getSession('enhance');
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  const result = await session.run({ [inputName]: toTensor(rgb, width, height) });
  const tensor = result[outputName];
  const output = new Float32Array(tensor.data);
  // Match models.multinex.enhance(): clip the network output before LAM.
  for (let i = 0; i < output.length; i += 1) output[i] = clamp(output[i]);
  return output;
}

function luminance(rgb, width, height) {
  const size = width * height;
  const output = new Float32Array(size);
  for (let i = 0; i < size; i += 1) {
    output[i] = 0.299 * rgb[i] + 0.587 * rgb[size + i] + 0.114 * rgb[size * 2 + i];
  }
  return output;
}

function gaussianBlur(values, width, height, sigma) {
  if (sigma <= 0) return values.slice();
  const radius = Math.min(Math.max(1, Math.ceil(3 * sigma)), Math.min(width, height) - 1);
  const kernel = new Float32Array(radius * 2 + 1);
  let total = 0;
  for (let k = -radius; k <= radius; k += 1) {
    const value = Math.exp(-(k * k) / (2 * sigma * sigma));
    kernel[k + radius] = value;
    total += value;
  }
  for (let k = 0; k < kernel.length; k += 1) kernel[k] /= total;
  const horizontal = new Float32Array(width * height);
  const output = new Float32Array(width * height);
  for (let y = 0; y < height; y += 1) {
    const row = y * width;
    for (let x = 0; x < width; x += 1) {
      let sum = 0;
      for (let k = -radius; k <= radius; k += 1) {
        sum += values[row + reflectIndex(x + k, width)] * kernel[k + radius];
      }
      horizontal[row + x] = sum;
    }
  }
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let sum = 0;
      for (let k = -radius; k <= radius; k += 1) {
        sum += horizontal[reflectIndex(y + k, height) * width + x] * kernel[k + radius];
      }
      output[y * width + x] = sum;
    }
  }
  return output;
}

function lamFuse(input, enhanced, width, height, tauL, tauH, sigma) {
  if (tauH <= tauL) throw new Error('τh 必须大于 τl');
  const size = width * height;
  const y = luminance(input, width, height);
  const light = gaussianBlur(y, width, height, sigma);
  const alpha = new Float32Array(size);
  const lam = new Float32Array(size * 3);
  const denominator = tauH - tauL;
  let alphaSum = 0;
  for (let i = 0; i < size; i += 1) {
    const a = clamp((tauH - light[i]) / denominator);
    alpha[i] = a;
    alphaSum += a;
    lam[i] = a * enhanced[i] + (1 - a) * input[i];
    lam[size + i] = a * enhanced[size + i] + (1 - a) * input[size + i];
    lam[size * 2 + i] = a * enhanced[size * 2 + i] + (1 - a) * input[size * 2 + i];
  }
  return { lam, alpha, light, alphaMean: alphaSum / size };
}

function renderInputPreview() {
  if (!state.input) return;
  const prepared = prepareImage(state.input);
  state.width = prepared.width;
  state.height = prepared.height;
  state.original = rgbaToRgb(prepared.pixels, prepared.width, prepared.height);
  renderRgb($('#originalCanvas'), state.original, state.width, state.height);
  $('#metricSize').textContent = `${state.width} × ${state.height}`;
}

function resetResults() {
  state.enhanced = null;
  state.lam = null;
  state.alpha = null;
  state.light = null;
  for (const id of ['enhancedCanvas', 'lamCanvas', 'alphaCanvas', 'lightCanvas']) {
    const canvas = $(`#${id}`);
    canvas.width = 1;
    canvas.height = 1;
  }
  $('#detectButton').disabled = true;
  $('#downloadButton').disabled = true;
  $('#detectNote').textContent = '先运行图像增强，再开始检测。';
  for (const id of ['metricEnhance', 'metricLam', 'metricAlpha']) $(`#${id}`).textContent = '—';
}

async function runEnhancement() {
  if (!state.original) throw new Error('请先选择图片');
  setStatus('正在本地推理', 'busy');
  $('#enhanceButton').disabled = true;
  const started = performance.now();
  try {
    setProgress('正在浏览器内执行 Multinex ONNX…');
    const enhancedStarted = performance.now();
    state.enhanced = await inferEnhancement(state.original, state.width, state.height);
    const enhancedMs = performance.now() - enhancedStarted;
    const tauL = Number($('#tauL').value);
    const tauH = Number($('#tauH').value);
    const sigma = Number($('#sigma').value);
    const lamStarted = performance.now();
    const fused = lamFuse(state.original, state.enhanced, state.width, state.height, tauL, tauH, sigma);
    const lamMs = performance.now() - lamStarted;
    state.lam = fused.lam;
    state.alpha = fused.alpha;
    state.light = fused.light;
    renderRgb($('#enhancedCanvas'), state.enhanced, state.width, state.height);
    renderRgb($('#lamCanvas'), state.lam, state.width, state.height);
    renderGray($('#alphaCanvas'), state.alpha, state.width, state.height);
    renderGray($('#lightCanvas'), state.light, state.width, state.height);
    $('#metricEnhance').textContent = `${enhancedMs.toFixed(0)} ms`;
    $('#metricLam').textContent = `${lamMs.toFixed(0)} ms`;
    $('#metricAlpha').textContent = fused.alphaMean.toFixed(3);
    $('#detectButton').disabled = false;
    $('#downloadButton').disabled = false;
    $('#detectNote').textContent = '模型已在本机运行。点击按钮比较三路检测结果。';
    setProgress(`完成。总耗时 ${(performance.now() - started).toFixed(0)} ms，图片未离开浏览器。`);
    setStatus('浏览器端推理已完成');
  } finally {
    $('#enhanceButton').disabled = false;
  }
}

function canvasToRgb(canvas) {
  const context = canvas.getContext('2d', { willReadFrequently: true });
  const pixels = context.getImageData(0, 0, canvas.width, canvas.height).data;
  return rgbaToRgb(pixels, canvas.width, canvas.height);
}

function letterbox(rgb, width, height, target = 640) {
  const scale = Math.min(target / width, target / height);
  const drawWidth = Math.max(1, Math.round(width * scale));
  const drawHeight = Math.max(1, Math.round(height * scale));
  const sourceCanvas = document.createElement('canvas');
  sourceCanvas.width = width;
  sourceCanvas.height = height;
  renderRgb(sourceCanvas, rgb, width, height);
  const canvas = document.createElement('canvas');
  canvas.width = target;
  canvas.height = target;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  context.fillStyle = 'rgb(114,114,114)';
  context.fillRect(0, 0, target, target);
  const padX = (target - drawWidth) / 2;
  const padY = (target - drawHeight) / 2;
  context.drawImage(sourceCanvas, padX, padY, drawWidth, drawHeight);
  return { rgb: rgbaToRgb(context.getImageData(0, 0, target, target).data, target, target), scale, padX, padY };
}

async function inferDetections(rgb, width, height, confidence) {
  const prepared = letterbox(rgb, width, height);
  const session = await getSession('detect');
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  const result = await session.run({ [inputName]: toTensor(prepared.rgb, 640, 640) });
  const data = result[outputName].data;
  const detections = [];
  for (let i = 0; i < 1000; i += 1) {
    const offset = i * 6;
    const score = Number(data[offset + 4]);
    const classId = Math.round(Number(data[offset + 5]));
    if (score < confidence || !COCO_TO_EXDARK[classId]) continue;
    const x1 = clamp((Number(data[offset]) - prepared.padX) / prepared.scale, 0, width);
    const y1 = clamp((Number(data[offset + 1]) - prepared.padY) / prepared.scale, 0, height);
    const x2 = clamp((Number(data[offset + 2]) - prepared.padX) / prepared.scale, 0, width);
    const y2 = clamp((Number(data[offset + 3]) - prepared.padY) / prepared.scale, 0, height);
    if (x2 <= x1 || y2 <= y1) continue;
    detections.push({ className: COCO_TO_EXDARK[classId], score, x1, y1, x2, y2 });
  }
  return detections.sort((a, b) => b.score - a.score).slice(0, 50);
}

function drawDetections(canvas, rgb, width, height, detections) {
  renderRgb(canvas, rgb, width, height);
  const context = canvas.getContext('2d');
  const scale = canvas.clientWidth / width || 1;
  context.lineWidth = Math.max(2, 2 / scale);
  context.font = `${Math.max(12, Math.round(13 / scale))}px system-ui`;
  for (const item of detections) {
    context.strokeStyle = '#f4c95d';
    context.fillStyle = '#17202c';
    context.strokeRect(item.x1, item.y1, item.x2 - item.x1, item.y2 - item.y1);
    const label = `${item.className} ${(item.score * 100).toFixed(0)}%`;
    const textWidth = context.measureText(label).width + 8;
    const textY = Math.max(16, item.y1);
    context.fillRect(item.x1, textY - 16, textWidth, 16);
    context.fillStyle = '#fff';
    context.fillText(label, item.x1 + 4, textY - 4);
  }
}

async function runDetection() {
  if (!state.original || !state.enhanced || !state.lam) throw new Error('请先运行图像增强');
  setStatus('正在本地检测', 'busy');
  $('#detectButton').disabled = true;
  try {
    const confidence = Number($('#confidence').value);
    setProgress('正在浏览器内执行 YOLO26n ONNX…');
    const started = performance.now();
    // ONNX Runtime Web serializes one session. Keep the three comparisons
    // sequential so a second run never collides with the first one.
    const original = await inferDetections(state.original, state.width, state.height, confidence);
    const enhanced = await inferDetections(state.enhanced, state.width, state.height, confidence);
    const lam = await inferDetections(state.lam, state.width, state.height, confidence);
    drawDetections($('#detectOriginalCanvas'), state.original, state.width, state.height, original);
    drawDetections($('#detectEnhancedCanvas'), state.enhanced, state.width, state.height, enhanced);
    drawDetections($('#detectLamCanvas'), state.lam, state.width, state.height, lam);
    $('#detectNote').textContent = `检测完成 ${(performance.now() - started).toFixed(0)} ms · 置信度 ≥ ${confidence.toFixed(2)} · 原图 ${original.length} 个，Multinex ${enhanced.length} 个，LAM ${lam.length} 个`;
    setProgress('检测结果已绘制在本机画布。');
    setStatus('浏览器端推理已完成');
  } finally {
    $('#detectButton').disabled = false;
  }
}

function waitForVideoEvent(video, eventName) {
  return new Promise((resolve, reject) => {
    const onEvent = () => { cleanup(); resolve(); };
    const onError = () => { cleanup(); reject(new Error('视频读取失败')); };
    const cleanup = () => {
      video.removeEventListener(eventName, onEvent);
      video.removeEventListener('error', onError);
    };
    video.addEventListener(eventName, onEvent, { once: true });
    video.addEventListener('error', onError, { once: true });
  });
}

function prepareVideoFrame(video, maxSide = 640) {
  const scale = Math.min(1, maxSide / Math.max(video.videoWidth, video.videoHeight));
  const width = Math.max(2, Math.floor(video.videoWidth * scale / 2) * 2);
  const height = Math.max(2, Math.floor(video.videoHeight * scale / 2) * 2);
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  context.drawImage(video, 0, 0, width, height);
  const pixels = context.getImageData(0, 0, width, height).data;
  return { rgb: rgbaToRgb(pixels, width, height), width, height };
}

function composeVideoFrames(frames, width, height) {
  const columns = frames.length;
  const size = width * height;
  const outputWidth = width * columns;
  const output = new Float32Array(outputWidth * height * 3);
  for (let channel = 0; channel < 3; channel += 1) {
    for (let y = 0; y < height; y += 1) {
      const outRow = channel * outputWidth * height + y * outputWidth;
      for (let column = 0; column < columns; column += 1) {
        const sourceRow = channel * size + y * width;
        output.set(frames[column].subarray(sourceRow, sourceRow + width), outRow + column * width);
      }
    }
  }
  return { rgb: output, width: outputWidth, height };
}

function renderVideoRgb(canvas, rgb, width, height) {
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  canvas.getContext('2d').putImageData(new ImageData(rgbToRgba(rgb, width, height), width, height), 0, 0);
}

async function loadVideoFile(file) {
  if (!file || !file.type.startsWith('video/')) throw new Error('请选择视频文件');
  if (state.videoInputUrl) URL.revokeObjectURL(state.videoInputUrl);
  state.videoFile = file;
  state.videoInputUrl = URL.createObjectURL(file);
  const video = $('#videoSource');
  video.src = state.videoInputUrl;
  video.load();
  await waitForVideoEvent(video, 'loadedmetadata');
  if (video.readyState < 2) await waitForVideoEvent(video, 'loadeddata');
  $('#videoNote').textContent = `${file.name} · ${video.videoWidth} × ${video.videoHeight} · ${video.duration.toFixed(1)} s`;
  $('#videoProgressNote').textContent = '视频已读取。点击“逐帧增强”开始本地处理。';
  $('#videoRunButton').disabled = false;
  $('#videoDownloadButton').disabled = true;
  if (state.videoOutputUrl) {
    URL.revokeObjectURL(state.videoOutputUrl);
    state.videoOutputUrl = null;
  }
  $('#videoOutput').removeAttribute('src');
}

async function seekVideo(video, time) {
  if (Math.abs(video.currentTime - time) < 0.001) return;
  const pending = waitForVideoEvent(video, 'seeked');
  video.currentTime = time;
  await pending;
}

async function runVideo() {
  if (!state.videoFile) throw new Error('请先选择视频');
  const video = $('#videoSource');
  if (video.readyState < 2) await waitForVideoEvent(video, 'loadeddata');
  const withMx = $('#videoWithMx').checked;
  const fps = Number.isFinite(video.duration) && video.duration > 0 ? 25 : 25;
  const frameCount = Math.min(300, Math.max(1, Math.ceil(video.duration * fps)));
  await seekVideo(video, 0);
  const first = prepareVideoFrame(video);
  const columns = withMx ? 3 : 2;
  const canvas = $('#videoCanvas');
  canvas.width = first.width * columns;
  canvas.height = first.height;
  if (!canvas.captureStream || !window.MediaRecorder) throw new Error('当前浏览器不支持视频录制');
  const stream = canvas.captureStream(fps);
  const mime = MediaRecorder.isTypeSupported('video/webm;codecs=vp9')
    ? 'video/webm;codecs=vp9' : 'video/webm';
  const recorder = new MediaRecorder(stream, { mimeType: mime });
  const chunks = [];
  recorder.ondataavailable = (event) => { if (event.data.size) chunks.push(event.data); };
  const stopped = new Promise((resolve) => { recorder.onstop = resolve; });
  recorder.start();
  const started = performance.now();
  $('#videoRunButton').disabled = true;
  $('#videoDownloadButton').disabled = true;
  setStatus('正在本地处理视频', 'busy');
  try {
    for (let index = 0; index < frameCount; index += 1) {
      const time = Math.min(video.duration - 0.001, index / fps);
      await seekVideo(video, Math.max(0, time));
      const frame = prepareVideoFrame(video);
      const enhanced = await inferEnhancement(frame.rgb, frame.width, frame.height);
      const tauL = Number($('#tauL').value);
      const tauH = Number($('#tauH').value);
      const sigma = Number($('#sigma').value);
      const fused = lamFuse(frame.rgb, enhanced, frame.width, frame.height, tauL, tauH, sigma);
      const parts = withMx ? [frame.rgb, enhanced, fused.lam] : [frame.rgb, fused.lam];
      const composite = composeVideoFrames(parts, frame.width, frame.height);
      renderVideoRgb(canvas, composite.rgb, composite.width, composite.height);
      $('#videoProgressNote').textContent = `已处理 ${index + 1}/${frameCount} 帧 · ${(performance.now() - started).toFixed(0)} ms · 结果在本机生成`;
      await new Promise((resolve) => requestAnimationFrame(resolve));
    }
  } finally {
    recorder.stop();
    await stopped;
    stream.getTracks().forEach((track) => track.stop());
    $('#videoRunButton').disabled = false;
  }
  const blob = new Blob(chunks, { type: mime });
  state.videoOutputUrl = URL.createObjectURL(blob);
  $('#videoOutput').src = state.videoOutputUrl;
  $('#videoDownloadButton').disabled = false;
  $('#videoProgressNote').textContent = `完成 ${frameCount} 帧 · ${mime} · ${(performance.now() - started).toFixed(0)} ms。输出视频由浏览器本地编码。`;
  setStatus('浏览器端推理已完成');
}

function formatMetric(value) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  return value.toFixed(4);
}

function renderAnalysisTable(tableId, rows, columns) {
  const table = $(`#${tableId}`);
  const head = table.querySelector('thead');
  const body = table.querySelector('tbody');
  head.replaceChildren();
  body.replaceChildren();
  const headerRow = document.createElement('tr');
  for (const column of columns) {
    const cell = document.createElement('th');
    cell.textContent = column.label;
    headerRow.appendChild(cell);
  }
  head.appendChild(headerRow);
  for (const row of rows) {
    const tableRow = document.createElement('tr');
    for (const column of columns) {
      const cell = document.createElement('td');
      cell.textContent = column.format ? column.format(row[column.key]) : String(row[column.key] ?? '—');
      tableRow.appendChild(cell);
    }
    body.appendChild(tableRow);
  }
}

function renderAnalysisFigures(tag) {
  const container = $('#analysisFigures');
  container.replaceChildren();
  const available = new Set(tag === 'win_v1'
    ? ANALYSIS_FIGURES.map(([name]) => name)
    : ['fig_ablation.png', 'fig_exdark_mixed.png', 'fig_exposure.png', 'fig_lol_methods.png', 'fig_lol_qualitative.png', 'fig_lol_time.png', 'fig_lol_v2real_methods.png', 'fig_map_ci.png']);
  for (const [name, caption] of ANALYSIS_FIGURES) {
    if (!available.has(name)) continue;
    const figure = document.createElement('figure');
    figure.className = 'analysis-figure';
    const image = document.createElement('img');
    image.loading = 'lazy';
    image.alt = caption;
    image.src = `analysis/figures/${tag}/${name}`;
    image.addEventListener('error', () => figure.remove(), { once: true });
    const figcaption = document.createElement('figcaption');
    figcaption.textContent = caption;
    figure.append(image, figcaption);
    container.appendChild(figure);
  }
}

function renderAnalysis(tag) {
  const selected = state.analysisData?.results?.[tag];
  if (!selected) throw new Error(`没有找到 ${tag} 的实验结果`);
  renderAnalysisTable('enhanceTable', selected.enhance || [], [
    { key: 'experiment', label: '实验' },
    { key: 'method', label: '方法' },
    { key: 'psnr', label: 'PSNR', format: formatMetric },
    { key: 'ssim', label: 'SSIM', format: formatMetric },
    { key: 'lpips', label: 'LPIPS', format: formatMetric },
    { key: 'time_ms', label: '耗时 ms', format: formatMetric },
  ]);
  renderAnalysisTable('detectTable', selected.detect || [], [
    { key: 'experiment', label: '实验' },
    { key: 'method', label: '方法' },
    { key: 'map50', label: 'mAP50', format: formatMetric },
    { key: 'precision', label: 'Precision', format: formatMetric },
    { key: 'recall', label: 'Recall', format: formatMetric },
    { key: 'clip_bright', label: '亮部裁剪', format: formatMetric },
    { key: 'dark_mean', label: '暗部均值', format: formatMetric },
  ]);
  renderAnalysisFigures(tag);
  const official = state.analysisData.officialTag === tag ? ' · 正式结果' : '';
  $('#analysisNote').textContent = `${tag}${official} · 指标来自 outputs/metrics.json 的静态副本。图表随版本目录加载。`;
}

async function loadAnalysis() {
  const select = $('#analysisTag');
  if (!state.analysisData) {
    $('#analysisNote').textContent = '正在读取实验结果…';
    const response = await fetch('analysis/analysis-data.json');
    if (!response.ok) throw new Error('实验结果读取失败');
    state.analysisData = await response.json();
    select.replaceChildren();
    for (const tag of state.analysisData.tags || Object.keys(state.analysisData.results || {})) {
      const option = document.createElement('option');
      option.value = tag;
      option.textContent = tag === state.analysisData.officialTag ? `${tag}（正式）` : tag;
      select.appendChild(option);
    }
    select.value = state.analysisData.officialTag || select.options[0]?.value || '';
  }
  renderAnalysis(select.value || state.analysisData.officialTag);
}

function downloadAnalysis() {
  if (!state.analysisData) return;
  const tag = $('#analysisTag').value;
  const payload = {
    officialTag: state.analysisData.officialTag,
    tag,
    results: state.analysisData.results?.[tag] || null,
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.download = `nightvision-x-${tag}-metrics.json`;
  link.href = url;
  link.click();
  URL.revokeObjectURL(url);
}

function showPage(page) {
  const validPages = new Set(['enhance', 'detect', 'analysis', 'video']);
  const selected = validPages.has(page) ? page : 'enhance';
  document.querySelectorAll('[data-page]').forEach((section) => {
    section.classList.toggle('is-hidden', section.dataset.page !== selected);
  });
  document.querySelectorAll('[data-page-target]').forEach((button) => {
    const active = button.dataset.pageTarget === selected;
    button.classList.toggle('active', active);
    button.setAttribute('aria-selected', String(active));
  });
  if (selected === 'analysis') loadAnalysis().catch(showError);
}

function downloadLam() {
  if (!state.lam) return;
  const link = document.createElement('a');
  link.download = 'nightvision-x-lam.png';
  link.href = $('#lamCanvas').toDataURL('image/png');
  link.click();
}

function updateSliderLabels() {
  $('#tauLValue').textContent = Number($('#tauL').value).toFixed(2);
  $('#tauHValue').textContent = Number($('#tauH').value).toFixed(2);
  $('#sigmaValue').textContent = `${$('#sigma').value} px`;
  $('#confValue').textContent = Number($('#confidence').value).toFixed(2);
}

function resetParameters() {
  $('#tauL').value = DEFAULT_PARAMETERS.tauL;
  $('#tauH').value = DEFAULT_PARAMETERS.tauH;
  $('#sigma').value = DEFAULT_PARAMETERS.sigma;
  $('#confidence').value = DEFAULT_PARAMETERS.confidence;
  $('#videoWithMx').checked = false;
  updateSliderLabels();
  setProgress('参数已复位。重新运行增强或视频处理即可应用默认值。');
  $('#videoProgressNote').textContent = state.videoFile
    ? '参数已复位。点击“逐帧增强”重新生成视频。'
    : '选择短视频后开始处理。';
}

function resetDetectionPage() {
  $('#confidence').value = DEFAULT_PARAMETERS.confidence;
  updateSliderLabels();
  for (const id of ['detectOriginalCanvas', 'detectEnhancedCanvas', 'detectLamCanvas']) {
    const canvas = $(`#${id}`);
    canvas.width = 1;
    canvas.height = 1;
  }
  $('#detectNote').textContent = state.enhanced
    ? '检测参数已复位。点击按钮重新比较三路检测结果。'
    : '先运行图像增强，再开始检测。';
  $('#detectButton').disabled = !state.enhanced;
  setProgress('检测参数已复位。');
}

function resetAnalysisPage() {
  if (!state.analysisData) {
    loadAnalysis().catch(showError);
    return;
  }
  $('#analysisTag').value = state.analysisData.officialTag || state.analysisData.tags?.[0] || '';
  renderAnalysis($('#analysisTag').value);
  $('#analysisNote').textContent = `${$('#analysisTag').value} · 已恢复正式结果版本。`;
}

function resetVideoPage() {
  const video = $('#videoSource');
  video.pause();
  video.removeAttribute('src');
  video.load();
  if (state.videoInputUrl) URL.revokeObjectURL(state.videoInputUrl);
  if (state.videoOutputUrl) URL.revokeObjectURL(state.videoOutputUrl);
  state.videoFile = null;
  state.videoInputUrl = null;
  state.videoOutputUrl = null;
  $('#videoInput').value = '';
  $('#videoWithMx').checked = false;
  $('#videoRunButton').disabled = true;
  $('#videoDownloadButton').disabled = true;
  $('#videoOutput').removeAttribute('src');
  $('#videoCanvas').width = 1;
  $('#videoCanvas').height = 1;
  $('#videoNote').textContent = '还没有选择视频。';
  $('#videoProgressNote').textContent = '视频页面已复位。选择短视频后开始处理。';
  setProgress('视频页面已复位。');
}

function showError(error) {
  console.error(error);
  setStatus('运行失败', 'error');
  setProgress(error.message || String(error));
}

$('#fileInput').addEventListener('change', (event) => loadFile(event.target.files[0]).catch(showError));
$('#sampleButton').addEventListener('click', () => loadSample().catch(showError));
$('#enhanceButton').addEventListener('click', () => runEnhancement().catch(showError));
$('#detectButton').addEventListener('click', () => runDetection().catch(showError));
$('#downloadButton').addEventListener('click', downloadLam);
$('#videoInput').addEventListener('change', (event) => loadVideoFile(event.target.files[0]).catch(showError));
$('#videoRunButton').addEventListener('click', () => runVideo().catch(showError));
$('#videoDownloadButton').addEventListener('click', () => {
  if (!state.videoOutputUrl) return;
  const link = document.createElement('a');
  link.download = 'nightvision-x-video.webm';
  link.href = state.videoOutputUrl;
  link.click();
});
$('#resetButton').addEventListener('click', resetParameters);
$('#detectResetButton').addEventListener('click', resetDetectionPage);
$('#analysisLoadButton').addEventListener('click', () => loadAnalysis().catch(showError));
$('#analysisDownloadButton').addEventListener('click', downloadAnalysis);
$('#analysisResetButton').addEventListener('click', resetAnalysisPage);
$('#videoResetButton').addEventListener('click', resetVideoPage);
$('#analysisTag').addEventListener('change', () => {
  if (state.analysisData) renderAnalysis($('#analysisTag').value);
});
for (const button of document.querySelectorAll('[data-page-target]')) {
  button.addEventListener('click', () => {
    const page = button.dataset.pageTarget;
    showPage(page);
    history.replaceState(null, '', `#${page}`);
  });
}
for (const id of ['tauL', 'tauH', 'sigma', 'confidence']) $(`#${id}`).addEventListener('input', updateSliderLabels);

const dropZone = $('#dropZone');
for (const eventName of ['dragenter', 'dragover']) dropZone.addEventListener(eventName, (event) => {
  event.preventDefault();
  dropZone.classList.add('dragging');
});
for (const eventName of ['dragleave', 'drop']) dropZone.addEventListener(eventName, (event) => {
  event.preventDefault();
  dropZone.classList.remove('dragging');
});
dropZone.addEventListener('drop', (event) => loadFile(event.dataTransfer.files[0]).catch(showError));

updateSliderLabels();
showPage(window.location.hash.slice(1) || 'enhance');
loadSample().catch(() => {
  setProgress('请上传图片开始本地推理。');
});
