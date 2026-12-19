import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.all.bundle.min.mjs';

const ORT_WASM_PATH = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
const CACHE_NAME = 'sign-harbour-vit-v2';

let session = null;
let meta = null;
let activeBackend = 'wasm';
let inferChain = Promise.resolve();

function postStatus(text) {
  self.postMessage({ type: 'status', text });
}

async function detectWebGpuF16() {
  if (typeof navigator === 'undefined' || !navigator.gpu) return false;
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    return Boolean(adapter && adapter.features && adapter.features.has('shader-f16'));
  } catch (_) {
    return false;
  }
}

async function fetchModelWithCache(modelUrl, labelText) {
  const cacheSupported = typeof caches !== 'undefined';
  if (cacheSupported) {
    try {
      const cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(modelUrl);
      if (cached && cached.ok) {
        postStatus(`Loading cached ${labelText}...`);
        return new Uint8Array(await cached.arrayBuffer());
      }
    } catch (_) {
      // Cache API may be restricted in private browsing / iframes
    }
  }

  postStatus(`Downloading ${labelText} (0%)...`);
  const res = await fetch(modelUrl);
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} fetching ${modelUrl}`);
  }

  const total = Number(res.headers.get('content-length')) || 0;
  let bytes;
  if (res.body && res.body.getReader) {
    const reader = res.body.getReader();
    const chunks = [];
    let received = 0;
    let lastPct = -1;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.byteLength;
      if (total > 0) {
        const pct = Math.min(99, Math.round((received / total) * 100));
        if (pct !== lastPct) {
          lastPct = pct;
          postStatus(`Downloading ${labelText} (${pct}%)...`);
        }
      } else {
        const mb = (received / (1024 * 1024)).toFixed(0);
        postStatus(`Downloading ${labelText} (${mb} MB)...`);
      }
    }

    bytes = new Uint8Array(received);
    let offset = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, offset);
      offset += chunk.byteLength;
    }
  } else {
    bytes = new Uint8Array(await res.arrayBuffer());
  }

  if (cacheSupported) {
    try {
      const cache = await caches.open(CACHE_NAME);
      await cache.put(
        modelUrl,
        new Response(bytes, { headers: { 'Content-Type': 'application/octet-stream' } })
      );
    } catch (_) {
      // Ignore quota / CacheStorage restrictions
    }
  }

  return bytes;
}

async function warmupSession(sess) {
  const inputName = meta.input_name || 'pixel_values';
  const dummy = new ort.Tensor('float32', new Float32Array(3 * 224 * 224), [1, 3, 224, 224]);
  await sess.run({ [inputName]: dummy });
}

function softmax(logits) {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i += 1) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  const exps = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i += 1) {
    const e = Math.exp(logits[i] - maxVal);
    exps[i] = e;
    sum += e;
  }
  if (sum > 0) {
    for (let i = 0; i < exps.length; i += 1) {
      exps[i] /= sum;
    }
  }
  return exps;
}

async function handleInit({ metaUrl }) {
  try {
    postStatus('Loading ViT metadata...');
    const appBaseUrl = new URL('../', self.location.href);
    const absMetaUrl = new URL(metaUrl || './models/model_meta.json', appBaseUrl).href;
    const metaRes = await fetch(absMetaUrl);
    if (!metaRes.ok) {
      throw new Error(`Metadata HTTP ${metaRes.status}`);
    }
    meta = await metaRes.json();

    ort.env.wasm.wasmPaths = ORT_WASM_PATH;
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.simd = true;

    const variants = meta.variants || {};
    const fp16Url = variants.webgpu_fp16
      ? new URL(variants.webgpu_fp16, appBaseUrl).href
      : null;
    const int8Url = new URL(
      variants.wasm_int8 || './models/isl_vit_int8.onnx',
      appBaseUrl
    ).href;

    const canWebGpu = Boolean(fp16Url && (await detectWebGpuF16()));
    if (canWebGpu) {
      try {
        const fp16Bytes = await fetchModelWithCache(fp16Url, 'ViT FP16 (WebGPU)');
        postStatus('Compiling WebGPU ViT shaders...');
        const gpuSession = await ort.InferenceSession.create(fp16Bytes, {
          executionProviders: ['webgpu'],
          graphOptimizationLevel: 'all',
        });
        await warmupSession(gpuSession);
        session = gpuSession;
        activeBackend = 'webgpu';
        self.postMessage({
          type: 'ready',
          backend: 'webgpu',
          label: 'ViT FP16 Ready (WebGPU GPU)',
          id2label: meta.id2label,
        });
        return;
      } catch (gpuErr) {
        console.warn('[vit-worker] WebGPU FP16 unavailable, falling back to INT8 WASM:', gpuErr);
      }
    }

    const int8Bytes = await fetchModelWithCache(int8Url, 'ViT INT8 (WASM)');
    postStatus('Initializing WASM ViT Worker...');
    const wasmSession = await ort.InferenceSession.create(int8Bytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    await warmupSession(wasmSession);
    session = wasmSession;
    activeBackend = 'wasm';
    self.postMessage({
      type: 'ready',
      backend: 'wasm',
      label: 'ViT INT8 Ready (WASM Worker)',
      id2label: meta.id2label,
    });
  } catch (err) {
    self.postMessage({
      type: 'init_error',
      error: err?.message || String(err),
    });
  }
}

async function runPredict({ reqId, tensorBuffer, filterType, topK }) {
  if (!session || !meta) {
    self.postMessage({ type: 'result', reqId, error: 'Model not initialized' });
    return;
  }

  const t0 = performance.now();
  const inputName = meta.input_name || 'pixel_values';
  const outputName = meta.output_name || 'logits';
  const id2label = meta.id2label || {};

  const tensorData = new Float32Array(tensorBuffer);
  const inputTensor = new ort.Tensor('float32', tensorData, [1, 3, 224, 224]);
  const outputs = await session.run({ [inputName]: inputTensor });
  const logits = outputs[outputName]?.data || Object.values(outputs)[0]?.data;
  if (!logits) {
    self.postMessage({ type: 'result', reqId, error: 'Empty model output' });
    return;
  }

  const probs = softmax(logits);
  const candidates = [];
  for (let idx = 0; idx < probs.length; idx += 1) {
    const label = String(id2label[String(idx)] ?? idx);
    if (filterType === 'alphabet' && !/^[A-Z]$/.test(label)) continue;
    if (filterType === 'numbers' && !/^[0-9]+$/.test(label)) continue;
    candidates.push({ label, confidence: Number(probs[idx]) });
  }
  candidates.sort((a, b) => b.confidence - a.confidence);
  const top = candidates.slice(0, topK || 3);
  const inferMs = Math.round(performance.now() - t0);

  self.postMessage({
    type: 'result',
    reqId,
    backend: activeBackend,
    label: top[0]?.label || null,
    confidence: top[0]?.confidence || 0,
    top_k: top,
    inferMs,
  });
}

self.addEventListener('message', (event) => {
  const msg = event.data || {};
  if (msg.type === 'init') {
    handleInit(msg);
    return;
  }
  if (msg.type === 'predict') {
    const task = () => runPredict(msg).catch((err) => {
      self.postMessage({ type: 'result', reqId: msg.reqId, error: err?.message || String(err) });
    });
    inferChain = inferChain.then(task, task);
  }
});
