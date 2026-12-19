import { computeHandsBbox, HF_CROP_PADDING } from './hand-rules.js';

const ORT_WASM_PATH = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
const CACHE_NAME = 'sign-harbour-vit-v1';

export class BrowserViTClassifier {
  constructor({
    modelUrl = './models/isl_vit_int8.onnx',
    metaUrl = './models/model_meta.json',
  } = {}) {
    this.modelUrl = modelUrl;
    this.metaUrl = metaUrl;
    this.meta = null;
    this.session = null;
    this.isLoading = false;
    this.isReady = false;
    this.loadError = null;
    this._loadPromise = null;
    this._inferChain = Promise.resolve();

    this.cropCanvas = document.createElement('canvas');
    this.cropCanvas.width = 224;
    this.cropCanvas.height = 224;
    this.cropCtx = this.cropCanvas.getContext('2d', { willReadFrequently: true });
  }

  async load(onStatus = null) {
    if (this.isReady) return true;
    if (this._loadPromise) return this._loadPromise;

    this.isLoading = true;
    this.loadError = null;

    this._loadPromise = (async () => {
      try {
        if (typeof window === 'undefined' || !window.ort) {
          throw new Error('onnxruntime-web runtime failed to load.');
        }

        if (onStatus) onStatus('Loading ViT metadata...');
        const metaRes = await fetch(this.metaUrl);
        if (!metaRes.ok) {
          throw new Error(`Failed to fetch model metadata (HTTP ${metaRes.status})`);
        }
        this.meta = await metaRes.json();

        const modelBytes = await this._fetchModelWithCache(onStatus);

        if (onStatus) onStatus('Initializing WASM ViT session...');
        window.ort.env.wasm.wasmPaths = ORT_WASM_PATH;
        window.ort.env.wasm.numThreads = 1;
        window.ort.env.wasm.simd = true;

        this.session = await window.ort.InferenceSession.create(modelBytes, {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
        });

        this.isReady = true;
        this.isLoading = false;
        if (onStatus) onStatus('ViT ONNX Ready (Browser WASM)');
        return true;
      } catch (err) {
        this.loadError = err?.message || String(err);
        this.isReady = false;
        this.isLoading = false;
        if (onStatus) onStatus(`ViT unavailable: ${this.loadError}`);
        return false;
      }
    })();

    return this._loadPromise;
  }

  async _fetchModelWithCache(onStatus) {
    const cacheSupported = typeof caches !== 'undefined';
    if (cacheSupported) {
      try {
        const cache = await caches.open(CACHE_NAME);
        const cached = await cache.match(this.modelUrl);
        if (cached && cached.ok) {
          if (onStatus) onStatus('Loading cached ViT ONNX (85 MB)...');
          const buf = await cached.arrayBuffer();
          return new Uint8Array(buf);
        }
      } catch (_) {
        // Fallback to direct fetch when Cache API is blocked in private frames
      }
    }

    if (onStatus) onStatus('Downloading ViT ONNX (0%)...');
    const res = await fetch(this.modelUrl);
    if (!res.ok) {
      throw new Error(`Failed to download ViT ONNX (HTTP ${res.status})`);
    }

    const total = Number(res.headers.get('content-length')) || 88650000;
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
        const pct = Math.min(99, Math.round((received / total) * 100));
        if (onStatus && pct !== lastPct) {
          lastPct = pct;
          onStatus(`Downloading ViT ONNX (${pct}%)...`);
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
          this.modelUrl,
          new Response(bytes, { headers: { 'Content-Type': 'application/octet-stream' } })
        );
      } catch (_) {
        // Best-effort browser caching
      }
    }

    return bytes;
  }

  _softmax(logits) {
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

  _preprocessSource(sourceEl, sourceW, sourceH, bbox) {
    this.cropCtx.imageSmoothingEnabled = true;
    this.cropCtx.imageSmoothingQuality = 'high';
    this.cropCtx.clearRect(0, 0, 224, 224);

    if (bbox) {
      const [x1, y1, x2, y2] = bbox;
      this.cropCtx.drawImage(sourceEl, x1, y1, Math.max(1, x2 - x1), Math.max(1, y2 - y1), 0, 0, 224, 224);
    } else {
      this.cropCtx.drawImage(sourceEl, 0, 0, sourceW, sourceH, 0, 0, 224, 224);
    }

    const rgba = this.cropCtx.getImageData(0, 0, 224, 224).data;
    const plane = 224 * 224;
    const tensorData = new Float32Array(3 * plane);
    const inv255 = 1.0 / 255.0;

    for (let i = 0; i < plane; i += 1) {
      const px = i * 4;
      tensorData[i] = (rgba[px] * inv255 - 0.5) / 0.5;
      tensorData[plane + i] = (rgba[px + 1] * inv255 - 0.5) / 0.5;
      tensorData[2 * plane + i] = (rgba[px + 2] * inv255 - 0.5) / 0.5;
    }
    return tensorData;
  }

  async predictFromSource(sourceEl, sourceW, sourceH, handsData = null, filterType = null, topK = 3) {
    if (!this.isReady || !this.session || !this.meta) return null;

    const bbox = handsData && handsData.length > 0
      ? computeHandsBbox(handsData, sourceW, sourceH, HF_CROP_PADDING)
      : null;

    const tensorData = this._preprocessSource(sourceEl, sourceW, sourceH, bbox);
    const inputName = this.meta.input_name || 'pixel_values';
    const outputName = this.meta.output_name || 'logits';
    const id2label = this.meta.id2label || {};

    // Serialize ONNX Runtime WASM calls to avoid overlapping session.run exceptions
    const runTask = async () => {
      const inputTensor = new window.ort.Tensor('float32', tensorData, [1, 3, 224, 224]);
      const outputs = await this.session.run({ [inputName]: inputTensor });
      const logits = outputs[outputName]?.data || Object.values(outputs)[0]?.data;
      if (!logits) return null;

      const probs = this._softmax(logits);
      const candidates = [];
      for (let idx = 0; idx < probs.length; idx += 1) {
        const label = String(id2label[String(idx)] ?? idx);
        if (filterType === 'alphabet' && !/^[A-Z]$/.test(label)) continue;
        if (filterType === 'numbers' && !/^[0-9]+$/.test(label)) continue;
        candidates.push({ label, confidence: Number(probs[idx]) });
      }
      candidates.sort((a, b) => b.confidence - a.confidence);
      const top = candidates.slice(0, topK);
      if (top.length === 0) return null;

      return {
        label: top[0].label,
        confidence: top[0].confidence,
        bbox,
        top_k: top,
      };
    };

    const resultPromise = this._inferChain.then(runTask, runTask);
    this._inferChain = resultPromise.catch(() => {});
    return resultPromise;
  }
}
