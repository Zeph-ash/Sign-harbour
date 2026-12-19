import { computeHandsBbox, HF_CROP_PADDING } from './hand-rules.js';

export class BrowserViTClassifier {
  constructor({ metaUrl = './models/model_meta.json' } = {}) {
    this.metaUrl = metaUrl;
    this.worker = null;
    this.isLoading = false;
    this.isReady = false;
    this.isBusy = false;
    this.loadError = null;
    this.backend = null; // 'webgpu' or 'wasm'
    this.backendLabel = 'Loading ViT...';
    this.lastInferMs = null;

    this._loadPromise = null;
    this._nextReqId = 1;
    this._pending = new Map();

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

    this._loadPromise = new Promise((resolve) => {
      try {
        this.worker = new Worker(new URL('./vit-worker.js', import.meta.url), { type: 'module' });
      } catch (err) {
        this.isLoading = false;
        this.loadError = err?.message || 'Failed to spawn ViT Web Worker';
        if (onStatus) onStatus(`ViT error: ${this.loadError}`);
        resolve(false);
        return;
      }

      this.worker.addEventListener('message', (event) => {
        const msg = event.data || {};
        if (msg.type === 'status') {
          this.backendLabel = msg.text;
          if (onStatus) onStatus(msg.text);
        } else if (msg.type === 'ready') {
          this.isReady = true;
          this.isLoading = false;
          this.backend = msg.backend;
          this.backendLabel = msg.label;
          if (onStatus) onStatus(msg.label);
          resolve(true);
        } else if (msg.type === 'init_error') {
          this.isReady = false;
          this.isLoading = false;
          this.loadError = msg.error;
          this.backendLabel = `ViT unavailable: ${msg.error}`;
          if (onStatus) onStatus(this.backendLabel);
          resolve(false);
        } else if (msg.type === 'result') {
          const entry = this._pending.get(msg.reqId);
          if (entry) {
            this._pending.delete(msg.reqId);
            this.isBusy = this._pending.size > 0;
            if (msg.error) {
              entry.resolve(null);
            } else {
              this.lastInferMs = msg.inferMs;
              entry.resolve({
                label: msg.label,
                confidence: msg.confidence,
                bbox: entry.bbox,
                top_k: msg.top_k,
                backend: msg.backend,
                inferMs: msg.inferMs,
              });
            }
          }
        }
      });

      this.worker.addEventListener('error', (err) => {
        const message = err?.message || 'ViT Worker crashed';
        this.loadError = message;
        this.isLoading = false;
        this.isBusy = false;
        for (const entry of this._pending.values()) {
          entry.resolve(null);
        }
        this._pending.clear();
        if (!this.isReady) {
          if (onStatus) onStatus(`ViT error: ${message}`);
          resolve(false);
        }
      });

      this.worker.postMessage({ type: 'init', metaUrl: this.metaUrl });
    });

    return this._loadPromise;
  }

  _preprocessSource(sourceEl, sourceW, sourceH, bbox) {
    this.cropCtx.imageSmoothingEnabled = true;
    this.cropCtx.imageSmoothingQuality = 'high';
    this.cropCtx.clearRect(0, 0, 224, 224);

    if (bbox) {
      const [x1, y1, x2, y2] = bbox;
      this.cropCtx.drawImage(
        sourceEl,
        x1,
        y1,
        Math.max(1, x2 - x1),
        Math.max(1, y2 - y1),
        0,
        0,
        224,
        224
      );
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

  predictFromSource(sourceEl, sourceW, sourceH, handsData = null, filterType = null, topK = 3) {
    if (!this.isReady || !this.worker) return Promise.resolve(null);

    const bbox =
      handsData && handsData.length > 0
        ? computeHandsBbox(handsData, sourceW, sourceH, HF_CROP_PADDING)
        : null;

    const tensorData = this._preprocessSource(sourceEl, sourceW, sourceH, bbox);
    const reqId = this._nextReqId++;
    this.isBusy = true;

    return new Promise((resolve) => {
      this._pending.set(reqId, { resolve, bbox });
      this.worker.postMessage(
        {
          type: 'predict',
          reqId,
          tensorBuffer: tensorData.buffer,
          filterType,
          topK,
        },
        [tensorData.buffer]
      );
    });
  }
}
