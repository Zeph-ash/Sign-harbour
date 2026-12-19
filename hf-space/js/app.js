import {
  BrowserHandProcessor,
  FINGERTIPS,
  GestureRecognizer,
  HAND_CONNECTIONS,
  HF_CROP_PADDING,
  buildGestureGuide,
  computeHandsBbox,
} from './hand-rules.js';
import { SentenceFormer } from './sentence-former.js';
import { resolvePhraseSpeech, speakInBrowser } from './tts-phrases.js';
import { BrowserViTClassifier } from './vit-onnx.js';

const MP_VISION_URL = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs';
const MP_WASM_DIR = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm';
const MAX_UPLOAD_BYTES = 5 * 1024 * 1024;
const MAX_IMAGE_WIDTH = 4096;
const MAX_IMAGE_HEIGHT = 4096;
const MAX_IMAGE_PIXELS = 12 * 1000 * 1000;
const ALLOWED_MIME_TYPES = new Set(['image/jpeg', 'image/png', 'image/webp', 'image/bmp']);

const handProcessor = new BrowserHandProcessor(0.4);
const recognizer = new GestureRecognizer();
const sentenceFormer = new SentenceFormer({ bufferDuration: 10.0, gestureHoldTime: 0.2, pauseThreshold: 0.5, minConfidence: 0.45 });
const vitClassifier = new BrowserViTClassifier();

const state = {
  language: 'English',
  mpVision: null,
  videoLandmarker: null,
  imageLandmarker: null,
  mpLoading: false,
  mpError: null,
  browserStream: null,
  browserCamActive: false,
  browserCamError: null,
  browserFrameBusy: false,
  browserLoopTimer: null,
  captureCanvas: document.createElement('canvas'),
  lastVideoTimestamp: -1,
  fps: 0,
  fpsFrames: 0,
  fpsWindowStart: 0,
  lastAiResult: null,
  lastAiAt: 0,
  aiInFlight: false,
  currentGesture: null,
  confidence: 0,
  topK: [],
  source: 'mediapipe_rules',
  isUploadingImage: false,
  guideData: buildGestureGuide(),
  activeGuideTab: 'ai_isl',
  logs: loadStoredLogs(),
  lastChipsKey: null,
  lastLogsKey: null,
  lastTopKMode: null,
  toastTimer: null,
};

const els = {
  scrollProgress: document.getElementById('scroll-progress'),
  navbar: document.getElementById('site-navbar'),
  heroFrame: document.getElementById('hero-frame'),
  heroOrbitStage: document.getElementById('hero-orbit-stage'),
  podiumStage: document.getElementById('podium-stage'),
  navAiPill: document.getElementById('nav-ai-pill'),
  navAiText: document.getElementById('nav-ai-text'),
  studioAlert: document.getElementById('studio-alert'),
  studioAlertText: document.getElementById('studio-alert-text'),
  studioAlertClose: document.getElementById('studio-alert-close'),
  studioToast: document.getElementById('studio-toast'),
  heroUploadBtn: document.getElementById('hero-upload-btn'),
  modeSwitcher: document.getElementById('mode-switcher'),
  langSwitcher: document.getElementById('lang-switcher'),
  fpsBadge: document.getElementById('fps-badge'),
  cameraToggleBtn: document.getElementById('camera-toggle-btn'),
  cameraRetryBtn: document.getElementById('camera-retry-btn'),
  cameraStage: document.getElementById('camera-stage'),
  browserVideo: document.getElementById('browser-video'),
  overlayCanvas: document.getElementById('overlay-canvas'),
  cameraOffline: document.getElementById('camera-offline'),
  cameraOfflineTitle: document.getElementById('camera-offline-title'),
  cameraOfflineMsg: document.getElementById('camera-offline-msg'),
  liveGesturePill: document.getElementById('live-gesture-pill'),
  liveGestureText: document.getElementById('live-gesture-text'),
  sourceTag: document.getElementById('source-tag'),
  topkBars: document.getElementById('topk-bars'),
  elapsedLabel: document.getElementById('elapsed-label'),
  recordProgressBar: document.getElementById('record-progress-bar'),
  recordProgressFill: document.getElementById('record-progress-fill'),
  outputDisplay: document.getElementById('output-display'),
  confirmedChips: document.getElementById('confirmed-chips'),
  recordBtn: document.getElementById('record-btn'),
  recordBtnLabel: document.getElementById('record-btn-label'),
  speakBtn: document.getElementById('speak-btn'),
  undoBtn: document.getElementById('undo-btn'),
  copyBtn: document.getElementById('copy-btn'),
  clearBtn: document.getElementById('clear-btn'),
  imageDropzone: document.getElementById('image-dropzone'),
  imageFileInput: document.getElementById('image-file-input'),
  dropzoneContent: document.getElementById('dropzone-content'),
  uploadedPreview: document.getElementById('uploaded-preview'),
  clearImageBtn: document.getElementById('clear-image-btn'),
  imageHandsBadge: document.getElementById('image-hands-badge'),
  imageWarningBox: document.getElementById('image-warning-box'),
  imageResultBox: document.getElementById('image-result-box'),
  imagePredLabel: document.getElementById('image-pred-label'),
  imagePredConf: document.getElementById('image-pred-conf'),
  imagePredTop3: document.getElementById('image-pred-top3'),
  guideTabs: document.getElementById('guide-tabs'),
  guideSearch: document.getElementById('guide-search'),
  guideCount: document.getElementById('guide-count'),
  guideGrid: document.getElementById('guide-grid'),
  logsList: document.getElementById('logs-list'),
};

function loadStoredLogs() {
  try {
    const raw = sessionStorage.getItem('sign_harbour_static_logs');
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch (_) {
    return [];
  }
}

function appendSessionLog(mode, language, output) {
  if (!output) return;
  const now = new Date();
  const ts = now.toTimeString().slice(0, 8);
  state.logs.unshift({ timestamp: ts, mode, language, output });
  state.logs = state.logs.slice(0, 15);
  try {
    sessionStorage.setItem('sign_harbour_static_logs', JSON.stringify(state.logs));
  } catch (_) {}
  renderLogs();
}

function showNotice(message, level = 'error') {
  if (!message) {
    els.studioAlert.hidden = true;
    els.studioAlertText.textContent = '';
    return;
  }
  els.studioAlert.classList.remove('warning', 'info');
  if (level === 'warning' || level === 'info') {
    els.studioAlert.classList.add(level);
  }
  els.studioAlertText.textContent = message;
  els.studioAlert.hidden = false;
}

function showToast(message, durationMs = 2400) {
  if (!message || !els.studioToast) return;
  if (state.toastTimer) clearTimeout(state.toastTimer);
  els.studioToast.textContent = message;
  els.studioToast.hidden = false;
  state.toastTimer = setTimeout(() => {
    els.studioToast.hidden = true;
  }, durationMs);
}

function clampPercent(value) {
  const num = Number(value);
  if (!Number.isFinite(num)) return 0;
  return Math.max(0, Math.min(100, Math.round(num * 100)));
}

function setupScrollAndMotion() {
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let scrollTicking = false;

  const updateScroll = () => {
    scrollTicking = false;
    const max = document.documentElement.scrollHeight - window.innerHeight;
    const ratio = max > 0 ? Math.min(1, Math.max(0, window.scrollY / max)) : 0;
    els.scrollProgress.style.transform = `scaleX(${ratio})`;
    els.navbar.classList.toggle('scrolled', window.scrollY > 24);
  };

  window.addEventListener(
    'scroll',
    () => {
      if (!scrollTicking) {
        scrollTicking = true;
        requestAnimationFrame(updateScroll);
      }
    },
    { passive: true }
  );
  updateScroll();

  if (reducedMotion || !('IntersectionObserver' in window)) {
    document.querySelectorAll('.zh, .zv').forEach((el) => el.classList.add('in'));
    return;
  }

  const revealObserver = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add('in');
          if (entry.target.classList.contains('zh')) {
            const words = entry.target.querySelectorAll('.wd i');
            words.forEach((w, idx) => {
              w.style.transitionDelay = `${idx * 70}ms`;
            });
          }
        }
      });
    },
    { threshold: 0.14 }
  );

  document.querySelectorAll('.zh, .zv').forEach((el, idx) => {
    if (el.classList.contains('zv')) {
      el.style.transitionDelay = `${(idx % 4) * 75}ms`;
    }
    revealObserver.observe(el);
  });

  const navLinks = Array.from(document.querySelectorAll('[data-nav-target]'));
  const sectionObserver = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          const target = entry.target.dataset.section;
          navLinks.forEach((link) => {
            link.classList.toggle('active', link.dataset.navTarget === target);
          });
        }
      });
    },
    { rootMargin: '-30% 0px -55% 0px' }
  );
  document.querySelectorAll('section[data-section]').forEach((sec) => sectionObserver.observe(sec));

  if (els.heroFrame && els.heroOrbitStage && els.podiumStage) {
    let targetX = 0;
    let targetY = 0;
    let curX = 0;
    let curY = 0;
    let rafId = null;

    const animateParallax = () => {
      curX += (targetX - curX) * 0.08;
      curY += (targetY - curY) * 0.08;
      els.heroOrbitStage.style.transform = `translate3d(${curX * 14}px, ${curY * 10}px, 0)`;
      els.podiumStage.style.transform = `translate3d(${curX * -8}px, ${curY * -6}px, 0)`;

      if (Math.abs(targetX - curX) > 0.002 || Math.abs(targetY - curY) > 0.002) {
        rafId = requestAnimationFrame(animateParallax);
      } else {
        rafId = null;
      }
    };

    const startParallax = () => {
      if (!rafId) rafId = requestAnimationFrame(animateParallax);
    };

    els.heroFrame.addEventListener('pointermove', (e) => {
      const rect = els.heroFrame.getBoundingClientRect();
      targetX = ((e.clientX - rect.left) / rect.width - 0.5) * 2;
      targetY = ((e.clientY - rect.top) / rect.height - 0.5) * 2;
      startParallax();
    });

    els.heroFrame.addEventListener('pointerleave', () => {
      targetX = 0;
      targetY = 0;
      startParallax();
    });
  }
}

async function ensureMediaPipeVision() {
  if (state.mpVision) return state.mpVision;
  state.mpVision = await import(MP_VISION_URL);
  return state.mpVision;
}

async function ensureVideoLandmarker() {
  if (state.videoLandmarker) return state.videoLandmarker;
  const vision = await ensureMediaPipeVision();
  const fileset = await vision.FilesetResolver.forVisionTasks(MP_WASM_DIR);
  state.videoLandmarker = await vision.HandLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: './models/hand_landmarker.task' },
    runningMode: 'VIDEO',
    numHands: 2,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
  return state.videoLandmarker;
}

async function ensureImageLandmarker() {
  if (state.imageLandmarker) return state.imageLandmarker;
  const vision = await ensureMediaPipeVision();
  const fileset = await vision.FilesetResolver.forVisionTasks(MP_WASM_DIR);
  state.imageLandmarker = await vision.HandLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: './models/hand_landmarker.task' },
    runningMode: 'IMAGE',
    numHands: 2,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
  return state.imageLandmarker;
}

function updateNavStatus(text) {
  els.navAiText.textContent = text;
  els.navAiPill.classList.toggle('ready', vitClassifier.isReady);
  els.navAiPill.classList.toggle('error', Boolean((vitClassifier.loadError || state.mpError) && !vitClassifier.isReady));
}

function speakText(textOverride = null) {
  const targetText =
    textOverride ||
    sentenceFormer.lastCompletedSentence ||
    (sentenceFormer.confirmedGestures.length ? sentenceFormer.formSentence() : '');

  if (!targetText) {
    const resolved = resolvePhraseSpeech('', state.language);
    if (resolved.status === 'empty') {
      showToast('Nothing recognized yet to speak.');
      return;
    }
  }

  const res = speakInBrowser(targetText, state.language);
  if (res.status === 'empty') {
    showToast('Nothing recognized yet to speak.');
    return;
  }
  if (res.status === 'started') {
    if (res.translationUsed === false) {
      showNotice(
        'Selected phrase is not in the built-in Hindi/Tamil dictionary; speaking original English text.',
        'info'
      );
    } else {
      showNotice('');
      showToast(`Speaking: ${res.translatedText || res.spoken}`);
    }
  } else {
    showNotice(res.error || 'No speech engine is available in this browser.', 'warning');
  }
}

function drawHandOverlay(ctx, w, h, hands, result) {
  ctx.clearRect(0, 0, w, h);

  (hands || []).forEach((hand) => {
    const lms = hand.landmarks || [];
    if (lms.length < 21) return;

    ctx.strokeStyle = 'rgba(16, 185, 129, 0.85)';
    ctx.lineWidth = 2;
    HAND_CONNECTIONS.forEach(([a, b]) => {
      ctx.beginPath();
      ctx.moveTo(lms[a].x * w, lms[a].y * h);
      ctx.lineTo(lms[b].x * w, lms[b].y * h);
      ctx.stroke();
    });

    const states = hand.features?.finger_states || {};
    FINGERTIPS.forEach(([idx, name]) => {
      const pt = lms[idx];
      ctx.beginPath();
      ctx.arc(pt.x * w, pt.y * h, 6, 0, Math.PI * 2);
      ctx.fillStyle = states[name] ? '#10b981' : '#ef4444';
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = '#ffffff';
      ctx.stroke();
    });
  });

  if (result?.bbox && result.bbox.length === 4) {
    const [x1, y1, x2, y2] = result.bbox;
    ctx.strokeStyle = '#7c5cff';
    ctx.lineWidth = 3;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    if (result.gesture) {
      const pct = clampPercent(result.confidence);
      const tag = `ViT-ISL: ${result.gesture} (${pct}%)`;
      ctx.font = '700 15px Manrope, sans-serif';
      const tw = ctx.measureText(tag).width + 14;
      const ty = Math.max(24, y1 - 8);
      ctx.fillStyle = 'rgba(90, 59, 217, 0.9)';
      ctx.fillRect(x1, ty - 20, tw, 24);
      ctx.fillStyle = '#ffffff';
      ctx.fillText(tag, x1 + 7, ty - 3);
    }
  }
}

function renderTopK(topK) {
  if (!topK || topK.length === 0) {
    if (state.lastTopKMode !== 'empty') {
      state.lastTopKMode = 'empty';
      els.topkBars.replaceChildren();
      const empty = document.createElement('div');
      empty.className = 'topk-empty';
      empty.textContent = 'Show 1 or 2 hands in front of the camera to see live probability scores.';
      els.topkBars.appendChild(empty);
    }
    return;
  }

  const count = Math.min(3, topK.length);
  if (state.lastTopKMode !== `rows:${count}`) {
    state.lastTopKMode = `rows:${count}`;
    els.topkBars.replaceChildren();
    for (let i = 0; i < count; i += 1) {
      const row = document.createElement('div');
      row.className = 'topk-row';
      const lbl = document.createElement('span');
      const track = document.createElement('div');
      track.className = 'topk-track';
      const fill = document.createElement('div');
      fill.className = 'topk-fill';
      track.appendChild(fill);
      const val = document.createElement('span');
      val.className = 'tabular';
      row.append(lbl, track, val);
      els.topkBars.appendChild(row);
    }
  }

  const rows = els.topkBars.children;
  for (let i = 0; i < count; i += 1) {
    const item = topK[i];
    const pct = clampPercent(item.confidence);
    const row = rows[i];
    row.children[0].textContent = String(item.label ?? '');
    row.children[1].firstChild.style.width = `${pct}%`;
    row.children[2].textContent = `${pct}%`;
  }
}

function renderChips() {
  const list = sentenceFormer.confirmedGestures;
  const key = JSON.stringify(list);
  if (key === state.lastChipsKey) return;
  state.lastChipsKey = key;

  els.confirmedChips.replaceChildren();
  if (list.length > 0) {
    list.forEach((g) => {
      const chip = document.createElement('span');
      chip.className = 'chip';
      chip.textContent = String(g);
      els.confirmedChips.appendChild(chip);
    });
  } else {
    const placeholder = document.createElement('span');
    placeholder.className = 'chip-placeholder';
    placeholder.textContent = 'Confirmed sign sequence will appear here';
    els.confirmedChips.appendChild(placeholder);
  }
}

function renderLogs() {
  const key = JSON.stringify(state.logs);
  if (key === state.lastLogsKey) return;
  state.lastLogsKey = key;

  els.logsList.replaceChildren();
  if (!state.logs || state.logs.length === 0) {
    const empty = document.createElement('div');
    empty.className = 'zo-empty';
    empty.textContent = 'No recognitions recorded in this browser tab yet. Start recording or upload an image above.';
    els.logsList.appendChild(empty);
    return;
  }

  state.logs.forEach((row) => {
    const line = document.createElement('div');
    line.className = 'zo-row';

    const ts = document.createElement('span');
    ts.textContent = row.timestamp || '';

    const modeWrap = document.createElement('span');
    const modeCode = document.createElement('code');
    modeCode.textContent = row.mode || '';
    modeWrap.appendChild(modeCode);

    const lang = document.createElement('span');
    lang.textContent = row.language || '';

    const output = document.createElement('strong');
    output.textContent = row.output || '';

    line.append(ts, modeWrap, lang, output);
    els.logsList.appendChild(line);
  });
}

function renderCameraArea() {
  els.browserVideo.hidden = !state.browserCamActive;
  els.overlayCanvas.hidden = !state.browserCamActive;
  els.cameraToggleBtn.textContent = state.browserCamActive ? 'Pause Cam' : 'Start Cam';

  if (state.browserCamActive) {
    els.cameraOffline.hidden = true;
  } else {
    els.cameraOffline.hidden = false;
    els.cameraOfflineTitle.textContent = state.browserCamError || 'Browser Camera Ready';
    els.cameraOfflineMsg.textContent = state.browserCamError
      ? 'Allow webcam permissions in your browser, or upload an ISL photo on the right.'
      : 'Click "Start Camera" to recognize signs live in your browser (zero server upload).';
  }
}

function syncUI() {
  els.modeSwitcher.querySelectorAll('.seg-btn').forEach((btn) => {
    const active = btn.dataset.mode === recognizer.mode;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-pressed', active ? 'true' : 'false');
  });

  els.langSwitcher.querySelectorAll('.seg-btn').forEach((btn) => {
    const active = btn.dataset.lang === state.language;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-pressed', active ? 'true' : 'false');
  });

  els.fpsBadge.textContent = state.browserCamActive ? `${state.fps} FPS` : '0 FPS';
  renderCameraArea();

  const detected = Boolean(state.currentGesture);
  els.cameraStage.classList.toggle('has-detection', detected);
  if (detected) {
    const pct = clampPercent(state.confidence);
    els.liveGestureText.textContent = `✓ ${state.currentGesture} (${pct}%)`;
    els.liveGesturePill.classList.add('detected');
  } else {
    els.liveGestureText.textContent = state.browserCamActive ? 'Waiting for hands...' : 'Camera paused';
    els.liveGesturePill.classList.remove('detected');
  }

  if (state.source === 'huggingface_vit') {
    const backendTag = vitClassifier.backend === 'webgpu' ? 'WebGPU FP16' : 'WASM INT8';
    const latTag = Number.isFinite(vitClassifier.lastInferMs) ? ` · ${vitClassifier.lastInferMs} ms` : '';
    els.sourceTag.textContent = `Hemg/ISL-ViT · ${backendTag}${latTag}`;
  } else {
    els.sourceTag.textContent = 'MediaPipe Rules';
  }
  renderTopK(state.topK);

  const progress = sentenceFormer.getProgress();
  if (progress.completion) {
    onRecordingCompleted(progress.completion.sentence);
  }

  const pctProgress = clampPercent(progress.progress);
  els.elapsedLabel.textContent = `${progress.elapsed.toFixed(1)}s / ${sentenceFormer.bufferDuration.toFixed(1)}s`;
  els.recordProgressFill.style.width = `${pctProgress}%`;
  els.recordProgressBar.setAttribute('aria-valuenow', String(pctProgress));
  els.outputDisplay.classList.toggle('is-recording', sentenceFormer.isRecording);

  if (sentenceFormer.isRecording) {
    els.recordBtn.classList.add('recording');
    els.recordBtnLabel.textContent = '⏹ Stop Recording';
    els.outputDisplay.textContent = sentenceFormer.confirmedGestures.length
      ? sentenceFormer.confirmedGestures.join(' → ')
      : 'Recording... hold a sign steady';
  } else {
    els.recordBtn.classList.remove('recording');
    els.recordBtnLabel.textContent = '▶ Start Recording';
    els.outputDisplay.textContent = sentenceFormer.lastCompletedSentence || 'Waiting for gestures...';
  }

  const hasGestures = sentenceFormer.confirmedGestures.length > 0;
  els.undoBtn.disabled = !hasGestures;
  els.copyBtn.disabled = !(sentenceFormer.lastCompletedSentence || hasGestures);

  renderChips();
  renderLogs();
}

function onRecordingCompleted(sentence) {
  if (sentence) {
    appendSessionLog(recognizer.mode, state.language, sentence);
    speakText(sentence);
  }
}

function scheduleNextFrame() {
  if (!state.browserCamActive) return;
  if (typeof requestAnimationFrame === 'function' && !document.hidden) {
    state.browserLoopTimer = requestAnimationFrame(runBrowserFrameLoop);
  } else {
    state.browserLoopTimer = setTimeout(runBrowserFrameLoop, 60);
  }
}

function triggerBackgroundViT(videoWidth, videoHeight, handsData) {
  if (!vitClassifier.isReady || state.aiInFlight || recognizer.mode === 'sentence') return;
  const nowMs = performance.now();
  const cooldownMs = vitClassifier.backend === 'webgpu' ? 75 : 220;
  if (nowMs - state.lastAiAt < cooldownMs) return;

  const activeMode = recognizer.mode;
  const filterType =
    activeMode === 'alphabet' ? 'alphabet' : activeMode === 'numbers' ? 'numbers' : null;

  state.aiInFlight = true;
  state.lastAiAt = nowMs;

  vitClassifier
    .predictFromSource(state.captureCanvas, videoWidth, videoHeight, handsData, filterType, 3)
    .then((res) => {
      if (state.browserCamActive && recognizer.mode === activeMode && res) {
        state.lastAiResult = res;
      }
    })
    .catch(() => {})
    .finally(() => {
      state.aiInFlight = false;
    });
}

async function runBrowserFrameLoop() {
  if (!state.browserCamActive) return;
  const video = els.browserVideo;
  if (!video || video.readyState < 2 || state.browserFrameBusy) {
    scheduleNextFrame();
    return;
  }

  const w = video.videoWidth || 640;
  const h = video.videoHeight || 480;
  state.captureCanvas.width = w;
  state.captureCanvas.height = h;
  const cctx = state.captureCanvas.getContext('2d');

  // Mirror webcam feed to match natural selfie orientation
  cctx.save();
  cctx.translate(w, 0);
  cctx.scale(-1, 1);
  cctx.drawImage(video, 0, 0, w, h);
  cctx.restore();

  state.browserFrameBusy = true;

  try {
    const landmarker = await ensureVideoLandmarker();
    let ts = Math.round(performance.now());
    if (ts <= state.lastVideoTimestamp) {
      ts = state.lastVideoTimestamp + 1;
    }
    state.lastVideoTimestamp = ts;

    // Decoupled fast MediaPipe tracking (~20-30 FPS); ViT runs asynchronously in Web Worker
    const mpResult = landmarker.detectForVideo(state.captureCanvas, ts);
    const handsData = handProcessor.processResults(mpResult, true);

    if (handsData.length === 0) {
      state.lastAiResult = null;
    } else if (vitClassifier.isReady && recognizer.mode !== 'sentence') {
      triggerBackgroundViT(w, h, handsData);
    }

    const aiResult =
      handsData.length > 0 && recognizer.mode !== 'sentence' ? state.lastAiResult : null;
    const rec = recognizer.recognize({ handsData, aiResult, stabilize: true });
    if (handsData.length > 0 && recognizer.mode !== 'sentence' && !rec.bbox) {
      rec.bbox = computeHandsBbox(handsData, w, h, HF_CROP_PADDING);
    }

    state.currentGesture = rec.gesture;
    state.confidence = rec.confidence;
    state.topK = rec.top_k || [];
    state.source = rec.source;

    if (sentenceFormer.isRecording) {
      const stepRes = sentenceFormer.addGesture(rec.gesture, rec.confidence);
      if (stepRes.completed) {
        onRecordingCompleted(stepRes.sentence);
      }
    }

    if (els.overlayCanvas.width !== w || els.overlayCanvas.height !== h) {
      els.overlayCanvas.width = w;
      els.overlayCanvas.height = h;
    }
    drawHandOverlay(els.overlayCanvas.getContext('2d'), w, h, handsData, rec);

    const nowFps = performance.now();
    if (!state.fpsWindowStart) state.fpsWindowStart = nowFps;
    state.fpsFrames += 1;
    const fpsSpan = nowFps - state.fpsWindowStart;
    if (fpsSpan >= 500) {
      state.fps = Math.round((state.fpsFrames * 1000) / fpsSpan);
      state.fpsFrames = 0;
      state.fpsWindowStart = nowFps;
    }
    syncUI();
  } catch (err) {
    state.mpError = err?.message || 'Camera inference error';
    showNotice(`Live tracking error: ${state.mpError}`, 'warning');
  } finally {
    state.browserFrameBusy = false;
    scheduleNextFrame();
  }
}

async function startBrowserCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    state.browserCamError = 'Browser webcam API is unavailable (requires HTTPS or localhost).';
    showNotice(state.browserCamError, 'warning');
    syncUI();
    return;
  }

  try {
    state.browserCamError = null;
    els.cameraOfflineTitle.textContent = 'Starting MediaPipe Hand Landmarker...';
    await ensureVideoLandmarker();

    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
      audio: false,
    });
    state.browserStream = stream;
    state.browserCamActive = true;
    handProcessor.resetSmoothing();
    els.browserVideo.srcObject = stream;
    await els.browserVideo.play();
    showNotice('');
    syncUI();
    runBrowserFrameLoop();
  } catch (err) {
    state.browserCamActive = false;
    state.browserCamError = `Webcam or MediaPipe error: ${err?.message || err}`;
    showNotice(state.browserCamError, 'warning');
    syncUI();
  }
}

function stopBrowserCamera() {
  state.browserCamActive = false;
  if (state.browserLoopTimer) {
    if (typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(state.browserLoopTimer);
    }
    clearTimeout(state.browserLoopTimer);
    state.browserLoopTimer = null;
  }
  if (state.browserStream) {
    state.browserStream.getTracks().forEach((track) => track.stop());
    state.browserStream = null;
  }
  if (els.browserVideo) {
    els.browserVideo.srcObject = null;
    els.browserVideo.hidden = true;
  }
  if (els.overlayCanvas) {
    const ctx = els.overlayCanvas.getContext('2d');
    ctx.clearRect(0, 0, els.overlayCanvas.width, els.overlayCanvas.height);
    els.overlayCanvas.hidden = true;
  }
  state.currentGesture = null;
  state.confidence = 0;
  state.lastAiResult = null;
  state.aiInFlight = false;
  state.fps = 0;
  state.fpsFrames = 0;
  state.fpsWindowStart = 0;
  handProcessor.resetSmoothing();
}

function resetImagePreview() {
  els.uploadedPreview.removeAttribute('src');
  els.uploadedPreview.hidden = true;
  els.dropzoneContent.hidden = false;
  els.clearImageBtn.hidden = true;
  els.imageWarningBox.hidden = true;
  els.imageResultBox.hidden = true;
  els.imageHandsBadge.textContent = 'Ready';
  els.imageFileInput.value = '';
}

function loadFileToImage(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error('Could not decode uploaded image file.'));
    };
    img.src = url;
  });
}

async function handleImageFile(file) {
  if (!file || state.isUploadingImage) return;
  if (!ALLOWED_MIME_TYPES.has(file.type)) {
    showNotice('Unsupported file type. Upload a JPEG, PNG, WEBP, or BMP image.', 'error');
    return;
  }
  if (file.size <= 0) {
    showNotice('Uploaded image file is empty.', 'error');
    return;
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    showNotice(`Image exceeds ${Math.round(MAX_UPLOAD_BYTES / (1024 * 1024))} MB upload limit.`, 'error');
    return;
  }

  state.isUploadingImage = true;
  els.imageDropzone.classList.add('loading');
  els.imageHandsBadge.textContent = 'Analyzing...';
  els.imageWarningBox.hidden = true;
  showNotice('');

  try {
    const img = await loadFileToImage(file);
    const w = img.naturalWidth;
    const h = img.naturalHeight;
    if (w > MAX_IMAGE_WIDTH || h > MAX_IMAGE_HEIGHT || w * h > MAX_IMAGE_PIXELS) {
      throw new Error(`Image dimensions (${w}x${h}) exceed 4096x4096 / 12 MP limit.`);
    }

    const imgCanvas = document.createElement('canvas');
    imgCanvas.width = w;
    imgCanvas.height = h;
    const ctx = imgCanvas.getContext('2d');
    ctx.drawImage(img, 0, 0, w, h);

    const landmarker = await ensureImageLandmarker();
    const mpResult = landmarker.detect(imgCanvas);
    const handsData = handProcessor.processResults(mpResult, false);

    let aiResult = null;
    const filterType =
      recognizer.mode === 'alphabet' ? 'alphabet' : recognizer.mode === 'numbers' ? 'numbers' : null;

    if (vitClassifier.isReady) {
      aiResult = await vitClassifier.predictFromSource(imgCanvas, w, h, handsData, filterType, 3);
    }

    let label = null;
    let confidence = 0;
    let topK = [];
    let bbox = aiResult?.bbox || null;
    let reliable = true;
    let warning = null;

    if (handsData.length === 0) {
      reliable = false;
      if (aiResult) {
        label = aiResult.label;
        confidence = aiResult.confidence;
        topK = aiResult.top_k || [];
        warning =
          'No hand landmarks detected by MediaPipe; raw image classification may be unreliable on non-hand objects.';
      } else {
        label = null;
        confidence = 0;
        warning = 'No hands detected, and the ViT ONNX model is still loading.';
      }
    } else if (aiResult) {
      label = aiResult.label;
      confidence = aiResult.confidence;
      topK = aiResult.top_k || [];
      if (confidence < 0.45) {
        reliable = false;
        warning = 'Low confidence prediction; ensure clear lighting and uncropped hand pose.';
      }
    } else {
      const ruleRec = recognizer.recognize({ handsData, aiResult: null, stabilize: false });
      label = ruleRec.gesture;
      confidence = ruleRec.confidence;
      warning = vitClassifier.isLoading
        ? 'ViT ONNX is still downloading; showing MediaPipe rule fallback result.'
        : 'Using MediaPipe rule fallback for this image.';
    }

    // Draw visual overlay onto preview copy
    const overlayResult = { gesture: label, confidence, bbox };
    const annotCanvas = document.createElement('canvas');
    annotCanvas.width = w;
    annotCanvas.height = h;
    const actx = annotCanvas.getContext('2d');
    actx.drawImage(imgCanvas, 0, 0);

    // Draw hands & bbox on top cleanly (preserve image pixels underneath)
    const layerCanvas = document.createElement('canvas');
    layerCanvas.width = w;
    layerCanvas.height = h;
    drawHandOverlay(layerCanvas.getContext('2d'), w, h, handsData, overlayResult);
    actx.drawImage(layerCanvas, 0, 0);

    els.uploadedPreview.src = annotCanvas.toDataURL('image/jpeg', 0.9);
    els.uploadedPreview.hidden = false;
    els.dropzoneContent.hidden = true;
    els.clearImageBtn.hidden = false;

    els.imageHandsBadge.textContent = `${handsData.length} Hand(s)`;
    els.imageResultBox.hidden = false;
    els.imageResultBox.classList.toggle('unreliable', !reliable);
    els.imagePredLabel.textContent = label || '—';
    els.imagePredConf.textContent = `${clampPercent(confidence)}%`;
    els.imagePredTop3.textContent = topK
      .map((t) => `${t.label} ${clampPercent(t.confidence)}%`)
      .join(' · ');

    if (warning) {
      els.imageWarningBox.textContent = warning;
      els.imageWarningBox.hidden = false;
    }

    if (label) {
      appendSessionLog(`photo:${recognizer.mode}`, state.language, label);
    }
  } catch (err) {
    els.imageHandsBadge.textContent = 'Error';
    showNotice(`Image prediction failed: ${err?.message || err}`, 'error');
  } finally {
    state.isUploadingImage = false;
    els.imageDropzone.classList.remove('loading');
    els.imageFileInput.value = '';
  }
}

function renderGuide() {
  const query = (els.guideSearch.value || '').trim().toLowerCase();
  const section = state.guideData[state.activeGuideTab] || {};
  const allEntries = Object.entries(section);
  const entries = allEntries.filter(([key, info]) => {
    if (!query) return true;
    return (
      key.toLowerCase().includes(query) ||
      (info.name || '').toLowerCase().includes(query) ||
      (info.description || '').toLowerCase().includes(query) ||
      (info.category || '').toLowerCase().includes(query)
    );
  });

  els.guideCount.textContent = query
    ? `${entries.length} / ${allEntries.length} signs`
    : `${allEntries.length} signs`;

  els.guideGrid.replaceChildren();
  if (entries.length === 0) {
    const empty = document.createElement('div');
    empty.className = 'topk-empty';
    empty.textContent = 'No matching signs found.';
    els.guideGrid.appendChild(empty);
    return;
  }

  entries.forEach(([key, info]) => {
    const card = document.createElement('button');
    card.type = 'button';
    card.className = 'guide-card guide-card-btn';
    card.setAttribute('aria-label', `Speak ${info.name || key}`);

    const top = document.createElement('div');
    top.className = 'guide-top';

    const title = document.createElement('span');
    title.textContent = `${info.emoji || '🤟'} ${info.name || ''}`;

    const cat = document.createElement('span');
    cat.className = 'guide-cat';
    cat.textContent = info.category || '';

    top.append(title, cat);

    const desc = document.createElement('small');
    desc.textContent = info.description || '';

    card.append(top, desc);
    card.addEventListener('click', () => speakText(info.name || key));
    els.guideGrid.appendChild(card);
  });
}

function bindEvents() {
  window.addEventListener('beforeunload', stopBrowserCamera);
  els.studioAlertClose.addEventListener('click', () => showNotice(''));

  els.modeSwitcher.addEventListener('click', (e) => {
    const btn = e.target.closest('.seg-btn');
    if (!btn) return;
    recognizer.setMode(btn.dataset.mode);
    state.currentGesture = null;
    state.confidence = 0;
    state.topK = [];
    state.lastAiResult = null;
    showNotice('');
    syncUI();
    showToast(`Mode: ${btn.textContent.trim()}`);
  });

  els.langSwitcher.addEventListener('click', (e) => {
    const btn = e.target.closest('.seg-btn');
    if (!btn) return;
    state.language = btn.dataset.lang || 'English';
    showNotice('');
    syncUI();
    showToast(`Voice: ${state.language}`);
  });

  els.recordBtn.addEventListener('click', () => {
    if (sentenceFormer.isRecording) {
      const sentence = sentenceFormer.stopRecording();
      onRecordingCompleted(sentence);
    } else {
      sentenceFormer.startRecording();
      state.lastChipsKey = null;
    }
    showNotice('');
    syncUI();
  });

  els.undoBtn.addEventListener('click', () => {
    sentenceFormer.undoLast();
    state.lastChipsKey = null;
    showNotice('');
    syncUI();
  });

  els.copyBtn.addEventListener('click', async () => {
    const text = (els.outputDisplay.textContent || '').trim();
    if (!text || text === 'Waiting for gestures...' || text === 'Recording... hold a sign steady') {
      showToast('Nothing to copy yet.');
      return;
    }
    try {
      await navigator.clipboard.writeText(text);
      showToast(`Copied "${text}"`);
    } catch (_) {
      showNotice('Clipboard access blocked by browser.', 'warning');
    }
  });

  els.clearBtn.addEventListener('click', () => {
    sentenceFormer.clear();
    state.lastChipsKey = null;
    showNotice('');
    syncUI();
  });

  els.speakBtn.addEventListener('click', () => speakText(null));

  const toggleCam = async () => {
    if (state.browserCamActive) {
      stopBrowserCamera();
      syncUI();
    } else {
      await startBrowserCamera();
    }
  };
  els.cameraToggleBtn.addEventListener('click', toggleCam);
  els.cameraRetryBtn.addEventListener('click', toggleCam);
  els.clearImageBtn.addEventListener('click', resetImagePreview);

  els.heroUploadBtn.addEventListener('click', () => {
    document.getElementById('studio').scrollIntoView({ behavior: 'smooth' });
    setTimeout(() => els.imageFileInput.click(), 350);
  });

  els.imageDropzone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      els.imageFileInput.click();
    }
  });

  els.imageFileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files[0]) {
      handleImageFile(e.target.files[0]);
    }
  });

  ['dragenter', 'dragover'].forEach((evtName) => {
    els.imageDropzone.addEventListener(evtName, (e) => {
      e.preventDefault();
      els.imageDropzone.classList.add('dragover');
    });
  });

  ['dragleave', 'drop'].forEach((evtName) => {
    els.imageDropzone.addEventListener(evtName, (e) => {
      e.preventDefault();
      els.imageDropzone.classList.remove('dragover');
    });
  });

  els.imageDropzone.addEventListener('drop', (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) handleImageFile(file);
  });

  els.guideTabs.addEventListener('click', (e) => {
    const btn = e.target.closest('.seg-btn');
    if (!btn) return;
    state.activeGuideTab = btn.dataset.guide;
    els.guideTabs.querySelectorAll('.seg-btn').forEach((b) => {
      const active = b === btn;
      b.classList.toggle('active', active);
      b.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
    renderGuide();
  });

  els.guideSearch.addEventListener('input', renderGuide);
}

setupScrollAndMotion();
bindEvents();
renderGuide();
syncUI();

// Preload quantized ONNX ViT model asynchronously in browser WASM without blocking rule modes or UI
vitClassifier.load((statusMsg) => updateNavStatus(statusMsg));

// Independent 100ms recording timer ensuring timeout finalizes cleanly even with paused camera / 0 hands
setInterval(() => {
  if (sentenceFormer.isRecording) {
    syncUI();
  }
}, 100);
