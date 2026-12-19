(() => {
  function getOrCreateSessionId() {
    let sid = sessionStorage.getItem('isl_session_id');
    if (!sid) {
      sid =
        typeof crypto !== 'undefined' && crypto.randomUUID
          ? crypto.randomUUID().replace(/-/g, '')
          : `sess_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
      sessionStorage.setItem('isl_session_id', sid);
    }
    return sid;
  }

  const HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [0, 9], [9, 10], [10, 11], [11, 12],
    [0, 13], [13, 14], [14, 15], [15, 16],
    [0, 17], [17, 18], [18, 19], [19, 20],
    [5, 9], [9, 13], [13, 17],
  ];
  const FINGERTIPS = [
    [4, 'thumb'],
    [8, 'index'],
    [12, 'middle'],
    [16, 'ring'],
    [20, 'pinky'],
  ];

  const state = {
    sessionId: getOrCreateSessionId(),
    cloudMode: false,
    cameraMode: 'server', // 'server' or 'browser'
    browserStream: null,
    browserCamActive: false,
    browserCamError: null,
    browserLoopTimer: null,
    browserFrameBusy: false,
    captureCanvas: document.createElement('canvas'),
    guideData: {},
    activeGuideTab: 'ai_isl',
    pollFailures: 0,
    isPolling: false,
    isUploadingImage: false,
    streamActive: false,
    apiToken: sessionStorage.getItem('isl_api_token') || '',
    authRequired: false,
    lastChipsKey: null,
    lastLogsKey: null,
    lastTopKMode: null,
    wasRecording: false,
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
    authBar: document.getElementById('auth-bar'),
    apiTokenInput: document.getElementById('api-token-input'),
    apiTokenSave: document.getElementById('api-token-save'),
    heroUploadBtn: document.getElementById('hero-upload-btn'),
    modeSwitcher: document.getElementById('mode-switcher'),
    langSwitcher: document.getElementById('lang-switcher'),
    camModeBtn: document.getElementById('cam-mode-btn'),
    fpsBadge: document.getElementById('fps-badge'),
    cameraToggleBtn: document.getElementById('camera-toggle-btn'),
    cameraRetryBtn: document.getElementById('camera-retry-btn'),
    cameraStage: document.getElementById('camera-stage'),
    videoFeed: document.getElementById('video-feed'),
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
    if (state.toastTimer) {
      clearTimeout(state.toastTimer);
    }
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

  function requestHeaders(extra = {}) {
    const headers = {
      'X-Session-Id': state.sessionId,
      ...extra,
    };
    if (state.apiToken) {
      headers['X-API-Token'] = state.apiToken;
    }
    return headers;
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

  async function postJson(url, payload = {}) {
    const res = await fetch(url, {
      method: 'POST',
      headers: requestHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify(payload),
    });
    const body = await res.json().catch(() => ({}));
    if (res.status === 401) {
      state.authRequired = true;
      els.authBar.hidden = false;
    }
    if (!res.ok) {
      throw new Error(body.detail || `Request failed (HTTP ${res.status})`);
    }
    return body;
  }

  function browserSpeakFallback(text, langCode) {
    if (!text || !('speechSynthesis' in window)) {
      return false;
    }
    try {
      const map = { en: 'en-IN', hi: 'hi-IN', ta: 'ta-IN' };
      const utter = new SpeechSynthesisUtterance(text);
      utter.lang = map[langCode] || 'en-IN';
      window.speechSynthesis.cancel();
      window.speechSynthesis.speak(utter);
      return true;
    } catch (_) {
      return false;
    }
  }

  async function speakText(textOverride = null) {
    const payload = textOverride ? { text: textOverride } : {};
    const data = await postJson('/api/speak', payload);
    if (data.status === 'empty') {
      showToast('Nothing recognized yet to speak.');
      return;
    }
    if (data.played_by === 'backend') {
      if (data.translation_used === false) {
        showNotice(
          'Selected phrase is not in the built-in Hindi/Tamil dictionary; speaking original English text.',
          'info'
        );
      } else {
        showNotice('');
        showToast(`Speaking: ${data.translated_text || data.spoken}`);
      }
      return;
    }
    if (data.fallback_recommended) {
      if (data.translation_used === false) {
        showNotice(
          'Selected phrase is not in the built-in Hindi/Tamil dictionary; speaking original English text.',
          'info'
        );
      }
      const ok = browserSpeakFallback(data.translated_text || data.spoken, data.language || 'en');
      if (ok) {
        showToast(`Speaking (browser): ${data.translated_text || data.spoken}`);
      } else {
        showNotice(data.error || 'No speech engine is available on this system.', 'warning');
      }
    }
  }

  function drawBrowserOverlay(result) {
    const canvas = els.overlayCanvas;
    const video = els.browserVideo;
    if (!canvas || !video || !state.browserCamActive) return;

    const w = video.videoWidth || 640;
    const h = video.videoHeight || 480;
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, w, h);

    if (!result) return;

    // Draw MediaPipe hand landmarks & extended/curled fingertip markers
    (result.hands || []).forEach((hand) => {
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

      const states = hand.finger_states || {};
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

    // Draw ViT bounding box
    if (result.bbox && result.bbox.length === 4) {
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

  async function runBrowserFrameLoop() {
    if (!state.browserCamActive || state.cameraMode !== 'browser') return;
    const video = els.browserVideo;
    if (!video || video.readyState < 2 || state.browserFrameBusy) {
      state.browserLoopTimer = setTimeout(runBrowserFrameLoop, 120);
      return;
    }

    const w = video.videoWidth || 640;
    const h = video.videoHeight || 480;
    state.captureCanvas.width = w;
    state.captureCanvas.height = h;
    const cctx = state.captureCanvas.getContext('2d');
    // Draw mirrored frame so left/right matches natural selfie orientation
    cctx.save();
    cctx.translate(w, 0);
    cctx.scale(-1, 1);
    cctx.drawImage(video, 0, 0, w, h);
    cctx.restore();

    state.browserFrameBusy = true;
    const t0 = performance.now();

    state.captureCanvas.toBlob(
      async (blob) => {
        try {
          if (!blob || !state.browserCamActive) return;
          const fd = new FormData();
          fd.append('file', blob, 'frame.jpg');
          const res = await fetch('/api/predict-frame', {
            method: 'POST',
            headers: requestHeaders(),
            body: fd,
          });
          if (res.status === 401) {
            state.authRequired = true;
            els.authBar.hidden = false;
            stopBrowserCamera();
            return;
          }
          if (res.ok) {
            const payload = await res.json();
            drawBrowserOverlay(payload);
            const dt = Math.max(1, performance.now() - t0);
            els.fpsBadge.textContent = `${Math.round(1000 / dt)} FPS`;
            if (payload.state) {
              syncUI(payload.state);
            }
          }
        } catch (_) {
          // Transient frame upload drop ignored; next frame continues
        } finally {
          state.browserFrameBusy = false;
          if (state.browserCamActive && state.cameraMode === 'browser') {
            state.browserLoopTimer = setTimeout(runBrowserFrameLoop, 110);
          }
        }
      },
      'image/jpeg',
      0.78
    );
  }

  async function startBrowserCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      state.browserCamError = 'Browser webcam API is unavailable (requires HTTPS or localhost).';
      showNotice(state.browserCamError, 'warning');
      renderCameraArea(false, state.browserCamError);
      return;
    }

    try {
      state.browserCamError = null;
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
        audio: false,
      });
      state.browserStream = stream;
      state.browserCamActive = true;
      els.browserVideo.srcObject = stream;
      await els.browserVideo.play();
      renderCameraArea(true, null);
      showNotice('');
      runBrowserFrameLoop();
    } catch (err) {
      state.browserCamActive = false;
      state.browserCamError = `Webcam permission or device error: ${err.message}`;
      showNotice(state.browserCamError, 'warning');
      renderCameraArea(false, state.browserCamError);
    }
  }

  function stopBrowserCamera() {
    state.browserCamActive = false;
    if (state.browserLoopTimer) {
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
  }

  function renderCameraArea(active, errorMsg) {
    if (state.cameraMode === 'browser') {
      els.videoFeed.hidden = true;
      if (state.streamActive || els.videoFeed.getAttribute('src')) {
        state.streamActive = false;
        els.videoFeed.removeAttribute('src');
      }
      els.browserVideo.hidden = !state.browserCamActive;
      els.overlayCanvas.hidden = !state.browserCamActive;
      els.cameraToggleBtn.textContent = state.browserCamActive ? 'Pause Cam' : 'Start Cam';

      if (state.browserCamActive) {
        els.cameraOffline.hidden = true;
      } else {
        els.cameraOffline.hidden = false;
        els.cameraOfflineTitle.textContent = errorMsg || 'Browser Camera Ready';
        els.cameraOfflineMsg.textContent = errorMsg
          ? 'Allow webcam permissions in your browser, or upload an ISL photo on the right.'
          : 'Click "Start Camera" to use your own webcam directly in the browser.';
      }
      return;
    }

    // Server MJPEG webcam mode
    els.browserVideo.hidden = true;
    els.overlayCanvas.hidden = true;
    els.videoFeed.hidden = !active;
    els.cameraToggleBtn.textContent = active ? 'Pause Cam' : 'Start Cam';

    if (active) {
      els.cameraOffline.hidden = true;
      if (!state.streamActive) {
        state.streamActive = true;
        els.videoFeed.setAttribute('src', `/api/video_feed?t=${Date.now()}`);
      }
    } else {
      if (state.streamActive || els.videoFeed.getAttribute('src')) {
        state.streamActive = false;
        els.videoFeed.removeAttribute('src');
      }
      els.cameraOffline.hidden = false;
      els.cameraOfflineTitle.textContent = errorMsg || 'Camera Paused';
      els.cameraOfflineMsg.textContent = errorMsg
        ? 'Check camera permissions or switch to Browser Cam / Upload ISL Image.'
        : 'Click "Start Cam" above or test an ISL hand photo on the right.';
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
      card.addEventListener('click', async () => {
        const phrase = info.name || key;
        try {
          await speakText(phrase);
        } catch (err) {
          showNotice(`Speech request failed: ${err.message}`, 'error');
        }
      });
      els.guideGrid.appendChild(card);
    });
  }

  function renderLogs(logs) {
    const key = JSON.stringify(logs || []);
    if (key === state.lastLogsKey) return;
    state.lastLogsKey = key;

    els.logsList.replaceChildren();
    if (!logs || logs.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'zo-empty';
      empty.textContent = 'No recognitions recorded in this session yet. Start recording or upload an image above.';
      els.logsList.appendChild(empty);
      return;
    }

    logs.forEach((row) => {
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

  function renderChips(gestures) {
    const list = gestures || [];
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

  function syncUI(data) {
    if (!data) return;

    if (typeof data.cloud_mode === 'boolean') {
      state.cloudMode = data.cloud_mode;
      if (data.cloud_mode) {
        state.cameraMode = 'browser';
        els.camModeBtn.hidden = true;
      } else {
        els.camModeBtn.hidden = false;
        els.camModeBtn.textContent = state.cameraMode === 'browser' ? 'Browser Cam' : 'Server Cam';
      }
    }

    if (typeof data.auth_required === 'boolean') {
      state.authRequired = data.auth_required;
      els.authBar.hidden = !(data.auth_required && !state.apiToken);
    }

    els.navAiText.textContent = data.ai_status || 'AI Loading...';
    els.navAiPill.classList.toggle('ready', Boolean(data.ai_ready));
    els.navAiPill.classList.toggle('error', Boolean(data.ai_error && !data.ai_ready));

    els.modeSwitcher.querySelectorAll('.seg-btn').forEach((btn) => {
      const active = btn.dataset.mode === data.mode;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
    els.langSwitcher.querySelectorAll('.seg-btn').forEach((btn) => {
      const active = btn.dataset.lang === data.language;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });

    if (state.cameraMode === 'server') {
      els.fpsBadge.textContent = `${data.fps || 0} FPS`;
      renderCameraArea(Boolean(data.camera_active), data.camera_error);
    } else {
      if (!state.browserCamActive) {
        els.fpsBadge.textContent = '0 FPS';
      }
      renderCameraArea(state.browserCamActive, state.browserCamError);
    }

    const camOn = state.cameraMode === 'browser' ? state.browserCamActive : Boolean(data.camera_active);
    const detected = Boolean(data.current_gesture);
    els.cameraStage.classList.toggle('has-detection', detected);
    if (detected) {
      const pct = clampPercent(data.confidence);
      els.liveGestureText.textContent = `✓ ${data.current_gesture} (${pct}%)`;
      els.liveGesturePill.classList.add('detected');
    } else {
      els.liveGestureText.textContent = camOn ? 'Waiting for hands...' : 'Camera paused';
      els.liveGesturePill.classList.remove('detected');
    }

    els.sourceTag.textContent =
      data.source === 'huggingface_vit' ? (data.model_id || 'HF ViT') : 'MediaPipe Rules';
    renderTopK(data.top_k);

    const pctProgress = clampPercent(data.progress);
    els.elapsedLabel.textContent = `${(data.elapsed_time || 0).toFixed(1)}s / ${(data.buffer_duration || 10).toFixed(1)}s`;
    els.recordProgressFill.style.width = `${pctProgress}%`;
    els.recordProgressBar.setAttribute('aria-valuenow', String(pctProgress));
    els.outputDisplay.classList.toggle('is-recording', Boolean(data.is_recording));

    // Auto-speak in browser when cloud timed buffer finishes
    if (state.wasRecording && !data.is_recording && state.cloudMode && data.final_output) {
      speakText(data.final_output).catch(() => {});
    }
    state.wasRecording = Boolean(data.is_recording);

    if (data.is_recording) {
      els.recordBtn.classList.add('recording');
      els.recordBtnLabel.textContent = '⏹ Stop Recording';
      els.outputDisplay.textContent = data.confirmed_gestures?.length
        ? data.confirmed_gestures.join(' → ')
        : 'Recording... hold a sign steady';
    } else {
      els.recordBtn.classList.remove('recording');
      els.recordBtnLabel.textContent = '▶ Start Recording';
      els.outputDisplay.textContent = data.final_output || 'Waiting for gestures...';
    }

    const hasGestures = Boolean(data.confirmed_gestures && data.confirmed_gestures.length > 0);
    els.undoBtn.disabled = !hasGestures;
    els.copyBtn.disabled = !(data.final_output || hasGestures);

    renderChips(data.confirmed_gestures);

    if (data.guide && Object.keys(state.guideData).length === 0) {
      state.guideData = data.guide;
      renderGuide();
    }

    renderLogs(data.logs);
  }

  async function pollState() {
    if (state.isPolling) return;
    state.isPolling = true;
    try {
      const res = await fetch('/api/state', { headers: requestHeaders() });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const data = await res.json();
      if (state.pollFailures > 0) {
        state.pollFailures = 0;
        showNotice('');
      }
      syncUI(data);
    } catch (_) {
      state.pollFailures += 1;
      if (state.pollFailures >= 3) {
        showNotice('Connection to studio server lost. Attempting to reconnect...', 'warning');
      }
    } finally {
      state.isPolling = false;
    }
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

  async function handleImageFile(file, retryCount = 0) {
    if (!file || (state.isUploadingImage && retryCount === 0)) return;
    state.isUploadingImage = true;
    els.imageDropzone.classList.add('loading');
    els.imageHandsBadge.textContent = 'Analyzing...';
    els.imageWarningBox.hidden = true;
    showNotice('');

    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await fetch('/api/predict-image', {
        method: 'POST',
        headers: requestHeaders(),
        body: formData,
      });
      const data = await res.json().catch(() => ({}));
      if (res.status === 401) {
        state.authRequired = true;
        els.authBar.hidden = false;
      }
      if (res.status === 503 && retryCount === 0) {
        showNotice('AI model is warming up; retrying upload automatically...', 'info');
        await new Promise((resolve) => setTimeout(resolve, 2000));
        return await handleImageFile(file, 1);
      }
      if (!res.ok) {
        throw new Error(data.detail || `Image upload failed (HTTP ${res.status})`);
      }

      if (data.preview_data_url) {
        els.uploadedPreview.src = data.preview_data_url;
        els.uploadedPreview.hidden = false;
        els.dropzoneContent.hidden = true;
        els.clearImageBtn.hidden = false;
      }

      els.imageHandsBadge.textContent = `${data.hands_detected} Hand(s)`;
      els.imageResultBox.hidden = false;
      els.imageResultBox.classList.toggle('unreliable', !data.reliable);
      els.imagePredLabel.textContent = data.label || '—';
      els.imagePredConf.textContent = `${clampPercent(data.confidence)}%`;
      els.imagePredTop3.textContent = (data.top_k || [])
        .map((t) => `${t.label} ${clampPercent(t.confidence)}%`)
        .join(' · ');

      if (data.warning) {
        els.imageWarningBox.textContent = data.warning;
        els.imageWarningBox.hidden = false;
      }

      await pollState();
    } catch (err) {
      els.imageHandsBadge.textContent = 'Error';
      showNotice(`Image prediction failed: ${err.message}`, 'error');
    } finally {
      state.isUploadingImage = false;
      els.imageDropzone.classList.remove('loading');
      els.imageFileInput.value = '';
    }
  }

  function bindEvents() {
    window.addEventListener('beforeunload', stopBrowserCamera);
    els.studioAlertClose.addEventListener('click', () => showNotice(''));

    els.apiTokenSave.addEventListener('click', () => {
      state.apiToken = (els.apiTokenInput.value || '').trim();
      if (state.apiToken) {
        sessionStorage.setItem('isl_api_token', state.apiToken);
        els.authBar.hidden = true;
        showToast('API token unlocked for this session.');
      } else {
        sessionStorage.removeItem('isl_api_token');
      }
    });

    els.videoFeed.addEventListener('error', () => {
      if (state.streamActive) {
        state.streamActive = false;
      }
    });

    els.camModeBtn.addEventListener('click', async () => {
      if (state.cloudMode) return;
      if (state.cameraMode === 'server') {
        state.cameraMode = 'browser';
        els.camModeBtn.textContent = 'Browser Cam';
        showToast('Switched to Browser Webcam');
        try {
          await postJson('/api/camera/toggle');
        } catch (_) {}
        renderCameraArea(false, null);
      } else {
        stopBrowserCamera();
        state.cameraMode = 'server';
        els.camModeBtn.textContent = 'Server Cam';
        showToast('Switched to Server Webcam');
        await pollState();
      }
    });

    els.modeSwitcher.addEventListener('click', async (e) => {
      const btn = e.target.closest('.seg-btn');
      if (!btn) return;
      try {
        const data = await postJson('/api/mode', { mode: btn.dataset.mode });
        showNotice('');
        syncUI(data);
        showToast(`Mode: ${btn.textContent.trim()}`);
      } catch (err) {
        showNotice(`Could not switch mode: ${err.message}`, 'error');
      }
    });

    els.langSwitcher.addEventListener('click', async (e) => {
      const btn = e.target.closest('.seg-btn');
      if (!btn) return;
      try {
        const data = await postJson('/api/language', { language: btn.dataset.lang });
        showNotice('');
        syncUI(data);
        showToast(`Voice: ${btn.dataset.lang}`);
      } catch (err) {
        showNotice(`Could not switch voice language: ${err.message}`, 'error');
      }
    });

    els.recordBtn.addEventListener('click', async () => {
      try {
        const data = await postJson('/api/record/toggle');
        showNotice('');
        syncUI(data);
      } catch (err) {
        showNotice(`Recording toggle failed: ${err.message}`, 'error');
      }
    });

    els.undoBtn.addEventListener('click', async () => {
      try {
        const data = await postJson('/api/undo');
        showNotice('');
        syncUI(data);
      } catch (err) {
        showNotice(`Could not undo gesture: ${err.message}`, 'error');
      }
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

    els.clearBtn.addEventListener('click', async () => {
      try {
        const data = await postJson('/api/clear');
        showNotice('');
        syncUI(data);
      } catch (err) {
        showNotice(`Could not clear output: ${err.message}`, 'error');
      }
    });

    els.speakBtn.addEventListener('click', async () => {
      try {
        await speakText(null);
      } catch (err) {
        showNotice(`Speech request failed: ${err.message}`, 'error');
      }
    });

    const toggleCam = async () => {
      if (state.cameraMode === 'browser') {
        if (state.browserCamActive) {
          stopBrowserCamera();
          renderCameraArea(false, null);
        } else {
          await startBrowserCamera();
        }
        return;
      }

      try {
        const data = await postJson('/api/camera/toggle');
        if (data.camera_active) {
          state.streamActive = true;
          els.videoFeed.setAttribute('src', `/api/video_feed?t=${Date.now()}`);
          showNotice('');
        } else {
          state.streamActive = false;
          els.videoFeed.removeAttribute('src');
          if (data.camera_error) {
            showNotice(`Camera unavailable: ${data.camera_error}`, 'warning');
          }
        }
        syncUI(data);
      } catch (err) {
        showNotice(`Camera toggle failed: ${err.message}`, 'error');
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
  pollState();
  setInterval(pollState, 220);
})();
