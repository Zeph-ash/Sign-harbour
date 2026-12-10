(() => {
  const state = {
    guideData: {},
    activeGuideTab: 'ai_isl',
    lastSpokenOutput: '',
    pollTimer: null,
  };

  const els = {
    scrollProgress: document.getElementById('scroll-progress'),
    navbar: document.getElementById('site-navbar'),
    navAiPill: document.getElementById('nav-ai-pill'),
    navAiText: document.getElementById('nav-ai-text'),
    heroUploadBtn: document.getElementById('hero-upload-btn'),
    modeSwitcher: document.getElementById('mode-switcher'),
    langSwitcher: document.getElementById('lang-switcher'),
    fpsBadge: document.getElementById('fps-badge'),
    cameraToggleBtn: document.getElementById('camera-toggle-btn'),
    cameraRetryBtn: document.getElementById('camera-retry-btn'),
    videoFeed: document.getElementById('video-feed'),
    cameraOffline: document.getElementById('camera-offline'),
    cameraOfflineTitle: document.getElementById('camera-offline-title'),
    cameraOfflineMsg: document.getElementById('camera-offline-msg'),
    liveGesturePill: document.getElementById('live-gesture-pill'),
    liveGestureText: document.getElementById('live-gesture-text'),
    sourceTag: document.getElementById('source-tag'),
    topkBars: document.getElementById('topk-bars'),
    elapsedLabel: document.getElementById('elapsed-label'),
    recordProgressFill: document.getElementById('record-progress-fill'),
    outputDisplay: document.getElementById('output-display'),
    confirmedChips: document.getElementById('confirmed-chips'),
    recordBtn: document.getElementById('record-btn'),
    recordBtnLabel: document.getElementById('record-btn-label'),
    speakBtn: document.getElementById('speak-btn'),
    clearBtn: document.getElementById('clear-btn'),
    imageDropzone: document.getElementById('image-dropzone'),
    imageFileInput: document.getElementById('image-file-input'),
    dropzoneContent: document.getElementById('dropzone-content'),
    uploadedPreview: document.getElementById('uploaded-preview'),
    imageHandsBadge: document.getElementById('image-hands-badge'),
    imageResultBox: document.getElementById('image-result-box'),
    imagePredLabel: document.getElementById('image-pred-label'),
    imagePredConf: document.getElementById('image-pred-conf'),
    imagePredTop3: document.getElementById('image-pred-top3'),
    guideTabs: document.getElementById('guide-tabs'),
    guideSearch: document.getElementById('guide-search'),
    guideGrid: document.getElementById('guide-grid'),
    logsList: document.getElementById('logs-list'),
  };

  /* Scroll progress bar + IntersectionObserver reveal animations */
  function setupScrollAnimations() {
    const updateScroll = () => {
      const max = document.documentElement.scrollHeight - window.innerHeight;
      const ratio = max > 0 ? Math.min(1, Math.max(0, window.scrollY / max)) : 0;
      els.scrollProgress.style.transform = `scaleX(${ratio})`;
      els.navbar.classList.toggle('scrolled', window.scrollY > 24);
    };
    window.addEventListener('scroll', updateScroll, { passive: true });
    updateScroll();

    const observer = new IntersectionObserver(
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
      observer.observe(el);
    });
  }

  async function postJson(url, payload = {}) {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    return res.json();
  }

  function browserSpeakFallback(text, langName) {
    if (!text || !('speechSynthesis' in window)) return;
    try {
      const map = { English: 'en-IN', Hindi: 'hi-IN', Tamil: 'ta-IN' };
      const utter = new SpeechSynthesisUtterance(text);
      utter.lang = map[langName] || 'en-IN';
      window.speechSynthesis.cancel();
      window.speechSynthesis.speak(utter);
    } catch (_) {
      // Ignore browser TTS errors if backend TTS handled it
    }
  }

  function renderTopK(topK) {
    if (!topK || topK.length === 0) {
      els.topkBars.innerHTML =
        '<div class="topk-empty">Show 1 or 2 hands in front of the camera to see live probability scores.</div>';
      return;
    }
    els.topkBars.innerHTML = topK
      .map((item) => {
        const pct = Math.round(item.confidence * 100);
        return `
          <div class="topk-row">
            <span>${escapeHtml(item.label)}</span>
            <div class="topk-track"><div class="topk-fill" style="width:${pct}%"></div></div>
            <span>${pct}%</span>
          </div>
        `;
      })
      .join('');
  }

  function renderGuide() {
    const query = (els.guideSearch.value || '').trim().toLowerCase();
    const section = state.guideData[state.activeGuideTab] || {};
    const entries = Object.entries(section).filter(([key, info]) => {
      if (!query) return true;
      return (
        key.toLowerCase().includes(query) ||
        (info.name || '').toLowerCase().includes(query) ||
        (info.description || '').toLowerCase().includes(query) ||
        (info.category || '').toLowerCase().includes(query)
      );
    });

    if (entries.length === 0) {
      els.guideGrid.innerHTML = '<div class="topk-empty">No matching signs found.</div>';
      return;
    }

    els.guideGrid.innerHTML = entries
      .map(
        ([, info]) => `
        <div class="guide-card">
          <div class="guide-top">
            <span>${escapeHtml(info.emoji || '🤟')} ${escapeHtml(info.name || '')}</span>
            <span class="guide-cat">${escapeHtml(info.category || '')}</span>
          </div>
          <small>${escapeHtml(info.description || '')}</small>
        </div>
      `
      )
      .join('');
  }

  function renderLogs(logs) {
    if (!logs || logs.length === 0) {
      els.logsList.innerHTML =
        '<div class="zo-empty">No recognitions recorded in this session yet. Start recording or upload an image above!</div>';
      return;
    }
    els.logsList.innerHTML = logs
      .map(
        (row) => `
        <div class="zo-row">
          <span>${escapeHtml(row.timestamp || '')}</span>
          <span><code>${escapeHtml(row.mode || '')}</code></span>
          <span>${escapeHtml(row.language || '')}</span>
          <strong>${escapeHtml(row.output || '')}</strong>
        </div>
      `
      )
      .join('');
  }

  function syncUI(data) {
    if (!data) return;

    // AI Status Pill
    els.navAiText.textContent = data.ai_status || 'AI Loading...';
    els.navAiPill.classList.toggle('ready', Boolean(data.ai_ready));

    // Mode & Language pills
    els.modeSwitcher.querySelectorAll('.seg-btn').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.mode === data.mode);
    });
    els.langSwitcher.querySelectorAll('.seg-btn').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.lang === data.language);
    });

    // Camera state
    els.fpsBadge.textContent = `${data.fps || 0} FPS`;
    els.cameraToggleBtn.textContent = data.camera_active ? 'Pause Cam' : 'Start Cam';
    if (data.camera_active) {
      els.cameraOffline.hidden = true;
      if (!els.videoFeed.getAttribute('src')) {
        els.videoFeed.setAttribute('src', `/api/video_feed?t=${Date.now()}`);
      }
    } else {
      els.cameraOffline.hidden = false;
      els.cameraOfflineTitle.textContent = data.camera_error || 'Camera Paused';
    }

    // Live detection badge
    if (data.current_gesture) {
      const pct = Math.round((data.confidence || 0) * 100);
      els.liveGestureText.textContent = `✓ ${data.current_gesture} (${pct}%)`;
      els.liveGesturePill.classList.add('detected');
    } else {
      els.liveGestureText.textContent = data.camera_active ? 'Waiting for hands...' : 'Camera paused';
      els.liveGesturePill.classList.remove('detected');
    }

    els.sourceTag.textContent =
      data.source === 'huggingface_vit' ? data.model_id : 'MediaPipe Rules';
    renderTopK(data.top_k);

    // Recording & sentence output
    els.elapsedLabel.textContent = `${(data.elapsed_time || 0).toFixed(1)}s / ${(data.buffer_duration || 10).toFixed(1)}s`;
    els.recordProgressFill.style.width = `${Math.round((data.progress || 0) * 100)}%`;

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

    if (data.confirmed_gestures && data.confirmed_gestures.length > 0) {
      els.confirmedChips.innerHTML = data.confirmed_gestures
        .map((g) => `<span class="chip">${escapeHtml(g)}</span>`)
        .join('');
    } else {
      els.confirmedChips.innerHTML =
        '<span class="chip-placeholder">Confirmed sign sequence will appear here</span>';
    }

    if (data.guide && Object.keys(state.guideData).length === 0) {
      state.guideData = data.guide;
      renderGuide();
    }

    renderLogs(data.logs);
  }

  async function pollState() {
    try {
      const res = await fetch('/api/state');
      if (res.ok) {
        const data = await res.json();
        syncUI(data);
      }
    } catch (_) {
      // Transient fetch failure ignored during poll
    }
  }

  async function handleImageFile(file) {
    if (!file) return;
    els.imageHandsBadge.textContent = 'Analyzing...';
    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await fetch('/api/predict-image', {
        method: 'POST',
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`);
      }
      if (data.preview_data_url) {
        els.uploadedPreview.src = data.preview_data_url;
        els.uploadedPreview.hidden = false;
        els.dropzoneContent.hidden = true;
      }
      els.imageHandsBadge.textContent = `${data.hands_detected} Hand(s)`;
      els.imageResultBox.hidden = false;
      els.imagePredLabel.textContent = data.label;
      els.imagePredConf.textContent = `${Math.round(data.confidence * 100)}%`;
      els.imagePredTop3.textContent = (data.top_k || [])
        .map((t) => `${t.label} ${Math.round(t.confidence * 100)}%`)
        .join(' · ');
      await pollState();
    } catch (err) {
      els.imageHandsBadge.textContent = 'Error';
      alert(`Image prediction failed: ${err.message}`);
    }
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function bindEvents() {
    els.modeSwitcher.addEventListener('click', async (e) => {
      const btn = e.target.closest('.seg-btn');
      if (!btn) return;
      const data = await postJson('/api/mode', { mode: btn.dataset.mode });
      syncUI(data);
    });

    els.langSwitcher.addEventListener('click', async (e) => {
      const btn = e.target.closest('.seg-btn');
      if (!btn) return;
      const data = await postJson('/api/language', { language: btn.dataset.lang });
      syncUI(data);
    });

    els.recordBtn.addEventListener('click', async () => {
      const data = await postJson('/api/record/toggle');
      syncUI(data);
    });

    els.clearBtn.addEventListener('click', async () => {
      const data = await postJson('/api/clear');
      syncUI(data);
    });

    els.speakBtn.addEventListener('click', async () => {
      const data = await postJson('/api/speak', {});
      const activeLang =
        els.langSwitcher.querySelector('.seg-btn.active')?.dataset.lang || 'English';
      if (data.spoken) {
        browserSpeakFallback(data.spoken, activeLang);
      }
    });

    const toggleCam = async () => {
      const data = await postJson('/api/camera/toggle');
      if (data.camera_active) {
        els.videoFeed.setAttribute('src', `/api/video_feed?t=${Date.now()}`);
      } else {
        els.videoFeed.removeAttribute('src');
      }
      syncUI(data);
    };

    els.cameraToggleBtn.addEventListener('click', toggleCam);
    els.cameraRetryBtn.addEventListener('click', toggleCam);

    els.heroUploadBtn.addEventListener('click', () => {
      document.getElementById('studio').scrollIntoView({ behavior: 'smooth' });
      setTimeout(() => els.imageFileInput.click(), 350);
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
        b.classList.toggle('active', b === btn);
      });
      renderGuide();
    });

    els.guideSearch.addEventListener('input', renderGuide);
  }

  setupScrollAnimations();
  bindEvents();
  pollState();
  state.pollTimer = setInterval(pollState, 220);
})();
