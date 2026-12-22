(() => {
  'use strict';

  const MODEL_URL = './model/skin_cancer_model.onnx';
  const METADATA_URL = './model/metadata.json';

  const els = {
    statusDot: document.getElementById('status-dot'),
    statusText: document.getElementById('status-text'),
    errorBox: document.getElementById('error-box'),
    cameraInput: document.getElementById('camera-input'),
    libraryInput: document.getElementById('library-input'),
    takePhotoBtn: document.getElementById('take-photo-btn'),
    pickLibraryBtn: document.getElementById('pick-library-btn'),
    uploadEmpty: document.getElementById('upload-empty'),
    previewContainer: document.getElementById('preview-container'),
    imagePreview: document.getElementById('image-preview'),
    previewFilename: document.getElementById('preview-filename'),
    changePhotoBtn: document.getElementById('change-photo-btn'),
    segButtons: Array.from(document.querySelectorAll('.seg-btn')),
    ageInput: document.getElementById('age-input'),
    sexSelect: document.getElementById('sex-select'),
    locationSelect: document.getElementById('location-select'),
    analyzeBtn: document.getElementById('analyze-btn'),
    analyzeSpinner: document.getElementById('analyze-spinner'),
    analyzeLabel: document.getElementById('analyze-label'),
    resultCard: document.getElementById('result-card'),
    resultPill: document.getElementById('result-pill'),
    resultConfidence: document.getElementById('result-confidence'),
    resultMessage: document.getElementById('result-message'),
    probBenignText: document.getElementById('prob-benign-text'),
    probBenignBar: document.getElementById('prob-benign-bar'),
    probMalignantText: document.getElementById('prob-malignant-text'),
    probMalignantBar: document.getElementById('prob-malignant-bar'),
    resultChips: document.getElementById('result-chips'),
    resetBtn: document.getElementById('reset-btn'),
    installInfoBtn: document.getElementById('install-info-btn'),
    installSheet: document.getElementById('install-sheet'),
    closeSheetBtn: document.getElementById('close-sheet-btn'),
    sheetOkBtn: document.getElementById('sheet-ok-btn'),
  };

  let ortSession = null;
  let metadata = null;
  let selectedFile = null;
  let previewUrl = null;
  let familyHistory = 0;
  let isRunning = false;

  function setStatus(state, text) {
    els.statusDot.className = 'status-dot' + (state ? ` ${state}` : '');
    els.statusText.textContent = text;
  }

  function showError(message) {
    els.errorBox.textContent = message;
    els.errorBox.classList.remove('hidden');
  }

  function clearError() {
    els.errorBox.textContent = '';
    els.errorBox.classList.add('hidden');
  }

  function updateAnalyzeButton() {
    els.analyzeBtn.disabled = isRunning || !ortSession || !metadata || !selectedFile;
    if (isRunning) {
      els.analyzeSpinner.classList.remove('hidden');
      els.analyzeLabel.textContent = 'Analyzing on device…';
    } else if (!ortSession || !metadata) {
      els.analyzeSpinner.classList.add('hidden');
      els.analyzeLabel.textContent = 'Loading Model…';
    } else {
      els.analyzeSpinner.classList.add('hidden');
      els.analyzeLabel.textContent = 'Analyze On Device';
    }
  }

  function titleCase(str) {
    return str.replace(/\b\w/g, (ch) => ch.toUpperCase());
  }

  function populateSelect(selectEl, keys) {
    keys.sort().forEach((key) => {
      const opt = document.createElement('option');
      opt.value = key;
      opt.textContent = titleCase(key);
      selectEl.appendChild(opt);
    });
  }

  async function initModels() {
    try {
      setStatus('', 'Loading on-device model…');
      updateAnalyzeButton();

      const metaResp = await fetch(METADATA_URL);
      if (!metaResp.ok) {
        throw new Error(`Failed to load metadata (${metaResp.status}).`);
      }
      metadata = await metaResp.json();
      populateSelect(els.sexSelect, Object.keys(metadata.sexMap));
      populateSelect(els.locationSelect, Object.keys(metadata.locMap));

      if (!window.ort) {
        throw new Error('ONNX Runtime Web failed to load.');
      }

      // Single-threaded WASM avoids SharedArrayBuffer requirements on iOS Safari and static hosts.
      // Use an absolute URL because ORT resolves relative wasmPaths from ort.wasm.min.js's directory.
      ort.env.wasm.wasmPaths = new URL('./vendor/', window.location.href).href;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;

      ortSession = await ort.InferenceSession.create(MODEL_URL, {
        executionProviders: ['wasm'],
      });

      setStatus('ready', 'Ready · On-Device');
    } catch (err) {
      console.error('Initialization error:', err);
      setStatus('error', 'Model failed to load');
      showError(
        `Could not initialize the on-device model: ${err.message}. ` +
          'Please make sure you opened this app over HTTPS or localhost.'
      );
    } finally {
      updateAnalyzeButton();
    }
  }

  async function registerServiceWorker() {
    if (!('serviceWorker' in navigator)) return;
    try {
      const reg = await navigator.serviceWorker.register('./sw.js', { scope: './' });
      if (reg.active) {
        setStatus('ready', ortSession ? 'Ready · Offline Capable' : 'Loading on-device model…');
      }
      navigator.serviceWorker.ready.then(() => {
        if (ortSession) {
          setStatus('ready', 'Ready · Offline Capable');
        }
      });
    } catch (err) {
      console.warn('Service worker registration skipped:', err);
    }
  }

  function handleSelectedFile(file) {
    clearError();
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      showError('Please select a valid image file (PNG, JPEG, HEIC, or WEBP).');
      return;
    }

    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      previewUrl = null;
    }

    selectedFile = file;
    previewUrl = URL.createObjectURL(file);
    els.imagePreview.src = previewUrl;
    els.previewFilename.textContent = file.name || 'Selected photo';
    els.uploadEmpty.classList.add('hidden');
    els.previewContainer.classList.remove('hidden');
    els.resultCard.classList.add('hidden');
    updateAnalyzeButton();
  }

  function clearPhoto() {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      previewUrl = null;
    }
    selectedFile = null;
    els.cameraInput.value = '';
    els.libraryInput.value = '';
    els.imagePreview.removeAttribute('src');
    els.previewContainer.classList.add('hidden');
    els.uploadEmpty.classList.remove('hidden');
    els.resultCard.classList.add('hidden');
    clearError();
    updateAnalyzeButton();
  }

  async function loadImageForCanvas(file) {
    if ('createImageBitmap' in window) {
      try {
        return await createImageBitmap(file, { imageOrientation: 'from-image' });
      } catch (_err) {
        // Fallback below for browsers that reject imageOrientation option
      }
    }
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => {
        URL.revokeObjectURL(url);
        resolve(img);
      };
      img.onerror = () => {
        URL.revokeObjectURL(url);
        reject(new Error('Could not decode the selected image.'));
      };
      img.src = url;
    });
  }

  async function imageToTensor(file) {
    const [targetH, targetW] = metadata.imageSize;
    const bitmap = await loadImageForCanvas(file);
    const canvas = document.createElement('canvas');
    canvas.width = targetW;
    canvas.height = targetH;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(bitmap, 0, 0, targetW, targetH);
    if (typeof bitmap.close === 'function') {
      bitmap.close();
    }

    const { data } = ctx.getImageData(0, 0, targetW, targetH);
    const planeSize = targetW * targetH;
    const chw = new Float32Array(3 * planeSize);
    for (let i = 0; i < planeSize; i++) {
      const base = i * 4;
      chw[i] = data[base] / 255.0;
      chw[planeSize + i] = data[base + 1] / 255.0;
      chw[2 * planeSize + i] = data[base + 2] / 255.0;
    }
    return new ort.Tensor('float32', chw, [1, 3, targetH, targetW]);
  }

  function applyRiskShift(probs, shift) {
    let p0 = Math.min(1, Math.max(0, probs[0] - shift));
    let p1 = Math.min(1, Math.max(0, probs[1] + shift));
    const sum = p0 + p1;
    if (sum > 0) {
      p0 /= sum;
      p1 /= sum;
    }
    return [p0, p1];
  }

  function predictLogisticProba(age, sexEncoded, locEncoded) {
    const lr = metadata.logisticRegression;
    const logit =
      lr.intercept +
      lr.coef[0] * age +
      lr.coef[1] * sexEncoded +
      lr.coef[2] * locEncoded;
    const p1 = 1 / (1 + Math.exp(-logit));
    return [1 - p1, p1];
  }

  function renderResult({ benignPct, malignantPct, predictedClass, elapsedMs, metaSummary }) {
    const isMalignant = predictedClass === 1;
    const confidence = isMalignant ? malignantPct : benignPct;

    els.resultPill.className = `result-pill ${isMalignant ? 'malignant' : 'benign'}`;
    els.resultPill.textContent = isMalignant ? 'Potentially Malignant' : 'Benign';
    els.resultConfidence.textContent = `${confidence.toFixed(1)}%`;
    els.resultMessage.textContent = metadata.messages[String(predictedClass)];

    els.probBenignText.textContent = `${benignPct.toFixed(1)}%`;
    els.probMalignantText.textContent = `${malignantPct.toFixed(1)}%`;
    els.probBenignBar.style.width = '0%';
    els.probMalignantBar.style.width = '0%';

    els.resultChips.innerHTML = '';
    const chips = [
      `On-device · ${Math.round(elapsedMs)} ms`,
      `Family history: ${metaSummary.history === 1 ? 'Yes' : 'No'}`,
    ];
    if (metaSummary.age !== null) chips.push(`Age: ${metaSummary.age}`);
    if (metaSummary.sex) chips.push(`Sex: ${titleCase(metaSummary.sex)}`);
    if (metaSummary.location) chips.push(`Location: ${titleCase(metaSummary.location)}`);
    chips.push(
      metaSummary.lrApplied
        ? 'Metadata model: Applied'
        : 'Metadata model: Skipped'
    );

    chips.forEach((label) => {
      const span = document.createElement('span');
      span.className = 'chip';
      span.textContent = label;
      els.resultChips.appendChild(span);
    });

    els.resultCard.classList.remove('hidden');
    requestAnimationFrame(() => {
      els.probBenignBar.style.width = `${benignPct.toFixed(1)}%`;
      els.probMalignantBar.style.width = `${malignantPct.toFixed(1)}%`;
    });
    els.resultCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  async function runAnalysis() {
    clearError();
    if (!selectedFile || !ortSession || !metadata) return;

    const rawAge = els.ageInput.value.trim();
    let ageVal = null;
    if (rawAge !== '') {
      ageVal = Number(rawAge);
      if (!Number.isFinite(ageVal) || ageVal < 0 || ageVal > 120) {
        showError('Please enter a valid age between 0 and 120.');
        return;
      }
    }

    const sexKey = els.sexSelect.value;
    const locKey = els.locationSelect.value;

    isRunning = true;
    updateAnalyzeButton();

    try {
      const start = performance.now();
      const inputTensor = await imageToTensor(selectedFile);
      const outputs = await ortSession.run({ image: inputTensor });
      const rawProbs = outputs.probabilities.data;
      let probs = [Number(rawProbs[0]), Number(rawProbs[1])];

      let lrApplied = false;
      if (ageVal !== null && sexKey !== '' && locKey !== '') {
        lrApplied = true;
        const lrProbs = predictLogisticProba(
          ageVal,
          metadata.sexMap[sexKey],
          metadata.locMap[locKey]
        );
        if (familyHistory === 1) {
          lrProbs[0] -= metadata.geneticsLrShift;
          lrProbs[1] += metadata.geneticsLrShift;
        }
        if (lrProbs[1] > lrProbs[0]) {
          probs = applyRiskShift(probs, metadata.metadataShift);
        }
      } else if (familyHistory === 1) {
        probs = applyRiskShift(probs, metadata.metadataShift);
      }

      const elapsedMs = performance.now() - start;
      const predictedClass = probs[1] > probs[0] ? 1 : 0;

      renderResult({
        benignPct: probs[0] * 100,
        malignantPct: probs[1] * 100,
        predictedClass,
        elapsedMs,
        metaSummary: {
          history: familyHistory,
          age: ageVal,
          sex: sexKey,
          location: locKey,
          lrApplied,
        },
      });
    } catch (err) {
      console.error('Inference error:', err);
      showError(`Analysis failed: ${err.message || 'Unable to process image.'}`);
    } finally {
      isRunning = false;
      updateAnalyzeButton();
    }
  }

  // Event bindings
  els.takePhotoBtn.addEventListener('click', () => els.cameraInput.click());
  els.pickLibraryBtn.addEventListener('click', () => els.libraryInput.click());
  els.changePhotoBtn.addEventListener('click', clearPhoto);
  els.resetBtn.addEventListener('click', () => {
    clearPhoto();
    window.scrollTo({ top: 0, behavior: 'smooth' });
  });

  els.cameraInput.addEventListener('change', (e) => handleSelectedFile(e.target.files[0]));
  els.libraryInput.addEventListener('change', (e) => handleSelectedFile(e.target.files[0]));

  els.segButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      familyHistory = Number(btn.dataset.history);
      els.segButtons.forEach((other) => {
        const active = other === btn;
        other.classList.toggle('active', active);
        other.setAttribute('aria-pressed', String(active));
      });
    });
  });

  els.analyzeBtn.addEventListener('click', runAnalysis);

  const openSheet = () => els.installSheet.classList.remove('hidden');
  const closeSheet = () => els.installSheet.classList.add('hidden');
  els.installInfoBtn.addEventListener('click', openSheet);
  els.closeSheetBtn.addEventListener('click', closeSheet);
  els.sheetOkBtn.addEventListener('click', closeSheet);
  els.installSheet.addEventListener('click', (e) => {
    if (e.target === els.installSheet) closeSheet();
  });

  // Expose lightweight parity check helper for automated verification
  window.__dermaPredict = {
    isReady: () => Boolean(ortSession && metadata),
    runOnTensor: async (data, shape = [1, 3, 64, 64]) => {
      const t = new ort.Tensor('float32', data, shape);
      const out = await ortSession.run({ image: t });
      return Array.from(out.probabilities.data);
    },
    predictLogisticProba,
  };

  initModels();
  registerServiceWorker();
})();
