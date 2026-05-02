/**
 * app/static/js/app.js
 * --------------------
 * Frontend logic for the CropGuard AI web UI.
 */

'use strict';

// ── DOM refs ──────────────────────────────────────────────────────────────────
const dropZone    = document.getElementById('dropZone');
const fileInput   = document.getElementById('fileInput');
const previewArea = document.getElementById('previewArea');
const previewImg  = document.getElementById('previewImg');
const changeBtn   = document.getElementById('changeBtn');
const analyseBtn  = document.getElementById('analyseBtn');
const loading     = document.getElementById('loading');
const resultCard  = document.getElementById('resultCard');
const resultMain  = document.getElementById('resultMain');
const resultInfo  = document.getElementById('resultInfo');
const confBar     = document.getElementById('confBar');
const confLabel   = document.getElementById('confLabel');
const top5List    = document.getElementById('top5List');
const resetBtn    = document.getElementById('resetBtn');
const errorCard   = document.getElementById('errorCard');
const errorMsg    = document.getElementById('errorMsg');
const errorResetBtn = document.getElementById('errorResetBtn');

let currentFile = null;

// ── Drag & drop ───────────────────────────────────────────────────────────────
dropZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropZone.classList.add('dragover');
});

['dragleave', 'dragend'].forEach(evt =>
  dropZone.addEventListener(evt, () => dropZone.classList.remove('dragover'))
);

dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.classList.remove('dragover');
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});

dropZone.addEventListener('click', () => fileInput.click());

// ── File input ────────────────────────────────────────────────────────────────
fileInput.addEventListener('change', () => {
  const file = fileInput.files[0];
  if (file) handleFile(file);
});

changeBtn.addEventListener('click', () => {
  fileInput.value = '';
  fileInput.click();
});

// ── Handle selected file ──────────────────────────────────────────────────────
function handleFile(file) {
  const allowedTypes = ['image/jpeg', 'image/png', 'image/webp', 'image/bmp'];
  if (!allowedTypes.includes(file.type)) {
    showError('Unsupported file type. Please upload a JPG, PNG, or WEBP image.');
    return;
  }
  if (file.size > 16 * 1024 * 1024) {
    showError('File is too large. Maximum size is 16 MB.');
    return;
  }

  currentFile = file;
  const url = URL.createObjectURL(file);
  previewImg.src = url;

  hideAll();
  previewArea.style.display = 'block';
  analyseBtn.style.display  = 'flex';
}

// ── Analyse button ────────────────────────────────────────────────────────────
analyseBtn.addEventListener('click', () => {
  if (!currentFile) return;

  hideAll();
  loading.style.display = 'block';

  const formData = new FormData();
  formData.append('file', currentFile);

  fetch('/predict', { method: 'POST', body: formData })
    .then(res => res.json())
    .then(data => {
      loading.style.display = 'none';
      if (data.success) {
        renderResult(data);
      } else {
        showError(data.error || 'An unexpected error occurred.');
      }
    })
    .catch(err => {
      loading.style.display = 'none';
      showError('Could not reach the server. Is it running?');
      console.error(err);
    });
});

// ── Render result ─────────────────────────────────────────────────────────────
function renderResult(data) {
  const { prediction, confidence, top5, disease_info, inference_ms } = data;

  // ── Main block ──────────────────────────────────────────────────────────────
  const severity = (disease_info && disease_info.severity) || 'unknown';
  const icon = severity === 'none'   ? '✅'
             : severity === 'high'   ? '🔴'
             : severity === 'medium' ? '🟠'
             :                        '🔵';

  resultMain.className = `result-main severity-${severity}`;
  resultMain.innerHTML = `
    <div class="result-icon">${icon}</div>
    <div>
      <div class="result-label">${escHtml(prediction)}</div>
      <div class="result-sub">Inference time: ${inference_ms} ms</div>
    </div>
  `;

  // ── Disease info ────────────────────────────────────────────────────────────
  if (disease_info && disease_info.description) {
    resultInfo.innerHTML = `
      <h4>About this disease</h4>
      <p>${escHtml(disease_info.description)}</p>
      <h4>Recommended treatment</h4>
      <p>${escHtml(disease_info.treatment)}</p>
    `;
  } else {
    resultInfo.innerHTML = '';
  }

  // ── Confidence bar ──────────────────────────────────────────────────────────
  const pct = Math.round(confidence * 100);
  confBar.style.width = pct + '%';
  confBar.className = 'conf-bar' + (pct >= 75 ? '' : pct >= 50 ? ' medium' : ' low');
  confLabel.textContent = `${pct}% confident`;

  // ── Top-5 list ──────────────────────────────────────────────────────────────
  top5List.innerHTML = '';
  top5.forEach((item, i) => {
    const prob = Math.round(item.confidence * 100);
    const li   = document.createElement('li');
    li.className = 'top5-item' + (i === 0 ? ' active' : '');
    li.innerHTML = `
      <span class="top5-name">${escHtml(item.class)}</span>
      <div class="top5-bar-wrap"><div class="top5-bar" style="width:${prob}%"></div></div>
      <span class="top5-prob">${prob}%</span>
    `;
    top5List.appendChild(li);
  });

  resultCard.style.display = 'block';
}

// ── Reset ─────────────────────────────────────────────────────────────────────
resetBtn.addEventListener('click', reset);
errorResetBtn.addEventListener('click', reset);

function reset() {
  currentFile = null;
  fileInput.value = '';
  previewImg.src = '';
  hideAll();
  dropZone.style.display = 'block';
}

// ── Error ─────────────────────────────────────────────────────────────────────
function showError(msg) {
  hideAll();
  errorMsg.textContent = msg;
  errorCard.style.display = 'block';
}

// ── Helpers ───────────────────────────────────────────────────────────────────
function hideAll() {
  [dropZone, previewArea, analyseBtn, loading, resultCard, errorCard].forEach(el => {
    el.style.display = 'none';
  });
}

function escHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

// ── Initial state ─────────────────────────────────────────────────────────────
dropZone.style.display = 'block';
