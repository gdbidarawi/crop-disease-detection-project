/**
 * mobile/api_client.js
 * ---------------------
 * JavaScript API client for the CropGuard AI backend.
 * Works in React Native, browser, and Node.js environments.
 *
 * Usage:
 *   import CropDiseaseClient from './api_client.js';
 *
 *   const client = new CropDiseaseClient('http://your-server:5000');
 *
 *   // Predict from a File/Blob (browser/RN):
 *   const result = await client.predict(imageFile);
 *
 *   // Check server health:
 *   const health = await client.health();
 */

class CropDiseaseClient {
  /**
   * @param {string} baseUrl  - Base URL of the Flask server, e.g. "http://localhost:5000"
   * @param {number} timeout  - Request timeout in milliseconds (default 30 s)
   */
  constructor(baseUrl = 'http://localhost:5000', timeout = 30000) {
    this.baseUrl = baseUrl.replace(/\/$/, '');
    this.timeout = timeout;
  }

  // ── Private helpers ─────────────────────────────────────────────────────────

  async _fetch(path, options = {}) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeout);

    try {
      const res = await fetch(`${this.baseUrl}${path}`, {
        ...options,
        signal: controller.signal,
      });

      const data = await res.json();

      if (!res.ok) {
        throw new APIError(
          data.error || `HTTP ${res.status}`,
          res.status,
          data
        );
      }

      return data;
    } catch (err) {
      if (err.name === 'AbortError') {
        throw new APIError('Request timed out', 408);
      }
      throw err;
    } finally {
      clearTimeout(timer);
    }
  }

  // ── Public API ──────────────────────────────────────────────────────────────

  /**
   * POST /predict
   * Upload an image File/Blob and get a disease prediction.
   *
   * @param {File|Blob} imageFile - The image to analyse
   * @param {string}    filename  - Optional filename hint (e.g. "leaf.jpg")
   *
   * @returns {Promise<PredictionResult>}
   *
   * PredictionResult shape:
   * {
   *   success:        true,
   *   prediction:     "TomatoBlight",
   *   confidence:     0.94,
   *   top5:           [{ class, confidence }, ...],
   *   all_predictions:{ "Healthy": 0.04, ... },
   *   disease_info:   { description, treatment, severity },
   *   inference_ms:   42
   * }
   */
  async predict(imageFile, filename = 'image.jpg') {
    if (!imageFile) throw new Error('imageFile is required');

    const formData = new FormData();
    formData.append('file', imageFile, filename);

    return this._fetch('/predict', {
      method: 'POST',
      body:   formData,
    });
  }

  /**
   * GET /health
   * Check server status and whether the model is loaded.
   *
   * @returns {Promise<{ status, model_loaded, num_classes, classes }>}
   */
  async health() {
    return this._fetch('/health');
  }

  /**
   * GET /classes
   * Return all disease class names the model can detect.
   *
   * @returns {Promise<{ classes: string[], count: number }>}
   */
  async getClasses() {
    return this._fetch('/classes');
  }
}


// ── Custom error type ─────────────────────────────────────────────────────────

class APIError extends Error {
  constructor(message, statusCode = 0, data = null) {
    super(message);
    this.name        = 'APIError';
    this.statusCode  = statusCode;
    this.data        = data;
  }
}


// ── React Native helper ───────────────────────────────────────────────────────

/**
 * predictFromUri  (React Native only)
 * ------------------------------------
 * Build a FormData entry from a local image URI (e.g. from ImagePicker).
 *
 * @param {CropDiseaseClient} client
 * @param {string}            uri      - e.g. "file:///data/user/.../image.jpg"
 * @param {string}            mimeType - e.g. "image/jpeg"
 */
async function predictFromUri(client, uri, mimeType = 'image/jpeg') {
  const filename = uri.split('/').pop() || 'leaf.jpg';

  // React Native FormData accepts a plain object with uri/name/type
  const formData = new FormData();
  formData.append('file', { uri, type: mimeType, name: filename });

  // Use the internal _fetch directly to skip the standard File handling
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), client.timeout);

  try {
    const res = await fetch(`${client.baseUrl}/predict`, {
      method: 'POST',
      body:   formData,
      signal: controller.signal,
    });
    return await res.json();
  } finally {
    clearTimeout(timer);
  }
}


// ── Demo usage (Node.js / browser console) ────────────────────────────────────

async function runDemo() {
  const client = new CropDiseaseClient('http://localhost:5000');

  try {
    console.log('Checking server health…');
    const health = await client.health();
    console.log('Health:', health);

    console.log('\nAvailable classes:');
    const { classes } = await client.getClasses();
    classes.forEach(c => console.log(' -', c));

    console.log('\nTo predict, call: client.predict(imageFileOrBlob)');
  } catch (err) {
    if (err instanceof APIError) {
      console.error(`API Error [${err.statusCode}]: ${err.message}`);
    } else {
      console.error('Network error:', err.message);
    }
  }
}


// ── Exports ───────────────────────────────────────────────────────────────────

// ES module export (browser, React Native, modern Node)
export default CropDiseaseClient;
export { APIError, predictFromUri, runDemo };

// CommonJS fallback (older Node)
if (typeof module !== 'undefined' && module.exports) {
  module.exports = CropDiseaseClient;
  module.exports.APIError         = APIError;
  module.exports.predictFromUri   = predictFromUri;
  module.exports.runDemo          = runDemo;
}
