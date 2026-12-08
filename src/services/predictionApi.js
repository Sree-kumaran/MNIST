/**
 * Prediction API service for DigitMind.
 *
 * Proposed Backend Integration Contract:
 *   POST {VITE_API_BASE_URL}/api/predict
 *   Request JSON:
 *     {
 *       "image": "<base64-encoded 28x28 grayscale PNG image>"
 *     }
 *   Response JSON:
 *     {
 *       "predicted_digit": 7,
 *       "confidence": 0.86,
 *       "probabilities": {
 *         "0": 0.02, "1": 0.01, "2": 0.00, "3": 0.04, "4": 0.01,
 *         "5": 0.03, "6": 0.00, "7": 0.86, "8": 0.02, "9": 0.01
 *       }
 *     }
 */

const RAW_BASE_URL = import.meta.env?.VITE_API_BASE_URL || '';
export const API_BASE_URL = RAW_BASE_URL.replace(/\/+$/, '');
export const HEALTH_ENDPOINT = `${API_BASE_URL}/api/health`;
export const PREDICT_ENDPOINT = `${API_BASE_URL}/api/predict`;
export const REQUEST_TIMEOUT_MS = 8000;
export const HEALTH_TIMEOUT_MS = 4000;
export const DIGIT_CLASSES = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'];

export class PredictionApiError extends Error {
  constructor(message, { code = 'UNKNOWN_ERROR', status = null } = {}) {
    super(message);
    this.name = 'PredictionApiError';
    this.code = code;
    this.status = status;
  }
}

/**
 * Validate and normalize the backend prediction payload.
 */
export function validatePredictionResponse(payload) {
  if (!payload || typeof payload !== 'object') {
    throw new PredictionApiError('Invalid response format from prediction backend.', {
      code: 'INVALID_RESPONSE',
    });
  }

  const predictedDigit = payload.predicted_digit;
  if (
    typeof predictedDigit !== 'number' ||
    !Number.isInteger(predictedDigit) ||
    predictedDigit < 0 ||
    predictedDigit > 9
  ) {
    throw new PredictionApiError('Backend returned an invalid predicted_digit.', {
      code: 'INVALID_RESPONSE',
    });
  }

  const confidence = payload.confidence;
  if (typeof confidence !== 'number' || !Number.isFinite(confidence) || confidence < 0 || confidence > 1) {
    throw new PredictionApiError('Backend returned an invalid confidence value.', {
      code: 'INVALID_RESPONSE',
    });
  }

  const rawProbs = payload.probabilities;
  if (!rawProbs || typeof rawProbs !== 'object') {
    throw new PredictionApiError('Backend response is missing class probabilities.', {
      code: 'INVALID_RESPONSE',
    });
  }

  const probabilities = {};
  for (const digit of DIGIT_CLASSES) {
    const val = rawProbs[digit];
    if (typeof val !== 'number' || !Number.isFinite(val) || val < 0 || val > 1) {
      throw new PredictionApiError(`Missing or non-finite probability for class "${digit}".`, {
        code: 'INVALID_RESPONSE',
      });
    }
    probabilities[digit] = val;
  }

  return {
    predictedDigit,
    confidence,
    probabilities,
    simulated: false,
  };
}

/**
 * Query GET /api/health to check backend connectivity and model readiness.
 */
export async function checkBackendHealth({ signal } = {}) {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), HEALTH_TIMEOUT_MS);

  const onCallerAbort = () => controller.abort();
  if (signal) {
    if (signal.aborted) {
      clearTimeout(timeoutId);
      throw new DOMException('Aborted', 'AbortError');
    }
    signal.addEventListener('abort', onCallerAbort, { once: true });
  }

  try {
    const response = await fetch(HEALTH_ENDPOINT, {
      method: 'GET',
      headers: { Accept: 'application/json' },
      signal: controller.signal,
    });

    if (!response.ok) {
      throw new PredictionApiError(`Health check returned HTTP ${response.status}`, {
        code: 'HTTP_ERROR',
        status: response.status,
      });
    }

    const data = await response.json();
    return {
      status: String(data?.status || 'unknown'),
      modelLoaded: Boolean(data?.model_loaded),
      inferenceReady: Boolean(data?.inference_ready),
      device: data?.device ? String(data.device) : null,
      detail: data?.detail ? String(data.detail) : null,
    };
  } finally {
    clearTimeout(timeoutId);
    if (signal) {
      signal.removeEventListener('abort', onCallerAbort);
    }
  }
}

/**
 * Send a base64-encoded 28x28 grayscale PNG image to the inference backend.
 * Combines caller AbortSignal with an internal request timeout.
 */
export async function requestPrediction(base64Image, { signal } = {}) {
  if (!base64Image || typeof base64Image !== 'string') {
    throw new PredictionApiError('No image data provided for inference.', {
      code: 'EMPTY_IMAGE',
    });
  }

  const controller = new AbortController();
  let timedOut = false;

  const timeoutId = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, REQUEST_TIMEOUT_MS);

  const onCallerAbort = () => controller.abort();
  if (signal) {
    if (signal.aborted) {
      clearTimeout(timeoutId);
      throw new DOMException('Aborted', 'AbortError');
    }
    signal.addEventListener('abort', onCallerAbort, { once: true });
  }

  try {
    const response = await fetch(PREDICT_ENDPOINT, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json',
      },
      body: JSON.stringify({ image: base64Image }),
      signal: controller.signal,
    });

    if (!response.ok) {
      let detail = `Backend returned HTTP ${response.status}`;
      try {
        const errBody = await response.json();
        if (errBody?.detail || errBody?.message || errBody?.error) {
          detail = String(errBody.detail || errBody.message || errBody.error);
        }
      } catch {
        // Ignore non-JSON error responses
      }
      throw new PredictionApiError(detail, {
        code: 'HTTP_ERROR',
        status: response.status,
      });
    }

    const data = await response.json();
    return validatePredictionResponse(data);
  } catch (error) {
    if (error instanceof PredictionApiError) {
      throw error;
    }
    if (error?.name === 'AbortError') {
      if (timedOut) {
        throw new PredictionApiError('Prediction request timed out. Backend may be unresponsive.', {
          code: 'TIMEOUT',
        });
      }
      throw error;
    }
    throw new PredictionApiError(
      'Unable to reach the prediction backend. Check that the model server is running.',
      { code: 'NETWORK_ERROR' }
    );
  } finally {
    clearTimeout(timeoutId);
    if (signal) {
      signal.removeEventListener('abort', onCallerAbort);
    }
  }
}

/**
 * Explicit Development Preview Mode (disabled by default).
 * Computes deterministic, non-ML heuristic scores from the 28x28 grayscale pixel buffer
 * strictly for UI testing when no model backend is connected.
 */
export async function simulatePreviewPrediction(grayscaleBytes, { signal } = {}) {
  await new Promise((resolve, reject) => {
    const timer = setTimeout(resolve, 140);
    if (signal) {
      if (signal.aborted) {
        clearTimeout(timer);
        reject(new DOMException('Aborted', 'AbortError'));
        return;
      }
      signal.addEventListener(
        'abort',
        () => {
          clearTimeout(timer);
          reject(new DOMException('Aborted', 'AbortError'));
        },
        { once: true }
      );
    }
  });

  // Simple quadrant & center-of-mass heuristic strictly for deterministic UI previewing
  const size = 28;
  let total = 0;
  let top = 0;
  let bottom = 0;
  let left = 0;
  let right = 0;
  let center = 0;
  let loopDiag = 0;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const v = grayscaleBytes[y * size + x] / 255;
      total += v;
      if (y < 14) top += v;
      else bottom += v;
      if (x < 14) left += v;
      else right += v;
      if (x >= 9 && x <= 18 && y >= 9 && y <= 18) center += v;
      if (Math.abs(x + y - 27) <= 3) loopDiag += v;
    }
  }

  const safeTotal = Math.max(total, 1e-4);
  const topRatio = top / safeTotal;
  const leftRatio = left / safeTotal;
  const centerRatio = center / safeTotal;
  const diagRatio = loopDiag / safeTotal;
  const aspectBalance = Math.abs(left - right) / safeTotal;

  // Deterministic logit table per digit solely to exercise all UI states
  const rawScores = [
    1.4 + (1 - centerRatio) * 2.4 - aspectBalance * 1.2, // 0: hollow center
    1.2 + centerRatio * 1.8 + (1 - Math.abs(leftRatio - 0.5)) * 1.1 - diagRatio * 0.5, // 1: vertical center
    1.1 + diagRatio * 1.6 + (1 - topRatio) * 0.9, // 2
    1.1 + (1 - leftRatio) * 2.1 + centerRatio * 0.8, // 3: right-heavy
    1.0 + topRatio * 1.4 + aspectBalance * 0.9, // 4
    1.1 + topRatio * 1.1 + diagRatio * 0.8 + (1 - aspectBalance) * 0.7, // 5
    1.0 + (1 - topRatio) * 2.0 + leftRatio * 0.8, // 6: bottom-left heavy
    1.3 + topRatio * 2.2 + diagRatio * 1.5, // 7: top-heavy diagonal
    1.2 + centerRatio * 2.2 + (1 - aspectBalance) * 1.1, // 8: center crossing
    1.1 + topRatio * 1.9 + (1 - leftRatio) * 1.3, // 9: top-right heavy
  ];

  const maxLogit = Math.max(...rawScores);
  const exps = rawScores.map((s) => Math.exp((s - maxLogit) * 2.2));
  const sumExps = exps.reduce((acc, v) => acc + v, 0);

  const probabilities = {};
  let predictedDigit = 0;
  let confidence = -1;

  DIGIT_CLASSES.forEach((digit, idx) => {
    const p = exps[idx] / sumExps;
    probabilities[digit] = p;
    if (p > confidence) {
      confidence = p;
      predictedDigit = idx;
    }
  });

  return {
    predictedDigit,
    confidence,
    probabilities,
    simulated: true,
  };
}
