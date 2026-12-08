import React from 'react';
import { AlertCircle, RefreshCw, Activity, Sparkles } from 'lucide-react';

/**
 * Displays the current predicted digit, formatted confidence percentage,
 * live inference state, and clear backend connection errors.
 */
export function PredictionCard({
  hasDrawing,
  prediction,
  isAnalyzing,
  error,
  previewMode,
  onRetry,
  onEnablePreviewMode,
}) {
  const hasValidPrediction =
    hasDrawing && prediction && typeof prediction.predictedDigit === 'number';

  const formattedConfidence = hasValidPrediction
    ? `${(prediction.confidence * 100).toFixed(1)}%`
    : '—';

  const getStatusText = () => {
    if (!hasDrawing) return 'Draw a digit to begin';
    if (error && !isAnalyzing) return 'Backend unavailable';
    if (isAnalyzing) return 'Analyzing...';
    if (hasValidPrediction) {
      return prediction.simulated ? 'Simulated preview ready' : 'Prediction ready';
    }
    return 'Waiting for model response';
  };

  const getIndicatorTone = () => {
    if (!hasDrawing) return 'idle';
    if (error && !isAnalyzing) return 'error';
    if (isAnalyzing) return 'analyzing';
    if (prediction?.simulated) return 'preview';
    if (hasValidPrediction) return 'ready';
    return 'idle';
  };

  const indicatorTone = getIndicatorTone();

  return (
    <section
      className="prediction-card"
      aria-label="Prediction Result"
      aria-live="polite"
    >
      <div className="prediction-card-header">
        <h2 className="prediction-title">Predicted Digit</h2>
        <div className={`inference-badge inference-badge--${indicatorTone}`}>
          <span className="inference-dot" aria-hidden="true" />
          <span>{getStatusText()}</span>
        </div>
      </div>

      <div className="prediction-display">
        <div
          className={`predicted-digit-box ${
            hasValidPrediction ? 'predicted-digit-box--filled' : ''
          } ${isAnalyzing && !hasValidPrediction ? 'predicted-digit-box--loading' : ''}`}
        >
          <span
            className="predicted-digit-value"
            aria-label={
              hasValidPrediction
                ? `Predicted digit ${prediction.predictedDigit}`
                : 'No predicted digit yet'
            }
          >
            {hasValidPrediction ? prediction.predictedDigit : '—'}
          </span>
        </div>

        <div className="prediction-metrics">
          <div className="metric-row">
            <span className="metric-label">Confidence</span>
            <span className="metric-value">{formattedConfidence}</span>
          </div>

          <div className="confidence-meter-track" aria-hidden="true">
            <div
              className={`confidence-meter-fill ${
                isAnalyzing && !hasValidPrediction ? 'is-loading' : ''
              }`}
              style={{
                width: hasValidPrediction
                  ? `${Math.min(100, Math.max(0, prediction.confidence * 100))}%`
                  : '0%',
              }}
            />
          </div>

          {prediction?.simulated && hasValidPrediction && (
            <div className="simulated-notice">
              <Sparkles size={13} aria-hidden="true" />
              <span>Simulated preview only — not from a trained MNIST model.</span>
            </div>
          )}

          {!hasDrawing && (
            <p className="prediction-empty-note">
              <Activity size={14} aria-hidden="true" />
              <span>Stroke on the 28 × 28 canvas to trigger live inference.</span>
            </p>
          )}
        </div>
      </div>

      {hasDrawing && error && !previewMode && (
        <div className="prediction-error-banner" role="alert">
          <div className="error-message-row">
            <AlertCircle size={16} className="error-icon" aria-hidden="true" />
            <div className="error-text">
              <strong>Model backend unavailable</strong>
              <span>{error}</span>
            </div>
          </div>

          <div className="error-actions">
            <button
              type="button"
              className="error-btn error-btn--retry"
              onClick={onRetry}
            >
              <RefreshCw size={13} aria-hidden="true" />
              <span>Retry</span>
            </button>
            <button
              type="button"
              className="error-btn error-btn--preview"
              onClick={onEnablePreviewMode}
            >
              <span>Enable Preview Mode</span>
            </button>
          </div>
        </div>
      )}
    </section>
  );
}
