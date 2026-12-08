import React from 'react';
import { DIGIT_CLASSES } from '../services/predictionApi.js';

/**
 * Full-width bottom panel displaying all ten digit class probabilities (0 through 9)
 * with consistent 1-decimal-place percentages, loading placeholders, and strongest-class highlight.
 */
export function ClassConfidencePanel({ hasDrawing, prediction, isAnalyzing }) {
  const probabilities = hasDrawing ? prediction?.probabilities : null;
  const predictedDigit =
    hasDrawing && typeof prediction?.predictedDigit === 'number'
      ? prediction.predictedDigit
      : null;

  const isInitialLoading = hasDrawing && isAnalyzing && !probabilities;

  return (
    <section
      className="confidence-panel"
      aria-label="Class confidence distribution for digits 0 through 9"
    >
      <div className="confidence-panel-header">
        <h2 className="confidence-panel-title">Class Probabilities</h2>
        <span className="confidence-panel-meta">
          {prediction?.simulated && hasDrawing
            ? 'Simulated Preview Scores'
            : isAnalyzing && hasDrawing
              ? 'Updating distribution…'
              : probabilities
                ? 'Softmax Confidence (0–9)'
                : 'Awaiting input'}
        </span>
      </div>

      <div className="confidence-grid" role="list">
        {DIGIT_CLASSES.map((digit) => {
          const digitNum = Number(digit);
          const rawProb = probabilities ? probabilities[digit] : null;
          const hasValue = typeof rawProb === 'number' && Number.isFinite(rawProb);
          const percent = hasValue ? rawProb * 100 : 0;
          const isTopClass = predictedDigit === digitNum && hasValue;

          return (
            <div
              key={digit}
              role="listitem"
              className={`confidence-cell ${isTopClass ? 'confidence-cell--active' : ''} ${
                isInitialLoading ? 'confidence-cell--loading' : ''
              }`}
              aria-label={
                hasValue
                  ? `Digit ${digit}: ${percent.toFixed(1)} percent`
                  : `Digit ${digit}: no prediction`
              }
            >
              <span className="cell-digit">{digit}</span>

              <span className="cell-percent">
                {isInitialLoading ? '…' : hasValue ? `${percent.toFixed(1)}%` : '—'}
              </span>

              <div
                className="cell-bar-track"
                role="progressbar"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={hasValue ? Number(percent.toFixed(1)) : 0}
                aria-label={`Confidence bar for digit ${digit}`}
              >
                <div
                  className={`cell-bar-fill ${isInitialLoading ? 'cell-bar-fill--shimmer' : ''}`}
                  style={{
                    width: isInitialLoading
                      ? '45%'
                      : hasValue
                        ? `${Math.min(100, Math.max(0, percent))}%`
                        : '0%',
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
