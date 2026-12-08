import React from 'react';
import { DISPLAY_SIZE, LOGICAL_SIZE } from '../hooks/useDrawingCanvas.js';

/**
 * Dual-canvas workspace: high-resolution smooth display canvas with 28x28 grid overlay
 * plus a hidden 28x28 grayscale inference canvas for MNIST-compatible model input.
 */
export function DrawingCanvas({
  displayCanvasRef,
  inferenceCanvasRef,
  isActive,
  hasDrawing,
  activeSampleLabel,
  pointerHandlers,
}) {
  return (
    <div className="canvas-stage">
      <div
        className={`canvas-frame ${isActive ? 'canvas-frame--active' : ''}`}
      >
        <canvas
          ref={displayCanvasRef}
          width={DISPLAY_SIZE}
          height={DISPLAY_SIZE}
          className="drawing-canvas"
          aria-label="Handwritten digit drawing canvas, 28 by 28 logical pixel grid"
          tabIndex={0}
          {...pointerHandlers}
        />

        {/* Hidden 28x28 inference surface holding downsampled grayscale input */}
        <canvas
          ref={inferenceCanvasRef}
          width={LOGICAL_SIZE}
          height={LOGICAL_SIZE}
          className="inference-canvas"
          aria-hidden="true"
        />

        {/* Subtle 28x28 logical pixel grid overlay */}
        <div className="pixel-grid-overlay" aria-hidden="true" />

        {/* Friendly empty state cue */}
        {!hasDrawing && (
          <div className="canvas-empty-hint" aria-hidden="true">
            <span className="canvas-empty-title">Draw a digit (0–9)</span>
            <span className="canvas-empty-sub">Mouse, touch, or stylus supported</span>
          </div>
        )}

        {activeSampleLabel && (
          <div className="canvas-sample-tag" aria-live="polite">
            {activeSampleLabel} · Sample input
          </div>
        )}
      </div>
    </div>
  );
}
