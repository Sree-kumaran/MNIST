import React from 'react';
import { Eraser, Undo2, PenLine, Grid } from 'lucide-react';

/**
 * Canvas action buttons and logical 28x28 input resolution indicator.
 */
export function DrawingControls({
  hasDrawing,
  canUndo,
  onClear,
  onUndo,
  onLoadExample,
}) {
  return (
    <div className="drawing-controls" role="toolbar" aria-label="Canvas controls">
      <div className="controls-actions">
        <button
          type="button"
          className="control-btn control-btn--secondary"
          onClick={onUndo}
          disabled={!canUndo}
          aria-label="Undo last stroke"
          title="Undo last stroke (Ctrl+Z)"
        >
          <Undo2 size={16} aria-hidden="true" />
          <span>Undo</span>
        </button>

        <button
          type="button"
          className="control-btn control-btn--secondary"
          onClick={onClear}
          disabled={!hasDrawing}
          aria-label="Clear canvas"
        >
          <Eraser size={16} aria-hidden="true" />
          <span>Clear Canvas</span>
        </button>

        <button
          type="button"
          className="control-btn control-btn--accent"
          onClick={onLoadExample}
          aria-label="Load an example handwritten digit onto the canvas"
        >
          <PenLine size={16} aria-hidden="true" />
          <span>Example Digit</span>
        </button>
      </div>

      <div className="resolution-indicator" aria-label="Logical model input dimensions">
        <Grid size={14} aria-hidden="true" />
        <span>28 × 28 pixels</span>
      </div>
    </div>
  );
}
