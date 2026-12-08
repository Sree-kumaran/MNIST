import { useCallback, useEffect, useRef, useState } from 'react';

export const LOGICAL_SIZE = 28;
export const DISPLAY_SCALE = 20;
export const DISPLAY_SIZE = LOGICAL_SIZE * DISPLAY_SCALE; // 560x560 exact 20x multiple
const STROKE_WIDTH = 38; // ~1.9px in 28x28 space, matching MNIST stroke weight
const MAX_HISTORY_STEPS = 40;

/**
 * Compute FNV-1a 32-bit hash of the 28x28 grayscale buffer to avoid duplicate inference calls.
 */
function hashGrayscaleBuffer(bytes) {
  let hash = 0x811c9dc5;
  for (let i = 0; i < bytes.length; i++) {
    hash ^= bytes[i];
    hash = Math.imul(hash, 0x01000193);
  }
  return hash >>> 0;
}

/**
 * Manage dual-canvas drawing state (560x560 smooth display + hidden 28x28 inference canvas),
 * pointer events for mouse/touch/stylus, stroke-level undo history, and deterministic downsampling.
 */
export function useDrawingCanvas({ onImageChange } = {}) {
  const displayCanvasRef = useRef(null);
  const inferenceCanvasRef = useRef(null);

  const isDrawingRef = useRef(false);
  const activePointerIdRef = useRef(null);
  const lastPointRef = useRef(null);
  const midPointRef = useRef(null);
  const historyRef = useRef([]);
  const lastHashRef = useRef(null);

  const [isActive, setIsActive] = useState(false);
  const [hasDrawing, setHasDrawing] = useState(false);
  const [canUndo, setCanUndo] = useState(false);
  const [activeSampleLabel, setActiveSampleLabel] = useState(null);

  const fillBlack = useCallback((canvas) => {
    if (!canvas) return;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.save();
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.restore();
  }, []);

  // Initialize both canvases with pure black backgrounds on mount
  useEffect(() => {
    fillBlack(displayCanvasRef.current);
    fillBlack(inferenceCanvasRef.current);
  }, [fillBlack]);

  /**
   * Downsample the 560x560 display canvas to the hidden 28x28 inference canvas using
   * exact 20x20 box averaging, returning base64 PNG + grayscale bytes + emptiness flag.
   */
  const extractInferencePayload = useCallback(() => {
    const displayCanvas = displayCanvasRef.current;
    const inferenceCanvas = inferenceCanvasRef.current;
    if (!displayCanvas || !inferenceCanvas) return null;

    const displayCtx = displayCanvas.getContext('2d', { willReadFrequently: true });
    const inferenceCtx = inferenceCanvas.getContext('2d', { willReadFrequently: true });

    const srcData = displayCtx.getImageData(0, 0, DISPLAY_SIZE, DISPLAY_SIZE).data;
    const dstImageData = inferenceCtx.createImageData(LOGICAL_SIZE, LOGICAL_SIZE);
    const dstData = dstImageData.data;
    const grayscaleBytes = new Uint8Array(LOGICAL_SIZE * LOGICAL_SIZE);

    const blockArea = DISPLAY_SCALE * DISPLAY_SCALE;
    let nonEmptyPixels = 0;

    for (let gy = 0; gy < LOGICAL_SIZE; gy++) {
      const startY = gy * DISPLAY_SCALE;
      for (let gx = 0; gx < LOGICAL_SIZE; gx++) {
        const startX = gx * DISPLAY_SCALE;
        let sum = 0;

        for (let dy = 0; dy < DISPLAY_SCALE; dy++) {
          const rowOffset = ((startY + dy) * DISPLAY_SIZE + startX) * 4;
          for (let dx = 0; dx < DISPLAY_SCALE; dx++) {
            // Display strokes are white (#FFFFFF) on black (#000000); red channel equals luminance.
            sum += srcData[rowOffset + dx * 4];
          }
        }

        const avg = Math.round(sum / blockArea);
        const idx = gy * LOGICAL_SIZE + gx;
        grayscaleBytes[idx] = avg;
        if (avg > 4) {
          nonEmptyPixels++;
        }

        const outOffset = idx * 4;
        dstData[outOffset] = avg;
        dstData[outOffset + 1] = avg;
        dstData[outOffset + 2] = avg;
        dstData[outOffset + 3] = 255;
      }
    }

    inferenceCtx.putImageData(dstImageData, 0, 0);

    const isEmpty = nonEmptyPixels === 0;
    const hash = isEmpty ? null : hashGrayscaleBuffer(grayscaleBytes);
    const dataUrl = inferenceCanvas.toDataURL('image/png');
    const base64Image = dataUrl.replace(/^data:image\/png;base64,/, '');

    return {
      isEmpty,
      hash,
      base64Image,
      grayscaleBytes,
    };
  }, []);

  const emitImageSnapshot = useCallback(
    ({ immediate = false } = {}) => {
      const payload = extractInferencePayload();
      if (!payload) return;

      setHasDrawing(!payload.isEmpty);

      if (payload.isEmpty) {
        if (lastHashRef.current !== null) {
          lastHashRef.current = null;
          onImageChange?.(null, { immediate: true });
        }
        return;
      }

      if (payload.hash === lastHashRef.current && !immediate) {
        return;
      }

      lastHashRef.current = payload.hash;
      onImageChange?.(payload, { immediate });
    },
    [extractInferencePayload, onImageChange]
  );

  const getCanvasPoint = useCallback((clientX, clientY) => {
    const canvas = displayCanvasRef.current;
    if (!canvas) return { x: 0, y: 0 };
    const rect = canvas.getBoundingClientRect();
    const scaleX = DISPLAY_SIZE / rect.width;
    const scaleY = DISPLAY_SIZE / rect.height;
    return {
      x: (clientX - rect.left) * scaleX,
      y: (clientY - rect.top) * scaleY,
    };
  }, []);

  const pushHistorySnapshot = useCallback(() => {
    const canvas = displayCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    const snapshot = ctx.getImageData(0, 0, DISPLAY_SIZE, DISPLAY_SIZE);
    const nextHistory = historyRef.current.slice(-(MAX_HISTORY_STEPS - 1));
    nextHistory.push(snapshot);
    historyRef.current = nextHistory;
    setCanUndo(true);
  }, []);

  const configureStrokeContext = useCallback((ctx) => {
    ctx.strokeStyle = '#FFFFFF';
    ctx.fillStyle = '#FFFFFF';
    ctx.lineWidth = STROKE_WIDTH;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
  }, []);

  const handlePointerDown = useCallback(
    (e) => {
      // Ignore secondary mouse buttons (e.g., right-click)
      if (e.pointerType === 'mouse' && e.button !== 0) return;

      e.preventDefault();
      const canvas = displayCanvasRef.current;
      if (!canvas) return;

      try {
        canvas.setPointerCapture(e.pointerId);
      } catch {
        // Ignore if pointer capture is unsupported in synthetic test events
      }

      pushHistorySnapshot();
      setActiveSampleLabel(null);

      isDrawingRef.current = true;
      activePointerIdRef.current = e.pointerId;
      setIsActive(true);

      const point = getCanvasPoint(e.clientX, e.clientY);
      lastPointRef.current = point;
      midPointRef.current = point;

      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      configureStrokeContext(ctx);
      ctx.beginPath();
      ctx.arc(point.x, point.y, STROKE_WIDTH / 2, 0, Math.PI * 2);
      ctx.fill();

      setHasDrawing(true);
      emitImageSnapshot({ immediate: false });
    },
    [configureStrokeContext, emitImageSnapshot, getCanvasPoint, pushHistorySnapshot]
  );

  const handlePointerMove = useCallback(
    (e) => {
      if (!isDrawingRef.current || activePointerIdRef.current !== e.pointerId) return;
      e.preventDefault();

      const canvas = displayCanvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      configureStrokeContext(ctx);

      const coalesced =
        typeof e.nativeEvent?.getCoalescedEvents === 'function'
          ? e.nativeEvent.getCoalescedEvents()
          : null;
      const events = coalesced && coalesced.length > 0 ? coalesced : [e];

      for (const evt of events) {
        const nextPoint = getCanvasPoint(evt.clientX, evt.clientY);
        const prevPoint = lastPointRef.current;
        const prevMid = midPointRef.current;

        if (!prevPoint || !prevMid) {
          lastPointRef.current = nextPoint;
          midPointRef.current = nextPoint;
          continue;
        }

        const nextMid = {
          x: (prevPoint.x + nextPoint.x) / 2,
          y: (prevPoint.y + nextPoint.y) / 2,
        };

        ctx.beginPath();
        ctx.moveTo(prevMid.x, prevMid.y);
        ctx.quadraticCurveTo(prevPoint.x, prevPoint.y, nextMid.x, nextMid.y);
        ctx.stroke();

        lastPointRef.current = nextPoint;
        midPointRef.current = nextMid;
      }

      emitImageSnapshot({ immediate: false });
    },
    [configureStrokeContext, emitImageSnapshot, getCanvasPoint]
  );

  const finishStroke = useCallback(
    (e) => {
      if (!isDrawingRef.current || activePointerIdRef.current !== e.pointerId) return;

      const canvas = displayCanvasRef.current;
      if (canvas) {
        try {
          if (canvas.hasPointerCapture?.(e.pointerId)) {
            canvas.releasePointerCapture(e.pointerId);
          }
        } catch {
          // Ignore release errors
        }

        const last = lastPointRef.current;
        const mid = midPointRef.current;
        if (last && mid) {
          const ctx = canvas.getContext('2d', { willReadFrequently: true });
          configureStrokeContext(ctx);
          ctx.beginPath();
          ctx.moveTo(mid.x, mid.y);
          ctx.lineTo(last.x, last.y);
          ctx.stroke();
        }
      }

      isDrawingRef.current = false;
      activePointerIdRef.current = null;
      lastPointRef.current = null;
      midPointRef.current = null;
      setIsActive(false);

      emitImageSnapshot({ immediate: true });
    },
    [configureStrokeContext, emitImageSnapshot]
  );

  const clearCanvas = useCallback(() => {
    isDrawingRef.current = false;
    activePointerIdRef.current = null;
    lastPointRef.current = null;
    midPointRef.current = null;
    historyRef.current = [];
    lastHashRef.current = null;

    fillBlack(displayCanvasRef.current);
    fillBlack(inferenceCanvasRef.current);

    setIsActive(false);
    setHasDrawing(false);
    setCanUndo(false);
    setActiveSampleLabel(null);
    onImageChange?.(null, { immediate: true });
  }, [fillBlack, onImageChange]);

  const undoStroke = useCallback(() => {
    if (historyRef.current.length === 0) return;

    const canvas = displayCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });

    const previousSnapshot = historyRef.current[historyRef.current.length - 1];
    historyRef.current = historyRef.current.slice(0, -1);
    ctx.putImageData(previousSnapshot, 0, 0);

    setCanUndo(historyRef.current.length > 0);
    setActiveSampleLabel(null);
    emitImageSnapshot({ immediate: true });
  }, [emitImageSnapshot]);

  const loadSampleDigit = useCallback(
    (sample) => {
      const canvas = displayCanvasRef.current;
      if (!canvas || !sample?.strokes) return;

      pushHistorySnapshot();
      fillBlack(canvas);

      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      configureStrokeContext(ctx);

      for (const stroke of sample.strokes) {
        if (stroke.length === 0) continue;
        ctx.beginPath();
        ctx.moveTo(stroke[0][0] * DISPLAY_SIZE, stroke[0][1] * DISPLAY_SIZE);
        for (let i = 1; i < stroke.length; i++) {
          const prev = stroke[i - 1];
          const curr = stroke[i];
          const midX = ((prev[0] + curr[0]) / 2) * DISPLAY_SIZE;
          const midY = ((prev[1] + curr[1]) / 2) * DISPLAY_SIZE;
          ctx.quadraticCurveTo(prev[0] * DISPLAY_SIZE, prev[1] * DISPLAY_SIZE, midX, midY);
        }
        const lastPt = stroke[stroke.length - 1];
        ctx.lineTo(lastPt[0] * DISPLAY_SIZE, lastPt[1] * DISPLAY_SIZE);
        ctx.stroke();
      }

      setActiveSampleLabel(sample.label);
      emitImageSnapshot({ immediate: true });
    },
    [configureStrokeContext, emitImageSnapshot, fillBlack, pushHistorySnapshot]
  );

  const retriggerPrediction = useCallback(() => {
    const payload = extractInferencePayload();
    if (!payload || payload.isEmpty) return;
    lastHashRef.current = payload.hash;
    onImageChange?.(payload, { immediate: true });
  }, [extractInferencePayload, onImageChange]);

  return {
    displayCanvasRef,
    inferenceCanvasRef,
    isActive,
    hasDrawing,
    canUndo,
    activeSampleLabel,
    pointerHandlers: {
      onPointerDown: handlePointerDown,
      onPointerMove: handlePointerMove,
      onPointerUp: finishStroke,
      onPointerCancel: finishStroke,
    },
    clearCanvas,
    undoStroke,
    loadSampleDigit,
    retriggerPrediction,
  };
}
