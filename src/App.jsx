import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Header } from './components/Header.jsx';
import { DrawingCanvas } from './components/DrawingCanvas.jsx';
import { DrawingControls } from './components/DrawingControls.jsx';
import { PredictionCard } from './components/PredictionCard.jsx';
import { ClassConfidencePanel } from './components/ClassConfidencePanel.jsx';
import { useDrawingCanvas } from './hooks/useDrawingCanvas.js';
import {
  PREDICT_ENDPOINT,
  checkBackendHealth,
  requestPrediction,
  simulatePreviewPrediction,
} from './services/predictionApi.js';
import { SAMPLE_DIGITS } from './utils/sampleDigits.js';

const DEBOUNCE_MS = 180;

export default function App() {
  const [prediction, setPrediction] = useState(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [error, setError] = useState(null);
  const [backendStatus, setBackendStatus] = useState('standby');
  const [healthDetail, setHealthDetail] = useState(null);
  const [previewMode, setPreviewMode] = useState(false);

  const previewModeRef = useRef(previewMode);
  previewModeRef.current = previewMode;

  const sampleIndexRef = useRef(0);
  const debounceTimerRef = useRef(null);
  const abortControllerRef = useRef(null);
  const requestSeqRef = useRef(0);
  const latestPayloadRef = useRef(null);

  const cancelPendingInference = useCallback(() => {
    if (debounceTimerRef.current) {
      clearTimeout(debounceTimerRef.current);
      debounceTimerRef.current = null;
    }
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
  }, []);

  const runInference = useCallback(async (payload) => {
    if (!payload) return;

    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
    }

    const controller = new AbortController();
    abortControllerRef.current = controller;
    const seq = ++requestSeqRef.current;

    setIsAnalyzing(true);
    setError(null);

    if (!previewModeRef.current) {
      setBackendStatus('connecting');
    }

    try {
      const result = previewModeRef.current
        ? await simulatePreviewPrediction(payload.grayscaleBytes, {
            signal: controller.signal,
          })
        : await requestPrediction(payload.base64Image, {
            signal: controller.signal,
          });

      if (seq !== requestSeqRef.current) return;

      setPrediction(result);
      setError(null);
      setIsAnalyzing(false);
      if (!previewModeRef.current) {
        setBackendStatus('connected');
      }
    } catch (err) {
      if (err?.name === 'AbortError' || seq !== requestSeqRef.current) {
        return;
      }

      setIsAnalyzing(false);
      if (!previewModeRef.current) {
        if (err?.status === 503) {
          setBackendStatus('model_unavailable');
          setHealthDetail(err?.message || null);
        } else {
          setBackendStatus('disconnected');
          setHealthDetail(null);
        }
        setPrediction(null);
        setError(err?.message || 'Unable to reach prediction backend.');
      }
    }
  }, []);

  const handleImageChange = useCallback(
    (payload, { immediate = false } = {}) => {
      latestPayloadRef.current = payload;

      if (!payload) {
        cancelPendingInference();
        requestSeqRef.current++;
        setPrediction(null);
        setError(null);
        setIsAnalyzing(false);
        return;
      }

      if (debounceTimerRef.current) {
        clearTimeout(debounceTimerRef.current);
        debounceTimerRef.current = null;
      }

      if (immediate) {
        runInference(payload);
      } else {
        setIsAnalyzing(true);
        debounceTimerRef.current = setTimeout(() => {
          debounceTimerRef.current = null;
          runInference(payload);
        }, DEBOUNCE_MS);
      }
    },
    [cancelPendingInference, runInference]
  );

  const {
    displayCanvasRef,
    inferenceCanvasRef,
    isActive,
    hasDrawing,
    canUndo,
    activeSampleLabel,
    pointerHandlers,
    clearCanvas,
    undoStroke,
    loadSampleDigit,
    retriggerPrediction,
  } = useDrawingCanvas({ onImageChange: handleImageChange });

  const refreshBackendHealth = useCallback(async ({ signal } = {}) => {
    try {
      const health = await checkBackendHealth({ signal });
      if (signal?.aborted) return;
      if (health.inferenceReady) {
        setBackendStatus('connected');
        setHealthDetail(null);
      } else {
        setBackendStatus('model_unavailable');
        setHealthDetail(health.detail || 'Backend reachable, but inference is not ready.');
      }
    } catch (err) {
      if (err?.name === 'AbortError' || signal?.aborted) return;
      setBackendStatus('disconnected');
      setHealthDetail(null);
    }
  }, []);

  // Check backend connectivity on startup and clean up pending requests on unmount
  useEffect(() => {
    const controller = new AbortController();
    refreshBackendHealth({ signal: controller.signal });
    return () => {
      controller.abort();
      cancelPendingInference();
    };
  }, [cancelPendingInference, refreshBackendHealth]);

  // Global Ctrl+Z / Cmd+Z shortcut for Undo
  useEffect(() => {
    const handleKeyDown = (e) => {
      if ((e.ctrlKey || e.metaKey) && !e.shiftKey && e.key.toLowerCase() === 'z') {
        if (canUndo) {
          e.preventDefault();
          undoStroke();
        }
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [canUndo, undoStroke]);

  const handleLoadExample = useCallback(() => {
    const sample = SAMPLE_DIGITS[sampleIndexRef.current % SAMPLE_DIGITS.length];
    sampleIndexRef.current += 1;
    loadSampleDigit(sample);
  }, [loadSampleDigit]);

  const handleTogglePreviewMode = useCallback(() => {
    setPreviewMode((prev) => {
      const next = !prev;
      previewModeRef.current = next;
      setError(null);
      if (!next) {
        setBackendStatus('standby');
        setPrediction(null);
        refreshBackendHealth();
      }
      // Schedule re-evaluation on current drawing if present
      if (latestPayloadRef.current) {
        setTimeout(() => retriggerPrediction(), 0);
      }
      return next;
    });
  }, [refreshBackendHealth, retriggerPrediction]);

  const handleEnablePreviewMode = useCallback(() => {
    if (previewModeRef.current) return;
    handleTogglePreviewMode();
  }, [handleTogglePreviewMode]);

  return (
    <div className="app-shell">
      <div className="app-container">
        <Header
          backendStatus={backendStatus}
          previewMode={previewMode}
          onTogglePreviewMode={handleTogglePreviewMode}
          endpointLabel={PREDICT_ENDPOINT}
          healthDetail={healthDetail}
        />

        <main className="main-workspace">
          <div className="canvas-column">
            <DrawingCanvas
              displayCanvasRef={displayCanvasRef}
              inferenceCanvasRef={inferenceCanvasRef}
              isActive={isActive}
              hasDrawing={hasDrawing}
              activeSampleLabel={activeSampleLabel}
              pointerHandlers={pointerHandlers}
            />
            <DrawingControls
              hasDrawing={hasDrawing}
              canUndo={canUndo}
              onClear={clearCanvas}
              onUndo={undoStroke}
              onLoadExample={handleLoadExample}
            />
          </div>

          <div className="prediction-column">
            <PredictionCard
              hasDrawing={hasDrawing}
              prediction={prediction}
              isAnalyzing={isAnalyzing}
              error={error}
              previewMode={previewMode}
              onRetry={retriggerPrediction}
              onEnablePreviewMode={handleEnablePreviewMode}
            />
          </div>
        </main>

        <ClassConfidencePanel
          hasDrawing={hasDrawing}
          prediction={prediction}
          isAnalyzing={isAnalyzing}
        />
      </div>
    </div>
  );
}
