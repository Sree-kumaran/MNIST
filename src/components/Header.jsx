import React from 'react';
import { Sparkles } from 'lucide-react';
import { BackendStatus } from './BackendStatus.jsx';

/**
 * Clean application header with DigitMind branding, MNIST badge, and backend connection status.
 */
export function Header({
  backendStatus,
  previewMode,
  onTogglePreviewMode,
  endpointLabel,
  healthDetail,
}) {
  return (
    <header className="app-header">
      <div className="header-brand">
        <div className="header-title-row">
          <h1 className="app-title">DigitMind</h1>
          <span className="model-badge">
            <Sparkles size={12} aria-hidden="true" />
            <span>MNIST · Deep Learning</span>
          </span>
        </div>
        <p className="app-subtitle">Real-Time Handwritten Digit Recognition</p>
      </div>

      <BackendStatus
        status={backendStatus}
        previewMode={previewMode}
        onTogglePreviewMode={onTogglePreviewMode}
        endpointLabel={endpointLabel}
        healthDetail={healthDetail}
      />
    </header>
  );
}
