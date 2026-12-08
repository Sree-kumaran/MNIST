import React from 'react';
import { Eye, Wifi, WifiOff, Loader2, Radio, AlertTriangle } from 'lucide-react';

/**
 * Displays backend connection status and an explicit opt-in Developer Preview Mode toggle.
 */
export function BackendStatus({
  status,
  previewMode,
  onTogglePreviewMode,
  endpointLabel,
  healthDetail,
}) {
  const getStatusMeta = () => {
    if (previewMode) {
      return {
        tone: 'preview',
        label: 'Preview Mode (Simulated)',
        Icon: Eye,
        title: 'Simulated preview enabled for UI testing. Real backend calls are bypassed.',
      };
    }

    switch (status) {
      case 'connected':
        return {
          tone: 'connected',
          label: 'Backend Connected',
          Icon: Wifi,
          title: `Connected to ${endpointLabel}`,
        };
      case 'connecting':
        return {
          tone: 'connecting',
          label: 'Connecting…',
          Icon: Loader2,
          title: `Sending inference request to ${endpointLabel}`,
        };
      case 'disconnected':
        return {
          tone: 'disconnected',
          label: 'Backend Disconnected',
          Icon: WifiOff,
          title: `Unable to reach ${endpointLabel}`,
        };
      case 'model_unavailable':
        return {
          tone: 'model_unavailable',
          label: 'Model Not Ready',
          Icon: AlertTriangle,
          title: healthDetail || 'Backend reachable, but trained model is not ready for inference.',
        };
      case 'standby':
      default:
        return {
          tone: 'standby',
          label: 'Backend Standby',
          Icon: Radio,
          title: `Ready to send requests to ${endpointLabel}`,
        };
    }
  };

  const { tone, label, Icon, title } = getStatusMeta();

  return (
    <div className="backend-status-group">
      <div
        className={`status-pill status-pill--${tone}`}
        title={title}
        role="status"
        aria-live="polite"
      >
        <Icon
          size={14}
          className={tone === 'connecting' ? 'status-icon spin' : 'status-icon'}
          aria-hidden="true"
        />
        <span className="status-dot" aria-hidden="true" />
        <span>{label}</span>
      </div>

      <button
        type="button"
        className={`preview-toggle ${previewMode ? 'preview-toggle--active' : ''}`}
        onClick={onTogglePreviewMode}
        aria-pressed={previewMode}
        title="Toggle explicit simulated preview mode for UI testing without a model backend"
      >
        <Eye size={14} aria-hidden="true" />
        <span>{previewMode ? 'Preview: On' : 'Preview: Off'}</span>
      </button>
    </div>
  );
}
