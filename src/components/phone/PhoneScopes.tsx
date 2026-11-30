import { useCallback } from 'react';
import { useTranslation } from 'react-i18next';
import { ChartArea, X } from 'lucide-react';

import ConnectedWaveform from '../panel/editor/ConnectedWaveform';
import { useEditorStore } from '../../store/useEditorStore';
import { useSettingsStore } from '../../store/useSettingsStore';
import { useEditorActions } from '../../hooks/useEditorActions';
import { useWaveformControls } from '../../hooks/useWaveformControls';

/**
 * Canvas scopes overlay (P2 §6): a floating trigger on the canvas opens the
 * shared waveform (histogram/parade + channel switcher + clipping toggle) in
 * a compact top-left panel. Reuses the editor-store visibility flag and the
 * ConnectedWaveform pipeline — zero new scope logic.
 */
export default function PhoneScopes() {
  const { t } = useTranslation();
  const isWaveformVisible = useEditorStore((state) => state.isWaveformVisible);
  const theme = useSettingsStore((state) => state.theme);
  const setEditor = useEditorStore((state) => state.setEditor);
  const { onToggleWaveform } = useWaveformControls();
  const { setAdjustments } = useEditorActions();

  const setDisplayMode = useCallback((mode: string) => setEditor({ activeWaveformChannel: mode }), [setEditor]);

  return (
    <>
      <button
        type="button"
        aria-label={t('editor.adjustments.tooltips.toggleAnalytics')}
        aria-pressed={isWaveformVisible}
        className={

          'absolute right-3 top-28 z-20 flex h-11 w-11 items-center justify-center rounded-full bg-surface/80 text-text-primary backdrop-blur transition-colors active:bg-surface select-none'
        }
        onClick={onToggleWaveform}
      >
        <ChartArea size={18} />
      </button>
      {isWaveformVisible && (
        <div className="absolute left-2 top-16 z-20 flex w-[62%] flex-col gap-1 rounded-2xl bg-bg-primary/85 p-2 shadow-[0_4px_20px_rgba(0,0,0,0.4)] backdrop-blur">
          <div className="flex items-center justify-between gap-2 pl-1">
            <span className="min-w-0 truncate text-xs font-semibold text-text-primary">
              {t('editor.adjustments.tooltips.toggleAnalytics')}
            </span>
            <button
              type="button"
              aria-label={t('phone.sheet.close')}
              className="-mr-1 flex h-9 w-9 shrink-0 items-center justify-center rounded-full text-text-secondary transition-colors active:bg-surface"
              onClick={onToggleWaveform}
            >
              <X size={16} />
            </button>
          </div>
          {/* The shared waveform fills its parent (h-full) — give it a fixed
              band, mirroring the desktop panel's 256px default at ~62% width. */}
          <div className="h-40">
            <ConnectedWaveform setDisplayMode={setDisplayMode} setAdjustments={setAdjustments} theme={theme} />
          </div>
        </div>
      )}
    </>
  );
}
