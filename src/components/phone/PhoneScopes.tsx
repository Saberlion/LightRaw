import { useCallback } from 'react';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';
import {
  AlertOctagon,
  BarChart3,
  ChartArea,
  CircleDot,
  Columns3,
  Palette,
  Sun,
  X,
  type LucideIcon,
} from 'lucide-react';
import type { ParseKeys } from 'i18next';

import ConnectedWaveform from '../panel/editor/ConnectedWaveform';
import { useEditorStore } from '../../store/useEditorStore';
import { useSettingsStore } from '../../store/useSettingsStore';
import { useEditorActions } from '../../hooks/useEditorActions';
import { useWaveformControls } from '../../hooks/useWaveformControls';
import { DisplayMode } from '../../utils/adjustments';

interface PhoneScopeMode {
  mode: DisplayMode;
  labelKey: ParseKeys;
  icon: LucideIcon;
}

// The shared waveform renders its channel switcher + clipping toggle inside a
// mouse-hover overlay (Waveform.tsx `isHovered`, 250ms after `mouseenter`), so
// on a touch screen those controls are unreachable — and their 28px buttons sit
// far below the 44px touch budget. The phone panel therefore carries its own
// always-visible control bar driving the same stores instead of requesting a
// `forceShowControls` prop on the shared component (M5).
const PHONE_SCOPE_MODES: PhoneScopeMode[] = [
  { mode: DisplayMode.Luma, labelKey: 'ui.waveform.tooltips.luma', icon: Sun },
  { mode: DisplayMode.Rgb, labelKey: 'ui.waveform.tooltips.rgb', icon: Palette },
  { mode: DisplayMode.Parade, labelKey: 'ui.waveform.tooltips.parade', icon: Columns3 },
  { mode: DisplayMode.Vectorscope, labelKey: 'ui.waveform.tooltips.vectorscope', icon: CircleDot },
  { mode: DisplayMode.Histogram, labelKey: 'ui.waveform.tooltips.histogram', icon: BarChart3 },
];

/**
 * Canvas scopes overlay (P2 §6): a floating trigger on the canvas opens the
 * shared waveform (histogram/parade) in a compact top-left panel, together with
 * a touch-sized channel switcher + clipping toggle. Reuses the editor-store
 * visibility flag and the ConnectedWaveform pipeline — zero new scope logic.
 */
export default function PhoneScopes() {
  const { t } = useTranslation();
  const isWaveformVisible = useEditorStore((state) => state.isWaveformVisible);
  const activeChannel = useEditorStore((state) => state.activeWaveformChannel);
  const showClipping = useEditorStore((state) => state.adjustments.showClipping ?? false);
  const theme = useSettingsStore((state) => state.theme);
  // Channel changes go through the shared hook on purpose: it sets the editor
  // store AND persists `activeWaveformChannel` into appSettings, exactly like
  // the desktop panel — a bare setEditor() call lost the choice on restart and
  // diverged from desktop behaviour (M6).
  const { onToggleWaveform, setActiveWaveformChannel } = useWaveformControls();
  const { setAdjustments } = useEditorActions();

  // Same store mutation ConnectedWaveform performs for the desktop overlay.
  const onToggleClipping = useCallback(
    () => setAdjustments((prev) => ({ ...prev, showClipping: !prev.showClipping })),
    [setAdjustments],
  );

  // The panel headline doubles as the "current channel" readout: the mode
  // buttons are icon-only (44px budget, ~360px viewport), so the active mode's
  // name is spelled out here.
  const activeModeLabelKey = PHONE_SCOPE_MODES.find((entry) => entry.mode === activeChannel)?.labelKey;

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
        <ChartArea size={20} />
      </button>
      {/* Translucent on purpose (user feedback 2026-12-02): the overlay sits
          over the preview on phones, so /95 + backdrop-blur hid the image
          entirely while analysing. /50 without blur keeps the waveform
          legible (coloured strokes on a dark wash) AND lets the photo show
          through for direct A/B judgement. */}
      {isWaveformVisible && (
        <div className="absolute left-2 top-16 z-30 flex w-[72%] flex-col gap-1 rounded-2xl bg-bg-primary/50 p-2 shadow-[0_4px_20px_rgba(0,0,0,0.4)]">
          <div className="flex items-center justify-between gap-1 pl-1">
            <span className="min-w-0 truncate text-xs font-semibold text-text-primary">
              {t(activeModeLabelKey ?? 'editor.adjustments.tooltips.toggleAnalytics')}
            </span>
            <div className="flex shrink-0 items-center">
              {/* Clipping toggle: 44px target in the header instead of the
                  shared 28px hover button. */}
              <button
                type="button"
                aria-label={
                  showClipping ? t('ui.waveform.tooltips.hideClipping') : t('ui.waveform.tooltips.showClipping')
                }
                aria-pressed={showClipping}
                className={clsx(
                  'flex h-11 w-11 items-center justify-center rounded-full transition-colors',
                  showClipping ? 'bg-accent text-button-text' : 'text-text-secondary active:bg-surface',
                )}
                onClick={onToggleClipping}
              >
                <AlertOctagon size={16} />
              </button>
              <button
                type="button"
                aria-label={t('phone.sheet.close')}
                className="flex h-11 w-11 shrink-0 items-center justify-center rounded-full text-text-secondary transition-colors active:bg-surface"
                onClick={onToggleWaveform}
              >
                <X size={16} />
              </button>
            </div>
          </div>
          {/* Channel switcher: fixed 44px touch targets, scrollable on the
              narrowest layouts. `phone-inspector-rail` drops the permanent
              thick phone scrollbar in favour of the edge-clipped last item. */}
          <div className="phone-inspector-rail flex items-center gap-1 overflow-x-auto pb-0.5">
            {PHONE_SCOPE_MODES.map(({ mode, labelKey, icon: Icon }) => {
              const isActive = activeChannel === mode;
              return (
                <button
                  key={mode}
                  type="button"
                  aria-label={t(labelKey)}
                  aria-pressed={isActive}
                  className={clsx(
                    'flex h-11 w-11 shrink-0 items-center justify-center rounded-full transition-colors select-none',
                    isActive ? 'bg-accent text-button-text' : 'bg-surface text-text-secondary active:text-text-primary',
                  )}
                  onClick={() => setActiveWaveformChannel(mode)}
                >
                  <Icon size={16} />
                </button>
              );
            })}
          </div>
          {/* The shared waveform fills its parent (h-full) — give it a fixed
              band, mirroring the desktop panel's 256px default at ~72% width. */}
          <div className="h-40">
            <ConnectedWaveform
              setDisplayMode={setActiveWaveformChannel}
              setAdjustments={setAdjustments}
              theme={theme}
              surfaceClass="bg-surface/30"
            />
          </div>
        </div>
      )}
    </>
  );
}
