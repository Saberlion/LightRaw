import { useState } from 'react';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';

import Slider from '../../ui/Slider';
import BottomSheet from '../BottomSheet';
import { HSL_MIXER_BANDS, HslMixerBand, HslMixerProperty } from '../../../utils/hslMixer';
import { Adjustments, INITIAL_ADJUSTMENTS } from '../../../utils/adjustments';
import { useEditorStore } from '../../../store/useEditorStore';
import { useEditorActions } from '../../../hooks/useEditorActions';

// Phone-owned swatch colors (P2 §12.1: no shared-component edits). Values are
// mirrored from the desktop color mixer's band swatches so both surfaces show
// the same band identity.
const BAND_SWATCHES: Record<HslMixerBand, string> = {
  reds: '#f87171',
  oranges: '#fb923c',
  yellows: '#facc15',
  greens: '#4ade80',
  aquas: '#2dd4bf',
  blues: '#60a5fa',
  purples: '#a78bfa',
  magentas: '#f472b6',
};

const BAND_PROPERTIES: Array<{ id: HslMixerProperty; labelKey: `adjustments.color.${HslMixerProperty}` }> = [
  { id: 'hue', labelKey: 'adjustments.color.hue' },
  { id: 'saturation', labelKey: 'adjustments.color.saturation' },
  { id: 'luminance', labelKey: 'adjustments.color.luminance' },
];

/**
 * HSL color-mixer sheet (P2 §4.2): band swatch chips select the color range,
 * three sliders carry the band's hue/saturation/luminance. Same adjustments
 * data as the desktop mixer (adjustments.hsl[band][property]).
 */
export default function PhoneHslSheet({ onClose }: { onClose(): void }) {
  const { t } = useTranslation();
  const [band, setBand] = useState<HslMixerBand>('reds');
  // Slice subscription (2026-12-03 perf): the sheet only reads the HSL mixer
  // map, so unrelated adjustment commits must not re-render it.
  const hsl = useEditorStore((state) => state.adjustments.hsl);
  const { setAdjustments } = useEditorActions();

  const onDragStateChange = (isDragging: boolean) =>
    useEditorStore.getState().setEditor({ isSliderDragging: isDragging });

  const bandValues = hsl?.[band] ?? INITIAL_ADJUSTMENTS.hsl[band];

  const handleChange = (property: HslMixerProperty, value: number | string) => {
    const numericValue = Number(value);
    setAdjustments((prev: Partial<Adjustments>) => ({
      ...prev,
      hsl: {
        ...(prev.hsl ?? {}),
        [band]: {
          ...(prev.hsl?.[band] ?? {}),
          [property]: numericValue,
        },
      },
    }));
  };

  return (
    <BottomSheet
      // Scope in the title (user feedback 2026-12-02): the rail carries GLOBAL
      // hue/saturation chips while these sliders are per-band, and the bare
      // same-name labels read as duplicated controls. Naming the active band
      // in the header makes the sheet's scope self-declaring.
      title={`${t('adjustments.color.colorMixer')} · ${t(`adjustments.color.mixerColors.${band}`)}`}
      onClose={onClose}
      heightPx={344}
    >
      <div
        className="phone-inspector-rail flex items-center gap-1.5 overflow-x-auto custom-scrollbar pb-1"
        role="tablist"
      >
        {HSL_MIXER_BANDS.map((name) => {
          const isActive = band === name;
          return (
            <button
              key={name}
              type="button"
              role="tab"
              aria-selected={isActive}
              className={clsx(
                'flex h-9 min-w-14 shrink-0 items-center justify-center gap-1.5 rounded-full px-2 text-[12px] font-medium transition-colors select-none',
                isActive
                  ? 'bg-text-primary text-bg-primary'
                  : 'bg-surface text-text-secondary active:text-text-primary',
              )}
              onClick={() => setBand(name)}
            >
              <span
                aria-hidden
                className="h-3.5 w-3.5 shrink-0 rounded-full"
                style={{ backgroundColor: BAND_SWATCHES[name] }}
              />
              {t(`adjustments.color.mixerColors.${name}`)}
            </button>
          );
        })}
      </div>
      <div className="pt-1">
        {BAND_PROPERTIES.map((property) => (
          <Slider
            key={property.id}
            label={t(property.labelKey)}
            max={100}
            min={-100}
            onChange={(event) => handleChange(property.id, event.target.value)}
            onDragStateChange={onDragStateChange}
            resetKey={`hsl.${band}.${property.id}`}
            step={1}
            value={Number(bandValues[property.id] ?? 0)}
          />
        ))}
      </div>
    </BottomSheet>
  );
}
