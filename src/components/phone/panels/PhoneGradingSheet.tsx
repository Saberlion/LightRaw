import { useState } from 'react';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';

import Slider from '../../ui/Slider';
import BottomSheet from '../BottomSheet';
import { Adjustments, ColorGrading, HueSatLum, INITIAL_ADJUSTMENTS } from '../../../utils/adjustments';
import { useEditorStore } from '../../../store/useEditorStore';
import { useEditorActions } from '../../../hooks/useEditorActions';

type GradingRange = 'shadows' | 'midtones' | 'highlights' | 'global';

const GRADING_RANGES: Array<{ id: GradingRange; labelKey: `adjustments.color.grading.${GradingRange}` }> = [
  { id: 'shadows', labelKey: 'adjustments.color.grading.shadows' },
  { id: 'midtones', labelKey: 'adjustments.color.grading.midtones' },
  { id: 'highlights', labelKey: 'adjustments.color.grading.highlights' },
  { id: 'global', labelKey: 'adjustments.color.grading.global' },
];

/**
 * Color grading sheet (P2 §4.3): range chips select shadows/midtones/highlights/
 * global, three sliders carry the range's hue/saturation/luminance (the wheel
 * interaction of the desktop panel becomes a segment — the data model and the
 * blending/balance sliders stay identical).
 */
export default function PhoneGradingSheet({ onClose }: { onClose(): void }) {
  const { t } = useTranslation();
  const [range, setRange] = useState<GradingRange>('midtones');
  // Slice subscription (2026-12-03 perf): only the grading map drives this sheet.
  const grading = useEditorStore((state) => state.adjustments.colorGrading);
  const { setAdjustments } = useEditorActions();

  const onDragStateChange = (isDragging: boolean) =>
    useEditorStore.getState().setEditor({ isSliderDragging: isDragging });

  const colorGrading = grading ?? INITIAL_ADJUSTMENTS.colorGrading;
  const rangeValues: HueSatLum = colorGrading[range] ?? { hue: 0, saturation: 0, luminance: 0 };

  const handleRangeChange = (property: keyof HueSatLum, value: number | string) => {
    const numericValue = Number(value);
    setAdjustments((prev: Partial<Adjustments>) => ({
      ...prev,
      colorGrading: {
        ...(prev.colorGrading ?? {}),
        [range]: { ...(prev.colorGrading?.[range] ?? {}), [property]: numericValue },
      },
    }));
  };

  const handleRangeSliderChange = (key: ColorGrading.Blending | ColorGrading.Balance, value: number | string) => {
    const numericValue = Number(value);
    setAdjustments((prev: Partial<Adjustments>) => ({
      ...prev,
      colorGrading: { ...(prev.colorGrading ?? {}), [key]: numericValue },
    }));
  };

  return (
    <BottomSheet
      // Scope in the title (user feedback 2026-12-02): same-name hue/saturation
      // chips live on the rail as GLOBAL controls; the active range named in
      // the header disambiguates these per-range sliders.
      title={`${t('adjustments.color.colorGrading')} · ${t(GRADING_RANGES.find((entry) => entry.id === range)?.labelKey ?? GRADING_RANGES[0].labelKey)}`}
      onClose={onClose}
      heightPx={460}
    >
      <div
        className="phone-inspector-rail flex items-center gap-1.5 overflow-x-auto custom-scrollbar pb-1"
        role="tablist"
      >
        {GRADING_RANGES.map((entry) => {
          const isActive = range === entry.id;
          return (
            <button
              key={entry.id}
              type="button"
              role="tab"
              aria-selected={isActive}
              className={clsx(
                'h-9 min-w-14 shrink-0 rounded-full px-3 text-[12px] font-medium transition-colors select-none',
                isActive
                  ? 'bg-text-primary text-bg-primary'
                  : 'bg-surface text-text-secondary active:text-text-primary',
              )}
              onClick={() => setRange(entry.id)}
            >
              {t(entry.labelKey)}
            </button>
          );
        })}
      </div>
      <div className="pt-1">
        <Slider
          label={t('adjustments.color.hue')}
          max={360}
          min={0}
          onChange={(event) => handleRangeChange('hue', event.target.value)}
          onDragStateChange={onDragStateChange}
          resetKey={`colorGrading.${range}.hue`}
          step={1}
          value={Number(rangeValues.hue ?? 0)}
        />
        <Slider
          label={t('adjustments.color.saturation')}
          max={100}
          min={0}
          onChange={(event) => handleRangeChange('saturation', event.target.value)}
          onDragStateChange={onDragStateChange}
          resetKey={`colorGrading.${range}.saturation`}
          step={1}
          value={Number(rangeValues.saturation ?? 0)}
        />
        <Slider
          label={t('adjustments.color.luminance')}
          max={100}
          min={-100}
          onChange={(event) => handleRangeChange('luminance', event.target.value)}
          onDragStateChange={onDragStateChange}
          resetKey={`colorGrading.${range}.luminance`}
          step={1}
          value={Number(rangeValues.luminance ?? 0)}
        />
        <Slider
          label={t('adjustments.color.grading.blending')}
          max={100}
          min={0}
          onChange={(event) => handleRangeSliderChange(ColorGrading.Blending, event.target.value)}
          onDragStateChange={onDragStateChange}
          resetKey="colorGrading.blending"
          step={1}
          value={Number(colorGrading.blending ?? 50)}
        />
        <Slider
          label={t('adjustments.color.grading.balance')}
          max={100}
          min={-100}
          onChange={(event) => handleRangeSliderChange(ColorGrading.Balance, event.target.value)}
          onDragStateChange={onDragStateChange}
          resetKey="colorGrading.balance"
          step={1}
          value={Number(colorGrading.balance ?? 0)}
        />
      </div>
    </BottomSheet>
  );
}
