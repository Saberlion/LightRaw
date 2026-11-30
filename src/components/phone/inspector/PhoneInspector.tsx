import { useCallback, useEffect, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';
import { AnimatePresence } from 'framer-motion';

import Slider from '../../ui/Slider';
import AdjustmentSection from '../../adjustments/AdjustmentSection';
import AdjustmentSliderResetProvider from '../../adjustments/AdjustmentSliderResetProvider';
import { PhoneInspectorGroupBar } from './PhoneInspectorGroupBar';
import { PHONE_SLIDER_TRACKS } from './adjustments/tracks';
import { getPhoneToolGroup, PhoneSliderTool, PhoneTool, PhoneToolGroupDef } from './groups';
import PhoneHslSheet from '../panels/PhoneHslSheet';
import PhoneGradingSheet from '../panels/PhoneGradingSheet';
import PhoneInfoSheet from '../panels/PhoneInfoSheet';
import PhoneMasks from '../panels/PhoneMasks';
import PhoneExportSheet from '../panels/PhoneExportSheet';
import { Panel, PhoneToolGroup } from '../../../types/ui';
import { useUIStore } from '../../../store/useUIStore';
import { canvasToolState, useEditorStore } from '../../../store/useEditorStore';
import { useSettingsStore } from '../../../store/useSettingsStore';
import { useEditorActions } from '../../../hooks/useEditorActions';
import { triggerDiscreteRender } from '../../../hooks/useImageProcessing';
import { Adjustments, getActiveTools, toggleToolActive } from '../../../utils/adjustments';
import {
  getRelativeWhiteBalance,
  getWhiteBalanceMode,
  kelvinSliderScale,
  MAX_TEMPERATURE,
  MAX_TINT,
  MIN_TEMPERATURE,
  RELATIVE_RANGE,
  resolveWhiteBalance,
  WhiteBalance,
  withKelvinWhiteBalance,
  withRelativeWhiteBalance,
  WhiteBalanceMode,
} from '../../../utils/whiteBalance';

interface PhoneInspectorProps {
  /** Sheet collapsed to the group strip (EditorView owns this state). */
  isCollapsed: boolean;
  /** Collapsed-state row: rating / copy / paste (same node the old sheet showed). */
  bottomBar: React.ReactNode;
  /** Legacy panels rendered into the sheet for transitional groups. */
  renderPanel(panelId: Panel): React.ReactNode;
  /** Group tap semantics live in the mount host (collapse/expand/switch). */
  onTapGroup(id: PhoneToolGroup): void;
}

/** Single-parameter big slider (P2 §3.1 band ①②). The shared Slider already
 * carries the whole label/reset/value/touch-drag affordance, so the band is
 * one instance with a semantic gradient track where the axis is bidirectional. */
function ParamSlider({ tool }: { tool: PhoneSliderTool }) {
  const { t } = useTranslation();
  const adjustments = useEditorStore((state) => state.adjustments);
  const { setAdjustments } = useEditorActions();

  const onDragStateChange = useCallback(
    (isDragging: boolean) => useEditorStore.getState().setEditor({ isSliderDragging: isDragging }),
    [],
  );

  const handleChange = useCallback(
    (event: { target: { value: number | string } }) => {
      const numericValue = parseFloat(String(event.target.value));
      if (Number.isNaN(numericValue)) return;
      setAdjustments((prev: Partial<Adjustments>) => ({ ...prev, [tool.key]: numericValue }));
    },
    [setAdjustments, tool.key],
  );

  const slider = (
    <Slider
      label={t(tool.labelKey)}
      max={tool.max}
      min={tool.min}
      onChange={handleChange}
      onDragStateChange={onDragStateChange}
      resetKey={String(tool.key)}
      step={tool.step}
      trackClassName={tool.track ? PHONE_SLIDER_TRACKS[tool.track] : undefined}
      value={Number(adjustments[tool.key] ?? 0)}
    />
  );

  // Center-marker tools (vignette) show the marker on the canvas while the
  // slider area is being touched — same affordance as the desktop panel.
  if (tool.centerMarker) {
    return (
      <div
        onPointerDown={() =>
          useEditorStore.getState().setEditor(canvasToolState({ activeCenterMarker: tool.centerMarker }))
        }
      >
        {slider}
      </div>
    );
  }
  return slider;
}

/** White balance tool: temperature/tint parameter chips above the big slider
 * (P2 §3.3). Reads the same shared white-balance model the desktop color
 * panel uses (relative offsets or absolute Kelvin against the as-shot value). */
function WbToolContent() {
  const { t } = useTranslation();
  const [param, setParam] = useState<keyof WhiteBalance>('temperature');
  const adjustments = useEditorStore((state) => state.adjustments);
  const selectedImage = useEditorStore((state) => state.selectedImage);
  const appSettings = useSettingsStore((state) => state.appSettings);
  const { setAdjustments } = useEditorActions();

  const onDragStateChange = useCallback(
    (isDragging: boolean) => useEditorStore.getState().setEditor({ isSliderDragging: isDragging }),
    [],
  );

  const asShotWhiteBalance = selectedImage?.asShotWhiteBalance;
  const kelvinAsShot = getWhiteBalanceMode(appSettings) === WhiteBalanceMode.Kelvin ? asShotWhiteBalance : undefined;
  const isKelvinMode = !!kelvinAsShot;
  const displayed = kelvinAsShot
    ? resolveWhiteBalance(kelvinAsShot, adjustments)
    : getRelativeWhiteBalance(asShotWhiteBalance, adjustments);

  const handleChange = useCallback(
    (key: keyof WhiteBalance, value: number | string) => {
      const numericValue = Number(value);
      setAdjustments((prev: Adjustments) => {
        if (kelvinAsShot) {
          return withKelvinWhiteBalance(prev, { ...resolveWhiteBalance(kelvinAsShot, prev), [key]: numericValue });
        }
        return prev.whiteBalance
          ? withRelativeWhiteBalance(prev, {
              ...getRelativeWhiteBalance(asShotWhiteBalance, prev),
              [key]: numericValue,
            })
          : { ...prev, [key]: numericValue };
      });
    },
    [asShotWhiteBalance, kelvinAsShot, setAdjustments],
  );

  const isTemperature = param === 'temperature';
  const track = isTemperature ? PHONE_SLIDER_TRACKS.temperature : PHONE_SLIDER_TRACKS.tint;

  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-center justify-center gap-2" role="tablist">
        {(['temperature', 'tint'] as const).map((key) => (
          <button
            key={key}
            role="tab"
            aria-selected={param === key}
            className={clsx(
              'h-8 rounded-full px-4 text-[13px] font-medium transition-colors select-none',
              param === key
                ? 'bg-text-primary text-bg-primary'
                : 'bg-surface text-text-secondary active:text-text-primary',
            )}
            onClick={() => setParam(key)}
          >
            {t(`adjustments.color.${key}`)}
          </button>
        ))}
      </div>
      <Slider
        key={param}
        label={t(`adjustments.color.${param}`)}
        max={
          param === 'temperature'
            ? isKelvinMode
              ? MAX_TEMPERATURE
              : RELATIVE_RANGE
            : isKelvinMode
              ? MAX_TINT
              : RELATIVE_RANGE
        }
        min={
          param === 'temperature'
            ? isKelvinMode
              ? MIN_TEMPERATURE
              : -RELATIVE_RANGE
            : isKelvinMode
              ? -MAX_TINT
              : -RELATIVE_RANGE
        }
        onChange={(event) => handleChange(param, event.target.value)}
        onDragStateChange={onDragStateChange}
        scale={param === 'temperature' && isKelvinMode ? kelvinSliderScale : undefined}
        step={1}
        trackClassName={track}
        value={Number(displayed?.[param] ?? 0)}
      />
    </div>
  );
}

/** Transitional inline rendering of a shared adjustment section (P2 §4/M2
 * replaces the color tools with dedicated sheets). Same wiring as the desktop
 * panel — read-only consumption of the shared section components. */
function SectionToolContent({ sectionName }: { sectionName: 'color' | 'details' | 'effects' | 'curves' }) {
  const adjustments = useEditorStore((state) => state.adjustments);
  const selectedImage = useEditorStore((state) => state.selectedImage);
  const isWbPickerActive = useEditorStore((state) => state.isWbPickerActive);
  const activeToolsState = useEditorStore((state) => state.adjustments.activeTools);
  const sectionVisibility = useEditorStore((state) => state.adjustments.sectionVisibility);
  const appSettings = useSettingsStore((state) => state.appSettings);
  const theme = useSettingsStore((state) => state.theme);
  const { setAdjustments } = useEditorActions();

  const activeTools = useMemo(
    () => getActiveTools({ activeTools: activeToolsState, sectionVisibility }),
    [activeToolsState, sectionVisibility],
  );

  const onToggleTool = useCallback(
    (id: string) => {
      setAdjustments((prev: Adjustments) => ({
        ...prev,
        activeTools: toggleToolActive(getActiveTools(prev), id),
      }));
    },
    [setAdjustments],
  );

  const toggleWbPicker = useCallback(() => {
    useEditorStore.getState().setEditor((state) => canvasToolState({ isWbPickerActive: !state.isWbPickerActive }));
  }, []);

  const onDragStateChange = useCallback(
    (isDragging: boolean) => useEditorStore.getState().setEditor({ isSliderDragging: isDragging }),
    [],
  );

  return (
    <AdjustmentSection
      sectionName={sectionName}
      activeTools={activeTools}
      onToggleTool={onToggleTool}
      adjustments={adjustments}
      setAdjustments={setAdjustments}
      theme={theme}
      appSettings={appSettings}
      asShotWhiteBalance={selectedImage?.asShotWhiteBalance}
      isWbPickerActive={isWbPickerActive}
      toggleWbPicker={toggleWbPicker}
      onDragStateChange={onDragStateChange}
    />
  );
}

/** Light group options row (P2 §3.1 band ③): tone mapper segment + auto
 * adjust action — the two light-group controls the desktop puts in the
 * tone-mapper switch header. */
function LightOptionsRow() {
  const { t } = useTranslation();
  const adjustments = useEditorStore((state) => state.adjustments);
  const selectedImage = useEditorStore((state) => state.selectedImage);
  const appSettings = useSettingsStore((state) => state.appSettings);
  const { setAdjustments, handleAutoAdjustments } = useEditorActions();

  const selectedMapper = adjustments.toneMapper || 'agx';

  const handleMapperChange = useCallback(
    (mapper: string) => {
      setAdjustments((prev: Partial<Adjustments>) => ({ ...prev, toneMapper: mapper as 'basic' | 'agx' }));
      triggerDiscreteRender(600);
    },
    [setAdjustments],
  );

  if (appSettings?.tonemapperOverrideEnabled) {
    return null;
  }

  return (
    <div className="flex items-center justify-center gap-2 pt-1">
      <div className="flex h-8 items-center gap-0.5 rounded-full bg-surface p-0.5" role="tablist">
        {(
          [
            { id: 'basic', labelKey: 'adjustments.basic.mappers.basic' },
            { id: 'agx', labelKey: 'adjustments.basic.mappers.agx' },
          ] as const
        ).map((option) => (
          <button
            key={option.id}
            role="tab"
            aria-selected={selectedMapper === option.id}
            className={clsx(
              'h-7 rounded-full px-3 text-[13px] font-medium transition-colors select-none',
              selectedMapper === option.id ? 'bg-text-primary text-bg-primary' : 'text-text-secondary',
            )}
            onClick={() => handleMapperChange(option.id)}
          >
            {t(option.labelKey)}
          </button>
        ))}
      </div>
      <button
        className="h-8 rounded-full bg-surface px-4 text-[13px] font-medium text-text-primary transition-colors active:bg-card-active select-none disabled:opacity-50"
        disabled={!selectedImage}
        onClick={() => handleAutoAdjustments()}
      >
        {t('editor.adjustments.tooltips.autoAdjust')}
      </button>
    </div>
  );
}

/** Secondary tool rail (P2 §3.1 band ④): horizontally scrollable pills, one
 * active tool rendered inverted (P2 §2.4.2). Slider tools carry an accent dot
 * when their value differs from the default, giving a "what was touched"
 * cue (P2 §2.4.7). */
function ToolRail({
  group,
  activeToolId,
  onSelect,
}: {
  group: PhoneToolGroupDef;
  activeToolId: string;
  onSelect(id: string): void;
}) {
  const { t } = useTranslation();
  const adjustments = useEditorStore((state) => state.adjustments);

  return (
    <div className="phone-inspector-rail flex items-center gap-1.5 overflow-x-auto custom-scrollbar pb-0.5" role="tablist">
      {group.tools.map((tool) => {
        const isActive = tool.id === activeToolId;
        const isModified = tool.kind === 'slider' && Math.abs(Number(adjustments[tool.key] ?? 0)) > 1e-9;

        return (
          <button
            key={tool.id}
            role="tab"
            aria-selected={isActive}
            className={clsx(
              'relative h-8 min-w-14 shrink-0 rounded-full px-3 text-[13px] font-medium transition-colors select-none',
              isActive ? 'bg-text-primary text-bg-primary' : 'bg-surface text-text-secondary active:text-text-primary',
            )}
            onClick={() => onSelect(tool.id)}
          >
            {t(tool.labelKey)}
            {isModified && <span aria-hidden className="absolute top-1 right-1.5 h-1.5 w-1.5 rounded-full bg-accent" />}
          </button>
        );
      })}
    </div>
  );
}

function ToolContent({
  group,
  tool,
  renderPanel,
}: {
  group: PhoneToolGroupDef;
  tool: PhoneTool;
  renderPanel(panelId: Panel): React.ReactNode;
}) {
  const { t } = useTranslation();
  const selectedImage = useEditorStore((state) => state.selectedImage);
  const setUI = useUIStore((state) => state.setUI);

  if (!selectedImage) {
    return (
      <div className="flex h-full min-h-20 items-center justify-center">
        <span className="text-center text-text-secondary">{t('editor.ai.noImageSelected')}</span>
      </div>
    );
  }

  if (tool.kind === 'panel') {
    // pb-21 clears the last content row past the floating group bar (same
    // pattern as the phone tab shell's tab pages).
    return <div className="min-h-40 pb-21">{renderPanel(tool.panel)}</div>;
  }
  if (tool.kind === 'sheet') {
    // The sheet opens automatically on tool selection; this card is the
    // re-open affordance after the sheet was dismissed.
    return (
      <div className="flex min-h-24 items-center justify-center py-2">
        <button
          type="button"
          className="h-11 rounded-full bg-surface px-6 text-sm font-medium text-text-primary transition-colors active:bg-card-active select-none"
          onClick={() => setUI({ phoneSheet: tool.sheet })}
        >
          {t(tool.labelKey)}
        </button>
      </div>
    );
  }
  if (tool.kind === 'masks') {
    // Phone-owned mask surface (P2 §5): cards, ops chips and the creation
    // rails; same stores as the desktop panel, no shared-component edits.
    return <PhoneMasks />;
  }
  if (tool.kind === 'section') {
    return (
      <div className="pb-2">
        <SectionToolContent sectionName={tool.section} />
      </div>
    );
  }
  if (tool.kind === 'wb') {
    return <WbToolContent />;
  }
  return (
    <div className="flex flex-col gap-2">
      <ParamSlider tool={tool} />
      {group.id === 'light' && <LightOptionsRow />}
    </div>
  );
}

/**
 * Phone editor inspector (docs/HARMONYOS_PHONE_UI_P2.md §3): the compact
 * bottom sheet's five-band skeleton — parameter row + big slider (①②),
 * options row (③, group-specific), secondary tool rail (④) and the group bar
 * (⑤, always visible, also the collapsed-state strip). Fully self-contained:
 * consumes the global stores/hooks directly, no props from the desktop panels.
 */
export default function PhoneInspector({ isCollapsed, bottomBar, renderPanel, onTapGroup }: PhoneInspectorProps) {
  const phoneInspector = useUIStore((state) => state.phoneInspector);
  const phoneSheet = useUIStore((state) => state.phoneSheet);
  const setUI = useUIStore((state) => state.setUI);

  const group = getPhoneToolGroup(phoneInspector.group);
  const tool = group.tools.find((candidate) => candidate.id === phoneInspector.tool) ?? group.tools[0];

  // Selecting a sheet tool opens its sheet (rail tap or group default). The
  // effect only reacts to tool changes, so closing the sheet leaves the tool
  // parked on its re-open card until the user switches tools.
  useEffect(() => {
    if (tool.kind === 'sheet') {
      setUI({ phoneSheet: tool.sheet });
    }
  }, [tool, setUI]);

  const selectTool = useCallback(
    (id: string) => {
      setUI((state) => ({ phoneInspector: { group: state.phoneInspector.group, tool: id } }));
    },
    [setUI],
  );

  const closeSheet = useCallback(() => setUI({ phoneSheet: null }), [setUI]);

  return (
    <div className="flex min-h-0 w-full flex-1 flex-col overflow-hidden">
      {!isCollapsed && (
        <AdjustmentSliderResetProvider>
          <div className="min-h-0 flex-1 overflow-y-auto custom-scrollbar px-[15px] pt-2 pb-1">
            <ToolContent group={group} tool={tool} renderPanel={renderPanel} />
          </div>
          {group.tools.length > 1 && (
            <div className="shrink-0 px-[15px] pb-1.5">
              <ToolRail group={group} activeToolId={tool.id} onSelect={selectTool} />
            </div>
          )}
        </AdjustmentSliderResetProvider>
      )}
      {isCollapsed && <div className="shrink-0 border-t border-surface">{bottomBar}</div>}
      <div className="shrink-0 px-1 pt-1 pb-1.5">
        <PhoneInspectorGroupBar activeGroup={group.id} onTapGroup={onTapGroup} />
      </div>
      <AnimatePresence>
        {phoneSheet === 'hsl' && <PhoneHslSheet key="hsl" onClose={closeSheet} />}
        {phoneSheet === 'grading' && <PhoneGradingSheet key="grading" onClose={closeSheet} />}
        {phoneSheet === 'photoInfo' && <PhoneInfoSheet key="photoInfo" onClose={closeSheet} />}
        {phoneSheet === 'export' && <PhoneExportSheet key="export" onClose={closeSheet} />}
      </AnimatePresence>
    </div>
  );
}
