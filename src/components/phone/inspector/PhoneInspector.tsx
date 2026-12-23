import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';
import { Focus, Sparkles } from 'lucide-react';
import { AnimatePresence } from 'framer-motion';

import Slider from '../../ui/Slider';
import AdjustmentSection from '../../adjustments/AdjustmentSection';
import AdjustmentSliderResetProvider from '../../adjustments/AdjustmentSliderResetProvider';
import { PhoneInspectorGroupBar } from './PhoneInspectorGroupBar';
import { PHONE_SLIDER_TRACKS } from './adjustments/tracks';
import { getPhoneToolGroup, PhoneSliderTool, PhoneTool, PhoneToolGroupDef, sheetForTool } from './groups';
import PhoneHslSheet from '../panels/PhoneHslSheet';
import PhoneGradingSheet from '../panels/PhoneGradingSheet';
import PhoneInfoSheet from '../panels/PhoneInfoSheet';
import PhoneMasks from '../panels/PhoneMasks';
import PhoneRepair from '../panels/PhoneRepair';
import PhoneExportSheet from '../panels/PhoneExportSheet';
import { Panel, PhoneToolGroup } from '../../../types/ui';
import { useUIStore } from '../../../store/useUIStore';
import { canvasToolState, useEditorStore } from '../../../store/useEditorStore';
import { useSettingsStore } from '../../../store/useSettingsStore';
import { useEditorActions } from '../../../hooks/useEditorActions';
import { triggerDiscreteRender } from '../../../hooks/useImageProcessing';
import {
  Adjustments,
  getActiveTools,
  getAiDenoiseEnablePatch,
  INITIAL_ADJUSTMENTS,
  toggleToolActive,
} from '../../../utils/adjustments';
import Switch from '../../ui/Switch';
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

/** Format a parameter value for the tool chip (PetalClip benchmark §7 A1). */
function formatToolValue(value: number, step: number): string {
  if (Math.abs(value) < 1e-9) return '';
  if (step < 1) return value.toFixed(2);
  return String(Math.round(value));
}

/** Single-parameter big slider (P2 §3.1 band ①②). The shared Slider already
 * carries the whole label/reset/value/touch-drag affordance, so the band is
 * one instance with a semantic gradient track where the axis is bidirectional. */
/** AI denoise as a first-class phone tool (BUG-2026-12-01-10): toggle + live
 * progress + amount/detail sliders straight in the rail content, instead of
 * four taps + a scroll dive into the shared Details section. */
const DENOISE_SLIDERS: PhoneSliderTool[] = [
  {
    kind: 'slider',
    id: 'aiDenoiseAmount',
    labelKey: 'adjustments.effects.amount',
    key: 'aiDenoiseAmount',
    min: 0,
    max: 100,
    step: 1,
    icon: Sparkles,
  },
  {
    kind: 'slider',
    id: 'aiDenoiseDetail',
    labelKey: 'adjustments.details.aiDenoiseDetail',
    key: 'aiDenoiseDetail',
    min: 0,
    max: 100,
    step: 1,
    icon: Focus,
  },
];

function DenoiseToolContent() {
  const { t } = useTranslation();
  const adjustments = useEditorStore((state) => state.adjustments);
  const aiDenoiseProgress = useEditorStore((state) =>
    state.selectedImage ? state.aiDenoiseProgress[state.selectedImage.path] : undefined,
  );
  const appSettings = useSettingsStore((state) => state.appSettings);
  const { setAdjustments } = useEditorActions();

  const enabled = !!adjustments.aiDenoiseEnabled;

  const handleToggle = (next: boolean) => {
    setAdjustments((prev: Partial<Adjustments>) => ({
      ...prev,
      ...(next ? getAiDenoiseEnablePatch(appSettings?.aiProvider) : { aiDenoiseEnabled: false }),
    }));
    triggerDiscreteRender(600);
  };

  return (
    <div className="flex flex-col gap-2 pb-1">
      <div className="flex items-center justify-between gap-3">
        <Switch label={t('adjustments.details.aiDenoise')} checked={enabled} onChange={handleToggle} />
        {aiDenoiseProgress !== undefined && (
          <span className="shrink-0 text-[11px] tabular-nums text-text-secondary">
            {Math.round(aiDenoiseProgress * 100)}%
          </span>
        )}
      </div>
      {enabled && DENOISE_SLIDERS.map((sliderTool) => <ParamSlider key={sliderTool.id} tool={sliderTool} />)}
    </div>
  );
}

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
      trackClassName={tool.track ? PHONE_SLIDER_TRACKS[tool.track] : 'bg-border-color'}
      value={Number(adjustments[tool.key] ?? 0)}
    />
  );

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
        // Reset semantics must mirror the desktop color panel (Color.tsx):
        // Kelvin mode restores the AS-SHOT value, relative mode the 0 offset.
        // Without defaultValue the shared Slider resets to undefined, which
        // handleChange turns into NaN - the Kelvin readout then fell back to
        // 0 instead of the as-shot temperature (BUG report 2026-12-02).
        defaultValue={param === 'temperature' ? (kelvinAsShot?.temperature ?? 0) : (kelvinAsShot?.tint ?? 0)}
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
function SectionToolContent({
  sectionName,
  onlyTool,
  onlySubTool,
}: {
  sectionName: 'color' | 'details' | 'effects' | 'curves';
  onlyTool?: string;
  onlySubTool?: 'lensBlur' | 'relight' | 'fog';
}) {
  const adjustments = useEditorStore((state) => state.adjustments);
  const selectedImage = useEditorStore((state) => state.selectedImage);
  const isWbPickerActive = useEditorStore((state) => state.isWbPickerActive);
  const activeToolsState = useEditorStore((state) => state.adjustments.activeTools);
  const sectionVisibility = useEditorStore((state) => state.adjustments.sectionVisibility);
  const appSettings = useSettingsStore((state) => state.appSettings);
  const theme = useSettingsStore((state) => state.theme);
  const { setAdjustments, handleLutSelect } = useEditorActions();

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
      onlyTool={onlyTool}
      onlySubTool={onlySubTool}
      activeTools={activeTools}
      onToggleTool={onToggleTool}
      adjustments={adjustments}
      setAdjustments={setAdjustments}
      // Effects.tsx declares handleLutSelect as a REQUIRED prop and wires it
      // straight into LUTControl's onLutSelect. AdjustmentSection forwards
      // props through a Record<string, any>, so omitting it type-checks and
      // then throws a TypeError the first time a LUT is tapped on the phone.
      handleLutSelect={handleLutSelect}
      theme={theme}
      appSettings={appSettings}
      asShotWhiteBalance={selectedImage?.asShotWhiteBalance}
      isWbPickerActive={isWbPickerActive}
      toggleWbPicker={toggleWbPicker}
      onDragStateChange={onDragStateChange}
    />
  );
}

/** Light group options row (P2 §3.1 band ③): tone mapper segment. */
function LightOptionsRow() {
  const { t } = useTranslation();
  const adjustments = useEditorStore((state) => state.adjustments);
  const appSettings = useSettingsStore((state) => state.appSettings);
  const { setAdjustments } = useEditorActions();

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
    </div>
  );
}

/** Secondary tool rail (P2 §3.1 band ④): horizontally scrollable pills.
 * PetalClip benchmark enhancements:
 * - A1: selected chip shows the current parameter value
 * - A2: each chip has a semantic icon (lucide, strokeWidth 1.5) */
/** Single rail chip with its OWN primitive store subscription (2026-12-03
 * perf): a slider drag commits adjustments at pointer rate; with the rail
 * subscribed to the whole object every chip re-rendered per commit. Now only
 * the chip whose own scalar value changed re-renders. */
function RailChip({
  tool,
  isActive,
  onSelect,
}: {
  tool: PhoneTool;
  isActive: boolean;
  onSelect(id: string): void;
}) {
  const { t } = useTranslation();
  const sliderKey = tool.kind === 'slider' ? tool.key : null;
  const rawValue = useEditorStore((state) => (sliderKey ? Number(state.adjustments[sliderKey] ?? 0) : 0));
  const ToolIcon = 'icon' in tool ? tool.icon : undefined;
  const value = tool.kind === 'slider' ? formatToolValue(rawValue, tool.step) : '';
  const isAuto = tool.kind === 'auto';
  // BUG-2026-12-01-08: non-selected chips need a "touched" marker or a
  // bulk change (auto-adjust) leaves the rail looking untouched.
  const isTouched = tool.kind === 'slider' && rawValue !== Number(INITIAL_ADJUSTMENTS[tool.key] ?? 0);

  return (
    <button
      type="button"
      role="tab"
      aria-selected={isActive}
      className={clsx(
        'relative flex h-9 shrink-0 items-center gap-1 rounded-full px-3 text-[12px] font-medium transition-colors select-none',
        isActive ? 'bg-text-primary text-bg-primary' : 'bg-surface text-text-secondary active:text-text-primary',
        // Auto chip gets an accent-tinted icon + trailing divider so it
        // reads as a one-tap action, not another slider param
        // (PetalClip benchmark §7 A3 review).
        isAuto && !isActive && 'text-accent after:absolute after:-right-1.5 after:h-4 after:w-px after:bg-border-color',
      )}
      onClick={() => onSelect(tool.id)}
    >
      {ToolIcon && (
        <ToolIcon size={14} strokeWidth={1.5} className={clsx('shrink-0', isAuto && !isActive && 'text-accent')} />
      )}
      <span className="whitespace-nowrap">{t(tool.labelKey)}</span>
      {/* A1: current value on the selected chip (PetalClip benchmark §7) */}
      {isActive && value && <span className="ml-0.5 text-[10px] tabular-nums opacity-70">{value}</span>}
      {/* Touched dot on non-selected chips (BUG-2026-12-01-08) */}
      {isTouched && !isActive && <span className="ml-0.5 h-1.5 w-1.5 shrink-0 rounded-full bg-accent" aria-hidden />}
    </button>
  );
}

function ToolRail({
  group,
  activeToolId,
  onSelect,
}: {
  group: PhoneToolGroupDef;
  activeToolId: string;
  onSelect(id: string): void;
}) {
  return (
    <div className="phone-inspector-rail flex items-center gap-1.5 overflow-x-auto" role="tablist">
      {group.tools.map((tool) => (
        <RailChip key={tool.id} tool={tool} isActive={tool.id === activeToolId} onSelect={onSelect} />
      ))}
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
  const { handleAutoAdjustments } = useEditorActions();

  if (!selectedImage) {
    return (
      <div className="flex h-full min-h-20 items-center justify-center">
        <span className="text-center text-text-secondary">{t('editor.ai.noImageSelected')}</span>
      </div>
    );
  }

  // A3: auto-adjust tool (PetalClip benchmark §7) — one tap triggers AI auto.
  if (tool.kind === 'auto') {
    return (
      <div className="flex min-h-24 flex-col items-center justify-center gap-2 py-2">
        <button
          type="button"
          className="h-11 rounded-full bg-surface px-6 text-sm font-medium text-text-primary transition-colors active:bg-card-active select-none"
          onClick={() => handleAutoAdjustments()}
        >
          {t(tool.labelKey)}
        </button>
      </div>
    );
  }

  if (tool.kind === 'panel') {
    return <div className="min-h-40 pb-21">{renderPanel(tool.panel)}</div>;
  }
  if (tool.kind === 'sheet') {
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
    return <PhoneMasks />;
  }
  if (tool.kind === 'repair') {
    return <PhoneRepair />;
  }
  if (tool.kind === 'section') {
    return (
      <div className="pb-2">
        <SectionToolContent sectionName={tool.section} onlyTool={tool.onlyTool} onlySubTool={tool.onlySubTool} />
      </div>
    );
  }
  if (tool.kind === 'denoise') {
    return <DenoiseToolContent />;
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
 * Phone editor inspector (docs/porting/HARMONYOS_PHONE_UI_P2.md §3): the compact
 * bottom sheet's five-band skeleton — parameter row + big slider (①②),
 * options row (③, group-specific), secondary tool rail (④) and the group bar
 * (⑤, always visible, also the collapsed-state strip). Fully self-contained:
 * consumes the global stores/hooks directly, no props from the desktop panels.
 *
 * Layout fix (PetalClip benchmark): the tool rail + group bar are in a
 * FIXED bottom zone (shrink-0, never scrolling), separated from the
 * scrollable content area by a border — they stay anchored regardless of
 * content scroll or canvas interaction.
 */
export default function PhoneInspector({ isCollapsed, bottomBar, renderPanel, onTapGroup }: PhoneInspectorProps) {
  const phoneInspector = useUIStore((state) => state.phoneInspector);
  const phoneSheet = useUIStore((state) => state.phoneSheet);
  const setUI = useUIStore((state) => state.setUI);

  // The shared spatial sub-section is AI-gated (!isAiFree in Effects.tsx) — hide
  // the first-class chip when the ai-free provider is selected so it never
  // opens an empty panel. Filtering the group here covers both the rail chips
  // and the content resolution below.
  const isAiFree = useSettingsStore((state) => state.appSettings?.aiProvider === 'ai-free');
  const groupDef = getPhoneToolGroup(phoneInspector.group);
  const group = useMemo(
    () =>
      isAiFree
        ? { ...groupDef, tools: groupDef.tools.filter((t) => !(t.kind === 'section' && t.onlyTool === 'spatial')) }
        : groupDef,
    [groupDef, isAiFree],
  );
  const tool = group.tools.find((candidate) => candidate.id === phoneInspector.tool) ?? group.tools[0];

  // The shared canvas gates its per-panel interaction layers on `activePanel`:
  // `isMasking` (brush strokes, gradient drag-to-draw, color/luminance sampling,
  // AI subject box, red overlay), `isCropping` (crop preview, guides, straighten
  // overlay) and `isAiEditing` (AI region selection) — see Editor.tsx:463-465.
  // The phone inspector replaces the desktop panel switcher and the only other
  // setter is a physical-keyboard shortcut, so the inspector must drive the flag
  // itself; without it those canvas layers never activate on touch (verified on
  // device: masks painted nothing, and the crop preview stayed invisible).
  const canvasPanelForTool: Panel | null =
    tool.kind === 'masks'
      ? Panel.Masks
      : tool.kind === 'repair'
        ? Panel.Ai
        : tool.kind === 'panel'
          ? tool.panel
          : null;
  const setPanel = useUIStore((state) => state.setPanel);
  useEffect(() => {
    if (!canvasPanelForTool) return;
    const previous = useUIStore.getState().activePanel;
    setPanel(canvasPanelForTool);
    return () => {
      // Restore whatever the desktop layout had selected so rotating/resizing
      // into a wide layout does not strand the user in that panel.
      if (previous) setPanel(previous);
    };
  }, [canvasPanelForTool, setPanel]);

  const { handleAutoAdjustments } = useEditorActions();

  const selectTool = useCallback(
    (id: string) => {
      // One-tap action chip (BUG-2026-12-01-09): auto-adjust fires on the tap
      // itself and the rail parks on the first slider, so the chip never
      // strands on an empty action slot; touched-dots + values give feedback.
      const target = group.tools.find((candidate) => candidate.id === id);
      if (target?.kind === 'auto') {
        void handleAutoAdjustments();
        const fallback = group.tools.find((candidate) => candidate.kind === 'slider');
        setUI((state) => ({
          phoneInspector: { ...state.phoneInspector, tool: fallback?.id ?? id },
        }));
        return;
      }
      // Opening a sheet belongs to the tap, not to an effect on `tool`: the
      // defs are module constants, so an effect keyed on the tool object never
      // re-fires for a repeated tap on the same chip (see groups.sheetForTool).
      const sheet = sheetForTool(phoneInspector.group, id);
      setUI((state) => ({
        phoneInspector: { ...state.phoneInspector, tool: id },
        ...(sheet ? { phoneSheet: sheet } : null),
      }));
    },
    [phoneInspector.group, setUI, group, handleAutoAdjustments],
  );

  const closeSheet = useCallback(() => setUI({ phoneSheet: null }), [setUI]);

  const scrollerRef = useRef<HTMLDivElement>(null);
  const contentRef = useRef<HTMLDivElement>(null);
  const chromeRef = useRef<HTMLDivElement>(null);

  // Publish the height the inspector actually needs (natural content +
  // padding + fixed bottom zone). The mount host sizes the floating panel from
  // it, so the panel fits its content on ANY device instead of relying on the
  // hand-tuned per-group viewport ratio (which cannot track content that scales
  // with viewport width — the curve canvas is aspect-square — while the panel
  // scales with viewport height). ResizeObserver covers group/tool switches,
  // locale changes and rotation.
  useEffect(() => {
    // Collapsed uses a constant strip height; publishing here would make the
    // expand transition start from the wrong value.
    if (isCollapsed) return;
    // Desktop panels rendered inline (crop / AI / presets / export / LUT) are
    // `h-full`: they fill whatever height the panel gives them and scroll
    // internally, so they have NO intrinsic height to measure. Feeding their
    // measured height back into the panel height would ratchet it to the
    // maximum (taller panel -> taller h-full content -> taller measurement).
    // Those tools keep the group's ratio; publishing null makes the mount host
    // fall back to it.
    if (tool.kind === 'panel') {
      if (useUIStore.getState().phonePanelContentHeight !== null) {
        setUI({ phonePanelContentHeight: null });
      }
      return;
    }
    const measure = () => {
      const content = contentRef.current?.offsetHeight ?? 0;
      const scrollerStyle = scrollerRef.current ? getComputedStyle(scrollerRef.current) : null;
      const paddingY = scrollerStyle
        ? (parseFloat(scrollerStyle.paddingTop) || 0) + (parseFloat(scrollerStyle.paddingBottom) || 0)
        : 0;
      const chrome = chromeRef.current?.offsetHeight ?? 0;
      const next = Math.ceil(content + paddingY + chrome);
      if (next > 0 && next !== useUIStore.getState().phonePanelContentHeight) {
        setUI({ phonePanelContentHeight: next });
      }
    };
    const observer = new ResizeObserver(measure);
    if (contentRef.current) observer.observe(contentRef.current);
    if (chromeRef.current) observer.observe(chromeRef.current);
    measure();
    return () => observer.disconnect();
  }, [isCollapsed, setUI, tool.kind]);

  return (
    <div className="flex min-h-0 w-full flex-1 flex-col overflow-hidden bg-bg-primary/45">
      {/* ── Scrollable content zone (content anchored to BOTTOM so the
           parameter row + slider sit directly above the tool rail;
           semi-transparent — the preview image shows through). The inner
           wrapper is what gets measured: min-h-full stretches it to the
           scroller, so only its child reports the natural content height. ── */}
      {!isCollapsed && (
        <AdjustmentSliderResetProvider>
          <div
            ref={scrollerRef}
            className="phone-inspector-scroll min-h-0 flex-1 overflow-y-auto pl-[15px] pr-[11px] pt-2 pb-1"
          >
            <div className="flex min-h-full flex-col justify-end">
              <div ref={contentRef}>
                <ToolContent group={group} tool={tool} renderPanel={renderPanel} />
              </div>
            </div>
          </div>
        </AdjustmentSliderResetProvider>
      )}
      {isCollapsed && <div className="shrink-0 border-t border-surface">{bottomBar}</div>}

      {/* ── FIXED bottom zone (shrink-0, never scrolls, never moves;
           semi-transparent so the image continues behind it). Measured as a
           unit so the panel height always includes it. The group bar clears
           the OHOS gesture indicator via the native avoid-area bridge —
           env(safe-area-inset-*) is unreliable in ArkWeb. ── */}
      <div ref={chromeRef} className="shrink-0">
        <div className="px-[15px] pt-1.5 pb-1">
          {!isCollapsed && group.tools.length > 1 && (
            <ToolRail group={group} activeToolId={tool.id} onSelect={selectTool} />
          )}
        </div>
        <div
          className="shrink-0 border-t border-border-color/30 px-1"
          style={{ paddingBottom: 'calc(6px + var(--safe-bottom, 0px))' }}
        >
          <PhoneInspectorGroupBar activeGroup={group.id} onTapGroup={onTapGroup} />
        </div>
      </div>

      {/* Bottom sheets (z-50 overlay, above the fixed zone) */}
      <AnimatePresence>
        {phoneSheet === 'hsl' && <PhoneHslSheet key="hsl" onClose={closeSheet} />}
        {phoneSheet === 'grading' && <PhoneGradingSheet key="grading" onClose={closeSheet} />}
        {phoneSheet === 'photoInfo' && <PhoneInfoSheet key="photoInfo" onClose={closeSheet} />}
        {phoneSheet === 'export' && <PhoneExportSheet key="export" onClose={closeSheet} />}
      </AnimatePresence>
    </div>
  );
}
