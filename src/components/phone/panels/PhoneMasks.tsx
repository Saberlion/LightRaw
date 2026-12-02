import { useCallback, useEffect, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';
import { v4 as uuidv4 } from 'uuid';
import { Plus, Trash2, Undo2, Eye, EyeOff, Layers, Loader2 } from 'lucide-react';

import Slider from '../../ui/Slider';
import AdjustmentSection from '../../adjustments/AdjustmentSection';
import { MASK_AI_TYPES, MASK_BASIC_TYPES, MASK_RANGE_TYPES, MASK_ICON_MAP } from '../../panel/right/Masks';
import { Mask, MaskType, SubMask, ToolType } from '../../../types/masks';
import { createSubMask } from '../../../utils/maskUtils';
import { ImageDimensions } from '../../../hooks/useImageRenderSize';
import { formatMaskTypeName, getSubMaskName } from '../../../utils/maskNames';
import {
  Adjustments,
  getActiveTools,
  INITIAL_MASK_CONTAINER,
  MaskAdjustments,
  MaskContainer,
  toggleToolActive,
} from '../../../utils/adjustments';
import { useEditorStore } from '../../../store/useEditorStore';
import type { BrushSettings } from '../../../types/editor';
import { useEditorActions } from '../../../hooks/useEditorActions';
import { useAiMasking } from '../../../hooks/useAiMasking';
import { selectAiModelDownloadStatus, useProcessStore } from '../../../store/useProcessStore';
import { useSettingsStore } from '../../../store/useSettingsStore';
import type { ParseKeys } from 'i18next';

/** Local-adjustment sections exposed on the phone. A mask's entire visual
 * effect comes from its container's own `adjustments` (read at
 * `render/uniforms.rs`), so basic + color are the two sections that actually
 * make a mask do something; the remaining desktop sections stay out of the
 * phone's scroll budget. */
const LOCAL_ADJUSTMENT_SECTIONS = ['basic', 'color'] as const;
type LocalAdjustmentSection = (typeof LOCAL_ADJUSTMENT_SECTIONS)[number];

/** Compact section heading. */
function SectionLabel({ children }: { children: React.ReactNode }) {
  return <div className="pt-2 pb-1 text-xs font-semibold text-text-secondary">{children}</div>;
}

/** Pill chip used for mask operations. h-11 keeps the 44px touch budget the
 * phone layout uses elsewhere (see PhoneTabShell's tab bar comment). */
function OpChip({
  label,
  icon,
  active,
  destructive,
  onClick,
}: {
  label: string;
  icon?: React.ReactNode;
  active?: boolean;
  destructive?: boolean;
  onClick(): void;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={clsx(
        'flex h-11 min-w-14 shrink-0 items-center justify-center gap-1 rounded-full px-3 text-[12px] font-medium transition-colors select-none',
        active
          ? 'bg-text-primary text-bg-primary'
          : destructive
            ? 'bg-surface text-red-400 active:bg-card-active'
            : 'bg-surface text-text-secondary active:text-text-primary',
      )}
    >
      {icon}
      {label}
    </button>
  );
}

/**
 * Phone masks (P2 §5): the mask group's inspector content. Three surfaces in
 * one scrollable body — container cards + new card, per-container operations,
 * and the creation tool rails. Data flows through the same stores as the
 * desktop panel (adjustments.masks / activeMaskContainerId / activeMaskId);
 * the creation logic mirrors MasksPanel's (phone-owned duplication, same
 * trade-off as the export sheet).
 */
export default function PhoneMasks() {
  const { t } = useTranslation();
  const [isCreating, setIsCreating] = useState(false);
  const [openSections, setOpenSections] = useState<Record<LocalAdjustmentSection, boolean>>({
    basic: true,
    color: false,
  });

  const { setAdjustments } = useEditorActions();
  const {
    handleGenerateAiForegroundMask,
    handleGenerateAiSkyMask,
    handleGenerateAiFaceMask,
    handleGenerateAiDepthMask,
    handleCancelAiTask,
  } = useAiMasking();

  // Slice subscriptions (2026-12-03 perf): the panel only reads the mask
  // containers plus the orientation fields MatchBrush sampling needs, so
  // unrelated adjustment commits (slider drags in other groups) no longer
  // re-render the whole mask panel.
  const masks = useEditorStore((state) => state.adjustments.masks);
  const orientationSteps = useEditorStore((state) => state.adjustments.orientationSteps);
  const rotation = useEditorStore((state) => state.adjustments.rotation);
  const flipHorizontal = useEditorStore((state) => state.adjustments.flipHorizontal);
  const flipVertical = useEditorStore((state) => state.adjustments.flipVertical);
  const selectedImage = useEditorStore((state) => state.selectedImage);
  const activeMaskContainerId = useEditorStore((state) => state.activeMaskContainerId);
  const activeMaskId = useEditorStore((state) => state.activeMaskId);
  const brushSettings = useEditorStore((state) => state.brushSettings);
  const setEditor = useEditorStore((state) => state.setEditor);
  const activeAiTasks = useProcessStore((state) => state.activeAiTasks);
  const aiModelDownloadStatus = useProcessStore(selectAiModelDownloadStatus);
  const appSettings = useSettingsStore((state) => state.appSettings);
  // The ai-free setting promises "no AI features at all" (and OHOS only ever
  // runs cpu / ai-free), so the AI rail disappears entirely in that mode.
  const isAiFree = appSettings?.aiProvider === 'ai-free';

  const containers: Array<MaskContainer> = masks ?? [];
  const container = containers.find((m) => m.id === activeMaskContainerId);
  const activeSubMask = container?.subMasks.find((sm) => sm.id === activeMaskId);
  const generatingSubMask = container?.subMasks.find((sm) => !!activeAiTasks[sm.id]);

  const onDragStateChange = useCallback(
    (isDragging: boolean) => useEditorStore.getState().setEditor({ isSliderDragging: isDragging }),
    [],
  );

  const updateContainer = (id: string, data: Partial<MaskContainer>) =>
    setAdjustments((prev: Adjustments) => ({
      ...prev,
      masks: (prev.masks ?? []).map((m) => (m.id === id ? { ...m, ...data } : m)),
    }));

  const updateSubMask = (id: string, data: Partial<SubMask>) =>
    setAdjustments((prev: Adjustments) => ({
      ...prev,
      masks: (prev.masks ?? []).map((m) =>
        m.subMasks.some((sm) => sm.id === id)
          ? { ...m, subMasks: m.subMasks.map((sm) => (sm.id === id ? { ...sm, ...data } : sm)) }
          : m,
      ),
    }));

  // Local adjustments target the container's own `adjustments`, not the global
  // ones (the renderer reads per-mask adjustments at uniforms.rs). Same shape
  // as MasksPanel's setMaskContainerAdjustments, and it goes through the shared
  // setAdjustments so every slider drag lands on the undo stack.
  const containerId: string | null = container?.id ?? null;
  const setContainerAdjustments = useCallback(
    (updater: MaskAdjustments | ((prev: MaskAdjustments) => MaskAdjustments)) => {
      if (!containerId) return;
      setAdjustments((prev: Adjustments) => ({
        ...prev,
        masks: (prev.masks ?? []).map((m) =>
          m.id === containerId
            ? { ...m, adjustments: typeof updater === 'function' ? updater(m.adjustments) : updater }
            : m,
        ),
      }));
    },
    [containerId, setAdjustments],
  );

  const containerAdjustments = container?.adjustments;
  const activeTools = useMemo(
    () =>
      getActiveTools({
        activeTools: containerAdjustments?.activeTools,
        sectionVisibility: containerAdjustments?.sectionVisibility,
      }),
    [containerAdjustments],
  );

  const onToggleContainerTool = useCallback(
    (id: string) => {
      setContainerAdjustments((prev) => ({ ...prev, activeTools: toggleToolActive(getActiveTools(prev), id) }));
    },
    [setContainerAdjustments],
  );

  // Fallback selection sweep (M2, mirrors MasksPanel): deleting, undoing or
  // bulk-reloading masks can strand the active ids. A stranded container id
  // leaves the cards unhighlighted and the canvas without a sub-mask, so the
  // dangling id is dropped here instead of lingering.
  useEffect(() => {
    if (!activeMaskContainerId) return;
    if (!containers.some((m) => m.id === activeMaskContainerId)) {
      setEditor({ activeMaskContainerId: null, activeMaskId: null });
    }
  }, [containers, activeMaskContainerId, setEditor]);

  // Mirrors MasksPanel.createMaskLogic: initial parameters per type so the
  // canvas layer starts in a sane state. Linear/Radial and Color/Luminance are
  // seeded separately — a radial mask's feather is a 0..1 fraction on the Rust
  // side (shapes.rs clamps it), so handing it the range-picker's 35 would flood
  // the whole mask and leave no solid core.
  const buildSubMask = (type: Mask) => {
    const subMask = selectedImage
      ? createSubMask(type, selectedImage)
      : createSubMask(type, { width: 1000, height: 1000 } as ImageDimensions);

    const steps = orientationSteps || 0;
    const isRotated = steps === 1 || steps === 3;
    const imgWidth = (isRotated ? selectedImage?.height : selectedImage?.width) || 1000;
    const imgHeight = (isRotated ? selectedImage?.width : selectedImage?.height) || 1000;

    if (type === Mask.Linear && subMask.parameters) {
      subMask.parameters.range = Math.min(imgWidth, imgHeight) * 0.1;
    }

    if (type === Mask.Linear || type === Mask.Radial || type === Mask.Color || type === Mask.Luminance) {
      if (!subMask.parameters) subMask.parameters = {};
      if (type === Mask.Linear || type === Mask.Radial) {
        // Phone (user feedback 2026-12-02): seed a visible default geometry
        // instead of the desktop draw-to-create sentinel (-10000 / radius 0 +
        // isInitialDraw). Touch has no crosshair cursor to advertise the
        // initial drag, so the sentinel left the mask invisible AND every
        // rotate/drag handle gated off (isSelected && !isToolActive) until
        // the user guessed the gesture. Center + fraction of the short side
        // mirrors the desktop min-draw fallback (ImageCanvas handleUp).
        const cx = imgWidth / 2;
        const cy = imgHeight / 2;
        const short = Math.min(imgWidth, imgHeight);
        if (type === Mask.Radial) {
          subMask.parameters = {
            ...subMask.parameters,
            centerX: cx,
            centerY: cy,
            radiusX: short * 0.3,
            radiusY: short * 0.3,
            rotation: 0,
          };
        } else {
          const d = short * 0.2;
          subMask.parameters = {
            ...subMask.parameters,
            startX: cx + d,
            startY: cy,
            endX: cx - d,
            endY: cy,
            range: subMask.parameters.range ?? short * 0.1,
          };
        }
      } else {
        // Colour / luminance range masks: no geometry, just the picker's
        // target sentinel and the default tolerance/feather (0..100 scale).
        subMask.parameters.isInitialDraw = true;
        subMask.parameters.targetX = -10000;
        subMask.parameters.targetY = -10000;
        subMask.parameters.tolerance = 20;
        subMask.parameters.feather = 35;
      }
    }

    if (type === Mask.MatchBrush && subMask.parameters) {
      // Sample points are mapped output -> source image in match_brush.rs, so
      // the orientation the mask was sampled in has to travel with it.
      subMask.parameters.rotation = rotation || 0;
      subMask.parameters.flipHorizontal = flipHorizontal || false;
      subMask.parameters.flipVertical = flipVertical || false;
      subMask.parameters.orientationSteps = steps;
    }

    if (type === Mask.AiDepth) {
      subMask.parameters = {
        ...subMask.parameters,
        minDepth: 20,
        maxDepth: 80,
        minFade: 15,
        maxFade: 15,
        feather: 10,
      };
    }
    return subMask;
  };

  const startAiGeneration = (type: Mask, subMaskId: string, parameters?: SubMask['parameters']) => {
    if (type === Mask.AiForeground) handleGenerateAiForegroundMask(subMaskId);
    else if (type === Mask.AiSky) handleGenerateAiSkyMask(subMaskId);
    else if (type === Mask.AiFace) handleGenerateAiFaceMask(subMaskId, parameters?.parts ?? []);
    else if (type === Mask.AiDepth) handleGenerateAiDepthMask(subMaskId, parameters);
    // AiText is not offered here: it needs a prompt up front, and the phone has
    // no prompt surface, so the rail filters it out instead of creating a mask
    // that could never generate anything.
  };

  const handleCreate = (type: Mask) => {
    const subMask = buildSubMask(type);
    const newContainer = {
      ...INITIAL_MASK_CONTAINER,
      id: uuidv4(),
      name: t('editor.masks.patches.maskName', { count: containers.length + 1 }),
      subMasks: [subMask],
    };
    setAdjustments((prev: Adjustments) => ({ ...prev, masks: [...(prev.masks ?? []), newContainer] }));
    setEditor({ activeMaskContainerId: newContainer.id, activeMaskId: subMask.id });
    if (type === Mask.Brush || type === Mask.Flow || type === Mask.MatchBrush) {
      setEditor((state) => ({
        brushSettings: {
          ...(state.brushSettings ?? { size: 100, feather: 50, tool: ToolType.Brush }),
          tool: ToolType.Brush,
        },
      }));
    }
    startAiGeneration(type, subMask.id, subMask.parameters);
    setIsCreating(false);
  };

  const handleDeleteContainer = (id: string) => {
    const target = containers.find((m) => m.id === id);
    target?.subMasks.forEach((sm) => {
      if (activeAiTasks[sm.id]) handleCancelAiTask(sm.id);
    });
    if (activeMaskContainerId === id) setEditor({ activeMaskContainerId: null, activeMaskId: null });
    setAdjustments((prev: Adjustments) => ({ ...prev, masks: (prev.masks ?? []).filter((m) => m.id !== id) }));
  };

  const handleDeleteSubMask = (subMaskId: string) => {
    if (activeAiTasks[subMaskId]) handleCancelAiTask(subMaskId);
    if (activeMaskId === subMaskId) setEditor({ activeMaskId: null });
    setAdjustments((prev: Adjustments) => ({
      ...prev,
      masks: (prev.masks ?? []).map((m) => ({
        ...m,
        subMasks: m.subMasks.filter((sm) => sm.id !== subMaskId),
      })),
    }));
  };

  const setBrushSettings = (updater: (settings: BrushSettings | null) => BrushSettings | null) =>
    setEditor((state) => ({ brushSettings: updater(state.brushSettings) }));

  const withBrushDefaults = (settings: BrushSettings | null): BrushSettings =>
    settings ?? { size: 100, feather: 50, tool: ToolType.Brush };

  const renderTypeRail = (titleKey: ParseKeys, types: Array<MaskType>) => {
    // `disabled` is the coming-soon flag from Masks.tsx; the desktop greys
    // those tiles out and refuses the click, so the phone doesn't offer them —
    // and a rail with nothing left renders no heading either.
    const available = types.filter((maskType) => !maskType.disabled);
    if (available.length === 0) return null;
    return (
      <>
        <SectionLabel>{t(titleKey)}</SectionLabel>
        <div className="phone-inspector-rail flex items-center gap-1.5 overflow-x-auto custom-scrollbar pb-1">
          {available.map((maskType) => {
            const Icon = MASK_ICON_MAP[maskType.type];
            return (
              <button
                key={maskType.type}
                type="button"
                className={clsx(
                  'flex h-16 min-w-16 shrink-0 flex-col items-center justify-center gap-1 rounded-xl bg-surface px-2 transition-colors active:bg-card-active select-none',
                )}
                onClick={() => handleCreate(maskType.type)}
              >
                <Icon size={18} className="text-text-primary" />
                <span className="max-w-full truncate text-[11px] leading-none text-text-secondary">
                  {formatMaskTypeName(maskType.type)}
                </span>
              </button>
            );
          })}
        </div>
      </>
    );
  };

  // AI rail contents: nothing under ai-free, and no AiText (see startAiGeneration).
  const aiTypes = isAiFree ? [] : MASK_AI_TYPES.filter((maskType) => maskType.type !== Mask.AiText);

  if (isCreating) {
    return (
      <div>
        {renderTypeRail('editor.masks.aiTitle', aiTypes)}
        {renderTypeRail('editor.masks.basicTitle', MASK_BASIC_TYPES)}
        {renderTypeRail('editor.masks.rangeTitle', MASK_RANGE_TYPES)}
        <button
          type="button"
          className="mt-3 h-11 w-full rounded-full bg-surface text-sm font-medium text-text-secondary active:bg-card-active select-none"
          onClick={() => setIsCreating(false)}
        >
          {t('library.header.cancel')}
        </button>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-2 pb-2">
      {containers.length === 0 ? (
        /* Empty state (12-shot audit: the lone + button floated in ~200dp of
           dead frosted space). Same CTA action, but with a title, hint and a
           primary button so the panel reads as an intentional screen. */
        <div className="flex flex-col items-center gap-2 pb-3 pt-6 text-center">
          <div className="flex h-14 w-14 items-center justify-center rounded-full bg-surface">
            <Layers size={24} className="text-text-secondary" />
          </div>
          <div className="text-sm font-semibold text-text-primary">{t('editor.masks.masksTitle')}</div>
          <div className="max-w-64 text-xs leading-relaxed text-text-secondary">{t('phone.masks.emptyHint')}</div>
          <button
            type="button"
            className="mt-2 flex h-11 items-center gap-2 rounded-full bg-text-primary px-6 text-sm font-medium text-bg-primary transition-colors active:opacity-80 select-none"
            onClick={() => setIsCreating(true)}
          >
            <Plus size={16} />
            {t('editor.masks.addNewMask')}
          </button>
        </div>
      ) : (
        /* Container cards (P2 §5.1): horizontal rail, active = accent border + check.
           The rail is a horizontal scroll container, and overflow-x:auto computes
           overflow-y to auto as well, so it clips at its own padding box — the
           active card's ring-2 paints 2px OUTSIDE its border box and used to lose
           its top edge (and slivers of the sides) to that clip, because the rail
           only reserved pb-1. -m-1 p-1 reserves 4px for the ring on every side
           inside the clip box while the negative margin keeps the rail's outer
           box — and therefore every row below it — exactly where it was. */
        <div className="phone-inspector-rail flex items-center gap-2 overflow-x-auto custom-scrollbar -m-1 p-1">
          {containers.map((m) => {
            const Icon = MASK_ICON_MAP[m.subMasks[0]?.type ?? Mask.All];
            const isActive = m.id === activeMaskContainerId;
            return (
              <button
                key={m.id}
                type="button"
                aria-current={isActive ? 'true' : undefined}
                className={clsx(
                  'relative flex h-16 min-w-16 shrink-0 flex-col items-center justify-center gap-1 rounded-xl px-2 transition-colors select-none',
                  isActive ? 'bg-surface ring-2 ring-accent' : 'bg-surface/60 active:bg-surface',
                )}
                onClick={() =>
                  setEditor({
                    activeMaskContainerId: m.id,
                    activeMaskId: m.subMasks[0]?.id ?? null,
                  })
                }
              >
                <Icon size={18} className={isActive ? 'text-accent' : 'text-text-secondary'} />
                <span className="max-w-full truncate text-[11px] leading-none text-text-secondary">{m.name}</span>
                {isActive && <span aria-hidden className="absolute top-1 right-1 h-2 w-2 rounded-full bg-accent" />}
              </button>
            );
          })}
          <button
            type="button"
            className="flex h-16 min-w-16 shrink-0 flex-col items-center justify-center gap-1 rounded-xl border border-dashed border-border-color px-2 transition-colors active:bg-surface select-none"
            onClick={() => setIsCreating(true)}
          >
            <Plus size={18} className="text-text-secondary" />
            <span className="max-w-full truncate px-1 text-[11px] leading-none text-text-secondary">
              {t('editor.masks.addNewMask')}
            </span>
          </button>
        </div>
      )}

      {container && (
        <>
          {/* Container operations (P2 §5.2 row 1). Delete sits at the far end
             behind a divider: a thumb aiming for "hide" must not land on an
             irreversible delete (undo is the safety net, so no confirm sheet,
             same as the desktop row). Labelled with the container name because
             the row below operates on a single component with the SAME three
             verbs — two unlabelled identical rows read as a rendering bug. */}
          <SectionLabel>{container.name}</SectionLabel>
          <div className="phone-inspector-rail flex items-center gap-1.5 overflow-x-auto custom-scrollbar pb-1">
            <OpChip
              label={t('editor.masks.settings.invertMask')}
              icon={<Undo2 size={14} />}
              active={container.invert}
              onClick={() => updateContainer(container.id!, { invert: !container.invert })}
            />
            <OpChip
              label={container.visible ? t('editor.masks.actions.hideMask') : t('editor.masks.actions.showMask')}
              icon={container.visible ? <EyeOff size={14} /> : <Eye size={14} />}
              onClick={() => updateContainer(container.id!, { visible: !container.visible })}
            />
            <span aria-hidden className="ml-auto h-6 w-px shrink-0 bg-border-color" />
            <OpChip
              label={t('editor.masks.actions.deleteMask')}
              icon={<Trash2 size={14} />}
              destructive
              onClick={() => handleDeleteContainer(container.id!)}
            />
          </div>

          {/* Sub-mask chips: tap to make the sub-mask the canvas/parameter
             target — or, while it is generating, to cancel that generation
             (M1: the only other way out was deleting the whole mask). */}
          <div className="phone-inspector-rail flex items-center gap-1.5 overflow-x-auto custom-scrollbar pb-1">
            {container.subMasks.map((sm) => {
              const isActive = sm.id === activeMaskId;
              const generating = !!activeAiTasks[sm.id];
              const Icon = MASK_ICON_MAP[sm.type];
              return (
                <button
                  key={sm.id}
                  type="button"
                  aria-current={isActive ? 'true' : undefined}
                  className={clsx(
                    'flex h-11 min-w-14 shrink-0 items-center gap-1.5 rounded-full px-3 text-[12px] font-medium transition-colors select-none',
                    isActive
                      ? 'bg-text-primary text-bg-primary'
                      : 'bg-surface text-text-secondary active:text-text-primary',
                  )}
                  onClick={() => (generating ? handleCancelAiTask(sm.id) : setEditor({ activeMaskId: sm.id }))}
                >
                  {generating ? <Loader2 size={14} className="animate-spin" /> : <Icon size={14} />}
                  {getSubMaskName(sm)}
                </button>
              );
            })}
          </div>

          {/* Generation status (M1): also the model-download readout, since the
             first SAM / DepthAnything run pulls hundreds of MB before the mask
             arrives and previously looked like a hang. Tapping cancels. */}
          {generatingSubMask && (
            <button
              type="button"
              className="flex h-11 w-full items-center gap-2 rounded-full bg-surface px-3 text-xs font-medium text-text-secondary transition-colors active:bg-card-active select-none"
              onClick={() => handleCancelAiTask(generatingSubMask.id)}
            >
              <Loader2 size={14} className="shrink-0 animate-spin text-accent" />
              <span className="min-w-0 flex-1 truncate text-left">
                {aiModelDownloadStatus
                  ? `${t('editor.masks.settings.aiModelDownloading')}${aiModelDownloadStatus}`
                  : t('editor.ai.settings.generating')}
              </span>
              <span className="shrink-0 text-text-primary">{t('library.header.cancel')}</span>
            </button>
          )}

          {/* Active sub-mask operations (P2 §5.2 row 2). Same destructive-action
             separation as the container row above; labelled with the component
             name so it is distinguishable from the container row. */}
          {activeSubMask && (
            <div className="flex flex-col gap-1">
              <SectionLabel>{getSubMaskName(activeSubMask)}</SectionLabel>
              <div className="phone-inspector-rail flex items-center gap-1.5 overflow-x-auto custom-scrollbar pb-1">
                <OpChip
                  label={t('editor.masks.settings.invertMask')}
                  icon={<Undo2 size={14} />}
                  active={activeSubMask.invert}
                  onClick={() => updateSubMask(activeSubMask.id, { invert: !activeSubMask.invert })}
                />
                <OpChip
                  label={
                    activeSubMask.visible ? t('editor.masks.actions.hideMask') : t('editor.masks.actions.showMask')
                  }
                  icon={activeSubMask.visible ? <EyeOff size={14} /> : <Eye size={14} />}
                  onClick={() => updateSubMask(activeSubMask.id, { visible: !activeSubMask.visible })}
                />
                <span aria-hidden className="ml-auto h-6 w-px shrink-0 bg-border-color" />
                <OpChip
                  label={t('editor.masks.actions.deleteMask')}
                  icon={<Trash2 size={14} />}
                  destructive
                  onClick={() => handleDeleteSubMask(activeSubMask.id)}
                />
              </div>
              <Slider
                label={t('editor.masks.settings.opacity')}
                max={100}
                min={0}
                onChange={(event) => updateSubMask(activeSubMask.id, { opacity: Number(event.target.value) })}
                onDragStateChange={onDragStateChange}
                resetKey={`masks.${container.id}.${activeSubMask.id}.opacity`}
                step={1}
                value={activeSubMask.opacity}
              />
              {(activeSubMask.type === Mask.Brush ||
                activeSubMask.type === Mask.Flow ||
                activeSubMask.type === Mask.MatchBrush) && (
                <>
                  <Slider
                    label={t('editor.masks.brush.size')}
                    max={200}
                    min={1}
                    fillOrigin="min"
                    onChange={(event) =>
                      setBrushSettings((settings) => ({
                        ...withBrushDefaults(settings),
                        size: Number(event.target.value),
                      }))
                    }
                    onDragStateChange={onDragStateChange}
                    step={1}
                    value={brushSettings?.size ?? 100}
                  />
                  <Slider
                    label={t('editor.masks.brush.feather')}
                    max={100}
                    min={0}
                    fillOrigin="min"
                    onChange={(event) =>
                      setBrushSettings((settings) => ({
                        ...withBrushDefaults(settings),
                        feather: Number(event.target.value),
                      }))
                    }
                    onDragStateChange={onDragStateChange}
                    step={1}
                    value={brushSettings?.feather ?? 50}
                  />
                  <div className="flex items-center gap-1.5 pb-1">
                    <OpChip
                      label={t('editor.masks.brush.brush')}
                      active={brushSettings?.tool === ToolType.Brush}
                      onClick={() =>
                        setBrushSettings((settings) => ({ ...withBrushDefaults(settings), tool: ToolType.Brush }))
                      }
                    />
                    <OpChip
                      label={t('editor.masks.brush.eraser')}
                      active={brushSettings?.tool === ToolType.Eraser}
                      onClick={() =>
                        setBrushSettings((settings) => ({ ...withBrushDefaults(settings), tool: ToolType.Eraser }))
                      }
                    />
                  </div>
                </>
              )}
            </div>
          )}

          {/* Local adjustments (C2 fix): the renderer only reads the container's
             own adjustments, so without these sliders a mask changed nothing on
             the image. Reuses the desktop section components (basic/color);
             basic is open by default, color is one tap away to keep the
             phone's scroll budget sane. */}
          <div className="flex flex-col">
            <SectionLabel>{t('editor.masks.maskAdjustmentsTitle')}</SectionLabel>
            <div className="phone-inspector-rail flex items-center gap-1.5 overflow-x-auto custom-scrollbar pb-1">
              {LOCAL_ADJUSTMENT_SECTIONS.map((section) => (
                <OpChip
                  key={section}
                  label={t(`editor.adjustments.sections.${section}` as ParseKeys)}
                  active={openSections[section]}
                  onClick={() => setOpenSections((prev) => ({ ...prev, [section]: !prev[section] }))}
                />
              ))}
            </div>
            {LOCAL_ADJUSTMENT_SECTIONS.filter((section) => openSections[section]).map((section) => (
              <AdjustmentSection
                key={section}
                sectionName={section}
                activeTools={activeTools}
                onToggleTool={onToggleContainerTool}
                adjustments={container.adjustments}
                setAdjustments={setContainerAdjustments}
                isForMask
                appSettings={appSettings}
                onDragStateChange={onDragStateChange}
              />
            ))}
          </div>
        </>
      )}
    </div>
  );
}
