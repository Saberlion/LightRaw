import { useCallback, useState } from 'react';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';
import { v4 as uuidv4 } from 'uuid';
import { Plus, Trash2, Undo2, Eye, EyeOff, Layers } from 'lucide-react';

import Slider from '../../ui/Slider';
import { MASK_AI_TYPES, MASK_BASIC_TYPES, MASK_RANGE_TYPES, MASK_ICON_MAP } from '../../panel/right/Masks';
import { Mask, SubMask, ToolType } from '../../../types/masks';
import { createSubMask } from '../../../utils/maskUtils';
import { ImageDimensions } from '../../../hooks/useImageRenderSize';
import { formatMaskTypeName, getSubMaskName } from '../../../utils/maskNames';
import { Adjustments, INITIAL_MASK_CONTAINER, MaskContainer } from '../../../utils/adjustments';
import { useEditorStore } from '../../../store/useEditorStore';
import type { BrushSettings } from '../../../types/editor';
import { useEditorActions } from '../../../hooks/useEditorActions';
import { useAiMasking } from '../../../hooks/useAiMasking';
import { useProcessStore } from '../../../store/useProcessStore';
import type { ParseKeys } from 'i18next';

/** Compact section heading. */
function SectionLabel({ children }: { children: React.ReactNode }) {
  return <div className="pt-2 pb-1 text-xs font-semibold text-text-secondary">{children}</div>;
}

/** Pill chip used for mask operations. */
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
        'flex h-8 min-w-14 shrink-0 items-center justify-center gap-1 rounded-full px-3 text-[12px] font-medium transition-colors select-none',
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

  const { setAdjustments } = useEditorActions();
  const {
    handleGenerateAiForegroundMask,
    handleGenerateAiSkyMask,
    handleGenerateAiFaceMask,
    handleGenerateAiDepthMask,
    handleCancelAiTask,
  } = useAiMasking();

  const masks = useEditorStore((state) => state.adjustments.masks);
  const selectedImage = useEditorStore((state) => state.selectedImage);
  const activeMaskContainerId = useEditorStore((state) => state.activeMaskContainerId);
  const activeMaskId = useEditorStore((state) => state.activeMaskId);
  const brushSettings = useEditorStore((state) => state.brushSettings);
  const setEditor = useEditorStore((state) => state.setEditor);
  const activeAiTasks = useProcessStore((state) => state.activeAiTasks);

  const containers: Array<MaskContainer> = masks ?? [];
  const container = containers.find((m) => m.id === activeMaskContainerId);
  const activeSubMask = container?.subMasks.find((sm) => sm.id === activeMaskId);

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

  // Mirrors MasksPanel.createMaskLogic: initial parameters per type so the
  // canvas layer starts in a sane state (geometry placeholders, depth range).
  const buildSubMask = (type: Mask) => {
    const subMask = selectedImage
      ? createSubMask(type, selectedImage)
      : createSubMask(type, { width: 1000, height: 1000 } as ImageDimensions);

    if (type === Mask.Linear && subMask.parameters) {
      const isRotated = (useEditorStore.getState().adjustments?.orientationSteps || 0) % 2 !== 0;
      const width = selectedImage?.width || 1000;
      const height = selectedImage?.height || 1000;
      subMask.parameters.range = Math.min(isRotated ? height : width, isRotated ? width : height) * 0.1;
    }
    if (type === Mask.Linear || type === Mask.Radial || type === Mask.Color || type === Mask.Luminance) {
      subMask.parameters = {
        ...subMask.parameters,
        isInitialDraw: true,
        startX: -10000,
        startY: -10000,
        endX: -10000,
        endY: -10000,
        centerX: -10000,
        centerY: -10000,
        radiusX: 0,
        radiusY: 0,
        targetX: -10000,
        targetY: -10000,
        tolerance: 20,
        feather: 35,
      };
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
    // AiText needs a text prompt collected before generation — no auto-run on
    // create (prompt entry is a follow-up surface).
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

  const renderTypeRail = (titleKey: ParseKeys, types: typeof MASK_AI_TYPES) => (
    <>
      <SectionLabel>{t(titleKey)}</SectionLabel>
      <div className="phone-inspector-rail flex items-center gap-1.5 overflow-x-auto custom-scrollbar pb-1">
        {types.map((maskType) => {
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

  if (isCreating) {
    return (
      <div>
        {renderTypeRail('editor.masks.aiTitle', MASK_AI_TYPES)}
        {renderTypeRail('editor.masks.basicTitle', MASK_BASIC_TYPES)}
        {renderTypeRail('editor.masks.rangeTitle', MASK_RANGE_TYPES)}
        <button
          type="button"
          className="mt-3 h-9 w-full rounded-full bg-surface text-sm font-medium text-text-secondary active:bg-card-active select-none"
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
        /* Container cards (P2 §5.1): horizontal rail, active = accent border + check. */
        <div className="phone-inspector-rail flex items-center gap-2 overflow-x-auto custom-scrollbar pb-1">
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
          {/* Container operations (P2 §5.2 row 1). */}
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
            <OpChip
              label={t('editor.masks.actions.deleteMask')}
              icon={<Trash2 size={14} />}
              destructive
              onClick={() => handleDeleteContainer(container.id!)}
            />
          </div>

          {/* Sub-mask chips: tap to make the sub-mask the canvas/parameter target. */}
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
                    'flex h-8 min-w-14 shrink-0 items-center gap-1.5 rounded-full px-3 text-[12px] font-medium transition-colors select-none',
                    isActive
                      ? 'bg-text-primary text-bg-primary'
                      : 'bg-surface text-text-secondary active:text-text-primary',
                  )}
                  onClick={() => setEditor({ activeMaskId: sm.id })}
                >
                  <Icon size={14} className={generating ? 'animate-pulse' : undefined} />
                  {getSubMaskName(sm)}
                </button>
              );
            })}
          </div>

          {/* Active sub-mask operations (P2 §5.2 row 2). */}
          {activeSubMask && (
            <div className="flex flex-col gap-1">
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
        </>
      )}
    </div>
  );
}
