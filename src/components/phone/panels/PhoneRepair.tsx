import { useCallback, useEffect, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';
import { v4 as uuidv4 } from 'uuid';
import { Plus, Trash2, Eye, EyeOff, Loader2, Paintbrush, Layers } from 'lucide-react';

import Slider from '../../ui/Slider';
import { AI_DIRECT_PATCH_TYPES, AI_TOUCH_UP_TYPES, AI_GENERATIVE_CREATION_TYPES, MASK_ICON_MAP } from '../../panel/right/Masks';
import { isStandaloneMask } from '../../../utils/patchStandalone';
import { Mask, MaskType, SubMask, SubMaskMode, ToolType } from '../../../types/masks';
import { createSubMask, countPatchesOfType } from '../../../utils/maskUtils';
import { formatMaskTypeName, getSubMaskName } from '../../../utils/maskNames';
import { Adjustments, AiPatch } from '../../../utils/adjustments';
import { ImageDimensions } from '../../../hooks/useImageRenderSize';
import { useEditorStore } from '../../../store/useEditorStore';
import { useEditorActions } from '../../../hooks/useEditorActions';
import { useAiMasking } from '../../../hooks/useAiMasking';
import { selectAiModelDownloadStatus, useProcessStore } from '../../../store/useProcessStore';
import { useSettingsStore } from '../../../store/useSettingsStore';
import type { BrushSettings } from '../../../types/editor';
import type { ParseKeys } from 'i18next';

/** Parameter sliders per sub-mask type, mirroring the desktop AIPanel config
 * (defaults are divided by `multiplier` at creation time, same as desktop). */
interface PatchParam {
  key: string;
  min: number;
  max: number;
  step: number;
  defaultValue?: number;
  multiplier?: number;
}
interface PatchSubMaskConfig {
  showBrushTools?: boolean;
  hideFeather?: boolean;
  hideToolSwitch?: boolean;
  defaultFeather?: number;
  parameters?: PatchParam[];
}
const SUB_MASK_CONFIG: Record<string, PatchSubMaskConfig> = {
  [Mask.Radial]: { parameters: [] },
  [Mask.Brush]: { showBrushTools: true, hideFeather: true },
  [Mask.Clone]: { showBrushTools: true, hideToolSwitch: true, defaultFeather: 35 },
  [Mask.Heal]: { showBrushTools: true, hideToolSwitch: true, defaultFeather: 35 },
  [Mask.Liquify]: {
    showBrushTools: true,
    parameters: [{ key: 'pressure', min: 1, max: 100, step: 1, defaultValue: 40 }],
  },
  [Mask.Retouch]: {
    showBrushTools: true,
    parameters: [{ key: 'intensity', min: 1, max: 100, step: 1, defaultValue: 40 }],
  },
  [Mask.Linear]: { parameters: [] },
  [Mask.QuickEraser]: { parameters: [{ key: 'grow', min: -100, max: 200, step: 1, defaultValue: 150 }] },
};

const PARAM_LABEL_KEYS: Record<string, ParseKeys> = {
  pressure: 'editor.ai.params.pressure',
  intensity: 'editor.ai.params.intensity',
  grow: 'editor.ai.params.grow',
};

/** Compact section heading (same visual language as PhoneMasks). */
function SectionLabel({ children }: { children: React.ReactNode }) {
  return <div className="pt-2 pb-1 text-xs font-semibold text-text-secondary">{children}</div>;
}

/** Pill chip for patch operations (44px touch budget, PhoneMasks OpChip twin). */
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
 * Phone repair (P2 phone style, 2026-12-02 redesign): replaces the inline
 * desktop AIPanel with the same three-surface language as PhoneMasks —
 * patch container cards + new card, per-container / per-component operations,
 * and creation tool rails. Data flows through the same stores as the desktop
 * panel (adjustments.aiPatches / activeAiPatchContainerId / activeAiSubMaskId);
 * creation logic mirrors AIPanel.handleAddAiPatchContainer (phone-owned
 * duplication, same trade-off as PhoneMasks / the export sheet).
 */
export default function PhoneRepair() {
  const { t } = useTranslation();
  const [isCreating, setIsCreating] = useState(false);

  const { setAdjustments } = useEditorActions();
  const { handleGenerateAiForegroundMask, handleCancelAiTask } = useAiMasking();

  // Slice subscription (2026-12-03 perf): only the patch container list
  // drives this panel.
  const aiPatches = useEditorStore((state) => state.adjustments.aiPatches);
  const selectedImage = useEditorStore((state) => state.selectedImage);
  const activePatchContainerId = useEditorStore((state) => state.activeAiPatchContainerId);
  const activeSubMaskId = useEditorStore((state) => state.activeAiSubMaskId);
  const brushSettings = useEditorStore((state) => state.brushSettings);
  const setEditor = useEditorStore((state) => state.setEditor);
  const activeAiTasks = useProcessStore((state) => state.activeAiTasks);
  const aiModelDownloadStatus = useProcessStore(selectAiModelDownloadStatus);
  const appSettings = useSettingsStore((state) => state.appSettings);
  const isOhos = useSettingsStore((state) => state.isOhos);
  const isAiFree = appSettings?.aiProvider === 'ai-free';

  const containers: Array<AiPatch> = aiPatches ?? [];
  const container = containers.find((p) => p.id === activePatchContainerId);
  const activeSubMask = container?.subMasks.find((sm) => sm.id === activeSubMaskId);
  // Standalone patches (clone/heal/liquify/retouch) carry exactly one sub-mask
  // that IS the patch: the desktop panel hides the component list for them, so
  // the phone targets that single sub-mask directly.
  const isStandalone = container ? container.subMasks.length === 1 && isStandaloneMask(container.subMasks[0].type) : false;
  const targetSubMask = isStandalone ? container?.subMasks[0] : activeSubMask;
  const generatingSubMask = container?.subMasks.find((sm) => !!activeAiTasks[sm.id]);

  const onDragStateChange = useCallback(
    (isDragging: boolean) => useEditorStore.getState().setEditor({ isSliderDragging: isDragging }),
    [],
  );

  const updateContainer = (id: string, data: Partial<AiPatch>) =>
    setAdjustments((prev: Adjustments) => ({
      ...prev,
      aiPatches: (prev.aiPatches ?? []).map((p) => (p.id === id ? { ...p, ...data } : p)),
    }));

  const updateSubMask = (id: string, data: Partial<SubMask>) =>
    setAdjustments((prev: Adjustments) => ({
      ...prev,
      aiPatches: (prev.aiPatches ?? []).map((p) =>
        p.subMasks.some((sm) => sm.id === id)
          ? { ...p, subMasks: p.subMasks.map((sm) => (sm.id === id ? { ...sm, ...data } : sm)) }
          : p,
      ),
    }));

  // Fallback selection sweep (mirrors PhoneMasks): undo/delete can strand the
  // active ids; drop them so cards un-highlight and the canvas detaches.
  useEffect(() => {
    if (activePatchContainerId && !containers.some((p) => p.id === activePatchContainerId)) {
      setEditor({ activeAiPatchContainerId: null, activeAiSubMaskId: null });
    }
  }, [containers, activePatchContainerId, setEditor]);

  const setBrushSettings = (updater: (settings: BrushSettings | null) => BrushSettings) =>
    setEditor((state) => ({ brushSettings: updater(state.brushSettings) }));

  const withBrushDefaults = (settings: BrushSettings | null): BrushSettings =>
    settings ?? { size: 100, feather: 50, tool: ToolType.Brush };

  // Mirrors AIPanel.createMaskLogic: config defaults + geometry sentinels so
  // the canvas layer starts in a sane state.
  const buildSubMask = (type: Mask, mode: SubMaskMode = SubMaskMode.Additive) => {
    const subMask = selectedImage
      ? createSubMask(type, selectedImage, mode)
      : createSubMask(type, { width: 1000, height: 1000 } as ImageDimensions, mode);

    const config = SUB_MASK_CONFIG[type];
    config?.parameters?.forEach((param: PatchParam) => {
      if (param.defaultValue !== undefined) {
        subMask.parameters[param.key] = param.defaultValue / (param.multiplier || 1);
      }
    });

    if (type === Mask.Linear || type === Mask.Radial) {
      if (!subMask.parameters) subMask.parameters = {};
      subMask.parameters.isInitialDraw = true;
      subMask.parameters.startX = -10000;
      subMask.parameters.startY = -10000;
      subMask.parameters.endX = -10000;
      subMask.parameters.endY = -10000;
      subMask.parameters.centerX = -10000;
      subMask.parameters.centerY = -10000;
      subMask.parameters.radiusX = 0;
      subMask.parameters.radiusY = 0;
    }
    return subMask;
  };

  // Mirrors AIPanel.handleAddAiPatchContainer (naming counts + brush priming).
  const handleCreate = (type: Mask) => {
    const subMask = buildSubMask(type);

    let name: string;
    if (type === Mask.QuickEraser) {
      name = t('editor.ai.patches.quickErase', { count: countPatchesOfType(aiPatches, Mask.QuickEraser) + 1 });
    } else if (type === Mask.Clone) {
      name = t('editor.ai.patches.clone', { count: countPatchesOfType(aiPatches, Mask.Clone) + 1 });
    } else if (type === Mask.Heal) {
      name = t('editor.ai.patches.heal', { count: countPatchesOfType(aiPatches, Mask.Heal) + 1 });
    } else if (type === Mask.Liquify) {
      name = t('editor.ai.patches.liquify', { count: countPatchesOfType(aiPatches, Mask.Liquify) + 1 });
    } else if (type === Mask.Retouch) {
      name = t('editor.ai.patches.retouch', { count: countPatchesOfType(aiPatches, Mask.Retouch) + 1 });
    } else {
      name = t('editor.ai.patches.aiEdit', { count: containers.length + 1 });
    }

    const newContainer: AiPatch = {
      id: uuidv4(),
      invert: false,
      isLoading: false,
      name,
      patchData: null,
      prompt: '',
      subMasks: [subMask],
      visible: true,
    };

    setAdjustments((prev: Adjustments) => ({ ...prev, aiPatches: [...(prev.aiPatches ?? []), newContainer] }));
    setEditor({ activeAiPatchContainerId: newContainer.id, activeAiSubMaskId: subMask.id });
    if (type === Mask.Brush || isStandaloneMask(type)) {
      const defaultFeather = SUB_MASK_CONFIG[type]?.defaultFeather;
      setEditor((state) => ({
        brushSettings: {
          ...(state.brushSettings ?? { size: 100, feather: 50, tool: ToolType.Brush }),
          size: 100,
          ...(defaultFeather !== undefined && { feather: defaultFeather }),
          tool: ToolType.Brush,
        },
      }));
    }
    if (type === Mask.AiForeground) handleGenerateAiForegroundMask(subMask.id);
    setIsCreating(false);
  };

  const handleDeleteContainer = (id: string) => {
    const target = containers.find((p) => p.id === id);
    target?.subMasks.forEach((sm) => {
      if (activeAiTasks[sm.id]) handleCancelAiTask(sm.id);
    });
    if (activePatchContainerId === id) setEditor({ activeAiPatchContainerId: null, activeAiSubMaskId: null });
    setAdjustments((prev: Adjustments) => ({ ...prev, aiPatches: (prev.aiPatches ?? []).filter((p) => p.id !== id) }));
  };

  const handleDeleteSubMask = (subMaskId: string) => {
    if (activeAiTasks[subMaskId]) handleCancelAiTask(subMaskId);
    if (activeSubMaskId === subMaskId) setEditor({ activeAiSubMaskId: null });
    setAdjustments((prev: Adjustments) => ({
      ...prev,
      aiPatches: (prev.aiPatches ?? []).map((p) => ({ ...p, subMasks: p.subMasks.filter((sm) => sm.id !== subMaskId) })),
    }));
  };

  const handleResetAll = () => {
    containers.forEach((p) => {
      if (activeAiTasks[p.id]) handleCancelAiTask(p.id);
      p.subMasks.forEach((sm) => {
        if (activeAiTasks[sm.id]) handleCancelAiTask(sm.id);
      });
    });
    setEditor({ activeAiPatchContainerId: null, activeAiSubMaskId: null });
    setAdjustments((prev: Adjustments) => ({ ...prev, aiPatches: [] }));
  };

  // OHOS: generative creation offers Quick Erase only (connector workflow is
  // desktop-only, docs/porting/HARMONYOS_PORTING.md §6.32); ai-free hides AI entirely.
  const generativeTypes = useMemo(() => {
    const base = isOhos
      ? AI_GENERATIVE_CREATION_TYPES.filter((maskType) => maskType.type === Mask.QuickEraser)
      : AI_GENERATIVE_CREATION_TYPES;
    return base.filter((maskType) => !maskType.disabled);
  }, [isOhos]);

  const renderTypeRail = (titleKey: ParseKeys, types: Array<MaskType>) => {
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
                className="flex h-16 min-w-16 shrink-0 flex-col items-center justify-center gap-1 rounded-xl bg-surface px-2 transition-colors active:bg-card-active select-none"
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

  if (isCreating) {
    return (
      <div>
        {renderTypeRail('editor.ai.manualCleanupTitle', AI_DIRECT_PATCH_TYPES)}
        {renderTypeRail('editor.ai.touchUpTitle', AI_TOUCH_UP_TYPES)}
        {!isAiFree && renderTypeRail('editor.ai.generativeEditTitle', generativeTypes)}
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

  const subMaskConfig = targetSubMask ? SUB_MASK_CONFIG[targetSubMask.type] || {} : {};

  return (
    <div className="flex flex-col gap-2 pb-2">
      {containers.length === 0 ? (
        /* Empty state mirrors PhoneMasks: icon + title + hint + primary CTA. */
        <div className="flex flex-col items-center gap-2 pb-3 pt-6 text-center">
          <div className="flex h-14 w-14 items-center justify-center rounded-full bg-surface">
            <Paintbrush size={24} className="text-text-secondary" />
          </div>
          <div className="text-sm font-semibold text-text-primary">{t('editor.ai.editsTitle')}</div>
          <div className="max-w-64 text-xs leading-relaxed text-text-secondary">{t('phone.repair.emptyHint')}</div>
          <button
            type="button"
            className="mt-2 flex h-11 items-center gap-2 rounded-full bg-text-primary px-6 text-sm font-medium text-bg-primary transition-colors active:opacity-80 select-none"
            onClick={() => setIsCreating(true)}
          >
            <Plus size={16} />
            {t('editor.ai.addNewEdit')}
          </button>
        </div>
      ) : (
        /* Patch cards: same rail language as PhoneMasks container cards, with
           the -m-1 p-1 clip-room fix so the active ring never gets cut. */
        <div className="phone-inspector-rail flex items-center gap-2 overflow-x-auto custom-scrollbar -m-1 p-1">
          {containers.map((p) => {
            const Icon = MASK_ICON_MAP[p.subMasks[0]?.type ?? Mask.Heal];
            const isActive = p.id === activePatchContainerId;
            return (
              <button
                key={p.id}
                type="button"
                aria-current={isActive ? 'true' : undefined}
                className={clsx(
                  'relative flex h-16 min-w-16 shrink-0 flex-col items-center justify-center gap-1 rounded-xl px-2 transition-colors select-none',
                  isActive ? 'bg-surface ring-2 ring-accent' : 'bg-surface/60 active:bg-surface',
                )}
                onClick={() =>
                  setEditor({
                    activeAiPatchContainerId: p.id,
                    activeAiSubMaskId: p.subMasks[0]?.id ?? null,
                  })
                }
              >
                <Icon size={18} className={isActive ? 'text-accent' : 'text-text-secondary'} />
                <span className="max-w-full truncate text-[11px] leading-none text-text-secondary">{p.name}</span>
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
              {t('editor.ai.addNewEdit')}
            </span>
          </button>
        </div>
      )}

      {container && (
        <>
          <SectionLabel>{container.name}</SectionLabel>
          <div className="phone-inspector-rail flex items-center gap-1.5 overflow-x-auto custom-scrollbar pb-1">
            <OpChip
              label={container.visible ? t('editor.ai.actions.hideEdit') : t('editor.ai.actions.showEdit')}
              icon={container.visible ? <EyeOff size={14} /> : <Eye size={14} />}
              onClick={() => updateContainer(container.id!, { visible: !container.visible })}
            />
            <span aria-hidden className="ml-auto h-6 w-px shrink-0 bg-border-color" />
            <OpChip
              label={t('editor.ai.actions.deleteEdit')}
              icon={<Trash2 size={14} />}
              destructive
              onClick={() => handleDeleteContainer(container.id!)}
            />
            <OpChip
              label={t('editor.ai.resetInpaintingTooltip')}
              icon={<Layers size={14} />}
              destructive
              onClick={handleResetAll}
            />
          </div>

          {/* Component chips (hidden for standalone patches: the single
              sub-mask IS the patch, same rule as the desktop panel). */}
          {!isStandalone && (
            <div className="phone-inspector-rail flex items-center gap-1.5 overflow-x-auto custom-scrollbar pb-1">
              {container.subMasks.map((sm) => {
                const isActive = sm.id === activeSubMaskId;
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
                    onClick={() => (generating ? handleCancelAiTask(sm.id) : setEditor({ activeAiSubMaskId: sm.id }))}
                  >
                    {generating ? <Loader2 size={14} className="animate-spin" /> : <Icon size={14} />}
                    {getSubMaskName(sm)}
                  </button>
                );
              })}
            </div>
          )}

          {generatingSubMask && (
            <button
              type="button"
              className="flex h-11 w-full items-center gap-2 rounded-full bg-surface px-3 text-xs font-medium text-text-secondary transition-colors active:bg-card-active select-none"
              onClick={() => handleCancelAiTask(generatingSubMask.id)}
            >
              <Loader2 size={14} className="shrink-0 animate-spin text-accent" />
              <span className="min-w-0 flex-1 truncate text-left">
                {aiModelDownloadStatus
                  ? `${t('editor.ai.settings.aiModelDownloading')}${aiModelDownloadStatus}`
                  : t('editor.ai.settings.generating')}
              </span>
              <span className="shrink-0 text-text-primary">{t('library.header.cancel')}</span>
            </button>
          )}

          {targetSubMask && (
            <div className="flex flex-col gap-1">
              <SectionLabel>{getSubMaskName(targetSubMask)}</SectionLabel>
              <div className="phone-inspector-rail flex items-center gap-1.5 overflow-x-auto custom-scrollbar pb-1">
                <OpChip
                  label={targetSubMask.visible ? t('editor.ai.actions.hideEdit') : t('editor.ai.actions.showEdit')}
                  icon={targetSubMask.visible ? <EyeOff size={14} /> : <Eye size={14} />}
                  onClick={() => updateSubMask(targetSubMask.id, { visible: !targetSubMask.visible })}
                />
                <span aria-hidden className="ml-auto h-6 w-px shrink-0 bg-border-color" />
                <OpChip
                  label={t('editor.ai.actions.deleteComponent')}
                  icon={<Trash2 size={14} />}
                  destructive
                  onClick={() => handleDeleteSubMask(targetSubMask.id)}
                />
              </div>
              <Slider
                label={t('editor.masks.settings.opacity')}
                max={100}
                min={0}
                onChange={(event) => updateSubMask(targetSubMask.id, { opacity: Number(event.target.value) })}
                onDragStateChange={onDragStateChange}
                resetKey={`aiPatches.${container.id}.${targetSubMask.id}.opacity`}
                step={1}
                value={targetSubMask.opacity}
              />

              {subMaskConfig.showBrushTools && (
                <>
                  <Slider
                    label={t('editor.ai.brush.size')}
                    max={200}
                    min={1}
                    fillOrigin="min"
                    onChange={(event) =>
                      setBrushSettings((settings) => ({ ...withBrushDefaults(settings), size: Number(event.target.value) }))
                    }
                    onDragStateChange={onDragStateChange}
                    step={1}
                    value={brushSettings?.size ?? 100}
                  />
                  {!subMaskConfig.hideFeather && (
                    <Slider
                      label={t('editor.ai.brush.feather')}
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
                  )}
                  {!subMaskConfig.hideToolSwitch && (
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
                  )}
                </>
              )}

              {subMaskConfig.parameters?.map((param: PatchParam) => (
                <Slider
                  key={param.key}
                  label={t(PARAM_LABEL_KEYS[param.key] ?? ('editor.ai.params.grow' as ParseKeys))}
                  max={param.max}
                  min={param.min}
                  onChange={(event) =>
                    updateSubMask(targetSubMask.id, {
                      parameters: { ...targetSubMask.parameters, [param.key]: Number(event.target.value) },
                    })
                  }
                  onDragStateChange={onDragStateChange}
                  resetKey={`aiPatches.${container.id}.${targetSubMask.id}.${param.key}`}
                  step={param.step}
                  value={Number(targetSubMask.parameters?.[param.key] ?? (param.defaultValue ?? 0) / (param.multiplier || 1))}
                />
              ))}
            </div>
          )}
        </>
      )}
    </div>
  );
}
