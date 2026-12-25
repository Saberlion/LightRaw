import { open } from '@tauri-apps/plugin-dialog';
import { Channel, invoke } from '@tauri-apps/api/core';
import React, { useEffect, useMemo, useRef, useState } from 'react';
import { ChevronDown, ImageOff, Upload, X, Trash2 } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { AnimatePresence, motion } from 'framer-motion';
import clsx from 'clsx';
import { useContextMenu } from '../../context/ContextMenuContext';
import { toast } from 'react-toastify';
import Slider from '../ui/Slider';
import { Invokes } from '../../types/invokes';
import { useEditorStore } from '../../store/useEditorStore';
import { useSettingsStore } from '../../store/useSettingsStore';
import { useHoverPreview, withLut } from '../../hooks/useEditorActions';
import { LutEntry, isCameraLut, useLutStore } from '../../store/useLutStore';
import { forgetCameraLut, useInstalledFrame, useVideoKind } from '../../store/videoIntegration';

interface LutPreview {
  path: string;
  thumb: string | null;
}

interface LUTControlProps {
  lutPath: string | null;
  lutName: string | null;
  lutIntensity: number;
  onLutSelect: (path: string, isBuiltIn: boolean) => void;
  onIntensityChange: (intensity: number) => void;
  onClear: () => void;
  onDragStateChange?: (isDragging: boolean) => void;
}

/** Group a LUT by its brand prefix for the filter bar. */
const CAMERA_BRANDS = ['Sony', 'Fuji', 'Canon', 'Nikon', 'Ricoh', 'Panasonic', 'Leica'] as const;

function getLutBrand(name: string): string {
  for (const brand of CAMERA_BRANDS) {
    if (name.startsWith(brand + ' ')) return brand;
  }
  if (/^[FK]-/.test(name)) return 'Film';
  return 'Creative';
}

/** Strip the camera-brand prefix for swatch labels ("Sony ST" → "ST"). */
// NOTE: display names now come from manifest.json `displayNames` via
// LutEntry.displayName; this is only the fallback when the manifest is absent.
function getLutDisplayName(name: string): string {
  for (const brand of CAMERA_BRANDS) {
    if (name.startsWith(brand + ' ')) return name.slice(brand.length + 1);
  }
  return name;
}
const PREVIEW_SIZE = 112;
const PREVIEW_CACHE_IMAGES = 8;
/** How long the LUT swatches wait for the grade to settle before regenerating. */
const SWATCH_REGENERATION_DELAY_MS = 1000;
const SUPPORTED_EXTENSIONS = ['cube', '3dl', 'png', 'jpg', 'jpeg', 'tiff'];

export default function LUTControl({
  lutPath,
  lutName,
  lutIntensity,
  onLutSelect,
  onIntensityChange,
  onClear,
  onDragStateChange,
}: LUTControlProps) {
  const { t } = useTranslation();
  const { showContextMenu } = useContextMenu();
  const selectedImagePath = useEditorStore((state) => state.selectedImage?.path ?? null);
  const isImageReady = useEditorStore((state) => state.selectedImage?.isReady ?? false);
  const exifMake = useEditorStore((state) => state.selectedImage?.exif?.Make ?? null);
  const editorAdjustments = useEditorStore((state) => state.adjustments);
  const isOhos = useSettingsStore((state) => state.isOhos);
  // Custom LUT import rides tauri-plugin-dialog (desktop) or the OHOS FileKit
  // bridge; the OHOS path is unverified, so the import entry points are not
  // rendered there for now (temporarily — see docs/porting/HARMONYOS_PORTING.md).
  const canImportLuts = !isOhos;

  const [isExpanded, setIsExpanded] = useState(false);
  // No "All" tab anymore — a concrete brand is always active. It defaults to
  // the selected image's camera make when we ship LUTs for it, else Fuji.
  const [activeBrand, setActiveBrand] = useState<string>('Fuji');
  const entries = useLutStore((state) => state.entries);
  const setEntries = useLutStore((state) => state.setEntries);
  const [previews, setPreviews] = useState<Record<string, string | null>>({});
  const [isLoadingPreviews, setIsLoadingPreviews] = useState(false);
  const previewCache = useRef<Map<string, Record<string, string | null>>>(new Map());
  const hoverPreview = useHoverPreview();
  const inProject = useVideoKind() === 'project';
  const installedFrame = useInstalledFrame();
  const isLocked = (entry: LutEntry) => inProject && isCameraLut(entry) && entry.path !== lutPath;

  const handleContextMenu = (event: React.MouseEvent, entry: LutEntry) => {
    if (entry.isBuiltIn) return;

    event.preventDefault();
    event.stopPropagation();

    showContextMenu(event.clientX, event.clientY, [
      {
        label: t('ui.lut.removeLut'),
        icon: Trash2,
        isDestructive: true,
        onClick: async () => {
          try {
            const updatedList = await invoke<LutEntry[]>('remove_lut', { path: entry.path });
            setEntries(updatedList);
            forgetCameraLut(entry.path);
            setPreviews((prev) => {
              const next = { ...prev };
              delete next[entry.path];
              return next;
            });
            previewCache.current.clear();
            if (entry.path === lutPath) {
              onClear();
            }
          } catch (err) {
            console.error('Failed to remove LUT:', err);
            toast.error(String(err));
          }
        },
      },
    ]);
  };

  useEffect(() => {
    void useLutStore.getState().refresh();
  }, []);

  // Swatch base = the editor's current adjustments minus the LUT state, so the
  // grid previews each LUT on the user's actual grade (hover parity; touch
  // platforms have no hover and only see the swatches).
  const adjustmentsBase = useMemo(() => {
    const base: Record<string, unknown> = { ...editorAdjustments };
    for (const key of ['lutPath', 'lutName', 'lutData', 'lutSize', 'lutIsSceneReferred']) {
      delete base[key];
    }
    return base;
  }, [editorAdjustments]);

  // Cheap stable fingerprint of the adjustments state (FNV-1a over the
  // serialized payload) - swatches must regenerate when the grade changes,
  // but not while every slider tick re-renders the panel.
  const adjustmentsFingerprint = useMemo(() => {
    const json = JSON.stringify(adjustmentsBase);
    let hash = 0x811c9dc5;
    for (let i = 0; i < json.length; i++) {
      hash ^= json.charCodeAt(i);
      hash = Math.imul(hash, 0x01000193) >>> 0;
    }
    return `${json.length.toString(16)}-${hash.toString(16)}`;
  }, [adjustmentsBase]);

  useEffect(() => {
    if (!isExpanded || !selectedImagePath || !isImageReady || entries.length === 0) {
      return;
    }
    const cacheKey = `${selectedImagePath}|${adjustmentsFingerprint}#${installedFrame ?? ''}|${entries
      .map((entry) => `${entry.path}:${entry.isBuiltIn ? 1 : 0}:${entry.isSceneReferred ? 1 : 0}`)
      .join(',')}`;
    const cached = previewCache.current.get(cacheKey);
    if (cached) {
      previewCache.current.delete(cacheKey);
      previewCache.current.set(cacheKey, cached);
      setPreviews(cached);
      setIsLoadingPreviews(false);
      return;
    }

    let isActive = true;
    let frame = 0;
    const results: Record<string, string | null> = {};
    const onPreview = new Channel<LutPreview>();
    onPreview.onmessage = ({ path, thumb }) => {
      results[path] = thumb;
      if (Object.keys(results).length === entries.length) {
        previewCache.current.set(cacheKey, results);
        while (previewCache.current.size > PREVIEW_CACHE_IMAGES) {
          previewCache.current.delete(previewCache.current.keys().next().value!);
        }
        if (!isActive) return;
        cancelAnimationFrame(frame);
        setPreviews({ ...results });
        setIsLoadingPreviews(false);
      } else if (isActive && !frame) {
        frame = requestAnimationFrame(() => {
          frame = 0;
          if (isActive) setPreviews({ ...results });
        });
      }
    };

    setPreviews({});
    setIsLoadingPreviews(true);
    // Debounced so a burst of adjustment changes (slider drags) only triggers
    // one swatch batch after the user settles; the Rust run token cancels
    // stale batches server-side, the timer here keeps them from starting.
    const timer = setTimeout(() => {
      invoke('generate_lut_previews', {
        luts: entries.map((entry) => ({ path: entry.path, isSceneReferred: entry.isSceneReferred })),
        size: PREVIEW_SIZE,
        jsAdjustments: adjustmentsBase,
        onPreview,
      }).catch((err) => {
        if (!isActive) return;
        console.error('Failed to generate LUT previews:', err);
        setIsLoadingPreviews(false);
      });
    }, SWATCH_REGENERATION_DELAY_MS);
    return () => {
      isActive = false;
      clearTimeout(timer);
      cancelAnimationFrame(frame);
    };
  }, [isExpanded, selectedImagePath, isImageReady, entries, adjustmentsFingerprint, adjustmentsBase, installedFrame]);

  useEffect(() => {
    useLutStore.setState({ browsing: isExpanded });
    return () => useLutStore.setState({ browsing: false });
  }, [isExpanded]);

  const handleImport = async () => {
    if (!canImportLuts) return;
    try {
      const { osPlatform } = useSettingsStore.getState();
      const isAndroid = osPlatform === 'android';

      let sourcePaths: string[] = [];
      // Unreachable while custom LUT import is hidden on OHOS; kept so the
      // FileKit bridge lights up again the moment canImportLuts allows it.
      if (isOhos) {
        // tauri-plugin-dialog is unavailable on OHOS; the FileKit picker
        // bridge filters by extension picker-side.
        sourcePaths = await invoke<string[]>(Invokes.PickOhosFiles, {
          supportedExtensions: SUPPORTED_EXTENSIONS,
          maxSelect: 100,
        });
      } else {
        const selected = await open({
          multiple: true,
          filters: isAndroid
            ? []
            : [
                {
                  name: t('ui.lut.filterLabel'),
                  extensions: [...SUPPORTED_EXTENSIONS, ...SUPPORTED_EXTENSIONS.map((ext) => ext.toUpperCase())],
                },
              ],
        });
        sourcePaths = Array.isArray(selected) ? selected : selected ? [selected] : [];
      }
      if (sourcePaths.length === 0) return;

      let validPaths = sourcePaths;
      if (isAndroid) {
        const resolvedNames = await Promise.all(
          sourcePaths.map(async (path) => {
            try {
              return await invoke<string>('resolve_android_content_uri_name', { uriStr: path });
            } catch (e) {
              console.error('Failed to resolve Android URI:', e);
              return path;
            }
          }),
        );
        const allowedExtensions = new Set(SUPPORTED_EXTENSIONS);
        validPaths = sourcePaths.filter((_, index) => {
          const resolvedName = resolvedNames[index];
          const ext = resolvedName.split('.').pop()?.toLowerCase() || '';
          if (!allowedExtensions.has(ext)) {
            console.warn(`Skipping unsupported file: ${resolvedName}`);
            return false;
          }
          return true;
        });
        if (validPaths.length === 0) {
          toast.error(t('ui.lut.importFailed'));
          return;
        }
      }

      const list = await invoke<LutEntry[]>('import_luts', { sourcePaths: validPaths });
      previewCache.current.clear();
      setEntries(list);
      setPreviews({});
    } catch (err) {
      console.error('Failed to import LUTs:', err);
      toast.error(t('ui.lut.importFailed'));
    }
  };

  const handleSwatchHover = (entry: LutEntry) => {
    if (entry.path === lutPath || isLocked(entry)) {
      hoverPreview.show(null);
      return;
    }
    hoverPreview.show((adjustments) => withLut(adjustments, entry));
  };

  const handleSwatchClick = (entry: LutEntry) => {
    if (isLocked(entry)) return;
    hoverPreview.show(null);
    if (entry.path === lutPath) {
      onClear();
    } else {
      onLutSelect(entry.path, entry.isSceneReferred);
    }
  };

  const builtInLuts = entries.filter((e) => e.isBuiltIn);
  const customLuts = entries.filter((e) => !e.isBuiltIn);

  // Repair projects saved before the LUT files were renamed (e.g. the CamRAW
  // pack lost its "CamRAW " prefix): the stored lutPath no longer exists, so
  // the renderer silently drops the LUT while the label still shows it. Match
  // by stem / display name and re-select the current file once.
  const repairedPathRef = useRef<string | null>(null);
  useEffect(() => {
    if (!lutPath || entries.length === 0 || repairedPathRef.current === lutPath) return;
    if (entries.some((e) => e.path === lutPath)) return;

    const stem = (p: string) => (p.split(/[\\/]/).pop() || '').replace(/\.(cube|3dl|png|jpe?g|tiff)$/i, '');
    const storedStem = stem(lutPath);
    const candidates = entries.filter((e) => {
      const entryStem = e.name;
      return (
        entryStem === storedStem || entryStem === storedStem.replace(/^CamRAW /, '') || e.displayName === storedStem
      );
    });

    if (candidates.length !== 1) return;
    repairedPathRef.current = lutPath;
    const target = candidates[0];
    console.log(`[lut] repairing stale path: ${lutPath} -> ${target.path}`);
    onLutSelect(target.path, target.isSceneReferred);
  }, [entries, lutPath, onLutSelect]);

  // Show the manifest displayName in the collapsed label too, so the header
  // reads "PROVIA" instead of "Fuji PROVIA.cube"; falls back to the stored
  // lutName (imported LUTs are not in the list when the dir is unreadable).
  const selectedLabel = useMemo(
    () => entries.find((e) => e.path === lutPath)?.displayName || lutName,
    [entries, lutPath, lutName],
  );

  const availableBrands = useMemo<Array<{ brand: string; count: number }>>(() => {
    if (builtInLuts.length === 0) return [];
    const set = new Map<string, number>();
    for (const e of builtInLuts) {
      const b = getLutBrand(e.name);
      set.set(b, (set.get(b) || 0) + 1);
    }
    return [...set.entries()]
      .sort(([a], [b]) => {
        const ai = (CAMERA_BRANDS as readonly string[]).indexOf(a);
        const bi = (CAMERA_BRANDS as readonly string[]).indexOf(b);
        return (ai >= 0 ? ai : 90) - (bi >= 0 ? bi : 90);
      })
      .map(([brand, count]) => ({ brand, count }));
  }, [builtInLuts]);

  // Match the EXIF Make (e.g. "FUJIFILM", "NIKON CORPORATION") against the
  // shipped LUT brand prefixes to find the tab consistent with the camera.
  const cameraBrand = useMemo(() => {
    if (!exifMake) return null;
    const make = exifMake.toLowerCase();
    return CAMERA_BRANDS.find((brand) => make.includes(brand.toLowerCase())) ?? null;
  }, [exifMake]);

  const defaultBrand = useMemo(() => {
    const brands = new Set(availableBrands.map(({ brand }) => brand));
    if (cameraBrand && brands.has(cameraBrand)) return cameraBrand;
    return brands.has('Fuji') ? 'Fuji' : (availableBrands[0]?.brand ?? 'Fuji');
  }, [cameraBrand, availableBrands]);

  // Default the active tab to the camera's brand (else Fuji); re-syncs when
  // the user switches to an image from another camera.
  useEffect(() => {
    setActiveBrand(defaultBrand);
  }, [defaultBrand]);

  const visibleBuiltInLuts = useMemo(
    () => builtInLuts.filter((e) => getLutBrand(e.name) === activeBrand),
    [builtInLuts, activeBrand],
  );

  const renderSwatch = (entry: LutEntry) => {
    const thumb = previews[entry.path];
    const isSelected = entry.path === lutPath;
    // The brand filter bar above already identifies the group; strip the
    // camera-brand prefix so the swatch just reads "ST" / "PROVIA" / "Standard".
    const displayName = entry.displayName || entry.name;
    const locked = isLocked(entry);
    return (
      <button
        key={entry.path}
        onMouseEnter={() => handleSwatchHover(entry)}
        onMouseLeave={hoverPreview.leave}
        onClick={() => handleSwatchClick(entry)}
        onContextMenu={entry.isBuiltIn ? undefined : (e) => handleContextMenu(e, entry)}
        aria-disabled={locked}
        className={`relative aspect-square rounded-md overflow-hidden bg-bg-tertiary border-2 transition-colors ${
          isSelected
            ? 'border-accent'
            : locked
              ? 'border-transparent opacity-40 cursor-not-allowed'
              : 'border-transparent hover:border-surface'
        }`}
        data-tooltip={locked ? t('ui.lut.cameraLut') : entry.name}
      >
        {isLoadingPreviews && thumb === undefined ? (
          <div className="w-full h-full animate-pulse bg-surface" />
        ) : thumb ? (
          <img src={thumb} alt={displayName} className="w-full h-full object-cover" draggable={false} />
        ) : (
          <div className="w-full h-full flex items-center justify-center text-text-secondary">
            <ImageOff size={18} />
          </div>
        )}
        <span className="absolute inset-x-0 bottom-0 px-1 py-0.5 text-[10px] text-white bg-black/60 truncate text-left">
          {displayName}
        </span>
      </button>
    );
  };

  return (
    <div className="mb-2">
      <div className="flex justify-between items-center">
        <span className="text-sm font-medium text-text-secondary select-none">{t('ui.lut.label')}</span>
        <div className="flex items-center gap-1">
          {lutName && (
            <button
              onClick={onClear}
              className="flex items-center justify-center p-0.5 rounded-full bg-bg-tertiary hover:bg-surface text-text-secondary hover:text-text-primary transition-colors"
              data-tooltip={t('ui.lut.clearLut')}
            >
              <X size={14} />
            </button>
          )}
          <button
            onClick={() => setIsExpanded((value) => !value)}
            className="flex items-center gap-1 text-sm text-text-secondary select-none cursor-pointer hover:text-accent transition-colors"
            data-tooltip={lutName || t('ui.lut.selectLutFile')}
          >
            <span className="truncate max-w-35 text-right">{selectedLabel || t('ui.lut.select')}</span>
            <ChevronDown size={16} className={`transition-transform duration-200 ${isExpanded ? 'rotate-180' : ''}`} />
          </button>
        </div>
      </div>

      <AnimatePresence initial={false}>
        {lutName && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.2, ease: 'easeInOut' }}
            className="overflow-hidden"
          >
            <div className="mt-3">
              <Slider
                label={t('ui.lut.intensity')}
                min={0}
                max={100}
                step={1}
                value={lutIntensity}
                defaultValue={100}
                onChange={(e) => onIntensityChange(Number(e.target.value))}
                onDragStateChange={onDragStateChange}
                fillOrigin="min"
              />
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      <AnimatePresence initial={false}>
        {isExpanded && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.25, ease: 'easeInOut' }}
            className="overflow-hidden"
          >
            <div className={`${lutName ? '' : 'mt-3'} pb-1 space-y-4`}>
              {builtInLuts.length > 0 && (
                <div>
                  {availableBrands.length > 1 && (
                    <div
                      className="flex gap-1.5 overflow-x-auto custom-scrollbar pb-2 mb-1"
                      style={{ scrollbarWidth: 'none' }}
                    >
                      {availableBrands.map(({ brand, count }) => (
                        <button
                          key={brand}
                          onClick={() => setActiveBrand(brand)}
                          className={clsx(
                            'shrink-0 px-2.5 py-1 rounded-full text-xs font-medium whitespace-nowrap transition-colors',
                            activeBrand === brand
                              ? 'bg-accent text-button-text'
                              : 'bg-surface text-text-secondary hover:text-text-primary',
                          )}
                        >
                          {brand} ({count})
                        </button>
                      ))}
                    </div>
                  )}
                  <div className="grid grid-cols-2 gap-2">{visibleBuiltInLuts.map(renderSwatch)}</div>
                </div>
              )}

              {/* Custom LUT import is unavailable on OHOS for now: the FileKit
                  bridge path is unverified, so every import entry point is
                  simply not rendered there (docs/porting/HARMONYOS_PORTING.md). With no
                  custom LUTs to show either, the whole section hides. */}
              {(customLuts.length > 0 || canImportLuts) && (
                <div>
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-sm font-medium text-text-secondary select-none">
                      {t('ui.lut.customLuts')}
                    </span>
                    {customLuts.length > 0 && canImportLuts && (
                      <button
                        onClick={handleImport}
                        className="text-xs text-text-secondary hover:text-accent flex items-center gap-1 transition-colors"
                        data-tooltip={t('ui.lut.import')}
                      >
                        <Upload size={12} />
                        {t('ui.lut.import')}
                      </button>
                    )}
                  </div>

                  {customLuts.length === 0 ? (
                    <button
                      onClick={handleImport}
                      className="w-full flex items-center justify-center gap-1.5 py-4 rounded-md bg-bg-tertiary hover:bg-surface border-2 border-dashed border-text-secondary/20 hover:border-text-secondary/40 text-sm text-text-primary transition-colors cursor-pointer"
                    >
                      <Upload size={16} />
                      {t('ui.lut.import')}
                    </button>
                  ) : (
                    <div className="grid grid-cols-2 gap-2">
                      {customLuts.map(renderSwatch)}

                      {canImportLuts && (
                        <button
                          onClick={handleImport}
                          className="aspect-square rounded-md bg-bg-tertiary border-2 border-dashed border-text-secondary/25 hover:border-accent flex items-center justify-center text-text-secondary hover:text-text-primary transition-all duration-150 cursor-pointer"
                          data-tooltip={t('ui.lut.import')}
                        >
                          <Upload size={18} />
                        </button>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
