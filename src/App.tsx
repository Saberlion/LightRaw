import {
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
  useState,
  useEffect,
  useCallback,
  useRef,
  useMemo,
  lazy,
  Suspense,
  useLayoutEffect,
} from 'react';
import { createPortal } from 'react-dom';
import { AnimatePresence, motion } from 'framer-motion';
import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { getCurrentWindow } from '@tauri-apps/api/window';
import { ToastContainer, toast, Slide } from 'react-toastify';
import {
  DndContext,
  DragOverlay,
  MouseSensor,
  TouchSensor,
  useSensor,
  useSensors,
  MeasuringStrategy,
} from '@dnd-kit/core';
import clsx from 'clsx';

import TitleBar from './window/TitleBar';
import FolderTree from './components/panel/right/FolderTree';
import SettingsPanel from './components/panel/SettingsPanel';
import SidePanelArea from './components/panel/SidePanelArea';
import GlobalTooltip from './components/ui/GlobalTooltip';
import AppModals from './components/modals/AppModals';
import AgreementGate, { AGREEMENT_VERSION } from './components/AgreementGate';

import { PANEL_ICONS } from './components/panel/PanelSwitcher';
import DockedFilmstrip from './components/panel/DockedFilmstrip';
import { ToolTileOverlay } from './components/ui/ToolTile';
import { getDropPlacement, layoutCollisionDetection, type LayoutDropData } from './utils/layoutDrop';
import AdjustmentSliderResetProvider from './components/adjustments/AdjustmentSliderResetProvider';
import LookSliderKeyframes from './components/video/inspector/LookSliderKeyframes';
import HistoryPanel from './components/panel/right/HistoryPanel';
import ProjectPanel from './components/video/ProjectPanel';
import InspectorPanel from './components/video/inspector/InspectorPanel';
import EffectsPanel from './components/video/EffectsPanel';
import CaptionsPanel from './components/video/CaptionsPanel';
import MixerPanel from './components/video/MixerPanel';
import LookPanelFrame from './components/video/LookPanelFrame';
import {
  TimelineDragOverlay,
  draggedPaths,
  dropEffectOnTimeline,
  dropMediaOnTimeline,
} from './components/video/timeline/drop';
import type { VideoDragData } from './components/video/EffectsPanel';
import {
  BIN_DRAG,
  FileDropTarget,
  ProjectThumbnails,
  dropOnProject,
  projectCloseGuard,
  useVideoKind,
} from './store/videoIntegration';

// Layout-exclusive subtrees load on demand (2026-12-03 bundle split, skill
// rule bundle-conditional): a phone never parses the desktop panels and a
// desktop never parses the phone shell/sheets. Each lazy chunk resolves from
// local assets in milliseconds; Suspense fallbacks keep chrome stable.
const Controls = lazy(() => import('./components/panel/right/ControlsPanel'));
const MetadataPanel = lazy(() => import('./components/panel/right/MetadataPanel'));
const CropPanel = lazy(() => import('./components/panel/right/CropPanel'));
const MasksPanel = lazy(() => import('./components/panel/right/MasksPanel'));
const AIPanel = lazy(() => import('./components/panel/right/AIPanel'));
const PresetsPanel = lazy(() => import('./components/panel/right/PresetsPanel'));
const LutPanel = lazy(() => import('./components/panel/right/LutPanel'));
const TetheringPanel = lazy(() => import('./components/panel/right/TetheringPanel'));
const ExportPanel = lazy(() => import('./components/panel/right/ExportPanel'));
const PhoneTabShell = lazy(() => import('./components/phone/PhoneTabShell'));
const PhoneExportSheet = lazy(() => import('./components/phone/panels/PhoneExportSheet'));
const PhoneSettings = lazy(() => import('./components/phone/panels/PhoneSettings'));

import EditorView from './components/views/EditorView';
import LibraryView from './components/views/LibraryView';

import { ContextMenuProvider } from './context/ContextMenuContext';
import { useSettingsStore } from './store/useSettingsStore';
import {
  DEFAULT_BOTTOM_PANEL_HEIGHT,
  DEFAULT_PANEL_WIDTH,
  isPortraitLayout,
  MAX_PANEL_WIDTH,
  MAX_TIMELINE_SHARE,
  defaultTimelineHeight,
  getReopenedPanelWidth,
  usableActivePanel,
  useUIStore,
} from './store/useUIStore';
import { findAlbum, useLibraryStore } from './store/useLibraryStore';
import { canvasToolState, useEditorStore } from './store/useEditorStore';
import { useProcessStore } from './store/useProcessStore';
import { useShallow } from 'zustand/react/shallow';

import { requestThumbnails } from './utils/thumbnails';
import { ImageDimensions } from './hooks/useImageRenderSize';
import { useKeyboardShortcuts } from './hooks/useKeyboardShortcuts';
import { useTauriListeners } from './hooks/useTauriListeners';
import { useFileOperations } from './hooks/useFileOperations';
import { useAppContextMenus } from './hooks/useAppContextMenus';
import { useSortedLibrary } from './hooks/useSortedLibrary';
import { useImagePreloader } from './hooks/useImagePreloader';
import { useAppNavigation } from './hooks/useAppNavigation';
import { useExternalEditSession } from './hooks/useExternalEditSession';
import { useOhosKeepScreenOn } from './hooks/useOhosKeepScreenOn';
import { useSafeAreaInsets } from './hooks/useSafeAreaInsets';
import ExternalEditBar from './components/panel/ExternalEditBar';
import { Status } from './types/export';

import { useEditorActions } from './hooks/useEditorActions';
import { useLibraryActions } from './hooks/useLibraryActions';
import { useProductivityActions } from './hooks/useProductivityActions';

import { useAppInitialization } from './hooks/useAppInitialization';
import { useUserActivity } from './hooks/useUserActivity';
import { useAndroidBackHandler } from './hooks/useAndroidBackHandler';
import './i18n';

import { Invokes } from './types/invokes';
import { ImageFile, SortDirection } from './types/library';
import { LibraryViewMode, ThumbnailSize, ThumbnailAspectRatio } from './types/settings';
import { LayoutMode, Panel, PanelRegion } from './types/ui';

import ImageProcessingManager from './components/managers/ImageProcessingManager';
import ImageLoaderManager from './components/managers/ImageLoaderManager';
import { isImmichAlbumId } from './utils/immichApi';
import { isLightThemeId } from './utils/themes';
import { guardWindowClose, watchWindowClose } from './utils/windowClose';
import { loadFolderChildren } from './utils/libraryOps';
import { MODAL_ROOT_ID } from './utils/modalRoot';
import { useImmichEvents } from './hooks/useImmichEvents';
import { useLibraryNavigator } from './hooks/useLibraryNavigator';
import LibraryFileDrop, { photoAtPoint } from './components/panel/right/LibraryFileDrop';
import { dropNavigatorItem, dropPhotosOnNavigator, isNavigatorDrag } from './components/panel/right/navigatorDrag';
import { isLibraryViewId, isPathsViewId } from './store/useNavigatorStore';
import { setFolderOpener } from './store/useOrganizeStore';

const DND_MEASURING = { droppable: { strategy: MeasuringStrategy.Always } };
const LAYOUT_SENSOR_OPTIONS = { activationConstraint: { distance: 5 } };
const FOLDER_TREE_STYLE = { width: '100%', height: '100%' };

const pointerOf = (event: Event | null) => {
  const source = event as (Partial<PointerEvent> & { touches?: TouchList }) | null;
  const x = source?.clientX ?? source?.touches?.[0]?.clientX;
  const y = source?.clientY ?? source?.touches?.[0]?.clientY;
  return x === undefined || y === undefined ? null : { x, y };
};

type Point = { x: number; y: number };

type Grab = Point & { fx: number; fy: number };

const grabOf = (e: { activatorEvent: Event | null; active: { rect: { current: { initial: DOMRect | null } } } }) => {
  const start = pointerOf(e.activatorEvent);
  const rect = e.active.rect.current.initial;
  if (!start) return null;
  const share = (offset: number, length: number) => (length > 0 ? Math.min(1, Math.max(0, offset / length)) : 0.5);
  return {
    ...start,
    fx: rect ? share(start.x - rect.left, rect.width) : 0.5,
    fy: rect ? share(start.y - rect.top, rect.height) : 0.5,
  };
};

let lastPointer: Point | null = null;

const trackPointer = (event: PointerEvent) => {
  lastPointer = { x: event.clientX, y: event.clientY };
};

const dropPoint = (e: { activatorEvent: Event | null; delta: Point }): Point => {
  if (lastPointer) return lastPointer;
  const start = pointerOf(e.activatorEvent) ?? { x: 0, y: 0 };
  return { x: start.x + e.delta.x, y: start.y + e.delta.y };
};

function CursorChip({ grab, children }: { grab: Grab | null; children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const node = ref.current;
    if (!node) return;
    const fx = grab?.fx ?? 0.5;
    const fy = grab?.fy ?? 0.5;
    const place = (x: number, y: number) => {
      node.style.transform = `translate3d(${x - fx * node.offsetWidth}px, ${y - fy * node.offsetHeight}px, 0)`;
    };
    place(lastPointer?.x ?? grab?.x ?? -9999, lastPointer?.y ?? grab?.y ?? -9999);
    const follow = (event: PointerEvent) => place(event.clientX, event.clientY);
    window.addEventListener('pointermove', follow, true);
    return () => window.removeEventListener('pointermove', follow, true);
  }, [grab]);
  return createPortal(
    <div ref={ref} className="fixed left-0 top-0 z-[999] pointer-events-none">
      {children}
    </div>,
    document.body,
  );
}

function DragChip({ children }: { children: ReactNode }) {
  return (
    <motion.div
      initial={{ opacity: 0, scale: 0.92 }}
      animate={{ opacity: 1, scale: 1 }}
      transition={{ duration: 0.12, ease: 'easeOut' }}
      style={{ transformOrigin: 'center' }}
    >
      {children}
    </motion.div>
  );
}

function ImageDragOverlayNode({ activeItem }: { activeItem: { path: string; paths: string[] } }) {
  const url = useProcessStore.getState().thumbnails[activeItem.path];
  const count = activeItem.paths.length;

  return (
    <DragChip>
      <div className="relative w-18 h-18">
        {count > 1 && (
          <div className="absolute inset-0 translate-x-1 -translate-y-1 rounded-lg bg-surface ring-1 ring-border-color/60 shadow-lg" />
        )}
        <div className="absolute inset-0 rounded-lg shadow-xl ring-2 ring-accent bg-surface overflow-hidden">
          {url && <img src={url} className="w-full h-full object-cover" />}
        </div>
        {count > 1 && (
          <div className="absolute -top-2 -right-2 min-w-5 h-5 px-1.5 flex items-center justify-center bg-accent text-button-text text-[11px] font-semibold rounded-full shadow-md">
            {count}
          </div>
        )}
      </div>
    </DragChip>
  );
}

function App() {
  const [activeImageDragItem, setActiveImageDragItem] = useState<{ path: string; paths: string[] } | null>(null);
  const [activeChipDrag, setActiveChipDrag] = useState<
    (Pick<VideoDragData, 'label' | 'icon'> & { tile: boolean }) | null
  >(null);
  const [dragGrab, setDragGrab] = useState<Grab | null>(null);

  const { appSettings, theme, isSystemDark, osPlatform, isOhos, isOhosKnown, ohosDeviceType, handleSettingsChange } =
    useSettingsStore(
      useShallow((state) => ({
        appSettings: state.appSettings,
        theme: state.theme,
        isSystemDark: state.isSystemDark,
        osPlatform: state.osPlatform,
        isOhos: state.isOhos,
        isOhosKnown: state.isOhosKnown,
        ohosDeviceType: state.ohosDeviceType,
        handleSettingsChange: state.handleSettingsChange,
      })),
    );

  const {
    activeView,
    isFullScreen,
    isWindowFullScreen,
    isInstantTransition,
    isLayoutReady,
    uiVisibility,
    leftPanelWidth,
    rightPanelWidth,
    compactEditorPanelHeightOverride,
    activePanel,
    activeLayoutDragItem,
    isSettingsOpen,
    phoneSheet,
    setUI,
    setLayoutDragItem,
    dropPanel,
    dockFilmstripToBottom,
  } = useUIStore(
    useShallow((state) => ({
      activeView: state.activeView,
      isFullScreen: state.isFullScreen,
      isWindowFullScreen: state.isWindowFullScreen,
      isInstantTransition: state.isInstantTransition,
      isLayoutReady: state.isLayoutReady,
      uiVisibility: state.uiVisibility,
      leftPanelWidth: state.leftPanelWidth,
      rightPanelWidth: state.rightPanelWidth,
      compactEditorPanelHeightOverride: state.compactEditorPanelHeightOverride,
      activePanel: usableActivePanel(state),
      activeLayoutDragItem: state.activeLayoutDragItem,
      isSettingsOpen: state.isSettingsOpen,
      phoneSheet: state.phoneSheet,
      setUI: state.setUI,
      setLayoutDragItem: state.setLayoutDragItem,
      dropPanel: state.dropPanel,
      dockFilmstripToBottom: state.dockFilmstripToBottom,
    })),
  );

  const { rootPaths, multiSelectedPaths } = useLibraryStore(
    useShallow((state) => ({
      rootPaths: state.rootPaths,
      multiSelectedPaths: state.multiSelectedPaths,
    })),
  );

  const { selectedImage, activeMaskContainerId, activeAiPatchContainerId, wgpuPhase, setEditor } = useEditorStore(
    useShallow((state) => ({
      selectedImage: state.selectedImage,
      activeMaskContainerId: state.activeMaskContainerId,
      activeAiPatchContainerId: state.activeAiPatchContainerId,
      wgpuPhase: state.wgpuPhase,
      setEditor: state.setEditor,
    })),
  );

  const { exportState, setExportState } = useProcessStore(
    useShallow((state) => ({
      exportState: state.exportState,
      setExportState: state.setExportState,
    })),
  );

  const defaultThumbnailSize =
    osPlatform === 'android' || (isOhos && ohosDeviceType === 'phone') ? ThumbnailSize.Small : ThumbnailSize.Medium;
  // CamRAW-style phone grid: Small (160px) gives two columns on the 366px
  // viewport; the desktop default Medium (240px) would fit only one.
  const defaultLibraryViewMode = osPlatform === 'android' ? LibraryViewMode.Recursive : LibraryViewMode.Flat;

  const selectedImagePathRef = useRef<string | null>(null);
  useEffect(() => {
    selectedImagePathRef.current = selectedImage?.path ?? null;
  }, [selectedImage?.path]);

  const prevAdjustmentsRef = useRef<any>(null);

  const [viewportSize, setViewportSize] = useState<ImageDimensions>(() => {
    if (typeof window === 'undefined') {
      return { width: 0, height: 0 };
    }

    return {
      width: Math.round(window.visualViewport?.width ?? window.innerWidth),
      height: Math.round(window.visualViewport?.height ?? window.innerHeight),
    };
  });

  const isBackendReadyRef = useRef(true);
  const previewJobIdRef = useRef<number>(0);
  const latestRenderedJobIdRef = useRef<number>(0);
  const currentResRef = useRef<number>(1280);
  const cachedEditStateRef = useRef<any | null>(null);

  const [libraryViewMode, setLibraryViewMode] = useState<LibraryViewMode>(defaultLibraryViewMode);
  const [isResizing, setIsResizing] = useState(false);
  const [thumbnailSize, setThumbnailSize] = useState(defaultThumbnailSize);
  const [thumbnailAspectRatio, setThumbnailAspectRatio] = useState(ThumbnailAspectRatio.Contain);

  const transformWrapperRef = useRef<any>(null);
  const wgpuBackgroundRef = useRef<HTMLDivElement>(null);
  const preloadedDataRef = useRef<{
    trees?: Promise<any>;
    images?: Promise<ImageFile[]>;
    rootPaths?: string[];
    currentPath?: string;
  }>({});

  useAppInitialization({
    preloadedDataRef,
    thumbnailSize,
    setThumbnailSize,
    thumbnailAspectRatio,
    setThumbnailAspectRatio,
    libraryViewMode,
    setLibraryViewMode,
  });

  useOhosKeepScreenOn();
  useSafeAreaInsets();

  const isAndroid = osPlatform === 'android';
  // OpenHarmony form factor: tablets are touch-first and keep the desktop
  // three-column layout out of the way (rail + drawer); 2in1 keeps desktop.
  // Phones reuse the Android phone rules (compact bottom sheet in portrait,
  // wide in landscape, full only on a genuinely desktop-sized viewport).
  const isOhosTablet = isOhos && ohosDeviceType === 'tablet';
  const isOhosPhone = isOhos && ohosDeviceType === 'phone';
  const isTouchUi = isAndroid || isOhosTablet || isOhosPhone;
  const COMPACT_EDITOR_MAX_WIDTH = 900;
  const ANDROID_COMPACT_MAX_WIDTH = 600;
  const ANDROID_FULL_MIN_WIDTH = 1000;

  const isPortraitViewport = viewportSize.width > 0 && viewportSize.height > viewportSize.width;

  const usePhoneLayout = isAndroid || isOhosPhone;
  const layoutMode: LayoutMode = usePhoneLayout
    ? viewportSize.width >= ANDROID_FULL_MIN_WIDTH
      ? 'full'
      : isPortraitViewport && viewportSize.width < ANDROID_COMPACT_MAX_WIDTH
        ? 'compact'
        : 'wide'
    : isOhosTablet
      ? // A pad gives the canvas priority: icon rail + panel drawer, and only a
        // genuinely narrow window (split screen / free window) drops to the
        // phone-style bottom sheet.
        viewportSize.width > 0 && viewportSize.width < 700
        ? 'compact'
        : 'wide'
      : isPortraitViewport && viewportSize.width > 0 && viewportSize.width <= COMPACT_EDITOR_MAX_WIDTH
        ? 'compact'
        : 'full';

  const useCompactPanels = layoutMode === 'compact';
  const useWidePanels = layoutMode === 'wide';
  const portraitLayout = useUIStore(isPortraitLayout);
  const videoKind = useVideoKind();
  const compactEditorPanelMinHeight = 220;
  const compactEditorPanelMaxHeight =
    viewportSize.height > 0
      ? Math.max(compactEditorPanelMinHeight, Math.min(Math.round(viewportSize.height * 0.85), 850))
      : 520;

  // Publish the bucket so consumers outside the React tree of the layout
  // (the OHOS back-gesture chain) can tell whether the phone inspector is
  // actually on screen, instead of re-deriving these breakpoint rules.
  useEffect(() => {
    if (useUIStore.getState().layoutMode !== layoutMode) setUI({ layoutMode });
  }, [layoutMode, setUI]);
  // Phone tab shell (docs/porting/HARMONYOS_PHONE_LAYOUT.md §3): only the OHOS phone
  // in its compact (portrait) layout gets the bottom tab navigation. Android
  // keeps its existing phone layout for now; landscape crosses 600px into
  // wide mode and drops the shell for the larger canvas.
  const usePhoneTabShell = isOhosPhone && useCompactPanels;

  // Tethering backend capability (fifth "connect" tab, OHOS_USB_TETHERING_PLAN
  // §4.4). is_tethering_supported is a compile-time constant on the Rust side,
  // so this is a single cheap invoke cached for the app lifetime.
  const [tetheringSupported, setTetheringSupported] = useState(false);
  useEffect(() => {
    invoke<boolean>(Invokes.IsTetheringSupported)
      .then(setTetheringSupported)
      .catch(() => setTetheringSupported(false));
  }, []);

  // The phone gallery renders CamRAW-style date sections, which only read
  // correctly over a date-sorted list — default the library sort to capture
  // date (newest first) once when the shell activates and the sort is still
  // the pristine default. The user can still change it from the view options;
  // any non-date sort simply drops the headers.
  useEffect(() => {
    if (!usePhoneTabShell) return;
    const { sortCriteria, setSortCriteria } = useLibraryStore.getState();
    if (sortCriteria.key === 'name' && sortCriteria.order === SortDirection.Ascending) {
      setSortCriteria({ key: 'date_taken', order: SortDirection.Descending });
    }
  }, [usePhoneTabShell]);

  // Touch tablets start with the adjustments rail collapsed so the canvas gets
  // the whole width; tapping a rail icon slides the panel out (SidePanelArea).
  const tabletPanelDefaultsAppliedRef = useRef(false);
  useEffect(() => {
    if (!isOhosTablet || tabletPanelDefaultsAppliedRef.current) return;
    tabletPanelDefaultsAppliedRef.current = true;
    setUI((state) => ({
      uiVisibility: { ...state.uiVisibility, rightPanel: false },
    }));
  }, [isOhosTablet, setUI]);

  // One line per form-factor/layout transition in the OHOS log, so the
  // tablet-vs-desktop routing is auditable on device (no devtools there).
  const lastLayoutLogRef = useRef('');
  useEffect(() => {
    if (!isOhos) return;
    const key = `${ohosDeviceType ?? 'pending'}:${layoutMode}`;
    if (lastLayoutLogRef.current === key) return;
    lastLayoutLogRef.current = key;
    console.info(
      `[ohos-layout] deviceType=${ohosDeviceType ?? 'pending'} mode=${layoutMode} viewport=${viewportSize.width}x${viewportSize.height} touchUi=${isTouchUi} hoverNone=${window.matchMedia('(hover: none)').matches} coarsePointer=${window.matchMedia('(pointer: coarse)').matches}`,
    );
  }, [isOhos, ohosDeviceType, layoutMode, isTouchUi, viewportSize.width, viewportSize.height]);

  const getDynamicCompactPanelHeight = () => {
    const { originalSize, adjustments } = useEditorStore.getState();
    const halfScreenHeight = viewportSize.height > 0 ? Math.round(viewportSize.height * 0.5) : 340;

    if (
      activeView !== 'editor' ||
      !selectedImage ||
      originalSize.width === 0 ||
      originalSize.height === 0 ||
      viewportSize.width === 0
    ) {
      return halfScreenHeight;
    }
    let effectiveRatio = originalSize.width / originalSize.height;
    const orientationSteps = adjustments?.orientationSteps || 0;
    if (orientationSteps % 2 !== 0) {
      effectiveRatio = originalSize.height / originalSize.width;
    }
    if (adjustments?.aspectRatio && adjustments.aspectRatio > 0) {
      effectiveRatio = adjustments.aspectRatio;
    }
    const desiredImageHeight = viewportSize.width / effectiveRatio;
    const topUiEstimation = !appSettings?.decorations && !isWindowFullScreen ? 110 : 60;
    const totalDesiredTopHeight = desiredImageHeight + topUiEstimation;
    const calculatedBottomHeight = Math.round(viewportSize.height - totalDesiredTopHeight);
    return Math.max(halfScreenHeight, calculatedBottomHeight);
  };

  const compactEditorPanelDefaultHeight = getDynamicCompactPanelHeight();
  const compactEditorPanelHeight = Math.max(
    compactEditorPanelMinHeight,
    Math.min(compactEditorPanelHeightOverride ?? compactEditorPanelDefaultHeight, compactEditorPanelMaxHeight),
  );
  const compactEditorPanelCollapsedHeight = 96;
  const timelineMaxHeight = Math.round(viewportSize.height * MAX_TIMELINE_SHARE);

  const { handleCopyAdjustments, handlePasteAdjustments, handleResetAdjustments, handleZoomChange } =
    useEditorActions();

  const navigationRefs = useMemo(
    () => ({
      transformWrapperRef,
      preloadedDataRef,
      cachedEditStateRef,
      selectedImagePathRef,
      isBackendReadyRef,
      latestRenderedJobIdRef,
      previewJobIdRef,
      currentResRef,
      prevAdjustmentsRef,
    }),
    [],
  );

  // Late-bound handleImportClick for useAppNavigation (see AppNavigationProps):
  // useFileOperations runs after useAppNavigation (it needs handleSelectSubfolder)
  // while the splash's handleOpenFolder needs the importer - the ref breaks the cycle.
  const importFilesRef = useRef<((targetPath: string, source?: 'files' | 'album') => Promise<void>) | null>(null);

  const {
    handleGoHome,
    handleBackToLibrary,
    handleImageSelect,
    handleSelectSubfolder,
    handleSelectAlbum,
    handleOpenFolder,
    handleOpenContainingFolder,
    handleNavBack,
    handleNavForward,
    handleContinueSession,
  } = useAppNavigation({
    importFilesRef,
    refs: navigationRefs,
  });

  const {
    externalEditSession,
    isFinishing: isExternalEditFinishing,
    finishExternalEdit,
  } = useExternalEditSession(handleImageSelect, handleOpenContainingFolder, handleSelectAlbum);

  const {
    handleRate,
    handleClearSelection,
    handleLibraryImageSingleClick,
    handleImageClick,
    handleSetFlag,
    refreshAllFolderTrees,
    handleTogglePinFolder,
    handleCreateAlbumItem,
    handleRenameAlbumItem,
  } = useLibraryActions(handleImageSelect);

  useEffect(() => {
    const { setImageSelectHandler } = useUIStore.getState();
    setImageSelectHandler(handleImageSelect);
    return () => setImageSelectHandler(null);
  }, [handleImageSelect]);

  const { displayList: sortedImageList, badges: groupBadgeInfo, total: unfilteredCount } = useSortedLibrary();
  useImagePreloader(sortedImageList);

  const handleLibraryRefresh = useCallback(async () => {
    const { currentFolderPath, activeAlbumId, albumTree } = useLibraryStore.getState();
    if (currentFolderPath) {
      if (currentFolderPath.startsWith('Album: ')) {
        if (activeAlbumId) {
          const album = findAlbum(albumTree, activeAlbumId);
          const shownName = currentFolderPath.slice('Album: '.length);
          if (album)
            await handleSelectAlbum(album.id, album.kind === 'quick' ? shownName : album.name, album.images, true);
          else if (isImmichAlbumId(activeAlbumId) || isLibraryViewId(activeAlbumId))
            await handleSelectAlbum(activeAlbumId, shownName, [], true);
          else if (isPathsViewId(activeAlbumId))
            await handleSelectAlbum(
              activeAlbumId,
              shownName,
              useLibraryStore.getState().imageList.map((image) => image.path),
              true,
            );
        }
      } else {
        await handleSelectSubfolder(currentFolderPath, false, undefined, false, true);
      }
    }
  }, [handleSelectSubfolder, handleSelectAlbum]);

  useEffect(() => {
    const { setLibraryRefreshHandler } = useUIStore.getState();
    setLibraryRefreshHandler(handleLibraryRefresh);
    return () => setLibraryRefreshHandler(null);
  }, [handleLibraryRefresh]);

  const {
    executeDelete,
    handleDeleteSelected,
    handleDeleteRejected,
    handleCreateFolder,
    handleRenameFolder,
    handleSaveRename,
    handleRenameFiles,
    handleStartImport,
    handleImportClick,
    handlePasteFiles,
  } = useFileOperations(
    handleLibraryRefresh,
    refreshAllFolderTrees,
    handleImageSelect,
    handleBackToLibrary,
    sortedImageList,
  );

  useEffect(() => {
    importFilesRef.current = handleImportClick;
  }, [handleImportClick]);

  const { handleMergeSettingsChange, handleSaveCollage, handleSaveMerge, handleStartMerge } =
    useProductivityActions(handleLibraryRefresh);

  const {
    handleEditorContextMenu,
    handleThumbnailContextMenu,
    handleFolderTreeContextMenu,
    handleAlbumTreeContextMenu,
    handleMainLibraryContextMenu,
    handleFolderDrop,
  } = useAppContextMenus({
    handleImageSelect,
    handleBackToLibrary,
    handleLibraryRefresh,
    handleRenameFiles,
    handleImportClick,
    refreshAllFolderTrees,
    refreshImageList: handleLibraryRefresh,
    executeDelete,
    handleDeleteRejected,
    handleTogglePinFolder,
  });

  useImmichEvents(handleLibraryRefresh);

  useTauriListeners({
    refreshAllFolderTrees,
    handleSelectSubfolder,
    refreshImageList: handleLibraryRefresh,
    prevAdjustmentsRef,
  });

  useAndroidBackHandler();
  useUserActivity();

  useKeyboardShortcuts({
    sortedImageList,
    handleBackToLibrary,
    handleDeleteSelected,
    handleDeleteRejected,
    handleGoHome,
    handleImageSelect,
    handlePasteFiles,
    handleZoomChange,
  });

  useEffect(() => {
    if (typeof window === 'undefined') return;

    const updateViewportSize = () => {
      const nextViewportSize = {
        width: Math.round(window.visualViewport?.width ?? window.innerWidth),
        height: Math.round(window.visualViewport?.height ?? window.innerHeight),
      };

      setViewportSize((prev) =>
        prev.width === nextViewportSize.width && prev.height === nextViewportSize.height ? prev : nextViewportSize,
      );
    };

    updateViewportSize();

    window.addEventListener('resize', updateViewportSize);
    window.addEventListener('orientationchange', updateViewportSize);
    window.visualViewport?.addEventListener('resize', updateViewportSize);

    return () => {
      window.removeEventListener('resize', updateViewportSize);
      window.removeEventListener('orientationchange', updateViewportSize);
      window.visualViewport?.removeEventListener('resize', updateViewportSize);
    };
  }, []);

  useEffect(() => {
    const handleGlobalContextMenu = (event: MouseEvent) => {
      event.preventDefault();
    };
    window.addEventListener('contextmenu', handleGlobalContextMenu);
    return () => window.removeEventListener('contextmenu', handleGlobalContextMenu);
  }, []);

  // Shared helper: resolves Theme.System (the default) through the OS color
  // scheme. The previous inline id list misread 'system' as dark, so the
  // 'light'/'dark' hint handed to children disagreed with the palette the
  // theme hook actually applied.
  const isLightTheme = useMemo(() => isLightThemeId(theme, isSystemDark), [theme, isSystemDark]);

  useEffect(() => {
    if (
      (activePanel !== Panel.Masks || !activeMaskContainerId) &&
      (activePanel !== Panel.Ai || !activeAiPatchContainerId)
    ) {
      setEditor({ isMaskControlHovered: false });
    }
  }, [activePanel, activeMaskContainerId, activeAiPatchContainerId, setEditor]);

  useEffect(() => {
    setEditor({
      ...canvasToolState(),
      isStraightenActive: false,
      isGuidedPerspectiveActive: false,
      activeMaskId: null,
      activeAiSubMaskId: null,
    });
  }, [activePanel, activeView, setEditor]);

  useEffect(() => {
    // OHOS: generative replace (ai-connector backend) is desktop-only
    // (docs/porting/HARMONYOS_PORTING.md §6.32) — no connector address can be
    // configured, so skip the status polling and its event listener entirely.
    if (isOhos) return;
    const unlisten = listen('ai-connector-status-update', (event: any) => {
      setEditor({ isAIConnectorConnected: event.payload.connected });
    });
    invoke(Invokes.CheckAIConnectorStatus);
    const interval = setInterval(() => invoke(Invokes.CheckAIConnectorStatus), 10000);
    return () => {
      clearInterval(interval);
      unlisten.then((f) => f());
    };
  }, [setEditor, isOhos]);

  const createResizeHandler = (stateKey: string, startSize: number) => (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    e.preventDefault();
    e.stopPropagation();
    setIsResizing(true);

    const pointerId = e.pointerId;
    const target = e.currentTarget;
    const startX = e.clientX;
    const startY = e.clientY;

    const previousTouchAction = document.documentElement.style.touchAction;
    const previousUserSelect = document.documentElement.style.userSelect;

    target.setPointerCapture?.(pointerId);
    document.documentElement.style.touchAction = 'none';
    document.documentElement.style.userSelect = 'none';

    const doDrag = (moveEvent: PointerEvent) => {
      if (moveEvent.pointerId !== pointerId) return;
      moveEvent.preventDefault();

      if (stateKey === 'left') {
        let w = startSize + (moveEvent.clientX - startX);
        if (w < 200) {
          setUI((state) => ({ uiVisibility: { ...state.uiVisibility, leftPanel: false } }));
        } else {
          w = Math.min(w, MAX_PANEL_WIDTH);
          setUI((state) => ({
            leftPanelWidth: Math.round(w),
            uiVisibility: { ...state.uiVisibility, leftPanel: true },
          }));
        }
      } else if (stateKey === 'right') {
        let w = startSize - (moveEvent.clientX - startX);
        if (w < 200) {
          setUI((state) => ({ uiVisibility: { ...state.uiVisibility, rightPanel: false } }));
        } else {
          w = Math.min(w, MAX_PANEL_WIDTH);
          setUI((state) => ({
            rightPanelWidth: Math.round(w),
            uiVisibility: { ...state.uiVisibility, rightPanel: true },
          }));
        }
      } else if (stateKey === 'bottom') {
        const newHeight = startSize - (moveEvent.clientY - startY);
        if (newHeight < 100) {
          setUI((state) => ({
            uiVisibility: { ...state.uiVisibility, filmstrip: false },
          }));
        } else {
          setUI((state) => ({
            bottomPanelHeight: Math.round(Math.min(newHeight, 400)),
            uiVisibility: { ...state.uiVisibility, filmstrip: true },
          }));
        }
      } else if (stateKey === 'timeline') {
        const newHeight = startSize - (moveEvent.clientY - startY);
        setUI(
          newHeight < 100
            ? { timelineCollapsed: true }
            : { timelineHeight: Math.round(Math.min(newHeight, timelineMaxHeight)), timelineCollapsed: false },
        );
      } else if (stateKey === 'compact') {
        setUI({
          compactEditorPanelHeightOverride: Math.round(
            Math.max(
              compactEditorPanelMinHeight,
              Math.min(startSize - (moveEvent.clientY - startY), compactEditorPanelMaxHeight),
            ),
          ),
        });
      }
    };

    const stopDrag = (upEvent: PointerEvent) => {
      if (upEvent.pointerId !== pointerId) return;
      if (target.hasPointerCapture?.(pointerId)) target.releasePointerCapture(pointerId);

      document.documentElement.style.cursor = '';
      document.documentElement.style.touchAction = previousTouchAction;
      document.documentElement.style.userSelect = previousUserSelect;

      window.removeEventListener('pointermove', doDrag);
      window.removeEventListener('pointerup', stopDrag);
      window.removeEventListener('pointercancel', stopDrag);
      setIsResizing(false);
    };

    document.documentElement.style.cursor = ['bottom', 'timeline', 'compact'].includes(stateKey)
      ? 'row-resize'
      : 'col-resize';

    window.addEventListener('pointermove', doDrag, { passive: false });
    window.addEventListener('pointerup', stopDrag);
    window.addEventListener('pointercancel', stopDrag);
  };

  const createResizeResetHandler = (stateKey: string) => () => {
    if (stateKey === 'left') {
      setUI((state) => ({
        leftPanelWidth: DEFAULT_PANEL_WIDTH,
        uiVisibility: { ...state.uiVisibility, leftPanel: true },
      }));
    } else if (stateKey === 'right') {
      setUI((state) => ({
        rightPanelWidth: DEFAULT_PANEL_WIDTH,
        uiVisibility: { ...state.uiVisibility, rightPanel: true },
      }));
    } else if (stateKey === 'bottom') {
      setUI((state) => ({
        bottomPanelHeight: DEFAULT_BOTTOM_PANEL_HEIGHT,
        uiVisibility: { ...state.uiVisibility, filmstrip: true },
      }));
    } else if (stateKey === 'timeline') {
      setUI({ timelineHeight: defaultTimelineHeight(), timelineCollapsed: false });
    } else if (stateKey === 'compact') {
      setUI({ compactEditorPanelHeightOverride: null });
    }
  };

  useEffect(() => {
    const appWindow = getCurrentWindow();
    const checkFullscreen = async () => {
      try {
        setUI({ isWindowFullScreen: await appWindow.isFullscreen() });
      } catch {
        // OpenHarmony has no window-state bridge for this query (the tao port
        // stubs it), so every resize poll would otherwise dump a rejection
        // stack into app.log; fullscreen is driven by the system there.
      }
    };
    checkFullscreen();
    const unlistenPromise = appWindow.onResized(checkFullscreen);
    return () => {
      unlistenPromise.then((unlisten: any) => unlisten());
    };
  }, [setUI]);

  useEffect(() => {
    const unguard = guardWindowClose(projectCloseGuard);
    const unlisten = watchWindowClose();
    return () => {
      unguard();
      void unlisten.then((stop) => stop());
    };
  }, []);

  const handleToggleFolder = useCallback((path: string) => {
    const expandedFolders = new Set(useLibraryStore.getState().expandedFolders);
    const isExpanding = !expandedFolders.delete(path);
    if (isExpanding) expandedFolders.add(path);
    useLibraryStore.getState().setLibrary({ expandedFolders });
    if (isExpanding) loadFolderChildren(path).catch((err) => toast.error(`Failed to load folder: ${err}`));
  }, []);

  const handleTreeSelectAlbum = useCallback(
    (id: string, name: string, images: string[], skipHistory?: boolean) =>
      handleSelectAlbum(id, name, images, false, skipHistory),
    [handleSelectAlbum],
  );

  const handleTreeFolderSelect = useCallback(
    (path: string, skipHistory?: boolean) => handleSelectSubfolder(path, false, undefined, true, false, skipHistory),
    [handleSelectSubfolder],
  );

  const handleNavigateToFolder = useCallback(
    (path: string) => handleSelectSubfolder(path, false, undefined, true),
    [handleSelectSubfolder],
  );

  useEffect(() => setFolderOpener(handleOpenContainingFolder), [handleOpenContainingFolder]);

  useLibraryNavigator({
    handleSelectAlbum: handleTreeSelectAlbum,
    handleSelectSubfolder: handleNavigateToFolder,
    refreshAllFolderTrees,
  });

  const renderAppPanelInner = useCallback(
    (panelId: Panel) => {
      switch (panelId) {
        case Panel.FolderTree:
          return (
            <FolderTree
              isResizing={isResizing}
              onContextMenu={handleFolderTreeContextMenu}
              onAlbumContextMenu={handleAlbumTreeContextMenu}
              onSelectAlbum={handleTreeSelectAlbum}
              onFolderSelect={handleTreeFolderSelect}
              onToggleFolder={handleToggleFolder}
              onOpenFolder={handleOpenFolder}
              onNavBack={handleNavBack}
              onNavForward={handleNavForward}
              style={FOLDER_TREE_STYLE}
              isInstantTransition={isInstantTransition}
            />
          );
        case Panel.Export:
          return (
            <ExportPanel
              exportState={exportState}
              multiSelectedPaths={multiSelectedPaths}
              selectedImage={selectedImage}
              setExportState={setExportState}
              appSettings={appSettings}
              onSettingsChange={handleSettingsChange}
              rootPaths={rootPaths}
              isVisible={true}
              onClose={() => setUI({ isLibraryExportPanelVisible: false })}
            />
          );
        case Panel.Adjustments:
          return (
            <LookPanelFrame>
              <AdjustmentSliderResetProvider>
                <LookSliderKeyframes>
                  <Controls />
                </LookSliderKeyframes>
              </AdjustmentSliderResetProvider>
            </LookPanelFrame>
          );
        case Panel.Metadata:
          return <MetadataPanel />;
        case Panel.Crop:
          return (
            <LookPanelFrame needs="clip">
              <AdjustmentSliderResetProvider>
                <CropPanel />
              </AdjustmentSliderResetProvider>
            </LookPanelFrame>
          );
        case Panel.Masks:
          return (
            <LookPanelFrame>
              <MasksPanel />
            </LookPanelFrame>
          );
        case Panel.Ai:
          return (
            <LookPanelFrame needs="media">
              <AIPanel />
            </LookPanelFrame>
          );
        case Panel.Lut:
          return <LutPanel />;
        case Panel.Presets:
          return (
            <LookPanelFrame browsable>
              <PresetsPanel />
            </LookPanelFrame>
          );
        case Panel.History:
          return <HistoryPanel />;
        case Panel.Tethering:
          return <TetheringPanel onLibraryRefresh={handleLibraryRefresh} onImageSelect={handleImageSelect} />;
        case Panel.MediaPool:
          return <ProjectPanel />;
        case Panel.Inspector:
          return <InspectorPanel />;
        case Panel.Effects:
          return <EffectsPanel />;
        case Panel.Captions:
          return <CaptionsPanel />;
        case Panel.Mixer:
          return <MixerPanel />;
        case Panel.Filmstrip:
          return (
            <DockedFilmstrip
              imageList={sortedImageList}
              groupBadgeInfo={groupBadgeInfo}
              onClearSelection={handleClearSelection}
              onContextMenu={handleThumbnailContextMenu}
              onEmptyAreaContextMenu={handleMainLibraryContextMenu}
              onImageSelect={handleImageClick}
              onRequestThumbnails={requestThumbnails}
              thumbnailAspectRatio={thumbnailAspectRatio}
            />
          );
        default:
          return null;
      }
    },
    [
      isResizing,
      handleFolderTreeContextMenu,
      handleAlbumTreeContextMenu,
      handleTreeSelectAlbum,
      handleTreeFolderSelect,
      handleToggleFolder,
      handleOpenFolder,
      handleNavBack,
      handleNavForward,
      setUI,
      isInstantTransition,
      exportState,
      multiSelectedPaths,
      selectedImage,
      setExportState,
      appSettings,
      handleSettingsChange,
      rootPaths,
      sortedImageList,
      handleClearSelection,
      handleThumbnailContextMenu,
      handleMainLibraryContextMenu,
      handleImageClick,
      requestThumbnails,
      thumbnailAspectRatio,
      groupBadgeInfo,
      handleBackToLibrary,
    ],
  );

  // Lazy panel chunks resolve from local assets in milliseconds; the Suspense
  // boundary keeps the panel region mounted (desktop side panel, phone sheet
  // and the inspector's inline `panel` tools all go through this wrapper).
  const renderAppPanel = useCallback(
    (panelId: Panel) => <Suspense fallback={null}>{renderAppPanelInner(panelId)}</Suspense>,
    [renderAppPanelInner],
  );

  const hasRoots = rootPaths && rootPaths.length > 0;
  const hasMainContent = hasRoots || (activeView === 'editor' && !!selectedImage);

  const shouldHideFolderTree = useCompactPanels || useWidePanels;
  const isWgpuActive =
    activeView === 'editor' && appSettings?.useWgpuRenderer !== false && !!selectedImage && wgpuPhase === 'live';
  const useMacWindowShell = osPlatform === 'macos' && !appSettings?.decorations && !isWindowFullScreen && !isFullScreen;

  // Mouse keeps the 5 px distance constraint; touch needs a short delay so a
  // drag does not hijack scrolling (dnd-kit's TouchSensor uses delay+tolerance).
  const layoutSensors = useSensors(
    useSensor(MouseSensor, LAYOUT_SENSOR_OPTIONS),
    useSensor(TouchSensor, { activationConstraint: { delay: 200, tolerance: 8 } }),
  );
  const isDndDragging = useRef(false);
  useEffect(() => {
    const keepDragEscape = (event: KeyboardEvent) => {
      if (event.code === 'Escape' && isDndDragging.current) event.stopPropagation();
    };
    document.addEventListener('keydown', keepDragEscape);
    return () => document.removeEventListener('keydown', keepDragEscape);
  }, []);
  const handleDragStart = (e: any) => {
    isDndDragging.current = true;
    lastPointer = null;
    window.addEventListener('pointermove', trackPointer, true);
    setDragGrab(grabOf(e));
    if (e.active.data.current?.type === 'layout-tab') {
      setLayoutDragItem(e.active.data.current.panel as Panel);
    } else if (String(e.active.data.current?.type).startsWith('video-') || e.active.data.current?.type === BIN_DRAG) {
      const { label, icon, type } = e.active.data.current as
        VideoDragData | { type: typeof BIN_DRAG; label: string; icon: VideoDragData['icon'] };
      setActiveChipDrag({ label, icon, tile: type !== BIN_DRAG });
    } else if (isNavigatorDrag(e.active.data.current)) {
      const { label, icon } = e.active.data.current;
      setActiveChipDrag({ label, icon, tile: false });
    } else if (e.active.data.current?.type === 'library-image') {
      const { path, paths } = e.active.data.current;
      setActiveImageDragItem({ path, paths: draggedPaths(path, paths) });
    }
  };

  const openHiddenSide = (region: PanelRegion) => {
    if (region.startsWith('left') && !uiVisibility.leftPanel) {
      setUI((state) => ({
        uiVisibility: { ...state.uiVisibility, leftPanel: true },
        leftPanelWidth: getReopenedPanelWidth(state.leftPanelWidth),
      }));
    } else if (region.startsWith('right') && !uiVisibility.rightPanel) {
      setUI((state) => ({
        uiVisibility: { ...state.uiVisibility, rightPanel: true },
        rightPanelWidth: getReopenedPanelWidth(state.rightPanelWidth),
      }));
    }
  };

  const resetDragState = () => {
    isDndDragging.current = false;
    window.removeEventListener('pointermove', trackPointer, true);
    setLayoutDragItem(null);
    setActiveImageDragItem(null);
    setActiveChipDrag(null);
  };

  const handleDragEnd = (e: any) => {
    resetDragState();
    const { active, over } = e;

    if (active.data.current?.type === 'layout-tab' && over) {
      const panel = active.data.current.panel as Panel;
      const dropData = over.data.current;
      if (dropData?.type === 'layout-region' || dropData?.type === 'layout-split') {
        const target = dropData as LayoutDropData;
        dropPanel(panel, {
          region: target.region,
          split: target.type === 'layout-split',
          placement: getDropPlacement(target.side, over.rect, active.rect.current.translated),
        });
      } else if (dropData?.type === 'layout-bottom' && panel === Panel.Filmstrip) {
        dockFilmstripToBottom();
      }
    }

    if (appSettings?.hideCollapsedPanels && active.data.current?.type === 'layout-tab' && over?.data.current?.region) {
      openHiddenSide(over.data.current.region as PanelRegion);
    }

    const isPoolTile = String(active.id).startsWith('media-pool-');

    if (String(active.data.current?.type).startsWith('video-') && over?.data.current?.type === 'video-timeline') {
      const point = dropPoint(e);
      dropEffectOnTimeline(active.data.current as VideoDragData, point.x, point.y);
    }

    const dropFolder = over?.data.current?.type === 'folder' ? (over.data.current.path as string) : null;

    if (!isPoolTile && active.data.current?.type === 'library-image') {
      const paths = activeImageDragItem?.paths || [active.data.current.path];
      if (dropFolder) handleFolderDrop(dropPoint(e), dropFolder, { paths });
      else dropPhotosOnNavigator(paths, over?.data.current);
    }

    if (isNavigatorDrag(active.data.current)) {
      const point = dropPoint(e);
      if (active.data.current.type !== 'navigator-folder') {
        dropNavigatorItem(active.data.current, over?.data.current, photoAtPoint(point.x, point.y));
      } else if (dropFolder) {
        handleFolderDrop(point, dropFolder, { folder: active.data.current.path });
      }
    }

    if (active.data.current?.type === 'library-image' && over?.data.current?.type === 'video-timeline') {
      const point = dropPoint(e);
      dropMediaOnTimeline(activeImageDragItem?.paths || [active.data.current.path], point.x, point.y);
    }

    if (over?.data.current?.type === 'video-project') {
      dropOnProject(active, over.data.current.path);
    }
  };

  const ActiveOverlayIcon = activeLayoutDragItem ? PANEL_ICONS[activeLayoutDragItem] : null;
  const shouldHideCollapsedPanels = appSettings?.hideCollapsedPanels && !activeLayoutDragItem;
  const collapsedLeftWidth = shouldHideCollapsedPanels ? 0 : 48;
  const collapsedRightWidth = shouldHideCollapsedPanels ? 0 : useWidePanels ? 58 : 48;
  const effectiveLeftWidth = uiVisibility.leftPanel ? leftPanelWidth : collapsedLeftWidth;
  const effectiveRightWidth = uiVisibility.rightPanel ? rightPanelWidth : collapsedRightWidth;
  const hasLeftPanels = !shouldHideFolderTree && hasMainContent;
  const panelsBesideViewer =
    portraitLayout &&
    videoKind === 'project' &&
    activeView === 'editor' &&
    !!selectedImage &&
    (uiVisibility.rightPanel || (hasLeftPanels && uiVisibility.leftPanel)) &&
    !useCompactPanels &&
    !isFullScreen &&
    hasMainContent;
  const rightPanels = (fill: boolean) => (
    <SidePanelArea
      side="right"
      width={effectiveRightWidth}
      topRegion="rightTop"
      bottomRegion="rightBottom"
      renderPanel={renderAppPanel}
      onWidthChange={createResizeHandler('right', effectiveRightWidth)}
      onWidthReset={createResizeResetHandler('right')}
      isResizing={isResizing}
      showAdditionalTabs={useWidePanels}
      showFolderTreeTab={isOhosTablet}
      fill={fill}
    />
  );
  const leftPanels = (fill: boolean) => (
    <SidePanelArea
      side="left"
      width={effectiveLeftWidth}
      topRegion="leftTop"
      bottomRegion="leftBottom"
      renderPanel={renderAppPanel}
      onWidthChange={createResizeHandler('left', effectiveLeftWidth)}
      onWidthReset={createResizeResetHandler('left')}
      isResizing={isResizing}
      fill={fill}
    />
  );
  const leftBesideViewer = panelsBesideViewer && hasLeftPanels;

  // First-launch consent gate (app-store compliance): until the user accepts
  // the current agreement version, render only the gate — managers, panels,
  // and the library (with all its effects) stay unmounted, so no file or
  // network activity happens before consent.
  // On OpenHarmony, AppGallery's standardized privacy-statement hosting
  // service already collects first-launch consent with its own platform
  // dialog, so the in-app gate must never render a second consent dialog
  // (AppGallery review feedback). Desktop and Android keep the gate.
  if (!appSettings || !isOhosKnown || (isOhos && ohosDeviceType === null)) {
    return <div className="h-dvh w-dvw bg-bg-primary" />;
  }

  if (!isOhos && appSettings.agreementAcceptedVersion !== AGREEMENT_VERSION) {
    return <AgreementGate appSettings={appSettings} onAgree={handleSettingsChange} />;
  }

  return (
    <>
      <ImageProcessingManager
        transformWrapperRef={transformWrapperRef}
        prevAdjustmentsRef={prevAdjustmentsRef}
        previewJobIdRef={previewJobIdRef}
        latestRenderedJobIdRef={latestRenderedJobIdRef}
        currentResRef={currentResRef}
      />
      <ImageLoaderManager cachedEditStateRef={cachedEditStateRef} />
      <div
        id={MODAL_ROOT_ID}
        className={clsx(
          'relative isolate flex flex-col h-dvh font-sans text-text-primary overflow-hidden select-none',
          useMacWindowShell && 'macos-window-shell',
          usePhoneTabShell && 'phone-tab-shell',
        )}
        style={
          // OHOS safe-area insets from the native avoid-area bridge
          // (phone layout G1). Other platforms keep their existing handling
          // (Android: MainActivity insets; desktop: none needed).
          isOhos
            ? {
                paddingTop: 'var(--safe-top)',
                paddingRight: 'var(--safe-right)',
                paddingBottom: 'var(--safe-bottom)',
                paddingLeft: 'var(--safe-left)',
              }
            : undefined
        }
      >
        <div
          ref={wgpuBackgroundRef}
          className="pointer-events-none absolute inset-0 -z-10 bg-bg-primary"
          style={{ clipPath: isWgpuActive ? 'var(--editor-viewport-clip, none)' : undefined }}
        />
        {!isTouchUi && (
          <div
            className={clsx(
              'shrink-0 overflow-hidden z-10000',
              !isInstantTransition && 'transition-all duration-300 ease-in-out',
              isFullScreen ? 'max-h-0 opacity-0 pointer-events-none' : 'max-h-15 opacity-100',
            )}
          >
            {appSettings?.decorations || (!isWindowFullScreen && <TitleBar />)}
          </div>
        )}
        <div
          className={clsx(
            'flex-1 flex flex-col min-h-0',
            isLayoutReady && hasMainContent && !isInstantTransition && 'transition-all duration-300 ease-in-out',
            // Phone shell: vertical padding is pure waste there — the safe-area
            // padding above already clears the status bar and the pill nav
            // carries its own bottom offset, so the content column goes
            // edge-to-edge vertically (side padding keeps the card rounded).
            hasMainContent && (isFullScreen ? 'p-0 gap-0' : usePhoneTabShell ? 'px-2 gap-2' : 'p-2 gap-2'),
          )}
        >
          <DndContext
            sensors={layoutSensors}
            onDragStart={handleDragStart}
            onDragEnd={handleDragEnd}
            onDragCancel={resetDragState}
            collisionDetection={layoutCollisionDetection}
            measuring={DND_MEASURING}
          >
            <div className="flex flex-row grow h-full min-h-0">
              {hasLeftPanels && !panelsBesideViewer && leftPanels(false)}
              <div className="relative flex-1 flex flex-col min-w-0">
                {selectedImage && externalEditSession && (
                  <ExternalEditBar
                    session={externalEditSession}
                    isFinishing={isExternalEditFinishing}
                    errorMessage={exportState.status === Status.Error ? exportState.errorMessage : ''}
                    onDone={finishExternalEdit}
                  />
                )}
                <div
                  className={clsx(
                    'flex-1 flex flex-col min-w-0 h-full',
                    activeView === 'editor' && selectedImage ? 'flex' : 'hidden',
                  )}
                >
                  {selectedImage && (
                    <EditorView
                      transformWrapperRef={transformWrapperRef}
                      wgpuBackgroundRef={wgpuBackgroundRef}
                      isResizing={isResizing}
                      layoutMode={layoutMode}
                      isTouchUi={isTouchUi}
                      isAndroid={isAndroid}
                      compactEditorPanelHeight={compactEditorPanelHeight}
                      compactEditorPanelCollapsedHeight={compactEditorPanelCollapsedHeight}
                      timelineMaxHeight={timelineMaxHeight}
                      thumbnailAspectRatio={thumbnailAspectRatio}
                      sortedImageList={sortedImageList}
                      createResizeHandler={createResizeHandler}
                      createResizeResetHandler={createResizeResetHandler}
                      handleBackToLibrary={handleBackToLibrary}
                      handleEditorContextMenu={handleEditorContextMenu}
                      handleThumbnailContextMenu={handleThumbnailContextMenu}
                      handleMainLibraryContextMenu={handleMainLibraryContextMenu}
                      handleImageClick={handleImageClick}
                      handleClearSelection={handleClearSelection}
                      handleCopyAdjustments={handleCopyAdjustments}
                      handlePasteAdjustments={handlePasteAdjustments}
                      handleRate={handleRate}
                      handleZoomChange={handleZoomChange}
                      requestThumbnails={requestThumbnails}
                      renderAppPanel={renderAppPanel}
                      sidePanels={panelsBesideViewer ? rightPanels(uiVisibility.rightPanel) : null}
                      rightPanelOpen={uiVisibility.rightPanel}
                      leftPanels={leftBesideViewer ? leftPanels(uiVisibility.leftPanel) : null}
                      leftPanelOpen={uiVisibility.leftPanel}
                    />
                  )}
                </div>
                <div
                  className={clsx(
                    'flex-1 flex flex-col min-w-0 h-full',
                    activeView === 'editor' && selectedImage ? 'hidden' : 'flex',
                  )}
                >
                  {usePhoneTabShell ? (
                    <>
                      <Suspense fallback={null}>
                        <PhoneTabShell
                          onSelectAlbum={(album) => {
                            handleSelectAlbum(album.id, album.name, album.images, false, false);
                            setUI({ phoneTab: 'gallery' });
                          }}
                          onNewAlbum={() => setUI({ isCreateAlbumModalOpen: true })}
                          onBatchDelete={handleDeleteSelected}
                          onBatchExport={() => {
                            // Guard in the action, not only in the render: a
                            // render-time guard alone leaves phoneSheet === 'export'
                            // behind once the selection is cleared, which then
                            // swallows one back gesture and pops a (non-batch)
                            // export sheet the next time the editor mounts.
                            if (multiSelectedPaths.length === 0) return;
                            setUI({ phoneSheet: 'export' });
                          }}
                          onBatchCopy={handleCopyAdjustments}
                          onBatchPaste={() => handlePasteAdjustments()}
                          onBatchRate={handleRate}
                          onBatchSetFlag={(flag, paths) => handleSetFlag(flag as 'pick' | 'reject', paths)}
                          onBatchRenameFiles={handleRenameFiles}
                          onClearSelection={handleClearSelection}
                          tetheringSupported={tetheringSupported}
                          hideNav={!rootPaths || rootPaths.length === 0}
                          renderTethering={() => (
                            <div className="w-full h-full flex flex-col p-4">
                              <TetheringPanel
                                onLibraryRefresh={handleLibraryRefresh}
                                onImageSelect={handleImageSelect}
                              />
                            </div>
                          )}
                          renderSettings={() => (
                            // Phone-native settings ("me" tab): grouped drill-in
                            // list + in-tab sub-pages, sized for the floating
                            // pill nav (its own scroll container, pb-24 inside).
                            <div className="w-full h-full flex flex-col min-h-0">
                              <Suspense fallback={null}>
                                <PhoneSettings
                                  appSettings={appSettings}
                                  // No back button inside the tab shell: the
                                  // pill nav owns leaving the page. The system
                                  // back gesture on the root page still
                                  // returns to the gallery tab (onLeave).
                                  onLeave={() => setUI({ phoneTab: 'gallery' })}
                                  onLibraryRefresh={handleLibraryRefresh}
                                  onSettingsChange={handleSettingsChange}
                                  rootPaths={rootPaths}
                                />
                              </Suspense>
                            </div>
                          )}
                        >
                          <LibraryView
                            sortedImageList={sortedImageList}
                            unfilteredCount={unfilteredCount}
                            groupBadgeInfo={groupBadgeInfo}
                            thumbnailSize={thumbnailSize}
                            thumbnailAspectRatio={thumbnailAspectRatio}
                            libraryViewMode={libraryViewMode}
                            isTouchUi={isTouchUi}
                            layoutMode={layoutMode}
                            isResizing={isResizing}
                            compactEditorPanelHeight={compactEditorPanelHeight}
                            compactEditorPanelCollapsedHeight={compactEditorPanelCollapsedHeight}
                            createResizeHandler={createResizeHandler}
                            createResizeResetHandler={createResizeResetHandler}
                            renderAppPanel={renderAppPanel}
                            setThumbnailSize={setThumbnailSize}
                            setThumbnailAspectRatio={setThumbnailAspectRatio}
                            setLibraryViewMode={setLibraryViewMode}
                            handleClearSelection={handleClearSelection}
                            handleLibraryImageSingleClick={handleLibraryImageSingleClick}
                            handleImageSelect={handleImageSelect}
                            handleRate={handleRate}
                            handleThumbnailContextMenu={handleThumbnailContextMenu}
                            handleMainLibraryContextMenu={handleMainLibraryContextMenu}
                            handleContinueSession={handleContinueSession}
                            handleGoHome={handleGoHome}
                            handleOpenFolder={handleOpenFolder}
                            handleNavigateToFolder={handleNavigateToFolder}
                            handleImportClick={handleImportClick}
                            handleLibraryRefresh={handleLibraryRefresh}
                            handleCopyAdjustments={handleCopyAdjustments}
                            handlePasteAdjustments={handlePasteAdjustments}
                            handleResetAdjustments={handleResetAdjustments}
                            requestThumbnails={requestThumbnails}
                            groupByDate
                            isPhoneLayout
                            gridBottomInset={80}
                            hideBottomBar
                            renderPhoneSettings={() => (
                              // Welcome-splash gear on phones: same phone-native
                              // page as the "me" tab, hosted as an overlay with
                              // its own back button (onBack closes the overlay).
                              <Suspense fallback={null}>
                                <PhoneSettings
                                  appSettings={appSettings}
                                  onBack={() => setUI({ isSettingsOpen: false })}
                                  onLibraryRefresh={handleLibraryRefresh}
                                  onSettingsChange={handleSettingsChange}
                                  rootPaths={rootPaths}
                                />
                              </Suspense>
                            )}
                          />
                        </PhoneTabShell>
                      </Suspense>
                      {/* Batch export sheet. The library container stays mounted
                        (hidden) while the editor is open, so gate on the view
                        too — otherwise this and the editor's own export sheet
                        both mount and both run size estimation. Wrapped in
                        AnimatePresence so BottomSheet's exit transition plays
                        (the editor path already does). */}
                      <AnimatePresence>
                        {phoneSheet === 'export' && activeView !== 'editor' && multiSelectedPaths.length > 0 && (
                          <Suspense fallback={null}>
                            <PhoneExportSheet key="batch-export" isBatch onClose={() => setUI({ phoneSheet: null })} />
                          </Suspense>
                        )}
                      </AnimatePresence>
                    </>
                  ) : (
                    <LibraryView
                      sortedImageList={sortedImageList}
                      unfilteredCount={unfilteredCount}
                      groupBadgeInfo={groupBadgeInfo}
                      thumbnailSize={thumbnailSize}
                      thumbnailAspectRatio={thumbnailAspectRatio}
                      libraryViewMode={libraryViewMode}
                      isTouchUi={isTouchUi}
                      layoutMode={layoutMode}
                      isResizing={isResizing}
                      compactEditorPanelHeight={compactEditorPanelHeight}
                      compactEditorPanelCollapsedHeight={compactEditorPanelCollapsedHeight}
                      createResizeHandler={createResizeHandler}
                      createResizeResetHandler={createResizeResetHandler}
                      renderAppPanel={renderAppPanel}
                      setThumbnailSize={setThumbnailSize}
                      setThumbnailAspectRatio={setThumbnailAspectRatio}
                      setLibraryViewMode={setLibraryViewMode}
                      handleClearSelection={handleClearSelection}
                      handleLibraryImageSingleClick={handleLibraryImageSingleClick}
                      handleImageSelect={handleImageSelect}
                      handleRate={handleRate}
                      handleThumbnailContextMenu={handleThumbnailContextMenu}
                      handleMainLibraryContextMenu={handleMainLibraryContextMenu}
                      handleContinueSession={handleContinueSession}
                      handleGoHome={handleGoHome}
                      handleOpenFolder={handleOpenFolder}
                      handleNavigateToFolder={handleNavigateToFolder}
                      handleImportClick={handleImportClick}
                      handleLibraryRefresh={handleLibraryRefresh}
                      handleCopyAdjustments={handleCopyAdjustments}
                      handlePasteAdjustments={handlePasteAdjustments}
                      handleResetAdjustments={handleResetAdjustments}
                      requestThumbnails={requestThumbnails}
                    />
                  )}
                </div>
                {isSettingsOpen && appSettings && hasMainContent && (
                  <div className="absolute inset-0 z-50 flex bg-bg-secondary rounded-lg">
                    {usePhoneTabShell ? (
                      // Hardware-keyboard shortcut entry on phones: same
                      // phone-native page, overlay-hosted with back button.
                      <div className="w-full h-full flex flex-col min-h-0">
                        <Suspense fallback={null}>
                          <PhoneSettings
                            appSettings={appSettings}
                            onBack={() => setUI({ isSettingsOpen: false })}
                            onLibraryRefresh={handleLibraryRefresh}
                            onSettingsChange={handleSettingsChange}
                            rootPaths={rootPaths}
                          />
                        </Suspense>
                      </div>
                    ) : (
                      <div className="w-full h-full flex flex-col p-4 lg:p-8 overflow-y-auto custom-scrollbar">
                        <SettingsPanel
                          appSettings={appSettings}
                          onBack={() => setUI({ isSettingsOpen: false })}
                          onLibraryRefresh={handleLibraryRefresh}
                          onSettingsChange={handleSettingsChange}
                          rootPaths={rootPaths}
                        />
                      </div>
                    )}
                  </div>
                )}
              </div>
              {!useCompactPanels && hasMainContent && !panelsBesideViewer && rightPanels(false)}
            </div>
            <DragOverlay dropAnimation={null}>
              {activeLayoutDragItem && ActiveOverlayIcon ? (
                <div className="w-10 h-10 bg-surface shadow-2xl rounded-md flex items-center justify-center text-text-primary ring-1 ring-border-color">
                  <ActiveOverlayIcon size={20} />
                </div>
              ) : null}
            </DragOverlay>
            {(activeImageDragItem || activeChipDrag) && (
              <CursorChip grab={dragGrab}>
                <TimelineDragOverlay>
                  {activeImageDragItem ? <ImageDragOverlayNode activeItem={activeImageDragItem} /> : null}
                  {activeChipDrag?.tile ? (
                    <ToolTileOverlay icon={activeChipDrag.icon} label={activeChipDrag.label} />
                  ) : activeChipDrag ? (
                    <DragChip>
                      <div className="flex items-center gap-2 pl-2.5 pr-3.5 h-8 rounded-full bg-surface/95 backdrop-blur-sm shadow-xl ring-1 ring-border-color/60 text-text-primary text-[13px] font-medium whitespace-nowrap">
                        <activeChipDrag.icon size={15} className="text-accent" />
                        {activeChipDrag.label}
                      </div>
                    </DragChip>
                  ) : null}
                </TimelineDragOverlay>
              </CursorChip>
            )}
            <FileDropTarget />
            <LibraryFileDrop />
          </DndContext>
        </div>
        <ProjectThumbnails onRequestThumbnails={requestThumbnails} />
        <AppModals
          handleImageSelect={handleImageSelect}
          handleMergeSettingsChange={handleMergeSettingsChange}
          handleSaveMerge={handleSaveMerge}
          handleStartMerge={handleStartMerge}
          handleCreateFolder={handleCreateFolder}
          handleRenameFolder={handleRenameFolder}
          handleSaveRename={handleSaveRename}
          handleStartImport={handleStartImport}
          handleSaveCollage={handleSaveCollage}
          handleCreateAlbumItem={handleCreateAlbumItem}
          handleRenameAlbumItem={handleRenameAlbumItem}
        />
        <ToastContainer
          position="bottom-right"
          autoClose={5000}
          hideProgressBar={false}
          newestOnTop
          closeOnClick
          rtl={false}
          pauseOnFocusLoss
          draggable={false}
          pauseOnHover
          theme={isLightTheme ? 'light' : 'dark'}
          transition={Slide}
          toastClassName={() =>
            clsx(
              'relative flex min-h-16 p-4 rounded-lg justify-between overflow-hidden cursor-pointer mb-4',
              'bg-surface! text-text-primary! border! border-border-color! shadow-2xl! w-[380px]! max-w-[calc(100vw-2rem)]!',
            )
          }
        />
      </div>
    </>
  );
}

const AppWrapper = () => {
  useEffect(() => {}, []);

  return (
    <ContextMenuProvider>
      <App />
      <GlobalTooltip />
    </ContextMenuProvider>
  );
};

export default AppWrapper;
