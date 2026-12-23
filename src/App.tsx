import {
  type PointerEvent as ReactPointerEvent,
  useState,
  useEffect,
  useCallback,
  useRef,
  useMemo,
  lazy,
  Suspense,
} from 'react';
import { AnimatePresence } from 'framer-motion';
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
  Modifier,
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
import { getDropPlacement, layoutCollisionDetection, type LayoutDropData } from './utils/layoutDrop';
import AdjustmentSliderResetProvider from './components/adjustments/AdjustmentSliderResetProvider';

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
  getReopenedPanelWidth,
  useUIStore,
} from './store/useUIStore';
import { useLibraryStore } from './store/useLibraryStore';
import { canvasToolState, useEditorStore } from './store/useEditorStore';
import { JobKind, useProcessStore } from './store/useProcessStore';
import { useShallow } from 'zustand/react/shallow';

import { useThumbnails } from './hooks/useThumbnails';
import { ImageDimensions } from './hooks/useImageRenderSize';
import { useKeyboardShortcuts } from './hooks/useKeyboardShortcuts';
import { useTauriListeners } from './hooks/useTauriListeners';
import { transferFiles, useFileOperations } from './hooks/useFileOperations';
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
import { useImmichEvents } from './hooks/useImmichEvents';

const DND_MEASURING = { droppable: { strategy: MeasuringStrategy.Always } };

const insertChildrenIntoTree = (node: any, targetPath: string, newChildren: any[]): any => {
  if (!node) return null;

  if (node.path === targetPath) {
    const mergedChildren = newChildren.map((newChild: any) => {
      const existingChild = node.children?.find((c: any) => c.path === newChild.path);
      if (existingChild && existingChild.children && existingChild.children.length > 0) {
        return { ...newChild, children: existingChild.children };
      }
      return newChild;
    });
    return { ...node, children: mergedChildren };
  }

  if (node.children && node.children.length > 0) {
    return {
      ...node,
      children: node.children.map((child: any) => insertChildrenIntoTree(child, targetPath, newChildren)),
    };
  }

  return node;
};

const imageDragModifier: Modifier = ({ active, activatorEvent, activeNodeRect, transform }) => {
  if (active?.data?.current?.type === 'library-image' && activatorEvent && activeNodeRect) {
    const event = activatorEvent as any;
    const startX = event.clientX ?? event.touches?.[0]?.clientX ?? 0;
    const startY = event.clientY ?? event.touches?.[0]?.clientY ?? 0;

    if (startX === 0 && startY === 0) return transform;

    const offsetX = startX - activeNodeRect.left - 48;
    const offsetY = startY - activeNodeRect.top - 48;

    return {
      ...transform,
      x: transform.x + offsetX,
      y: transform.y + offsetY,
    };
  }
  return transform;
};

function ImageDragOverlayNode({ activeItem }: { activeItem: { path: string; paths: string[] } }) {
  const url = useProcessStore.getState().thumbnails[activeItem.path];
  const count = activeItem.paths.length;

  return (
    <div className="w-24 h-24 rounded-lg shadow-2xl border-2 border-accent relative bg-surface overflow-hidden flex items-center justify-center">
      {url && <img src={url} className="w-full h-full object-cover" />}
      {count > 1 && (
        <div className="absolute top-1 right-1 bg-accent text-button-text text-xs font-bold px-2 py-0.5 rounded-full shadow-md z-10">
          {count}
        </div>
      )}
    </div>
  );
}

function App() {
  const [activeImageDragItem, setActiveImageDragItem] = useState<{ path: string; paths: string[] } | null>(null);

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
      activePanel: state.activePanel,
      activeLayoutDragItem: state.activeLayoutDragItem,
      isSettingsOpen: state.isSettingsOpen,
      phoneSheet: state.phoneSheet,
      setUI: state.setUI,
      setLayoutDragItem: state.setLayoutDragItem,
      dropPanel: state.dropPanel,
      dockFilmstripToBottom: state.dockFilmstripToBottom,
    })),
  );

  const { rootPaths, currentFolderPath, expandedFolders, multiSelectedPaths, setLibrary } = useLibraryStore(
    useShallow((state) => ({
      rootPaths: state.rootPaths,
      currentFolderPath: state.currentFolderPath,
      expandedFolders: state.expandedFolders,
      multiSelectedPaths: state.multiSelectedPaths,
      setLibrary: state.setLibrary,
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

  const { requestThumbnails, clearThumbnailQueue, markGenerated } = useThumbnails();

  const transformWrapperRef = useRef<any>(null);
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
    clearThumbnailQueue,
    importFilesRef,
    refs: navigationRefs,
  });

  const {
    externalEditSession,
    isFinishing: isExternalEditFinishing,
    finishExternalEdit,
  } = useExternalEditSession(handleImageSelect, handleOpenContainingFolder);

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

  const { displayList: sortedImageList, badges: groupBadgeInfo } = useSortedLibrary();
  useImagePreloader(sortedImageList);

  const handleLibraryRefresh = useCallback(async () => {
    if (currentFolderPath) {
      if (currentFolderPath.startsWith('Album: ')) {
        const { activeAlbumId, albumTree } = useLibraryStore.getState();
        if (activeAlbumId) {
          const findObj = (nodes: any[]): any => {
            for (const n of nodes) {
              if (n.id === activeAlbumId) return n;
              if (n.type === 'group') {
                const f = findObj(n.children);
                if (f) return f;
              }
            }
            return null;
          };
          const album = findObj(albumTree);
          if (album) await handleSelectAlbum(album.id, album.name, album.images, true);
          else if (isImmichAlbumId(activeAlbumId))
            await handleSelectAlbum(activeAlbumId, currentFolderPath.slice('Album: '.length), [], true);
        }
      } else {
        await handleSelectSubfolder(currentFolderPath, false, undefined, false, true);
      }
    }
  }, [currentFolderPath, handleSelectSubfolder, handleSelectAlbum]);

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
    markGenerated,
    prevAdjustmentsRef,
  });

  useAndroidBackHandler();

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
          w = Math.min(w, 600);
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
          w = Math.min(w, 600);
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

    document.documentElement.style.cursor = stateKey === 'bottom' ? 'row-resize' : 'col-resize';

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

  const handleToggleFolder = useCallback(
    async (path: string) => {
      const isExpanding = !expandedFolders.has(path);
      setLibrary((state) => {
        const newSet = new Set(state.expandedFolders);
        if (isExpanding) {
          newSet.add(path);
        } else {
          newSet.delete(path);
        }
        return { expandedFolders: newSet };
      });
      if (!isExpanding) return;
      try {
        const showCounts = appSettings?.enableFolderImageCounts ?? false;
        const newChildren: any[] = await invoke(Invokes.GetFolderChildren, {
          path,
          showImageCounts: showCounts,
        });
        setLibrary((state) => ({
          folderTrees: state.folderTrees.map((t: any) => insertChildrenIntoTree(t, path, newChildren)),
        }));
        setLibrary((state) => ({
          pinnedFolderTrees: state.pinnedFolderTrees.map((tree) => insertChildrenIntoTree(tree, path, newChildren)),
        }));
      } catch (err) {
        toast.error(`Failed to load folder: ${err}`);
      }
    },
    [expandedFolders, appSettings?.enableFolderImageCounts, setLibrary],
  );

  const renderAppPanelInner = useCallback(
    (panelId: Panel) => {
      switch (panelId) {
        case Panel.FolderTree:
          return (
            <FolderTree
              isResizing={isResizing}
              onContextMenu={handleFolderTreeContextMenu}
              onAlbumContextMenu={handleAlbumTreeContextMenu}
              onSelectAlbum={(id, name, images, skipHistory) => handleSelectAlbum(id, name, images, false, skipHistory)}
              onFolderSelect={(path, skipHistory) =>
                handleSelectSubfolder(path, false, undefined, true, false, skipHistory)
              }
              onToggleFolder={handleToggleFolder}
              onOpenFolder={handleOpenFolder}
              onNavBack={handleNavBack}
              onNavForward={handleNavForward}
              style={{ width: '100%', height: '100%' }}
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
            <AdjustmentSliderResetProvider>
              <Controls />
            </AdjustmentSliderResetProvider>
          );
        case Panel.Metadata:
          return <MetadataPanel />;
        case Panel.Crop:
          return (
            <AdjustmentSliderResetProvider>
              <CropPanel />
            </AdjustmentSliderResetProvider>
          );
        case Panel.Masks:
          return <MasksPanel />;
        case Panel.Ai:
          return <AIPanel />;
        case Panel.Lut:
          return <LutPanel />;
        case Panel.Presets:
          return <PresetsPanel />;
        case Panel.Tethering:
          return <TetheringPanel onLibraryRefresh={handleLibraryRefresh} onImageSelect={handleImageSelect} />;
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
      handleSelectAlbum,
      handleSelectSubfolder,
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
    useSensor(MouseSensor, { activationConstraint: { distance: 5 } }),
    useSensor(TouchSensor, { activationConstraint: { delay: 200, tolerance: 8 } }),
  );
  const handleDragStart = (e: any) => {
    if (e.active.data.current?.type === 'layout-tab') {
      setLayoutDragItem(e.active.data.current.panel as Panel);
    } else if (e.active.data.current?.type === 'library-image') {
      const path = e.active.data.current.path;
      const multiSelected = useLibraryStore.getState().multiSelectedPaths;
      const paths = multiSelected.includes(path) ? multiSelected : [path];
      setActiveImageDragItem({ path, paths });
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
    setLayoutDragItem(null);
    setActiveImageDragItem(null);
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

    if (active.data.current?.type === 'library-image' && over?.data.current?.type === 'folder') {
      const targetFolder = over.data.current.path;
      const sourcePaths = activeImageDragItem?.paths || [active.data.current.path];

      transferFiles(JobKind.Move, sourcePaths, targetFolder)
        .then(() => {
          refreshAllFolderTrees();
          handleLibraryRefresh();
          useLibraryStore.getState().setLibrary({ multiSelectedPaths: [] });
        })
        .catch((err) => {
          toast.error(`Failed to move files: ${err}`);
        });
    }

    if (active.data.current?.type === 'library-image' && over?.data.current?.type === 'album') {
      const targetAlbumId = over.data.current.id;
      const sourcePaths = activeImageDragItem?.paths || [active.data.current.path];

      invoke(Invokes.AddToAlbum, { albumId: targetAlbumId, paths: sourcePaths })
        .then(() => invoke(Invokes.GetAlbums))
        .then((updatedTree: any) => {
          useLibraryStore.getState().setLibrary({ albumTree: updatedTree, multiSelectedPaths: [] });
          handleLibraryRefresh();
        })
        .catch((err) => {
          toast.error(`Failed to add to album: ${err}`);
        });
    }
  };

  const ActiveOverlayIcon = activeLayoutDragItem ? PANEL_ICONS[activeLayoutDragItem] : null;
  const shouldHideCollapsedPanels = appSettings?.hideCollapsedPanels && !activeLayoutDragItem;
  const collapsedLeftWidth = shouldHideCollapsedPanels ? 0 : 48;
  const collapsedRightWidth = shouldHideCollapsedPanels ? 0 : useWidePanels ? 58 : 48;
  const effectiveLeftWidth = uiVisibility.leftPanel ? leftPanelWidth : collapsedLeftWidth;
  const effectiveRightWidth = uiVisibility.rightPanel ? rightPanelWidth : collapsedRightWidth;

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
        className={clsx(
          'flex flex-col h-dvh font-sans text-text-primary overflow-hidden select-none',
          useMacWindowShell && 'macos-window-shell',
          usePhoneTabShell && 'phone-tab-shell',
          isWgpuActive ? 'bg-transparent' : 'bg-bg-primary',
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
        {!isTouchUi && (
          <div
            className={clsx(
              'shrink-0 overflow-hidden z-50',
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
              {!shouldHideFolderTree && hasMainContent && (
                <SidePanelArea
                  side="left"
                  width={effectiveLeftWidth}
                  topRegion="leftTop"
                  bottomRegion="leftBottom"
                  renderPanel={renderAppPanel}
                  onWidthChange={createResizeHandler('left', effectiveLeftWidth)}
                  onWidthReset={createResizeResetHandler('left')}
                  isResizing={isResizing}
                />
              )}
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
                      isResizing={isResizing}
                      layoutMode={layoutMode}
                      isTouchUi={isTouchUi}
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
                                  onBack={() => setUI({ phoneTab: 'gallery' })}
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
                            groupBadgeInfo={groupBadgeInfo}
                            thumbnailSize={thumbnailSize}
                            thumbnailAspectRatio={thumbnailAspectRatio}
                            libraryViewMode={libraryViewMode}
                            isTouchUi={isTouchUi}
                            layoutMode={layoutMode}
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
                            handleNavigateToFolder={(path) => handleSelectSubfolder(path, false, undefined, true)}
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
                      groupBadgeInfo={groupBadgeInfo}
                      thumbnailSize={thumbnailSize}
                      thumbnailAspectRatio={thumbnailAspectRatio}
                      libraryViewMode={libraryViewMode}
                      isTouchUi={isTouchUi}
                      layoutMode={layoutMode}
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
                      handleNavigateToFolder={(path) => handleSelectSubfolder(path, false, undefined, true)}
                      handleImportClick={handleImportClick}
                      handleLibraryRefresh={handleLibraryRefresh}
                      handleCopyAdjustments={handleCopyAdjustments}
                      handlePasteAdjustments={handlePasteAdjustments}
                      handleResetAdjustments={handleResetAdjustments}
                      requestThumbnails={requestThumbnails}
                    />
                  )}
                </div>
                {isSettingsOpen && appSettings && hasRoots && (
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
              {!useCompactPanels && hasMainContent && (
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
                />
              )}
            </div>
            <DragOverlay modifiers={activeImageDragItem ? [imageDragModifier] : undefined} dropAnimation={null}>
              {activeLayoutDragItem && ActiveOverlayIcon ? (
                <div className="w-10 h-10 bg-surface shadow-2xl rounded-md flex items-center justify-center text-text-primary ring-1 ring-border-color">
                  <ActiveOverlayIcon size={20} />
                </div>
              ) : null}
              {activeImageDragItem ? <ImageDragOverlayNode activeItem={activeImageDragItem} /> : null}
            </DragOverlay>
          </DndContext>
        </div>
        <AppModals
          handleImageSelect={handleImageSelect}
          handleMergeSettingsChange={handleMergeSettingsChange}
          handleSaveMerge={handleSaveMerge}
          handleStartMerge={handleStartMerge}
          handleCreateFolder={handleCreateFolder}
          handleRenameFolder={handleRenameFolder}
          handleSaveRename={handleSaveRename}
          handleStartImport={handleStartImport}
          handleSetFlag={handleSetFlag}
          handleRate={handleRate}
          executeDelete={executeDelete}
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
              'bg-surface! text-text-primary! border! border-border-color! shadow-2xl! max-w-[420px]!',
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
