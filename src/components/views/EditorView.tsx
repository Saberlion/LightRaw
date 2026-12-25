import {
  type RefObject,
  type PointerEvent as ReactPointerEvent,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  lazy,
  Suspense,
} from 'react';
import { useShallow } from 'zustand/react/shallow';
import clsx from 'clsx';
import { motion, AnimatePresence } from 'framer-motion';
import { useTranslation } from 'react-i18next';
import { useDroppable } from '@dnd-kit/core';

import Editor from '../panel/Editor';
import BottomBar from '../panel/BottomBar';
import Resizer from '../ui/Resizer';
import ClipBar from '../video/ClipBar';
// Phone-only subtrees load on demand (2026-12-03 bundle split): desktops never
// parse the inspector/scopes/filmstrip; phones pull them when the compact
// layout mounts. groups.ts stays static — it is defs + icons only, and the
// panel-height memo needs its constants at first paint.
const PhoneInspector = lazy(() => import('../phone/inspector/PhoneInspector'));
const PhoneScopes = lazy(() => import('../phone/PhoneScopes'));
const PhoneFilmstrip = lazy(() => import('../phone/PhoneFilmstrip'));
import {
  defaultToolFor,
  getPhoneToolGroup,
  PHONE_PANEL_COLLAPSED_HEIGHT,
  PHONE_PANEL_DEFAULT_RATIO,
  PHONE_PANEL_MAX_HEIGHT,
  PHONE_PANEL_MIN_HEIGHT,
  sheetForTool,
} from '../phone/inspector/groups';
import { useEditorStore } from '../../store/useEditorStore';
import {
  DEFAULT_PORTRAIT_SPLIT,
  MAX_VIEWER_SHARE,
  MIN_VIEWER_WIDTH,
  clampPortraitSplit,
  isFilmstripDocked,
  useUIStore,
} from '../../store/useUIStore';
import { useLibraryStore } from '../../store/useLibraryStore';
import { useProcessStore } from '../../store/useProcessStore';
import { useLookEditable, useVideoKind } from '../../store/videoIntegration';
import { getImageFlag } from '../../utils/imageFlags';
import { useViewportSize } from '../../hooks/useViewportSize';

import { ImageFile } from '../../types/library';
import { Orientation, Panel } from '../../types/ui';
import { ThumbnailAspectRatio } from '../../types/settings';

interface EditorViewProps {
  transformWrapperRef: RefObject<any>;
  wgpuBackgroundRef: RefObject<HTMLDivElement | null>;
  isResizing: boolean;
  layoutMode: 'compact' | 'wide' | 'full';
  isTouchUi: boolean;
  isAndroid: boolean;
  compactEditorPanelHeight: number;
  compactEditorPanelCollapsedHeight: number;
  timelineMaxHeight: number;
  thumbnailAspectRatio: ThumbnailAspectRatio;
  sortedImageList: ImageFile[];
  createResizeHandler: (stateKey: string, startSize: number) => (e: ReactPointerEvent<HTMLDivElement>) => void;
  createResizeResetHandler: (stateKey: string) => () => void;
  handleBackToLibrary: () => void;
  handleEditorContextMenu: (...args: any) => void;
  handleThumbnailContextMenu: (...args: any) => void;
  handleMainLibraryContextMenu?: (...args: any) => void;
  handleImageClick: (path: string, modifiers?: PhoneImageClickModifiers) => void;
  handleClearSelection: () => void;
  handleCopyAdjustments: () => void;
  handlePasteAdjustments: () => void;
  handleRate: (...args: any) => void;
  handleZoomChange: (zoom: number) => void;
  requestThumbnails: any;
  renderAppPanel: (panelId: any) => React.ReactNode;
  sidePanels?: React.ReactNode;
  leftPanels?: React.ReactNode;
  leftPanelOpen?: boolean;
  rightPanelOpen?: boolean;
}

/** The subset of a pointer/mouse event the image-click handler actually reads.
 * Phone surfaces (filmstrip drawer) have no DOM event to forward, and casting
 * `{}` to React.MouseEvent only works until some layer calls preventDefault. */
export interface PhoneImageClickModifiers {
  ctrlKey?: boolean;
  metaKey?: boolean;
  shiftKey?: boolean;
}

const PORTRAIT_ASPECT = 9 / 16;

const columnDrag = (onMove: (x: number) => void) => (event: ReactPointerEvent<HTMLDivElement>) => {
  if (event.pointerType === 'mouse' && event.button !== 0) return;
  event.preventDefault();
  const handle = event.currentTarget;
  const root = document.documentElement.style;
  const previous = { cursor: root.cursor, userSelect: root.userSelect };
  handle.setPointerCapture(event.pointerId);
  root.cursor = 'col-resize';
  root.userSelect = 'none';
  const move = (moveEvent: PointerEvent) => onMove(moveEvent.clientX);
  const end = () => {
    root.cursor = previous.cursor;
    root.userSelect = previous.userSelect;
    handle.removeEventListener('pointermove', move);
    handle.removeEventListener('pointerup', end);
    handle.removeEventListener('pointercancel', end);
  };
  handle.addEventListener('pointermove', move);
  handle.addEventListener('pointerup', end);
  handle.addEventListener('pointercancel', end);
};

function FilmstripDropzone({ height }: { height: number }) {
  const { t } = useTranslation();
  const { setNodeRef, isOver } = useDroppable({ id: 'layout-bottom', data: { type: 'layout-bottom' } });

  return (
    <motion.div
      ref={setNodeRef}
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.25, ease: 'easeOut' }}
      className={clsx(
        'absolute inset-x-0 bottom-0 z-30 rounded-lg border-2 flex items-center justify-center transition-all duration-200 backdrop-blur-sm overflow-hidden',
        isOver
          ? 'scale-[0.98] border-transparent bg-accent/20 text-accent font-semibold'
          : 'border-dashed border-accent/40 bg-bg-secondary/60 text-text-secondary',
      )}
      style={{ height }}
    >
      <span className="text-xs uppercase tracking-wider pointer-events-none">
        {t('editor.switcher.tooltips.filmstrip')}
      </span>
    </motion.div>
  );
}

export default function EditorView({
  transformWrapperRef,
  wgpuBackgroundRef,
  isResizing,
  layoutMode,
  isTouchUi,
  timelineMaxHeight,
  thumbnailAspectRatio,
  sortedImageList,
  createResizeHandler,
  createResizeResetHandler,
  handleBackToLibrary,
  handleEditorContextMenu,
  handleThumbnailContextMenu,
  handleMainLibraryContextMenu,
  handleImageClick,
  handleClearSelection,
  handleCopyAdjustments,
  handlePasteAdjustments,
  handleRate,
  handleZoomChange,
  requestThumbnails,
  renderAppPanel,
  sidePanels,
  leftPanels,
  leftPanelOpen = false,
  rightPanelOpen = true,
}: EditorViewProps) {
  const { selectedImage } = useEditorStore(
    useShallow((state) => ({
      selectedImage: state.selectedImage,
    })),
  );

  const {
    isFullScreen,
    isInstantTransition,
    uiVisibility,
    bottomPanelHeight,
    timelineHeight,
    timelineCollapsed,
    isFilmstripInSidePanel,
    isDraggingFilmstrip,
    viewerWidth,
    portraitSplit,
    setUI,
  } = useUIStore(
    useShallow((state) => ({
      isFullScreen: state.isFullScreen,
      isInstantTransition: state.isInstantTransition,
      uiVisibility: state.uiVisibility,
      bottomPanelHeight: state.bottomPanelHeight,
      timelineHeight: state.timelineHeight,
      timelineCollapsed: state.timelineCollapsed,
      isFilmstripInSidePanel: layoutMode === 'full' && isFilmstripDocked(state),
      isDraggingFilmstrip: state.activeLayoutDragItem === Panel.Filmstrip,
      viewerWidth: state.viewerWidth,
      portraitSplit: state.portraitSplit,
      setUI: state.setUI,
    })),
  );

  const { multiSelectedPaths, imageRatings, flag, isViewLoading } = useLibraryStore(
    useShallow((state) => ({
      multiSelectedPaths: state.multiSelectedPaths,
      imageRatings: state.imageRatings,
      flag: getImageFlag(state.imageList, selectedImage?.path),
      isViewLoading: state.isViewLoading,
    })),
  );

  const videoKind = useVideoKind();
  const hasVideoTimeline = videoKind === 'project';
  const hasClipBar = videoKind === 'clip';
  const isLookEditable = useLookEditable();
  const bottomHeight = hasVideoTimeline ? Math.min(timelineHeight, timelineMaxHeight) : bottomPanelHeight;
  const besideViewer = !!sidePanels && layoutMode !== 'compact';
  const gridRef = useRef<HTMLDivElement>(null);
  const leftRef = useRef<HTMLDivElement>(null);
  const panelsRef = useRef<HTMLDivElement>(null);
  const [gridHeight, setGridHeight] = useState(() => window.innerHeight);

  useLayoutEffect(() => {
    const grid = gridRef.current;
    if (!besideViewer || !grid) return;
    const observer = new ResizeObserver(([entry]) => setGridHeight(entry.contentRect.height));
    observer.observe(grid);
    return () => observer.disconnect();
  }, [besideViewer]);

  const viewerColumn = `clamp(${MIN_VIEWER_WIDTH}px, ${viewerWidth ?? Math.round(gridHeight * PORTRAIT_ASPECT)}px, ${MAX_VIEWER_SHARE * 100}%)`;
  const leftOpen = !!leftPanels && leftPanelOpen;
  const panelColumns =
    leftOpen && rightPanelOpen
      ? `minmax(0, ${portraitSplit}fr) 0.5rem minmax(0, ${1 - portraitSplit}fr)`
      : leftOpen
        ? 'minmax(0, 1fr) 0px auto'
        : `${leftPanels ? 'auto' : '0px'} 0px minmax(0, 1fr)`;

  const dragSplit = columnDrag((x) => {
    const left = leftRef.current?.getBoundingClientRect();
    const panels = panelsRef.current?.getBoundingClientRect();
    if (!left || !panels || panels.right <= left.left) return;
    setUI({ portraitSplit: clampPortraitSplit((x - left.left) / (panels.right - left.left)) });
  });
  const dragViewer = columnDrag((x) => {
    const grid = gridRef.current?.getBoundingClientRect();
    if (!grid) return;
    const width = Math.min(Math.max(grid.right - x, MIN_VIEWER_WIDTH), grid.width * MAX_VIEWER_SHARE);
    setUI({ viewerWidth: Math.round(width) });
  });

  const { isCopied, isPasted } = useProcessStore(
    useShallow((state) => ({
      isCopied: state.isCopied,
      isPasted: state.isPasted,
    })),
  );

  // Phone sheet (P2 §3): the group strip is always visible; the inspector body
  // collapses when the active group is tapped again. Group tap semantics:
  // tapping the open group collapses the sheet, tapping another group switches
  // and keeps the sheet open. The collapsed flag lives in the UI store (not in
  // this mount host's local state) so the back-gesture chain can collapse the
  // inspector before it falls through to leaving the editor.
  const { isCompactPanelCollapsed, phoneInspectorGroup, phoneInspectorTool, phonePanelContentHeight } = useUIStore(
    useShallow((state) => ({
      isCompactPanelCollapsed: state.phoneInspector.collapsed,
      phoneInspectorGroup: state.phoneInspector.group,
      phoneInspectorTool: state.phoneInspector.tool,
      phonePanelContentHeight: state.phonePanelContentHeight,
    })),
  );
  const isCompactSheetOpen = !isCompactPanelCollapsed;

  const viewportSize = useViewportSize();

  // Floating inspector height: driven by the MEASURED content height that
  // PhoneInspector publishes (content + fixed bottom zone), clamped to the
  // phone bounds. The per-group `panelHeightRatio` in groups.ts only seeds the
  // first paint, before ResizeObserver has reported — hand-tuned ratios alone
  // cannot track content that scales with viewport WIDTH (the curve canvas is
  // `aspect-square`) while the panel scales with viewport HEIGHT, which is why
  // every ratio needed re-tuning per device.
  const compactEditorPanelHeight = useMemo(() => {
    const { height: viewportH } = viewportSize;
    const group = getPhoneToolGroup(phoneInspectorGroup);
    const tool = group.tools.find((candidate) => candidate.id === phoneInspectorTool);
    const isSection = !!tool && tool.kind === 'section';
    const ratio =
      (isSection ? tool.panelHeightRatio : undefined) ?? group.panelHeightRatio ?? PHONE_PANEL_DEFAULT_RATIO;
    // Ceiling: a group/tool whose content is a scrollable list caps below the
    // global maximum so the preview stays visible while editing it.
    const capRatio = (isSection ? tool.panelMaxRatio : undefined) ?? group.panelMaxRatio ?? 0.85;
    const max = Math.max(PHONE_PANEL_MIN_HEIGHT, Math.min(Math.round(viewportH * capRatio), PHONE_PANEL_MAX_HEIGHT));
    const natural = phonePanelContentHeight ?? Math.round(viewportH * ratio);
    return Math.max(PHONE_PANEL_MIN_HEIGHT, Math.min(natural, max));
  }, [viewportSize.height, phoneInspectorGroup, phoneInspectorTool, phonePanelContentHeight]);
  const compactEditorPanelCollapsedHeight = PHONE_PANEL_COLLAPSED_HEIGHT;

  const handlePhoneGroupTap = (id: typeof phoneInspectorGroup) => {
    if (id === phoneInspectorGroup) {
      setUI((state) => ({
        phoneInspector: { ...state.phoneInspector, collapsed: !state.phoneInspector.collapsed },
      }));
      return;
    }
    // Switching groups expands the body and lands on the group's default tool.
    // A group whose default tool is a sheet (info/export) opens it right away:
    // sheet opening is event-driven because an effect keyed on the tool object
    // cannot re-fire for a repeated tap (see groups.sheetForTool).
    const tool = defaultToolFor(id);
    setUI({ phoneInspector: { group: id, tool, collapsed: false }, phoneSheet: sheetForTool(id, tool) });
  };

  const editorNode = (
    <Editor
      onBackToLibrary={handleBackToLibrary}
      onContextMenu={handleEditorContextMenu}
      onImageSelect={handleImageClick}
      transformWrapperRef={transformWrapperRef}
      wgpuBackgroundRef={wgpuBackgroundRef}
      // Compact (phone portrait) anchors the fitted preview to the top of a
      // FULL-height canvas viewport: the preview sits next to the toolbar
      // instead of centring mid-screen, while pinch-zoom and pan keep the whole
      // viewport to work with (a height-clamped wrapper would confine zoom to
      // the unzoomed image box).
      canvasVerticalAlign={layoutMode === 'compact' ? 'top' : 'center'}
    />
  );

  const editorBottomBarComponent = (
    <BottomBar
      filmstripHeight={bottomHeight}
      imageList={sortedImageList}
      imageRatings={imageRatings}
      isCopied={isCopied}
      isCopyDisabled={!selectedImage || !isLookEditable}
      isFilmstripVisible={hasVideoTimeline ? !timelineCollapsed : uiVisibility.filmstrip}
      isLoading={isViewLoading}
      isPasted={isPasted}
      isPasteDisabled={useEditorStore.getState().copiedAdjustments === null || !isLookEditable}
      isRatingDisabled={!selectedImage}
      isResizing={isResizing}
      multiSelectedPaths={multiSelectedPaths}
      onClearSelection={handleClearSelection}
      onContextMenu={handleThumbnailContextMenu}
      onEmptyAreaContextMenu={handleMainLibraryContextMenu}
      onCopy={handleCopyAdjustments}
      onOpenCopyPasteSettings={() => setUI({ isCopyPasteSettingsModalOpen: true })}
      onImageSelect={handleImageClick}
      onPaste={() => handlePasteAdjustments()}
      onRate={handleRate}
      onRequestThumbnails={requestThumbnails}
      onZoomChange={handleZoomChange}
      rating={imageRatings[selectedImage?.path || ''] || 0}
      flag={flag}
      selectedImage={selectedImage ?? undefined}
      showFilmstrip={layoutMode !== 'compact'}
      layoutMode={layoutMode}
      showZoomControls={!isTouchUi && videoKind !== 'project'}
      thumbnailAspectRatio={thumbnailAspectRatio}
      totalImages={sortedImageList.length}
    />
  );

  const editorBottomBarNode = (
    <div
      className={clsx(
        'flex flex-col w-full overflow-hidden shrink-0',
        !isResizing && !isInstantTransition && 'transition-all duration-300 ease-in-out',
      )}
      style={{
        maxHeight: isFullScreen ? '0px' : hasVideoTimeline ? `${bottomHeight + 100}px` : '500px',
        opacity: isFullScreen ? 0 : 1,
        gridArea: besideViewer ? 'timeline' : undefined,
      }}
    >
      {layoutMode !== 'compact' &&
        (isFilmstripInSidePanel && !hasVideoTimeline ? (
          <div className="h-2 shrink-0" />
        ) : (
          <Resizer
            direction={Orientation.Horizontal}
            onMouseDown={createResizeHandler(hasVideoTimeline ? 'timeline' : 'bottom', bottomHeight)}
            onDoubleClick={createResizeResetHandler(hasVideoTimeline ? 'timeline' : 'bottom')}
          />
        ))}
      {editorBottomBarComponent}
    </div>
  );

  const clipBarNode = hasClipBar ? (
    <div
      className={clsx(
        'shrink-0 overflow-hidden',
        !isResizing && !isInstantTransition && 'transition-all duration-300 ease-in-out',
      )}
      style={{ maxHeight: isFullScreen ? 0 : 56, opacity: isFullScreen ? 0 : 1 }}
    >
      <div className={layoutMode === 'compact' ? undefined : 'pt-2'}>
        <ClipBar compact={layoutMode === 'compact'} />
      </div>
    </div>
  ) : null;

  // PetalClip immersive layout (benchmark §1.1): the canvas fills the ENTIRE
  // viewport; the inspector overlays the bottom as a floating panel — the
  // preview image extends behind the tool rail and group bar. The top-edge
  // shadow + border creates the "floating card" look even when the image
  // content is light (backdrop-filter alone is too subtle on ArkWeb).
  const editorMobilePanelNode =
    layoutMode === 'compact' ? (
      <div
        className={clsx(
          'absolute bottom-0 inset-x-0 z-20 flex flex-col overflow-hidden',
          'rounded-t-3xl border-t border-x border-border-color/40',
          'shadow-[0_-8px_32px_rgba(0,0,0,0.18)]',
          !isResizing && !isInstantTransition && 'transition-all duration-300 ease-in-out',
        )}
        style={{
          height: isFullScreen ? 0 : isCompactSheetOpen ? compactEditorPanelHeight : compactEditorPanelCollapsedHeight,
          opacity: isFullScreen ? 0 : 1,
        }}
      >
        <Suspense fallback={null}>
          <PhoneInspector
            isCollapsed={isCompactPanelCollapsed}
            onTapGroup={handlePhoneGroupTap}
            bottomBar={editorBottomBarComponent}
            renderPanel={renderAppPanel}
          />
        </Suspense>
      </div>
    ) : null;

  return (
    <div
      ref={gridRef}
      className={clsx(
        'grow h-full min-h-0',
        besideViewer ? 'grid' : ['flex', layoutMode === 'compact' ? 'flex-col gap-2' : 'flex-col'],
      )}
      style={
        besideViewer
          ? {
              gridTemplateColumns: `${panelColumns} 0.5rem ${viewerColumn}`,
              gridTemplateRows: 'minmax(0, 1fr) auto',
              gridTemplateAreas: '"left split panels handle viewer" "timeline timeline timeline handle viewer"',
            }
          : undefined
      }
    >
      {/* Canvas fills the FULL viewport in compact — the inspector floats on
          top of it (PetalClip immersive pattern). The Editor keeps the whole
          viewport as its zoom/pan surface and anchors the fitted preview to
          the top itself (canvasVerticalAlign), so no height-clamped wrapper is
          needed here — clamping would confine pinch-zoom to the unzoomed
          image box. */}
      <div
        className={clsx(
          'relative flex-1 flex flex-col min-w-0',
          (layoutMode === 'compact' || besideViewer) && 'min-h-0',
          layoutMode === 'compact' && 'phone-editor-canvas',
        )}
        style={besideViewer ? { gridArea: 'viewer' } : undefined}
      >
        {editorNode}
        {layoutMode === 'compact' && (
          <>
            <Suspense fallback={null}>
              <PhoneScopes />
            </Suspense>
            <Suspense fallback={null}>
              <PhoneFilmstrip
                imageList={sortedImageList}
                selectedPath={selectedImage?.path}
                rating={imageRatings[selectedImage?.path || ''] || 0}
                bottomOffset={(() => {
                  if (isFullScreen) return 12;
                  const panel = Math.round(
                    isCompactSheetOpen ? compactEditorPanelHeight : compactEditorPanelCollapsedHeight,
                  );
                  // Float just above the panel, but never higher than just below
                  // the editor toolbar: a tall panel (masks/curves hit the 85%
                  // cap) would otherwise push the trigger into the toolbar row.
                  // 64 = editor chrome above the canvas, 44 = trigger height,
                  // 8 = breathing room.
                  const maxOffset = Math.max(12, viewportSize.height - 64 - 44 - 8);
                  return Math.min(panel + 12, maxOffset);
                })()}
                onImageSelect={(path) => handleImageClick(path, {})}
                onRate={(path, rating) => handleRate(rating, [path])}
                onRequestThumbnails={requestThumbnails}
              />
            </Suspense>
          </>
        )}
        {/* Inspector overlays the canvas bottom — image shows through */}
        {editorMobilePanelNode}
        <AnimatePresence>
          {isFilmstripInSidePanel && isDraggingFilmstrip && <FilmstripDropzone height={bottomPanelHeight} />}
        </AnimatePresence>
      </div>
      {clipBarNode}
      {besideViewer && (
        <div ref={leftRef} className="flex min-w-0 min-h-0" style={{ gridArea: 'left' }}>
          {leftPanels}
        </div>
      )}
      {besideViewer && (
        <div
          className="cursor-col-resize"
          style={{ gridArea: 'split' }}
          onPointerDown={dragSplit}
          onDoubleClick={() => setUI({ portraitSplit: DEFAULT_PORTRAIT_SPLIT })}
        />
      )}
      {besideViewer && (
        <div ref={panelsRef} className="flex min-w-0 min-h-0" style={{ gridArea: 'panels' }}>
          {sidePanels}
        </div>
      )}
      {besideViewer && (
        <div
          className="cursor-col-resize"
          style={{ gridArea: 'handle' }}
          onPointerDown={dragViewer}
          onDoubleClick={() => setUI({ viewerWidth: null })}
        />
      )}
      {layoutMode !== 'compact' && editorBottomBarNode}
    </div>
  );
}
