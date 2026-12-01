import { type RefObject, type PointerEvent as ReactPointerEvent, useEffect, useMemo, useState } from 'react';
import { useShallow } from 'zustand/react/shallow';
import clsx from 'clsx';
import { motion, AnimatePresence } from 'framer-motion';
import { useTranslation } from 'react-i18next';
import { useDroppable } from '@dnd-kit/core';

import Editor from '../panel/Editor';
import BottomBar from '../panel/BottomBar';
import Resizer from '../ui/Resizer';
import PhoneInspector from '../phone/inspector/PhoneInspector';
import { defaultToolFor } from '../phone/inspector/groups';
import PhoneScopes from '../phone/PhoneScopes';
import PhoneFilmstrip from '../phone/PhoneFilmstrip';

import { getZoomContentSize, useEditorStore } from '../../store/useEditorStore';
import { isFilmstripDocked, useUIStore } from '../../store/useUIStore';
import { useLibraryStore } from '../../store/useLibraryStore';
import { useProcessStore } from '../../store/useProcessStore';
import { getImageFlag } from '../../utils/imageFlags';

import { ImageFile } from '../../types/library';
import { Orientation, Panel } from '../../types/ui';
import { ThumbnailAspectRatio } from '../../types/settings';

interface EditorViewProps {
  transformWrapperRef: RefObject<any>;
  isResizing: boolean;
  layoutMode: 'compact' | 'wide' | 'full';
  isTouchUi: boolean;
  compactEditorPanelHeight: number;
  compactEditorPanelCollapsedHeight: number;
  thumbnailAspectRatio: ThumbnailAspectRatio;
  sortedImageList: ImageFile[];
  createResizeHandler: (stateKey: string, startSize: number) => (e: ReactPointerEvent<HTMLDivElement>) => void;
  createResizeResetHandler: (stateKey: string) => () => void;
  handleBackToLibrary: () => void;
  handleEditorContextMenu: (...args: any) => void;
  handleThumbnailContextMenu: (...args: any) => void;
  handleMainLibraryContextMenu?: (...args: any) => void;
  handleImageClick: (...args: any) => void;
  handleClearSelection: () => void;
  handleCopyAdjustments: () => void;
  handlePasteAdjustments: () => void;
  handleRate: (...args: any) => void;
  handleZoomChange: (zoom: number) => void;
  handlePanelSelect: (panelId: any) => void;
  requestThumbnails: any;
  renderAppPanel: (panelId: any, opts?: { compact?: boolean }) => React.ReactNode;
}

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
  isResizing,
  layoutMode,
  isTouchUi,
  compactEditorPanelHeight,
  compactEditorPanelCollapsedHeight,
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
    isFilmstripInSidePanel,
    isDraggingFilmstrip,
    setUI,
  } = useUIStore(
    useShallow((state) => ({
      isFullScreen: state.isFullScreen,
      isInstantTransition: state.isInstantTransition,
      uiVisibility: state.uiVisibility,
      bottomPanelHeight: state.bottomPanelHeight,
      isFilmstripInSidePanel: layoutMode === 'full' && isFilmstripDocked(state),
      isDraggingFilmstrip: state.activeLayoutDragItem === Panel.Filmstrip,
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

  const { isCopied, isPasted } = useProcessStore(
    useShallow((state) => ({
      isCopied: state.isCopied,
      isPasted: state.isPasted,
    })),
  );

  // Phone sheet (P2 §3): the group strip is always visible; the inspector body
  // collapses when the active group is tapped again. Group tap semantics:
  // tapping the open group collapses the sheet, tapping another group switches
  // and keeps the sheet open.
  const [isCompactPanelCollapsed, setCompactPanelCollapsed] = useState(false);
  const isCompactSheetOpen = !isCompactPanelCollapsed;

  const phoneInspectorGroup = useUIStore((state) => state.phoneInspector.group);

  // Dynamic canvas height (compact): size the editor area to chrome +
  // width-fitted image height so the preview top-aligns instead of
  // centering mid-screen. Uses the orientation/crop-aware content size
  // from the editor store, so rotation and crop changes recompute it.
  // Portrait/tall images clamp to the full viewport height and still fill
  // it edge to edge (extending behind the floating inspector).
  const imageContentSize = useEditorStore(useShallow(getZoomContentSize));
  const [viewportSize, setViewportSize] = useState(() =>
    typeof window === 'undefined' ? { w: 0, h: 0 } : { w: window.innerWidth, h: window.innerHeight },
  );
  useEffect(() => {
    const onResize = () => setViewportSize({ w: window.innerWidth, h: window.innerHeight });
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, []);
  const compactCanvasHeight = useMemo(() => {
    if (layoutMode !== 'compact' || !imageContentSize.width || !imageContentSize.height) return undefined;
    const { w: viewportW, h: viewportH } = viewportSize;
    if (!viewportW || !viewportH) return undefined;
    // Editor root chrome (Editor.tsx): p-2 padding (8+8) + max-h-25 toolbar
    // (100) + gap-2 (8), all in CSS px; padding collapses in fullscreen.
    const chrome = isFullScreen ? 0 : 116;
    const editorPaddingW = isFullScreen ? 0 : 16;
    const fittedH = ((viewportW - editorPaddingW) * imageContentSize.height) / imageContentSize.width;
    return Math.round(Math.min(viewportH, chrome + fittedH));
  }, [layoutMode, imageContentSize.width, imageContentSize.height, viewportSize, isFullScreen]);

  const handlePhoneGroupTap = (id: typeof phoneInspectorGroup) => {
    if (id === phoneInspectorGroup && !isCompactPanelCollapsed) {
      setCompactPanelCollapsed(true);
      return;
    }
    setCompactPanelCollapsed(false);
    if (id !== phoneInspectorGroup) {
      // Group switches close any open sheet — a sheet belongs to its tool.
      setUI({ phoneInspector: { group: id, tool: defaultToolFor(id) }, phoneSheet: null });
    }
  };

  const editorNode = (
    <Editor
      onBackToLibrary={handleBackToLibrary}
      onContextMenu={handleEditorContextMenu}
      onImageSelect={handleImageClick}
      transformWrapperRef={transformWrapperRef}
    />
  );

  const editorBottomBarComponent = (
    <BottomBar
      filmstripHeight={bottomPanelHeight}
      imageList={sortedImageList}
      imageRatings={imageRatings}
      isCopied={isCopied}
      isCopyDisabled={!selectedImage}
      isFilmstripVisible={uiVisibility.filmstrip}
      isLoading={isViewLoading}
      isPasted={isPasted}
      isPasteDisabled={useEditorStore.getState().copiedAdjustments === null}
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
      showZoomControls={!isTouchUi}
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
        maxHeight: isFullScreen ? '0px' : '500px',
        opacity: isFullScreen ? 0 : 1,
      }}
    >
      {layoutMode !== 'compact' &&
        (isFilmstripInSidePanel ? (
          <div className="h-2 shrink-0" />
        ) : (
          <Resizer
            direction={Orientation.Horizontal}
            onMouseDown={createResizeHandler('bottom', bottomPanelHeight)}
            onDoubleClick={createResizeResetHandler('bottom')}
          />
        ))}
      {editorBottomBarComponent}
    </div>
  );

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
        <PhoneInspector
          isCollapsed={isCompactPanelCollapsed}
          onTapGroup={handlePhoneGroupTap}
          bottomBar={editorBottomBarComponent}
          renderPanel={renderAppPanel}
        />
      </div>
    ) : null;

  return (
    <div className={clsx('flex grow h-full min-h-0', 'flex-col')}>
      {/* Canvas fills the FULL viewport in compact — the inspector floats on
          top of it (PetalClip immersive pattern). The editorNode wrapper gets
          a JS-computed height (chrome + fitted image height) so the image
          top-aligns; the floating panel/scopes/filmstrip stay anchored to
          this full-height parent. */}
      <div className={clsx('relative flex-1 flex flex-col min-w-0 min-h-0')}>
        <div
          className={clsx('flex flex-col min-w-0 min-h-0', !compactCanvasHeight && 'flex-1')}
          style={compactCanvasHeight ? { height: compactCanvasHeight, flexShrink: 0 } : undefined}
        >
          {editorNode}
        </div>
        {layoutMode === 'compact' && (
          <>
            <PhoneScopes />
            <PhoneFilmstrip
              imageList={sortedImageList}
              selectedPath={selectedImage?.path}
              rating={imageRatings[selectedImage?.path || ''] || 0}
              bottomOffset={
                isFullScreen
                  ? 12
                  : Math.round(isCompactSheetOpen ? compactEditorPanelHeight : compactEditorPanelCollapsedHeight) + 12
              }
              onImageSelect={(path) => handleImageClick(path, {} as React.MouseEvent)}
              onRate={(path, rating) => handleRate(rating, [path])}
              onRequestThumbnails={requestThumbnails}
            />
          </>
        )}
        {/* Inspector overlays the canvas bottom — image shows through */}
        {editorMobilePanelNode}
        <AnimatePresence>
          {isFilmstripInSidePanel && isDraggingFilmstrip && <FilmstripDropzone height={bottomPanelHeight} />}
        </AnimatePresence>
      </div>
      {layoutMode !== 'compact' && editorBottomBarNode}
    </div>
  );
}
