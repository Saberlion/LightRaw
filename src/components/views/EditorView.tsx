import { type RefObject, type PointerEvent as ReactPointerEvent, useMemo } from 'react';
import { useShallow } from 'zustand/react/shallow';
import clsx from 'clsx';
import { motion, AnimatePresence } from 'framer-motion';
import { useTranslation } from 'react-i18next';
import { useDroppable } from '@dnd-kit/core';

import Editor from '../panel/Editor';
import BottomBar from '../panel/BottomBar';
import Resizer from '../ui/Resizer';
import PhoneInspector from '../phone/inspector/PhoneInspector';
import {
  defaultToolFor,
  getPhoneToolGroup,
  PHONE_PANEL_COLLAPSED_HEIGHT,
  PHONE_PANEL_DEFAULT_RATIO,
  PHONE_PANEL_MAX_HEIGHT,
  PHONE_PANEL_MIN_HEIGHT,
  sheetForTool,
} from '../phone/inspector/groups';
import PhoneScopes from '../phone/PhoneScopes';
import PhoneFilmstrip from '../phone/PhoneFilmstrip';

import { getZoomContentSize, useEditorStore } from '../../store/useEditorStore';
import { isFilmstripDocked, useUIStore } from '../../store/useUIStore';
import { useLibraryStore } from '../../store/useLibraryStore';
import { useProcessStore } from '../../store/useProcessStore';
import { getImageFlag } from '../../utils/imageFlags';
import { useViewportSize } from '../../hooks/useViewportSize';

import { ImageFile } from '../../types/library';
import { Orientation, Panel } from '../../types/ui';
import { ThumbnailAspectRatio } from '../../types/settings';

interface EditorViewProps {
  transformWrapperRef: RefObject<any>;
  isResizing: boolean;
  layoutMode: 'compact' | 'wide' | 'full';
  isTouchUi: boolean;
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
}

/** The subset of a pointer/mouse event the image-click handler actually reads.
 * Phone surfaces (filmstrip drawer) have no DOM event to forward, and casting
 * `{}` to React.MouseEvent only works until some layer calls preventDefault. */
export interface PhoneImageClickModifiers {
  ctrlKey?: boolean;
  metaKey?: boolean;
  shiftKey?: boolean;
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

  // Dynamic canvas height (compact): size the editor area to chrome +
  // width-fitted image height so the preview top-aligns instead of
  // centering mid-screen. Uses the orientation/crop-aware content size
  // from the editor store, so rotation and crop changes recompute it.
  // Portrait/tall images clamp to the full viewport height and still fill
  // it edge to edge (extending behind the floating inspector).
  const imageContentSize = useEditorStore(useShallow(getZoomContentSize));
  const compactCanvasHeight = useMemo(() => {
    // Full-screen preview keeps the natural flex height: there is no toolbar
    // chrome to reserve, and clamping to the fitted image height would pin a
    // landscape image to the top of a portrait viewport with dead space below.
    if (layoutMode !== 'compact' || isFullScreen) return undefined;
    if (!imageContentSize.width || !imageContentSize.height) return undefined;
    const { width: viewportW, height: viewportH } = viewportSize;
    if (!viewportW || !viewportH) return undefined;
    // Editor root chrome above the image viewport (Editor.tsx): p-2 top
    // padding (8) + EditorToolbar root h-12 (48) + gap-2 (8) = 64 CSS px.
    // NOTE: the toolbar container's max-h-25 is a CAP, not its height.
    const chrome = 64;
    const editorPaddingW = 16; // Editor root p-2, both sides
    const fittedH = ((viewportW - editorPaddingW) * imageContentSize.height) / imageContentSize.width;
    return Math.round(Math.min(viewportH, chrome + fittedH));
  }, [layoutMode, isFullScreen, imageContentSize.width, imageContentSize.height, viewportSize]);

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
