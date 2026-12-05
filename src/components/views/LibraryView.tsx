import { useCallback } from 'react';
import { useShallow } from 'zustand/react/shallow';

import MainLibrary from '../panel/MainLibrary';
import BottomBar from '../panel/BottomBar';

import { useUIStore } from '../../store/useUIStore';
import { useLibraryStore } from '../../store/useLibraryStore';
import { useEditorStore } from '../../store/useEditorStore';
import { selectAiModelDownloadStatus, selectAiTaggingJob, useProcessStore } from '../../store/useProcessStore';
import { useSettingsStore } from '../../store/useSettingsStore';

import { ImageFile } from '../../types/library';
import { LibraryViewMode, ThumbnailAspectRatio, ThumbnailSize } from '../../types/settings';
import { GroupBadgeInfo, GroupId } from '../../utils/imageGrouping';
import { getImageFlag } from '../../utils/imageFlags';

interface LibraryViewProps {
  sortedImageList: ImageFile[];
  groupBadgeInfo: Map<GroupId, GroupBadgeInfo> | null;
  thumbnailSize: ThumbnailSize;
  thumbnailAspectRatio: ThumbnailAspectRatio;
  libraryViewMode: LibraryViewMode;
  isTouchUi: boolean;
  layoutMode: 'compact' | 'wide' | 'full';
  setThumbnailSize: (size: ThumbnailSize) => void;
  setThumbnailAspectRatio: (ratio: ThumbnailAspectRatio) => void;
  setLibraryViewMode: (mode: LibraryViewMode) => void;
  handleClearSelection: () => void;
  handleLibraryImageSingleClick: (...args: any) => void;
  handleImageSelect: (...args: any) => void;
  handleRate: (...args: any) => void;
  handleThumbnailContextMenu: (...args: any) => void;
  handleMainLibraryContextMenu: (...args: any) => void;
  handleContinueSession: (...args: any) => void;
  handleGoHome: (...args: any) => void;
  handleOpenFolder: (...args: any) => void;
  handleNavigateToFolder: (path: string) => void;
  handleImportClick: (path: string, source?: 'files' | 'album') => void;
  handleLibraryRefresh: () => Promise<void>;
  handleCopyAdjustments: () => void;
  handlePasteAdjustments: () => void;
  handleResetAdjustments: () => void;
  requestThumbnails: any;
  /** Phone gallery: date section headers (see MainLibrary). */
  groupByDate?: boolean;
  /** Phone tab shell: compact header + smaller default thumbnails. */
  isPhoneLayout?: boolean;
  /** Phone floating nav: grid bottom spacer height (see MainLibrary). */
  gridBottomInset?: number;
  /** Phone tab shell: the shell owns the bottom bar area (tab nav / batch
   * actions), so the library BottomBar would stack on top of it. */
  hideBottomBar?: boolean;
  /** Phone splash-host settings overlay: forwards the mount host's
   * phone-native settings renderer into MainLibrary (isolation gate: the
   * phone page may only enter shared files through render props owned by
   * App.tsx). */
  renderPhoneSettings?: () => React.ReactNode;
}

export default function LibraryView({
  sortedImageList,
  groupBadgeInfo,
  thumbnailSize,
  thumbnailAspectRatio,
  libraryViewMode,
  isTouchUi,
  layoutMode,
  setThumbnailSize,
  setThumbnailAspectRatio,
  setLibraryViewMode,
  handleClearSelection,
  handleLibraryImageSingleClick,
  handleImageSelect,
  handleRate,
  handleThumbnailContextMenu,
  handleMainLibraryContextMenu,
  handleContinueSession,
  handleGoHome,
  handleOpenFolder,
  handleNavigateToFolder,
  handleImportClick,
  handleLibraryRefresh,
  handleCopyAdjustments,
  handlePasteAdjustments,
  handleResetAdjustments,
  requestThumbnails,
  groupByDate = false,
  isPhoneLayout = false,
  gridBottomInset = 0,
  hideBottomBar = false,
  renderPhoneSettings,
}: LibraryViewProps) {
  const { activeView, setUI } = useUIStore(
    useShallow((state) => ({
      activeView: state.activeView,
      setUI: state.setUI,
    })),
  );

  const {
    rootPaths,
    currentFolderPath,
    libraryActivePath,
    multiSelectedPaths,
    imageList,
    imageRatings,
    isViewLoading,
    isTreeLoading,
  } = useLibraryStore(
    useShallow((state) => ({
      rootPaths: state.rootPaths,
      currentFolderPath: state.currentFolderPath,
      libraryActivePath: state.libraryActivePath,
      multiSelectedPaths: state.multiSelectedPaths,
      imageList: state.imageList,
      imageRatings: state.imageRatings,
      isViewLoading: state.isViewLoading,
      isTreeLoading: state.isTreeLoading,
    })),
  );

  const { appSettings, supportedTypes, theme, isOhos, handleSettingsChange } = useSettingsStore(
    useShallow((state) => ({
      appSettings: state.appSettings,
      supportedTypes: state.supportedTypes,
      theme: state.theme,
      isOhos: state.isOhos,
      handleSettingsChange: state.handleSettingsChange,
    })),
  );

  const { aiModelDownloadStatus, aiTaggingJob, importState, isCopied, isPasted } = useProcessStore(
    useShallow((state) => ({
      aiModelDownloadStatus: selectAiModelDownloadStatus(state),
      aiTaggingJob: selectAiTaggingJob(state),
      importState: state.importState,
      isCopied: state.isCopied,
      isPasted: state.isPasted,
    })),
  );

  const handleMainLibraryImportClick = useCallback(
    () => handleImportClick(currentFolderPath as string),
    [handleImportClick, currentFolderPath],
  );
  const handleImportFromAlbum = useCallback(
    () => handleImportClick(currentFolderPath as string, 'album'),
    [handleImportClick, currentFolderPath],
  );

  return (
    <div className="flex flex-row grow h-full min-h-0">
      <div className="flex-1 flex flex-col min-w-0 gap-2">
        <MainLibrary
          activePath={libraryActivePath}
          aiModelDownloadStatus={aiModelDownloadStatus}
          aiTaggingJob={aiTaggingJob}
          appSettings={appSettings}
          currentFolderPath={currentFolderPath}
          groupBadgeInfo={groupBadgeInfo}
          groupByDate={groupByDate}
          isPhoneLayout={isPhoneLayout}
          gridBottomInset={gridBottomInset}
          imageList={sortedImageList}
          imageRatings={imageRatings}
          importState={importState}
          isLoading={isViewLoading}
          isTreeLoading={isTreeLoading}
          isTouchUi={isTouchUi}
          libraryViewMode={libraryViewMode}
          multiSelectedPaths={multiSelectedPaths}
          onClearSelection={handleClearSelection}
          onContextMenu={handleThumbnailContextMenu}
          onNavigateToFolder={handleNavigateToFolder}
          onContinueSession={handleContinueSession}
          onEmptyAreaContextMenu={handleMainLibraryContextMenu}
          onGoHome={handleGoHome}
          onImageClick={handleLibraryImageSingleClick}
          onImageDoubleClick={handleImageSelect}
          onImportClick={handleMainLibraryImportClick}
          onImportFromAlbum={isOhos ? handleImportFromAlbum : undefined}
          onLibraryRefresh={handleLibraryRefresh}
          onOpenFolder={handleOpenFolder}
          onSettingsChange={handleSettingsChange}
          onThumbnailAspectRatioChange={setThumbnailAspectRatio}
          onThumbnailSizeChange={setThumbnailSize}
          onRequestThumbnails={requestThumbnails}
          renderPhoneSettings={renderPhoneSettings}
          rootPaths={rootPaths}
          setLibraryViewMode={setLibraryViewMode}
          theme={theme}
          thumbnailAspectRatio={thumbnailAspectRatio}
          thumbnailSize={thumbnailSize}
        />
        {rootPaths && rootPaths.length > 0 && !hideBottomBar && (
          <BottomBar
            isCopied={isCopied}
            isCopyDisabled={multiSelectedPaths.length === 0}
            isExportDisabled={multiSelectedPaths.length === 0}
            isLibraryView={true}
            layoutMode={layoutMode}
            isPasted={isPasted}
            isPasteDisabled={useEditorStore.getState().copiedAdjustments === null || multiSelectedPaths.length === 0}
            isRatingDisabled={multiSelectedPaths.length === 0}
            isResetDisabled={multiSelectedPaths.length === 0}
            multiSelectedPaths={multiSelectedPaths}
            onCopy={handleCopyAdjustments}
            onExportClick={() =>
              setUI((state) => ({ isLibraryExportPanelVisible: !state.isLibraryExportPanelVisible }))
            }
            onOpenCopyPasteSettings={() => setUI({ isCopyPasteSettingsModalOpen: true })}
            onPaste={() => handlePasteAdjustments()}
            onRate={handleRate}
            onReset={() => handleResetAdjustments()}
            rating={imageRatings[libraryActivePath || ''] || 0}
            flag={getImageFlag(imageList, libraryActivePath)}
            thumbnailAspectRatio={thumbnailAspectRatio}
            totalImages={imageList.length}
          />
        )}
      </div>
    </div>
  );
}
