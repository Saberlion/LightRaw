import { useCallback, useRef } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { open } from '@tauri-apps/plugin-dialog';
import { dirname, homeDir } from '@tauri-apps/api/path';
import { toast } from 'react-toastify';
import i18n from 'i18next';
import { findImage } from '../utils/imageFlags';
import { findAlbum, selectionWith, useLibraryStore } from '../store/useLibraryStore';
import { canvasToolState, useEditorStore } from '../store/useEditorStore';
import { useUIStore } from '../store/useUIStore';
import { useProcessStore } from '../store/useProcessStore';
import { useSettingsStore } from '../store/useSettingsStore';
import { confirmProjectLeave, enterLibrary, routeLibraryOpen } from '../store/videoIntegration';
import { Invokes } from '../types/invokes';
import { LibraryViewMode } from '../types/settings';
import { AlbumItem, ExifSortValues, ImageFile } from '../types/library';
import { INITIAL_ADJUSTMENTS } from '../utils/adjustments';
import { loadImage } from '../utils/backendPayload';
import { adjustmentsFromMetadata } from '../utils/developDefaults';
import { isSameValue } from '../utils/editHistory';
import { globalImageCache } from '../utils/ImageLRUCache';
import { decodeImage } from '../utils/decodeImage';
import { debouncedSave, debouncedSetHistory } from './useEditorActions';
import { notifyEmbeddedPreview } from './useImageLoader';
import { clearLibrarySelection } from './useLibraryActions';
import { computeSortedLibrary } from './useSortedLibrary';
import { getImmichAlbumImages, isImmichAlbumId } from '../utils/immichApi';
import { isLibraryViewId, libraryViewFor } from '../store/useNavigatorStore';
import { addFolderToLibrary, loadFolderChildren, samePath } from '../utils/libraryOps';
import { clearThumbnailQueue, readSortValues } from '../utils/thumbnails';

export interface AppNavigationProps {
  // Late-bound import entry point (handleImportClick from useFileOperations).
  // useAppNavigation runs before useFileOperations in App.tsx while the latter
  // depends on this hook's handleSelectSubfolder - a cycle - so App.tsx stores
  // the importer in this ref right after useFileOperations returns.
  importFilesRef?: React.MutableRefObject<((targetPath: string, source?: 'files' | 'album') => Promise<void>) | null>;
  refs: {
    transformWrapperRef: React.RefObject<any>;
    preloadedDataRef: React.RefObject<any>;
    cachedEditStateRef: React.RefObject<any>;
    selectedImagePathRef: React.RefObject<string | null>;
    isBackendReadyRef: React.RefObject<boolean>;
    latestRenderedJobIdRef: React.RefObject<number>;
    previewJobIdRef: React.RefObject<number>;
    currentResRef: React.RefObject<number>;
    prevAdjustmentsRef: React.RefObject<any>;
  };
}

let exifLoadGeneration = 0;
let imageSelectGeneration = 0;

const loadExifForImages = async (
  files: ImageFile[],
  sortKey: string,
  setLibrary: ReturnType<typeof useLibraryStore.getState>['setLibrary'],
) => {
  const exifSortKeys = ['date_taken', 'iso', 'shutter_speed', 'aperture', 'focal_length'];
  const isExifSortActive = exifSortKeys.includes(sortKey);
  const generation = ++exifLoadGeneration;

  const { exifByPath: previousExif, exifSortValues: previousSortValues } = useLibraryStore.getState();
  const knownExif: Record<string, Record<string, string>> = {};
  const knownSortValues: Record<string, ExifSortValues> = {};
  for (const file of files) {
    const exif = previousExif[file.path] || file.exif;
    if (exif) knownExif[file.path] = exif;
    const sortValues = previousSortValues[file.path];
    if (sortValues) knownSortValues[file.path] = sortValues;
  }

  if (isExifSortActive) {
    Object.assign(
      knownSortValues,
      await readSortValues(files.map((f) => f.path).filter((path) => !knownSortValues[path])),
    );
    if (generation !== exifLoadGeneration) return;
  }
  const listed = new Set(files.map((file) => file.path));
  const editing = useEditorStore.getState().selectedImage?.path;
  if (editing) listed.add(editing);
  const keep = (path: string | null) => (path && listed.has(path) ? path : null);
  setLibrary((state) => {
    const selected = state.multiSelectedPaths.filter((path) => listed.has(path));
    return {
      imageList: files,
      exifByPath: knownExif,
      exifSortValues: knownSortValues,
      multiSelectedPaths: selected.length === state.multiSelectedPaths.length ? state.multiSelectedPaths : selected,
      libraryActivePath: keep(state.libraryActivePath),
      selectionAnchorPath: keep(state.selectionAnchorPath),
    };
  });
};

export function useAppNavigation({ importFilesRef, refs }: AppNavigationProps) {
  const {
    transformWrapperRef,
    preloadedDataRef,
    cachedEditStateRef,
    selectedImagePathRef,
    isBackendReadyRef,
    latestRenderedJobIdRef,
    previewJobIdRef,
    currentResRef,
    prevAdjustmentsRef,
  } = refs;

  const folderRequestRef = useRef(0);

  const goHome = useCallback(() => {
    ++folderRequestRef.current;
    enterLibrary();
    useLibraryStore.getState().setLibrary({
      rootPaths: [],
      currentFolderPath: null,
      activeAlbumId: null,
      imageList: [],
      imageRatings: {},
      folderTrees: [],
      multiSelectedPaths: [],
      libraryActivePath: null,
      expandedFolders: new Set(),
    });
    useUIStore.getState().setUI({ isLibraryExportPanelVisible: false });
  }, []);

  const handleGoHome = useCallback(() => {
    void confirmProjectLeave().then((confirmed) => {
      if (confirmed) goHome();
    });
  }, [goHome]);

  const resetEditorView = useCallback(() => {
    transformWrapperRef.current?.resetTransform(0);
    useEditorStore.getState().setEditor({
      zoom: 1,
      showOriginal: false,
      previewOverride: null,
    });
  }, [refs]);

  const backToLibrary = useCallback(() => {
    const projectPath = enterLibrary();
    const { selectedImage } = useEditorStore.getState();
    const { setLibrary } = useLibraryStore.getState();
    const { setUI } = useUIStore.getState();

    if (!projectPath && selectedImage?.path && cachedEditStateRef.current) {
      globalImageCache.set(selectedImage.path, cachedEditStateRef.current);
    }
    resetEditorView();

    debouncedSave.flush();
    debouncedSetHistory.flush();

    const lastActivePath = projectPath ?? selectedImage?.path ?? null;
    const isStillVisible =
      lastActivePath !== null &&
      computeSortedLibrary(useLibraryStore.getState(), useSettingsStore.getState()).some(
        (img) => img.path === lastActivePath,
      );

    if (isStillVisible) {
      setLibrary({ libraryActivePath: lastActivePath });
    } else if (!projectPath) {
      clearLibrarySelection();
    }
    // isFullScreen must not survive an editor exit: it is only cleared inside
    // toggleFullScreen otherwise, and re-entering the editor would reopen into
    // the chrome-less preview (no toolbar/sheet, keyboard-only exits).
    // The phone overlays are editor-scoped for the same reason: a drawer or
    // sheet left open here would (a) swallow the next back gesture in the
    // library — the back chain closes overlays before navigating — and
    // (b) reappear on top of the editor the next time it mounts.
    setUI({
      activeView: 'library',
      slideDirection: 1,
      isFullScreen: false,
      phoneSheet: null,
      phoneFilmstripOpen: false,
    });
  }, [refs, resetEditorView]);

  const handleBackToLibrary = useCallback(() => {
    void confirmProjectLeave().then((confirmed) => {
      if (confirmed) backToLibrary();
    });
  }, [backToLibrary]);

  const handleImageSelect = useCallback(
    async (path: string, openInEditor: boolean = true) => {
      if (openInEditor && findImage(useLibraryStore.getState().imageList, path)?.is_offline) {
        toast.info(i18n.t('library.navigator.fileOffline'));
        return;
      }
      if (routeLibraryOpen(path, openInEditor)) return;
      const generation = ++imageSelectGeneration;
      const { selectedImage, isSliderDragging, resetHistory, stashHistory, setEditor } = useEditorStore.getState();
      const { setLibrary } = useLibraryStore.getState();
      const { setUI } = useUIStore.getState();
      const wasEditorVisible = useUIStore.getState().activeView === 'editor';

      if (openInEditor) {
        setUI({ activeView: 'editor' });
      }

      if (selectedImage?.path === path) return;

      debouncedSave.flush();

      if (selectedImage?.path && cachedEditStateRef.current) {
        globalImageCache.set(selectedImage.path, cachedEditStateRef.current);
      }

      const cachedThumb = useProcessStore.getState().thumbnails[path];
      const cachedMedium = useProcessStore.getState().mediumThumbnails[path] || cachedThumb;

      const cached = globalImageCache.get(path);
      const isFrontendCached = Boolean(cached && cached.selectedImage?.isReady);
      const canKeepWgpuLive =
        useSettingsStore.getState().appSettings?.useWgpuRenderer !== false &&
        wasEditorVisible &&
        useEditorStore.getState().wgpuPhase === 'live';
      const isCachedInBackend = canKeepWgpuLive
        ? await invoke<boolean>('is_image_cached', { path }).catch(() => false)
        : false;

      if (generation !== imageSelectGeneration) return;

      const keepWgpuLive = canKeepWgpuLive && isCachedInBackend && useEditorStore.getState().wgpuPhase === 'live';

      if (!keepWgpuLive) {
        await decodeImage((isFrontendCached && cached?.finalPreviewUrl) || cachedMedium);
        if (generation !== imageSelectGeneration) return;
        setEditor({ wgpuPhase: 'hidden' });
      }

      stashHistory();
      selectedImagePathRef.current = path;

      setLibrary({
        multiSelectedPaths: selectionWith(path),
        libraryActivePath: path,
        selectionAnchorPath: path,
      });

      setEditor({
        showOriginal: false,
        activeMaskId: null,
        activeMaskContainerId: null,
        activeAiPatchContainerId: null,
        activeAiSubMaskId: null,
        ...canvasToolState(),
        activeRelightLightId: null,
        previewOverride: null,
      });

      setUI({
        isLibraryExportPanelVisible: false,
        // A sheet belongs to the image it was opened for — do not carry it
        // across images. The filmstrip drawer deliberately survives: browsing
        // images from the drawer is its whole purpose.
        phoneSheet: null,
      });

      if (isFrontendCached && cached) {
        setEditor({
          selectedImage: {
            ...cached.selectedImage,
            thumbnailUrl: cachedMedium || cached.selectedImage.thumbnailUrl,
          },
          originalSize: cached.originalSize,
          histogram: cached.histogram,
          waveform: cached.waveform,
          finalPreviewUrl: cached.finalPreviewUrl,
          uncroppedAdjustedPreviewUrl: cached.uncroppedPreviewUrl,
        });

        setEditor({ adjustments: cached.adjustments });
        resetHistory(cached.adjustments, path, true);
        prevAdjustmentsRef.current = { path, adjustments: cached.adjustments };

        setLibrary({ isViewLoading: false });

        latestRenderedJobIdRef.current = previewJobIdRef.current;
        isBackendReadyRef.current = false;
        currentResRef.current = Infinity;

        loadImage(path)
          .then((_result: any) => {
            if (selectedImagePathRef.current !== path) return;
            isBackendReadyRef.current = true;
            currentResRef.current = 0;
            setEditor({ originalSize: { width: _result.width, height: _result.height } });
            notifyEmbeddedPreview(_result);
          })
          .catch((err: any) => {
            if (selectedImagePathRef.current !== path) return;
            if (!String(err).includes('cancelled')) console.error('Background load_image failed on cache hit:', err);
            isBackendReadyRef.current = true;
            currentResRef.current = 0;
          });

        invoke(Invokes.LoadMetadata, { path })
          .then((metadata: any) => {
            if (selectedImagePathRef.current !== path) return;
            const freshAdjustments = adjustmentsFromMetadata(metadata.adjustments);
            if (!isSliderDragging && !isSameValue(cached.adjustments, freshAdjustments)) {
              setEditor({ adjustments: freshAdjustments });
              resetHistory(freshAdjustments, path, true);
              prevAdjustmentsRef.current = { path, adjustments: freshAdjustments };
              globalImageCache.set(path, { ...cached, adjustments: freshAdjustments });
            }
          })
          .catch((err) => console.error('Failed background metadata sync on cache hit:', err));

        return;
      }

      isBackendReadyRef.current = true;

      const imageFile = useLibraryStore.getState().imageList.find((img) => img.path === path);
      setEditor({
        selectedImage: {
          exif: null,
          group_id: imageFile?.group_id ?? null,
          height: 0,
          isRaw: false,
          isReady: false,
          metadata: null,
          path,
          thumbnailUrl: cachedMedium,
          width: 0,
        },
        originalSize: { width: 0, height: 0 },
        histogram: null,
        waveform: null,
        uncroppedAdjustedPreviewUrl: null,
      });

      setLibrary({ isViewLoading: true });

      setEditor((state) => {
        const prev = state.finalPreviewUrl;
        if (prev?.startsWith('blob:') && !globalImageCache.isProtected(prev)) {
          setTimeout(() => {
            if (!globalImageCache.isProtected(prev)) {
              URL.revokeObjectURL(prev);
            }
          }, 250);
        }
        return { finalPreviewUrl: null };
      });

      setEditor((state) => {
        if (state.interactivePatch?.url) URL.revokeObjectURL(state.interactivePatch.url);
        return { interactivePatch: null };
      });
    },
    [refs],
  );

  const handleSelectSubfolder = useCallback(
    async (
      path: string | null,
      isNewRoot = false,
      preloadedImages?: ImageFile[],
      expandParents = true,
      preserveEditor = false,
      skipHistory = false,
    ) => {
      if (!preserveEditor && !(await confirmProjectLeave())) return;
      const requestId = ++folderRequestRef.current;
      const isCurrentRequest = () =>
        folderRequestRef.current === requestId && useLibraryStore.getState().currentFolderPath === path;
      const { appSettings, handleSettingsChange } = useSettingsStore.getState();
      const { pinnedFolders } = appSettings || { pinnedFolders: [] };
      const { setLibrary, sortCriteria, navHistory, navIndex } = useLibraryStore.getState();
      const { setUI } = useUIStore.getState();
      const { selectedImage, resetHistory, stashHistory, setEditor } = useEditorStore.getState();
      const libraryViewMode = appSettings?.libraryViewMode;

      if (!skipHistory && path) {
        useLibraryStore.getState().pushNavHistory({ type: 'folder', path });
      }

      const projectPath = preserveEditor ? null : enterLibrary();

      if (!preserveEditor) {
        clearThumbnailQueue();
        setLibrary({
          isViewLoading: true,
          activeAlbumId: null,
          libraryScrollTop: skipHistory ? (navHistory[navIndex].scrollTop ?? 0) : 0,
        });
        globalImageCache.clear();
        if (useUIStore.getState().activeView === 'editor') resetEditorView();
        setUI({ activeView: 'library', isFullScreen: false });
      } else {
        setLibrary({ isViewLoading: true, activeAlbumId: null });
      }

      try {
        const { rootPaths, expandedFolders: currentExpandedFolders } = useLibraryStore.getState();
        let newExpandedFolders = new Set(currentExpandedFolders);

        if (isNewRoot && path) {
          newExpandedFolders = new Set([path]);
          if (appSettings) {
            handleSettingsChange({ ...appSettings, lastRootPath: path } as any);
          }
        } else if (path && expandParents) {
          const allRoots = [...(rootPaths || []), ...(pinnedFolders || [])].filter(Boolean) as string[];
          const isInsideRoot = (r: string) =>
            path === r || (path.startsWith(r) && (/[\\/]$/.test(r) || ['/', '\\'].includes(path[r.length])));
          const relevantRoot = allRoots
            .filter(isInsideRoot)
            .reduce<string | undefined>((best, r) => (!best || r.length > best.length ? r : best), undefined);

          if (relevantRoot) {
            const separator = path.includes('/') ? '/' : '\\';
            const parentSeparatorIndex = path.lastIndexOf(separator);

            if (parentSeparatorIndex > -1 && path.length > relevantRoot.length) {
              let current = path.substring(0, parentSeparatorIndex);
              while (current && current.length >= relevantRoot.length) {
                newExpandedFolders.add(current);
                const nextParentIndex = current.lastIndexOf(separator);
                if (nextParentIndex === -1 || current === relevantRoot) break;
                current = current.substring(0, nextParentIndex);
              }
            }
            newExpandedFolders.add(relevantRoot);
          }
        }

        setLibrary({
          currentFolderPath: path,
          expandedFolders: newExpandedFolders,
          ...(preserveEditor ? {} : { imageList: [], multiSelectedPaths: [], libraryActivePath: null }),
        });

        const outermostOpened = isNewRoot
          ? null
          : [...newExpandedFolders]
              .filter((folder) => !currentExpandedFolders.has(folder))
              .reduce<string | null>((best, folder) => (!best || folder.length < best.length ? folder : best), null);
        if (outermostOpened) loadFolderChildren(outermostOpened).catch(console.error);

        if (!preserveEditor && !projectPath && selectedImage) {
          debouncedSave.flush();
          stashHistory();
          setEditor({ selectedImage: null, finalPreviewUrl: null, uncroppedAdjustedPreviewUrl: null, histogram: null });
          setEditor({ adjustments: INITIAL_ADJUSTMENTS });
          resetHistory(INITIAL_ADJUSTMENTS, null);
        }

        const command =
          libraryViewMode === LibraryViewMode.Recursive ? Invokes.ListImagesRecursive : Invokes.ListImagesInDir;

        let files: ImageFile[];
        if (preloadedImages) {
          files = preloadedImages;
        } else {
          files = await invoke(command, { path });
          if (!isCurrentRequest()) return;
        }

        const initialRatings: Record<string, number> = {};
        files.forEach((f) => {
          if (f.rating) initialRatings[f.path] = f.rating;
        });
        setLibrary({ imageRatings: initialRatings });

        await loadExifForImages(files, sortCriteria.key, setLibrary);
      } catch (err) {
        if (!isCurrentRequest()) return;
        console.error('Failed to load folder contents:', err);
        toast.error('Failed to load images from the selected folder.');
      } finally {
        if (isCurrentRequest()) {
          useLibraryStore.getState().setLibrary({ isViewLoading: false });
        }
      }
    },
    [refs, resetEditorView],
  );

  const handleSelectAlbum = useCallback(
    async (albumId: string, albumName: string, imagePaths: string[], preserveEditor = false, skipHistory = false) => {
      if (!preserveEditor && !(await confirmProjectLeave())) return;
      const requestId = ++folderRequestRef.current;
      const { setLibrary, sortCriteria, navHistory, navIndex } = useLibraryStore.getState();
      const { setUI } = useUIStore.getState();

      if (!skipHistory) {
        useLibraryStore.getState().pushNavHistory({ type: 'album', path: albumId, albumName, images: imagePaths });
      }

      if (!preserveEditor) {
        enterLibrary();
        clearThumbnailQueue();
        setLibrary({ libraryScrollTop: skipHistory ? (navHistory[navIndex].scrollTop ?? 0) : 0, imageList: [] });
        globalImageCache.clear();
        if (useUIStore.getState().activeView === 'editor') resetEditorView();
        setUI({ activeView: 'library', isFullScreen: false });
      }

      const albumFolderPath = `Album: ${albumName}`;
      const isCurrentAlbum = () => {
        const { currentFolderPath, activeAlbumId } = useLibraryStore.getState();
        return (
          folderRequestRef.current === requestId && currentFolderPath === albumFolderPath && activeAlbumId === albumId
        );
      };

      setLibrary({
        isViewLoading: true,
        currentFolderPath: albumFolderPath,
        activeAlbumId: albumId,
      });

      try {
        const view = libraryViewFor(albumId);
        const files: ImageFile[] = isImmichAlbumId(albumId)
          ? await getImmichAlbumImages(albumId)
          : view
            ? await invoke(Invokes.LibraryList, { view })
            : await invoke(Invokes.GetAlbumImages, { paths: imagePaths });
        if (!isCurrentAlbum()) return true;

        const initialRatings: Record<string, number> = {};
        files.forEach((f) => {
          if (f.rating) initialRatings[f.path] = f.rating;
        });

        setLibrary({
          imageRatings: initialRatings,
          ...(preserveEditor ? {} : { multiSelectedPaths: [], libraryActivePath: null }),
        });

        await loadExifForImages(files, sortCriteria.key, setLibrary);
        return true;
      } catch (err) {
        console.error('Failed to load album images:', err);
        toast.error(`Failed to load album: ${err}`);
        return false;
      } finally {
        if (isCurrentAlbum()) {
          setLibrary({ isViewLoading: false });
        }
      }
    },
    [resetEditorView],
  );

  const revisit = useCallback(
    (targetIndex: number) => {
      const { navHistory, albumTree, moveNavHistory } = useLibraryStore.getState();
      const target = navHistory[targetIndex];
      if (!target) return;
      moveNavHistory(targetIndex);

      if (target.type === 'folder') {
        handleSelectSubfolder(target.path, false, undefined, true, false, true);
      } else {
        const album = findAlbum(albumTree, target.path);
        handleSelectAlbum(target.path, album?.name ?? target.albumName!, album?.images ?? target.images!, false, true);
      }
    },
    [handleSelectSubfolder, handleSelectAlbum],
  );

  const handleNavBack = useCallback(async () => revisit(useLibraryStore.getState().navIndex - 1), [revisit]);

  const handleNavForward = useCallback(async () => revisit(useLibraryStore.getState().navIndex + 1), [revisit]);

  const handleOpenContainingFolder = useCallback(
    async (filePath: string) => {
      const folderPath = await dirname(filePath);
      if (!folderPath || useLibraryStore.getState().currentFolderPath === folderPath) return;
      await handleSelectSubfolder(folderPath, false, undefined, true, true);
    },
    [handleSelectSubfolder],
  );

  // intent: 'open' = the welcome splash's primary entry (first run / "open
  // library"), 'add' = explicit add-folder. Phones resolve 'open' to the
  // internal library root; 'add' always opens the system folder picker.
  const handleOpenFolder = useCallback(
    async (intent: 'open' | 'add' = 'add') => {
      const { osPlatform, isOhos } = useSettingsStore.getState();
      const isAndroid = osPlatform === 'android';

      try {
        let selectedPath = '';
        if (isAndroid) {
          selectedPath = await invoke<string>(Invokes.GetOrCreateInternalLibraryRoot);
        } else if (isOhos) {
          // OHOS: tauri-plugin-dialog is excluded (its rfd backend has no
          // OpenHarmony support); the ArkTS DocumentViewPicker bridge returns
          // the picked folder path (null when the user cancelled).
          // intent distinguishes the two call sites: 'open' is the welcome
          // splash's primary entry, while 'add' is any splash tap when a
          // library already exists. On a phone neither may touch the
          // directory picker: folder grants cannot persist there and the
          // library is the internal root, so 'open' enters it directly and
          // 'add' opens the FILE picker instead - the picked images import
          // straight into the internal root (the FileMgr's folder-mode UI
          // is a phone-skinned directory tree that does not fit this flow).
          // Phones AND tablets (2026-11-28, product decision) open the
          // internal library root and, on 'add', the FILE picker that
          // imports straight into it. The folder picker stays 2in1-only:
          // the directory-tree UI fits the desktop form factor, and 2in1
          // grants persist. (Tablet grants DO persist - TC-FILE-09 - but
          // the internal-root flow keeps the two touch form factors
          // consistent.)
          const deviceType = useSettingsStore.getState().ohosDeviceType;
          if (deviceType === 'phone' || deviceType === 'tablet') {
            const internalRoot = await invoke<string>(Invokes.GetOrCreateInternalLibraryRoot);
            if (intent === 'add' && importFilesRef?.current) {
              await importFilesRef.current(internalRoot, 'files');
            }
            selectedPath = internalRoot;
          } else {
            selectedPath = (await invoke<string | null>(Invokes.PickOhosFolder)) ?? '';
          }
        } else {
          const selected = await open({ directory: true, multiple: false, defaultPath: await homeDir() });
          if (typeof selected === 'string') {
            selectedPath = selected;
          }
        }

        if (selectedPath) {
          if (!(await addFolderToLibrary(selectedPath, false))) return;
          const { appSettings, handleSettingsChange } = useSettingsStore.getState();
          const { rootPaths, folderTrees, setLibrary } = useLibraryStore.getState();
          const isRoot = rootPaths.some((path) => samePath(path, selectedPath));
          if (!isRoot || !folderTrees.some((tree) => samePath(tree.path, selectedPath))) {
            if (!isRoot) {
              const newRootPaths = [...rootPaths, selectedPath];
              setLibrary({ rootPaths: newRootPaths });
              if (appSettings) void handleSettingsChange({ ...appSettings, rootFolders: newRootPaths });
            }

            setLibrary({ isTreeLoading: true });
            try {
              const newTree = await invoke(Invokes.GetFolderTree, {
                path: selectedPath,
                expandedFolders: [selectedPath],
                showImageCounts:
                  appSettings?.enableFolderImageCounts || appSettings?.folderTreeSort?.key === 'imageCount',
              });
              setLibrary((state) => ({
                folderTrees: [...state.folderTrees.filter((tree) => !samePath(tree.path, selectedPath)), newTree],
              }));
            } catch (e) {
              toast.error(`Failed to load folder tree: ${e}`);
            } finally {
              setLibrary({ isTreeLoading: false });
            }
          }
          await handleSelectSubfolder(selectedPath, true);
        }
      } catch (err) {
        console.error(isAndroid ? 'Failed to open Android library root:' : 'Failed to open directory dialog:', err);
        toast.error(isAndroid ? 'Failed to open library.' : 'Failed to open folder selection dialog.');
      }
    },
    [handleSelectSubfolder, importFilesRef],
  );

  const handleContinueSession = () => {
    const restore = async () => {
      const { appSettings, isOhos, handleSettingsChange } = useSettingsStore.getState();
      const { setLibrary } = useLibraryStore.getState();

      let rootFolders = appSettings?.rootFolders?.length
        ? appSettings.rootFolders
        : appSettings?.lastRootPath
          ? [appSettings.lastRootPath]
          : [];

      if (rootFolders.length === 0) return;

      const folderState = appSettings?.lastFolderState;
      let pathToSelect = folderState?.currentFolderPath || rootFolders[0];

      // OpenHarmony: FileKit picker grants do not survive app reinstalls, so
      // saved roots turn unreadable until the user re-picks them — and the
      // tree/children scanners swallow the read_dir EPERM, which would
      // restore into an empty library (porting doc 6.13). Probe the roots
      // first and re-request authorization for the dead ones.
      if (isOhos) {
        let aliveRoots: string[] | null = null;
        try {
          const readable = await invoke<boolean[]>(Invokes.CheckPathsReadable, { paths: rootFolders });
          aliveRoots = rootFolders.filter((_, i) => readable[i] === true);
        } catch (err) {
          console.warn('Failed to probe library root readability, skipping re-grant flow', err);
        }

        if (aliveRoots !== null && aliveRoots.length < rootFolders.length) {
          const alive = aliveRoots;
          console.warn(
            'Library roots unreadable (FileKit grant revoked?), requesting re-grant:',
            rootFolders.filter((r) => !alive.includes(r)),
          );
          toast.info(i18n.t('library.toasts.regrantNeeded'));
          const repicked = await invoke<string | null>(Invokes.PickOhosFolder);
          const underRoot = (p: string, root: string) =>
            p === root || p.startsWith(root.endsWith('/') ? root : root + '/');

          if (repicked) {
            rootFolders = alive.filter((r) => !underRoot(r, repicked) && !underRoot(repicked, r));
            rootFolders.push(repicked);
            if (!pathToSelect.startsWith('Album: ') && !rootFolders.some((r) => underRoot(pathToSelect, r))) {
              pathToSelect = repicked;
            }
            // The startup preload resolved against dead roots (empty trees);
            // drop it so the restore below loads fresh data.
            preloadedDataRef.current = undefined;
            if (appSettings) {
              await handleSettingsChange({ ...appSettings, rootFolders });
            }
          } else if (alive.length === 0) {
            toast.error(i18n.t('library.toasts.restoreFailed'));
            // The startup preload was resolved while the roots were dead
            // (empty trees). If the roots become readable again later and
            // the user retries "continue session", the probe now passes and
            // the restore below would otherwise reuse that stale empty
            // preload -> a 0/0 library until an app restart (BUG-2026-11-28-16).
            preloadedDataRef.current = undefined;
            handleGoHome();
            return;
          } else {
            // Picker cancelled: keep only the roots that are still readable.
            // The dead ones must not linger in the saved roots, and a
            // remembered folder under one of them must not be restored as
            // the current folder (it would show as an empty "0/0" library).
            rootFolders = alive;
            if (!pathToSelect.startsWith('Album: ') && !rootFolders.some((r) => underRoot(pathToSelect, r))) {
              pathToSelect = rootFolders[0];
            }
            // The startup preload resolved against dead roots (empty trees);
            // drop it so the restore below loads fresh data.
            preloadedDataRef.current = undefined;
            if (appSettings) {
              await handleSettingsChange({ ...appSettings, rootFolders });
            }
          }
        }
      }

      // FUSE user-storage roots (Download etc., via FileKit grants) are
      // cloud-synced mounts: "optimized storage" offloads surface as 0-byte
      // stubs that render as permanent grey placeholder cards, and writes
      // depend on a grant that must be re-activated on every launch (the
      // entire failure chain of porting doc §6.40). The app-internal library
      // root is the recommended default. Warn once — not on every launch.
      const isFuseUserStorage = (p: string) => p.startsWith('/storage/Users/') || p.startsWith('/storage/media/');
      // The "shown" flag lives in the app settings, not in localStorage: the
      // webview storage did not survive cold starts on an OHOS phone and the
      // notice came back on every launch (BUG-2026-12-30-P06).
      if (appSettings && rootFolders.some(isFuseUserStorage) && !appSettings.fuseRootNoticeShown) {
        await handleSettingsChange({ ...appSettings, fuseRootNoticeShown: true });
        toast.info(i18n.t('library.toasts.fuseRootNotice'), { autoClose: 10000 });
      }

      setLibrary({ rootPaths: rootFolders });

      if (folderState?.expandedFolders) {
        const newExpandedFolders = new Set<string>(folderState.expandedFolders);
        setLibrary({ expandedFolders: newExpandedFolders });
      } else {
        setLibrary({ expandedFolders: new Set(rootFolders) });
      }

      setLibrary({ isTreeLoading: true });
      try {
        let treesData;
        if (preloadedDataRef.current?.rootPaths?.join() === rootFolders.join() && preloadedDataRef.current.trees) {
          treesData = await preloadedDataRef.current.trees;
          preloadedDataRef.current.trees = undefined;
        } else {
          const expandedArr = folderState?.expandedFolders
            ? Array.from(new Set(folderState.expandedFolders))
            : rootFolders;
          treesData = await invoke(Invokes.GetPinnedFolderTrees, {
            paths: rootFolders,
            expandedFolders: expandedArr,
            showImageCounts: appSettings?.enableFolderImageCounts || appSettings?.folderTreeSort?.key === 'imageCount',
          });
        }
        setLibrary({ folderTrees: treesData });
      } catch (err) {
        console.error('Failed to restore folder trees:', err);
      } finally {
        setLibrary({ isTreeLoading: false });
      }

      let preloadedImages: ImageFile[] | undefined = undefined;
      if (preloadedDataRef.current?.currentPath === pathToSelect && preloadedDataRef.current.images) {
        try {
          preloadedImages = await preloadedDataRef.current.images;
          preloadedDataRef.current.images = undefined;
        } catch (e) {
          console.error('Failed to retrieve preloaded images', e);
        }
      }

      if (pathToSelect && pathToSelect.startsWith('Album: ')) {
        const activeAlbumId = folderState?.activeAlbumId;
        if (activeAlbumId) {
          try {
            const albumTree = await invoke<Array<AlbumItem>>(Invokes.GetAlbums);
            setLibrary({ albumTree });

            const album = findAlbum(albumTree, activeAlbumId);
            if (album) {
              await handleSelectAlbum(album.id, album.name, album.images);
            } else if (
              !(isImmichAlbumId(activeAlbumId) || isLibraryViewId(activeAlbumId)) ||
              !(await handleSelectAlbum(activeAlbumId, pathToSelect.slice('Album: '.length), []))
            ) {
              await handleSelectSubfolder(rootFolders[0], false, undefined, false);
            }
          } catch (e) {
            console.error('Failed to restore album session:', e);
            await handleSelectSubfolder(rootFolders[0], false, undefined, false);
          }
        } else {
          await handleSelectSubfolder(rootFolders[0], false, undefined, false);
        }
      } else {
        await handleSelectSubfolder(pathToSelect, false, preloadedImages, false);
      }
    };

    restore().catch((err) => {
      console.error('Failed to restore session:', err);
      toast.error(i18n.t('library.toasts.restoreFailed'));
      handleGoHome();
      useLibraryStore.getState().setLibrary({ isTreeLoading: false });
    });
  };

  return {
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
  };
}
