import { useEffect, useMemo, useRef } from 'react';
import { useTranslation } from 'react-i18next';

import BottomSheet from '../BottomSheet';
import ExportPanel from '../../panel/right/ExportPanel';
import { Status } from '../../../types/export';
import { useProcessStore } from '../../../store/useProcessStore';
import { useEditorStore } from '../../../store/useEditorStore';
import { useSettingsStore } from '../../../store/useSettingsStore';
import { useLibraryStore } from '../../../store/useLibraryStore';
import { useUIStore } from '../../../store/useUIStore';

interface PhoneExportSheetProps {
  onClose(): void;
  /** True when opened from the library batch bar (multi-image export). */
  isBatch?: boolean;
}

/**
 * Export sheet (P2 §8): tall bottom sheet hosting the export panel (single
 * data source — the same ExportPanel component the desktop uses, read-only
 * consumption). The sheet provides the phone shell: overlay dismissal
 * (mask/back gesture), drag bar, scrollable body. The BUG-22 full-screen
 * overlay in App.tsx is removed — this sheet replaces it.
 *
 * On export completion the sheet auto-closes so the user lands back on the
 * gallery/editor with the result toast.
 *
 * The panel is the sheet body's direct child (no `pb-20` spacer wrapper, which
 * only existed for the tab shell's floating nav): it is `h-full` with its own
 * scroll area, so it fills the sheet body instead of nesting a second scroll
 * container inside the body's.
 */
export default function PhoneExportSheet({ onClose, isBatch = false }: PhoneExportSheetProps) {
  const { t } = useTranslation();
  const exportState = useProcessStore((state) => state.exportState);
  const setExportState = useProcessStore((state) => state.setExportState);
  const selectedImage = useEditorStore((state) => state.selectedImage);
  const appSettings = useSettingsStore((state) => state.appSettings);
  const handleSettingsChange = useSettingsStore((state) => state.handleSettingsChange);
  const rootPaths = useLibraryStore((state) => state.rootPaths);
  const multiSelectedPaths = useLibraryStore((state) => state.multiSelectedPaths);
  const activeView = useUIStore((state) => state.activeView);

  const isExporting = exportState.status === Status.Exporting || exportState.status === Status.Cancelling;
  const isDone = exportState.status === Status.Success;

  // Two mounts share this component and both key off `phoneSheet === 'export'`:
  // the editor inspector (App.tsx → PhoneInspector, single image) and the
  // library batch bar (App.tsx:1265, multi-image). The library branch lives in
  // the editor's `display:none` container, which keeps it MOUNTED while the
  // editor is open — so without this guard two ExportPanels would run their
  // own `EstimateExportSizes` debounce (and preset init) concurrently, one of
  // them invisible. Only the mount that matches the current view may render.
  const isEditorOpen = activeView === 'editor' && selectedImage !== null;
  const ownsSheet = isBatch ? !isEditorOpen : isEditorOpen;

  // ExportPanel treats `onClose` presence as the "library batch context" flag
  // (ExportPanel.tsx:478 `const isLibraryContext = !!onClose`) and then reads
  // `multiSelectedPaths` as the ONLY path source — that shared-component
  // contract is why the editor used to export zero images here. So: pass
  // `onClose` only for batch, and in the editor hand over exactly the open
  // image (not the store's `multiSelectedPaths`, which can still hold a
  // multi-selection carried over from the grid).
  // Memoized: ExportPanel keys its size-estimation effect off this array's
  // identity, so a fresh array per render would re-arm the 500ms debounce.
  const pathsToExport = useMemo(
    () => (isBatch ? multiSelectedPaths : selectedImage ? [selectedImage.path] : []),
    [isBatch, multiSelectedPaths, selectedImage],
  );

  const handleClose = () => {
    if (isExporting) return;
    // Clear selection state after a successful batch export so the batch bar
    // doesn't linger over the grid.
    if (isBatch && isDone && multiSelectedPaths.length > 0) {
      useLibraryStore.getState().setLibrary({ multiSelectedPaths: [] });
    }
    onClose();
  };

  // Auto-close on completion (the contract in the component comment above).
  // Keyed off the transition INTO Success from a running state: `exportState`
  // keeps the last run's `Success` after the sheet closes, so a mount-time
  // check alone would close a freshly reopened sheet at once. Until this
  // existed the sheet stayed open after a batch export and the grid kept its
  // multi-selection (BUG-2026-12-30-P05).
  const previousStatus = useRef(exportState.status);
  useEffect(() => {
    const wasRunning =
      previousStatus.current === Status.Exporting || previousStatus.current === Status.Cancelling;
    previousStatus.current = exportState.status;
    if (!ownsSheet || !wasRunning || exportState.status !== Status.Success) return;
    if (isBatch && useLibraryStore.getState().multiSelectedPaths.length > 0) {
      useLibraryStore.getState().setLibrary({ multiSelectedPaths: [] });
    }
    onClose();
  }, [exportState.status, ownsSheet, isBatch, onClose]);

  if (!ownsSheet) return null;

  return (
    <BottomSheet title={t('export.title')} onClose={handleClose} height="tall" draggable>
      {/* BUG-2026-12-01-07: the sheet body is content-height (capped at 85%), so
          ExportPanel's `h-full` root collapsed and its shrink-0 CTA footer fell
          below the clip — unreachable by touch or a11y. This wrapper gives the
          panel a definite height AND clips overflow, so the panel's internal
          middle scrolls and the CTA footer stays pinned inside the sheet. */}
      <div className="h-[62vh] min-h-0 overflow-hidden">
        <div className="flex h-full min-h-0 flex-col">
          <ExportPanel
            exportState={exportState}
            multiSelectedPaths={pathsToExport}
            selectedImage={selectedImage ?? null}
            setExportState={setExportState}
            appSettings={appSettings}
            onSettingsChange={handleSettingsChange}
            rootPaths={rootPaths}
            // The guard above guarantees this render is the one on screen, so the
            // panel's `isVisible` gating (preset init + size estimation) is live.
            isVisible={true}
            onClose={isBatch ? handleClose : undefined}
          />
        </div>
      </div>
    </BottomSheet>
  );
}
