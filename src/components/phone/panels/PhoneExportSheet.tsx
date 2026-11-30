import { useTranslation } from 'react-i18next';

import BottomSheet from '../BottomSheet';
import ExportPanel from '../../panel/right/ExportPanel';
import { Status } from '../../../types/export';
import { useProcessStore } from '../../../store/useProcessStore';
import { useEditorStore } from '../../../store/useEditorStore';
import { useSettingsStore } from '../../../store/useSettingsStore';
import { useLibraryStore } from '../../../store/useLibraryStore';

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

  const isExporting = exportState.status === Status.Exporting || exportState.status === Status.Cancelling;
  const isDone = exportState.status === Status.Success;

  const handleClose = () => {
    if (isExporting) return;
    // Clear selection state after a successful batch export so the batch bar
    // doesn't linger over the grid.
    if (isBatch && isDone && multiSelectedPaths.length > 0) {
      useLibraryStore.getState().setLibrary({ multiSelectedPaths: [] });
    }
    onClose();
  };

  return (
    <BottomSheet title={t('export.title')} onClose={handleClose} height="tall">
      <div className="pb-20">
        <ExportPanel
          exportState={exportState}
          multiSelectedPaths={isBatch ? multiSelectedPaths : []}
          selectedImage={selectedImage ?? null}
          setExportState={setExportState}
          appSettings={appSettings}
          onSettingsChange={handleSettingsChange}
          rootPaths={rootPaths}
          isVisible={true}
          onClose={handleClose}
        />
      </div>
    </BottomSheet>
  );
}
