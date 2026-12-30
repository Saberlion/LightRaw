import { invoke } from '@tauri-apps/api/core';
import { Invokes } from '../types/invokes';

/**
 * Staged album-import paths (OHOS). The MediaLibraryKit picker returns media
 * URIs, and the ArkTS side copies the selected assets into the app cache so the
 * regular import pipeline can copy them into the library. Those cache files are
 * removed once the import worker emits `import-complete`.
 */
let pendingPaths: string[] = [];

export function setOhosImportStaging(paths: string[]): void {
  pendingPaths = paths;
}

/**
 * Remove staged copies the import will not use. The ArkTS picker stages every
 * picked file into the app cache before the frontend filters by extension;
 * files the frontend rejects (unsupported formats) are never handed to the
 * import worker, so nobody removed them and they piled up in
 * `import_staging/pick_<id>/` (BUG-2026-12-30-E03).
 */
export async function removeOhosImportStaging(paths: string[]): Promise<void> {
  if (paths.length === 0) return;
  try {
    await invoke(Invokes.CleanupOhosImportStaging, { paths });
  } catch (err) {
    console.warn('Failed to remove rejected OHOS import staging files:', err);
  }
}

export async function cleanupOhosImportStaging(): Promise<void> {
  if (pendingPaths.length === 0) return;
  const paths = pendingPaths;
  pendingPaths = [];
  try {
    await invoke(Invokes.CleanupOhosImportStaging, { paths });
  } catch (err) {
    console.warn('Failed to clean the OHOS import staging directory:', err);
  }
}
