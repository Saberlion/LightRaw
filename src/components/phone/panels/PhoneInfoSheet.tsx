import { useTranslation } from 'react-i18next';

import BottomSheet from '../BottomSheet';
import MetadataPanel from '../../panel/right/MetadataPanel';

/**
 * Photo info sheet (P2 §4.6): tall bottom sheet hosting the metadata panel
 * (single data source — read-only consumption). The sheet provides the phone
 * shell: overlay dismissal (mask/back gesture), scrollable body, drag bar.
 *
 * No bottom padding: the `pb-20` here used to reserve room for the floating
 * pill nav of PhoneTabShell, but sheets render above that nav over the editor
 * and reserved an empty 80px band. The metadata panel is the sheet body's
 * direct child here: it is `h-full` with its own `overflow-y-auto` body, so it
 * fills the body exactly and the sheet body itself never overflows — only one
 * container can scroll at a time (no nested-scroll trap under the finger).
 */
export default function PhoneInfoSheet({ onClose }: { onClose(): void }) {
  const { t } = useTranslation();

  return (
    <BottomSheet title={t('editor.switcher.tooltips.info')} onClose={onClose} height="tall" draggable>
      <MetadataPanel />
    </BottomSheet>
  );
}
