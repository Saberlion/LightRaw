import { useTranslation } from 'react-i18next';

import BottomSheet from '../BottomSheet';
import MetadataPanel from '../../panel/right/MetadataPanel';

/**
 * Photo info sheet (P2 §4.6): tall bottom sheet hosting the metadata panel
 * (single data source — read-only consumption). The sheet provides the phone
 * shell: overlay dismissal (mask/back gesture), scrollable body, drag bar.
 */
export default function PhoneInfoSheet({ onClose }: { onClose(): void }) {
  const { t } = useTranslation();

  return (
    <BottomSheet title={t('editor.switcher.tooltips.info')} onClose={onClose} height="tall">
      <div className="pb-20">
        <MetadataPanel />
      </div>
    </BottomSheet>
  );
}
