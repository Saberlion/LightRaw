import { motion } from 'framer-motion';
import { X } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';

interface BottomSheetProps {
  /** 'half' ≈ 36% screen (260-340px bands); 'tall' ≤85% with drag-to-close. */
  height?: 'half' | 'tall';
  /** Explicit pixel height override (half sheets with known content). */
  heightPx?: number;
  title: string;
  onClose(): void;
  children: React.ReactNode;
}

/**
 * Phone bottom sheet base (P2 §4.1): dim mask (tap = close), spring slide-in,
 * top-corner radius 24 with drag bar + drag-to-close on the tall variant.
 * Fixed to the viewport at z-50 — covers the inspector group bar by design.
 */
export default function BottomSheet({ height = 'half', heightPx, title, onClose, children }: BottomSheetProps) {
  const { t } = useTranslation();
  const isTall = height === 'tall' && heightPx === undefined;

  return (
    <motion.div
      className="fixed inset-0 z-50 flex items-end justify-center"
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.15 }}
    >
      {/* Mask: an inert-looking button keeps the tap target accessible. */}
      <button
        type="button"
        aria-label={t('phone.sheet.close')}
        className="absolute inset-0 bg-black/40"
        onClick={onClose}
      />
      <motion.div
        role="dialog"
        aria-label={title}
        className={clsx(
          'relative flex w-full flex-col rounded-t-3xl bg-bg-primary shadow-[0_-4px_24px_rgba(0,0,0,0.4)]',
          isTall && 'touch-none',
        )}
        style={{ height: heightPx, maxHeight: isTall ? '85%' : undefined }}
        initial={{ y: '100%' }}
        animate={{ y: 0 }}
        exit={{ y: '100%' }}
        transition={{ type: 'spring', bounce: 0.12, duration: 0.4 }}
        drag={isTall ? 'y' : false}
        dragConstraints={{ top: 0, bottom: 0 }}
        dragElastic={{ top: 0, bottom: 0.5 }}
        onDragEnd={(_event, info) => {
          if (info.offset.y > 120) onClose();
        }}
      >
        {isTall && (
          <div className="mx-auto mt-2 mb-1 h-1 w-14 shrink-0 rounded-full bg-surface" aria-hidden />
        )}
        <div className="flex shrink-0 items-center justify-between px-4 pt-2 pb-1">
          <span className="min-w-0 truncate text-sm font-semibold text-text-primary">{title}</span>
          <button
            type="button"
            aria-label={t('phone.sheet.close')}
            className="-mr-2 flex h-11 w-11 shrink-0 items-center justify-center rounded-full text-text-secondary transition-colors active:bg-surface"
            onClick={onClose}
          >
            <X size={20} />
          </button>
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto custom-scrollbar px-4 pb-4">{children}</div>
      </motion.div>
    </motion.div>
  );
}
