import { motion, useDragControls } from 'framer-motion';
import { X } from 'lucide-react';
import { useEffect, useRef } from 'react';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';

interface BottomSheetProps {
  /**
   * Explicit height band. `'tall'` = size to content and let the (shared)
   * panel inside own the scroll. Any sheet without it either sets `heightPx`
   * or sizes to its content — there is no implicit third band.
   */
  height?: 'tall';
  /** Explicit pixel height override. Still capped at 85% of the viewport. */
  heightPx?: number;
  /**
   * Drag-to-close (drag bar + `touch-none`), deliberately independent of
   * `height`: the pixel-height sheets must keep native touch scrolling of
   * their content, while the tall panel sheets want the sheet gesture.
   */
  draggable?: boolean;
  title: string;
  onClose(): void;
  children: React.ReactNode;
}

/** Drag-to-close thresholds: a deliberate pull OR a flick, see `onDragEnd`. */
const CLOSE_OFFSET_PX = 120;
const CLOSE_VELOCITY = 500;

/**
 * Phone bottom sheet base (P2 §4.1): dim scrim (tap = close), spring slide-in,
 * top-corner radius 24, optional drag bar + drag-to-close.
 * Fixed to the viewport at z-50 — covers the inspector group bar by design.
 */
export default function BottomSheet({
  height,
  heightPx,
  draggable = false,
  title,
  onClose,
  children,
}: BottomSheetProps) {
  const { t } = useTranslation();
  const isTall = height === 'tall';
  const closeButtonRef = useRef<HTMLButtonElement>(null);
  const restoreFocusRef = useRef<HTMLElement | null>(null);
  // BUG-2026-12-01-13: drag-to-close starts only from the grab handles below.
  const dragControls = useDragControls();

  // Focus contract: move focus into the sheet on open (the close button is the
  // first control in DOM order) and hand it back to whatever owned it before —
  // otherwise dismissing the sheet drops focus on <body> and the next hardware
  // key (Esc on a tablet keyboard, Tab) goes nowhere useful.
  useEffect(() => {
    restoreFocusRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    closeButtonRef.current?.focus();
    return () => {
      const previous = restoreFocusRef.current;
      if (previous && document.contains(previous)) previous.focus();
    };
  }, []);

  // Esc closes: every overlay in this app implements its own Esc handler
  // (ConfirmModal, Dropdown, ContextMenu, …) — there is no shared layer.
  // Document-level so it also fires while focus sits on the sheet body.
  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      event.stopPropagation();
      onClose();
    };
    document.addEventListener('keydown', handleKeyDown);
    return () => document.removeEventListener('keydown', handleKeyDown);
  }, [onClose]);

  return (
    <motion.div
      className="fixed inset-0 z-50 flex items-end justify-center"
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.15 }}
    >
      {/*
        Scrim: decorative, not a control. A plain div (instead of the previous
        <button aria-label="Close">) keeps it out of the a11y tree and the tab
        order — dismissal is already reachable via Esc and the close button, so
        a focusable full-screen "close" would only add a duplicate stop that
        screen readers cannot distinguish from the sheet itself.
      */}
      <div aria-hidden className="absolute inset-0 bg-black/40" onClick={onClose} />
      <motion.div
        role="dialog"
        aria-modal="true"
        aria-label={title}
        className={clsx(
          'relative flex w-full flex-col rounded-t-3xl bg-bg-primary shadow-[0_-4px_24px_rgba(0,0,0,0.4)]',
        )}
        // maxHeight is unconditional: a fixed `heightPx` (460px grading sheet)
        // would otherwise overflow a landscape phone (~360-400px tall) and push
        // the title bar + close button off-screen, leaving only the scrim as an
        // exit. The body then scrolls inside the clamped box.
        style={{ height: isTall ? undefined : heightPx, maxHeight: '85%' }}
        initial={{ y: '100%' }}
        animate={{ y: 0 }}
        exit={{ y: '100%' }}
        transition={{ type: 'spring', bounce: 0.12, duration: 0.4 }}
        drag={draggable ? 'y' : false}
        // BUG-2026-12-01-13: drag-to-close is handle-scoped (drag bar + title
        // row) via dragControls; a whole-panel dragListener with touch-none
        // swallowed the inner content's touch scrolling and flick-closed the
        // sheet mid-form-scroll (export sheet repeatedly dismissed).
        dragListener={false}
        dragControls={dragControls}
        dragConstraints={{ top: 0, bottom: 0 }}
        dragElastic={{ top: 0, bottom: 0.5 }}
        onDragEnd={(_event, info) => {
          // Distance OR velocity: with `dragElastic` 0.5 the sheet only travels
          // half of the finger, so a quick 80px flick is a committed dismiss
          // gesture while a slow 130px drag may be an accidental reposition.
          if (info.offset.y > CLOSE_OFFSET_PX || info.velocity.y > CLOSE_VELOCITY) onClose();
        }}
      >
        {draggable && (
          // bg-surface (241) on the sheet's bg-bg-primary (245) measured Δ4/255 —
          // the grab affordance was effectively invisible. Use a fraction of the
          // text colour so it reads on every theme.
          <div
            className="mx-auto mt-2 mb-1 h-4 w-14 shrink-0 touch-none rounded-full"
            onPointerDown={(event) => dragControls.start(event)}
            aria-hidden
          >
            <div className="mx-auto mt-1.5 h-1 w-14 rounded-full bg-text-secondary/40" />
          </div>
        )}
        <div
          className={clsx('flex shrink-0 items-center justify-between px-4 pt-2 pb-1', draggable && 'touch-none')}
          onPointerDown={draggable ? (event) => dragControls.start(event) : undefined}
        >
          <span className="min-w-0 truncate text-sm font-semibold text-text-primary">{title}</span>
          <button
            ref={closeButtonRef}
            type="button"
            aria-label={t('phone.sheet.close')}
            className="-mr-2 flex h-11 w-11 shrink-0 items-center justify-center rounded-full text-text-secondary transition-colors active:bg-surface"
            onClick={onClose}
          >
            <X size={20} />
          </button>
        </div>
        {/* Body clears the OHOS gesture indicator: env(safe-area-inset-*) is
            unreliable in ArkWeb, so this uses the native avoid-area bridge
            value (hooks/useSafeAreaInsets). */}
        <div
          className="min-h-0 flex-1 overflow-y-auto px-4 pb-4"
          style={{ paddingBottom: 'calc(16px + var(--safe-bottom, 0px))' }}
        >
          {children}
        </div>
      </motion.div>
    </motion.div>
  );
}
