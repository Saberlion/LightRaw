import { useEffect, useMemo } from 'react';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';
import { Images, Star, X } from 'lucide-react';

import { useUIStore } from '../../store/useUIStore';
import { useProcessStore } from '../../store/useProcessStore';
import { ImageFile } from '../../types/library';

interface PhoneFilmstripProps {
  imageList: Array<ImageFile>;
  selectedPath?: string;
  rating: number;
  /** Distance in CSS px from the container's bottom edge. Keeps the trigger
   * above the floating inspector panel (open or collapsed) instead of
   * underneath/overlapping it. */
  bottomOffset: number;
  onImageSelect(path: string): void;
  onRate(path: string, rating: number): void;
  onRequestThumbnails(paths: Array<string>): void;
}

/** Floating trigger + the in-editor filmstrip drawer (P2 §7). */
export default function PhoneFilmstrip({
  imageList,
  selectedPath,
  rating,
  bottomOffset,
  onImageSelect,
  onRate,
  onRequestThumbnails,
}: PhoneFilmstripProps) {
  const { t } = useTranslation();
  const isOpen = useUIStore((state) => state.phoneFilmstripOpen);
  const setUI = useUIStore((state) => state.setUI);
  const thumbnails = useProcessStore((state) => state.thumbnails);

  const selectedIndex = useMemo(
    () => imageList.findIndex((image) => image.path === selectedPath),
    [imageList, selectedPath],
  );

  // Request a window of thumbnails around the current image; the drawer is
  // transient, so nothing is requested while it is closed.
  useEffect(() => {
    if (!isOpen || selectedIndex < 0) return;
    const start = Math.max(0, selectedIndex - 15);
    const end = Math.min(imageList.length, selectedIndex + 25);
    const paths = imageList.slice(start, end).map((image) => image.path);
    if (paths.length > 0) onRequestThumbnails(paths);
  }, [isOpen, selectedIndex, imageList, onRequestThumbnails]);

  const close = () => setUI({ phoneFilmstripOpen: false });

  return (
    <>
      <button
        type="button"
        aria-label={t('editor.switcher.tooltips.filmstrip')}
        className="absolute right-3 z-20 flex h-11 w-11 items-center justify-center rounded-full bg-surface/80 text-text-primary backdrop-blur transition-colors active:bg-surface select-none"
        style={{ bottom: bottomOffset }}
        onClick={() => setUI({ phoneFilmstripOpen: true })}
      >
        <Images size={18} />
      </button>
      {isOpen && (
        <div className="absolute inset-x-0 bottom-0 z-30 rounded-t-3xl bg-bg-primary px-3 pb-2 pt-2 shadow-[0_-4px_24px_rgba(0,0,0,0.4)]">
          <div className="flex items-center justify-between gap-2 pb-1.5">
            <span className="shrink-0 pl-1 text-xs font-semibold tabular-nums text-text-secondary">
              {selectedIndex >= 0 ? selectedIndex + 1 : 0} / {imageList.length}
            </span>
            <div className="flex items-center gap-0.5" role="radiogroup" aria-label={t('contextMenus.editor.rating')}>
              {[1, 2, 3, 4, 5].map((star) => (
                <button
                  key={star}
                  type="button"
                  role="radio"
                  aria-checked={rating === star}
                  aria-label={t('contextMenus.editor.rating')}
                  className="flex h-11 w-11 items-center justify-center rounded-full text-text-secondary transition-colors active:bg-surface"
                  onClick={() => selectedPath && onRate(selectedPath, star)}
                >
                  <Star size={18} className={rating >= star ? 'fill-accent text-accent' : undefined} />
                </button>
              ))}
            </div>
            <button
              type="button"
              aria-label={t('phone.sheet.close')}
              className="-mr-1 flex h-11 w-11 shrink-0 items-center justify-center rounded-full text-text-secondary transition-colors active:bg-surface"
              onClick={close}
            >
              <X size={18} />
            </button>
          </div>
          <div className="phone-inspector-rail flex items-center gap-1.5 overflow-x-auto custom-scrollbar pb-1">
            {imageList.map((image) => {
              const isCurrent = image.path === selectedPath;
              const src = thumbnails[image.path];
              return (
                <button
                  key={image.path}
                  type="button"
                  aria-current={isCurrent ? 'true' : undefined}
                  className={clsx(
                    'h-14 w-14 shrink-0 overflow-hidden rounded-lg transition-colors select-none',
                    isCurrent ? 'ring-2 ring-accent' : 'opacity-80 active:opacity-100',
                  )}
                  onClick={() => onImageSelect(image.path)}
                >
                  {src ? (
                    <img src={src} alt="" className="h-full w-full object-cover" draggable={false} />
                  ) : (
                    <span className="block h-full w-full bg-surface" />
                  )}
                </button>
              );
            })}
          </div>
        </div>
      )}
    </>
  );
}
