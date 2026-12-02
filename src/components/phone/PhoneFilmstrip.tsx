import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';
import { Images, Star, X } from 'lucide-react';

import { useUIStore } from '../../store/useUIStore';
import { useProcessStore } from '../../store/useProcessStore';
import { useShallow } from 'zustand/react/shallow';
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

// Tile geometry, must stay in sync with the tile classes below
// (h-14 w-14 = 56px, mr-1.5 = 6px). A fixed stride is what makes windowed
// rendering possible: the spacers are sized from it, so the scrollbar ratio
// stays identical to a fully rendered strip (H11).
const TILE_SIZE = 56;
const TILE_GAP = 6;
const TILE_STRIDE = TILE_SIZE + TILE_GAP;
/** Extra tiles kept mounted on each side of the viewport so a fast fling does
 * not flash empty slots before the next window commit. */
const OVERSCAN = 8;
/** Tiles rendered before the scroll container has been measured (first paint
 * after opening); irrelevant afterwards, the measured window takes over. */
const UNMEASURED_WINDOW = 40;
/** Space kept between the selected tile and the viewport edge when opening. */
const EDGE_MARGIN = TILE_GAP;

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

  const selectedIndex = useMemo(
    () => imageList.findIndex((image) => image.path === selectedPath),
    [imageList, selectedPath],
  );

  const scrollRef = useRef<HTMLDivElement | null>(null);
  const frameRef = useRef<number | null>(null);
  // Committed render window. `null` = not measured yet, the render then falls
  // back to a window anchored on the selection.
  const [renderWindow, setRenderWindow] = useState<{ first: number; last: number } | null>(null);
  const renderWindowRef = useRef<{ first: number; last: number } | null>(null);

  /**
   * Recompute the rendered window from the real scroll position and queue the
   * thumbnails for it. Called on scroll (rAF-throttled) and on open, never from
   * render: a stale 40-tile window used to leave every far-away tile grey
   * forever, because only the selection neighbourhood was ever requested.
   */
  const syncWindow = useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    const total = imageList.length;
    const viewportWidth = el.clientWidth;
    if (total === 0 || viewportWidth === 0) return;

    const scrollLeft = el.scrollLeft;
    const first = Math.max(0, Math.floor(scrollLeft / TILE_STRIDE) - OVERSCAN);
    const last = Math.min(total, Math.ceil((scrollLeft + viewportWidth) / TILE_STRIDE) + OVERSCAN);

    const previous = renderWindowRef.current;
    if (!previous || previous.first !== first || previous.last !== last) {
      renderWindowRef.current = { first, last };
      setRenderWindow({ first, last });
    }

    // Overscan is requested too, so tiles are already decoded when they scroll
    // in. useThumbnails dedupes (pending + generated sets), so repeated calls
    // for an unchanged window cost nothing.
    onRequestThumbnails(imageList.slice(first, last).map((image) => image.path));
  }, [imageList, onRequestThumbnails]);

  // rAF-throttled scroll handler: recompute at most once per frame, and keep
  // the pending frame cancellable on unmount.
  const handleScroll = () => {
    if (frameRef.current !== null) return;
    frameRef.current = requestAnimationFrame(() => {
      frameRef.current = null;
      syncWindow();
    });
  };

  useEffect(
    () => () => {
      if (frameRef.current !== null) {
        cancelAnimationFrame(frameRef.current);
        frameRef.current = null;
      }
    },
    [],
  );

  useEffect(() => {
    if (!isOpen) {
      // Drop the window so the next open re-anchors on the current image (the
      // drawer subtree is unmounted while closed, so nothing else keeps state).
      renderWindowRef.current = null;
      setRenderWindow(null);
      return;
    }

    const el = scrollRef.current;
    if (!el) return;

    // Bring the current image into view without churn: only pan when the tile
    // is actually outside the viewport, so tapping a visible tile (which moves
    // the selection) never re-scrolls and therefore never re-fires the
    // thumbnail request in a loop.
    const viewportWidth = el.clientWidth;
    if (viewportWidth > 0 && selectedIndex >= 0) {
      const tileLeft = selectedIndex * TILE_STRIDE;
      const tileRight = tileLeft + TILE_SIZE;
      if (tileLeft - EDGE_MARGIN < el.scrollLeft) {
        el.scrollLeft = Math.max(0, tileLeft - EDGE_MARGIN);
      } else if (tileRight + EDGE_MARGIN > el.scrollLeft + viewportWidth) {
        el.scrollLeft = tileRight + EDGE_MARGIN - viewportWidth;
      }
    }

    syncWindow();
  }, [isOpen, selectedIndex, syncWindow]);

  // Window actually rendered: the measured one, or a selection-anchored guess
  // for the very first paint (the spacer widths already reserve the full strip
  // width, so the scrollbar geometry is correct even before the measurement).
  const { first, last } = useMemo(() => {
    if (renderWindow) return renderWindow;
    const anchor = selectedIndex >= 0 ? selectedIndex : 0;
    const fallbackFirst = Math.max(0, anchor - 15);
    return { first: fallbackFirst, last: Math.min(imageList.length, fallbackFirst + UNMEASURED_WINDOW) };
  }, [renderWindow, selectedIndex, imageList.length]);

  const visibleImages = imageList.slice(first, last);
  const leftSpacer = first * TILE_STRIDE;
  const rightSpacer = Math.max(0, (imageList.length - last) * TILE_STRIDE);

  // Window-scoped thumbnail subscription (2026-12-03 perf): subscribing to the
  // whole thumbnails map re-rendered the drawer on EVERY thumbnail arrival in
  // the library (hundreds during import/scroll-back); now only src changes
  // inside the rendered window commit (shallow-compared array).
  const windowSrcs = useProcessStore(
    useShallow((state) => {
      const srcs: Array<string | undefined> = [];
      for (let i = first; i < last; i++) srcs.push(state.thumbnails[imageList[i]?.path]);
      return srcs;
    }),
  );

  const close = () => setUI({ phoneFilmstripOpen: false });

  return (
    <>
      <button
        type="button"
        aria-label={t('editor.switcher.tooltips.filmstrip')}
        aria-expanded={isOpen}
        className="absolute right-3 z-20 flex h-11 w-11 items-center justify-center rounded-full bg-surface/80 text-text-primary backdrop-blur transition-colors active:bg-surface select-none"
        style={{ bottom: bottomOffset }}
        onClick={() => setUI({ phoneFilmstripOpen: !isOpen })}
      >
        <Images size={18} />
      </button>
      {isOpen && (
        <>
          {/* Tap-outside-to-close scrim (L-filmstrip-2). It sits above the
              canvas but below the drawer, and below the floating inspector
              panel (same z-20, mounted later) so parameters stay usable.
              aria-hidden + tabIndex -1 keep it out of the a11y tree: pointer
              dismissal is a convenience, the drawer keeps a real Close button.
              It is a <button> so the click has native semantics. */}
          <button
            type="button"
            aria-hidden="true"
            tabIndex={-1}
            className="absolute inset-0 z-20 bg-black/40"
            onClick={close}
          />
          <div
            className="absolute inset-x-0 bottom-0 z-30 rounded-t-3xl bg-bg-primary px-3 pt-2 shadow-[0_-4px_24px_rgba(0,0,0,0.4)]"
            style={{ paddingBottom: 'calc(8px + var(--safe-bottom, 0px))' }}
          >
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
            {/* Windowed strip: the spacer widths reproduce the full strip's
                scrollable width, so only the visible tiles (plus OVERSCAN) ever
                exist in the DOM: 5000 images no longer mean 5000 buttons on a
                Maleoon GPU device (H11). Tiles carry mr-1.5 instead of a
                container gap so every slot advances by exactly TILE_STRIDE.
                -m-1 p-1 keeps the current tile's ring-2 (painted 2px outside
                its border box) inside this scroll container's clip box — same
                clipping trap as the PhoneMasks container rail. */}
            <div
              ref={scrollRef}
              onScroll={handleScroll}
              className="phone-inspector-rail flex items-center overflow-x-auto -m-1 p-1"
            >
              <div aria-hidden="true" className="shrink-0" style={{ width: leftSpacer }} />
              {visibleImages.map((image, index) => {
                const isCurrent = image.path === selectedPath;
                const src = windowSrcs[index];
                return (
                  <button
                    key={image.path}
                    type="button"
                    aria-current={isCurrent ? 'true' : undefined}
                    className={clsx(
                      'mr-1.5 h-14 w-14 shrink-0 overflow-hidden rounded-lg transition-colors select-none',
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
              <div aria-hidden="true" className="shrink-0" style={{ width: rightSpacer }} />
            </div>
          </div>
        </>
      )}
    </>
  );
}
