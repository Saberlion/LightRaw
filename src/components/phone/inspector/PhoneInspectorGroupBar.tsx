import { useCallback, useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';

import { PhoneToolGroup } from '../../../types/ui';
import { PHONE_TOOL_GROUPS } from './groups';
import './inspector.css';

interface PhoneInspectorGroupBarProps {
  activeGroup: PhoneToolGroup;
  /**
   * Tap handling lives in the mount host (EditorView owns the collapsed/
   * expanded state): tapping the open group collapses the sheet, tapping
   * another group switches and keeps the sheet open (P2 §3.1).
   */
  onTapGroup(id: PhoneToolGroup): void;
}

/** Gap kept between the selected group and the clipped rail edge. */
const EDGE_MARGIN = 8;

/**
 * Bottom group rail of the phone editor inspector (P2 §3.1 band ⑤): pill
 * container, icon-over-label buttons, horizontally scrollable, selected = accent
 * color plus a non-color underline (WCAG 1.4.1 — color alone is not enough).
 */
export function PhoneInspectorGroupBar({ activeGroup, onTapGroup }: PhoneInspectorGroupBarProps) {
  const { t } = useTranslation();
  const rowRef = useRef<HTMLDivElement | null>(null);
  const frameRef = useRef<number | null>(null);
  // Index range currently inside the viewport (measured). Drives two things:
  // the right-edge "more content" fade and which buttons are exposed to
  // assistive tech (see the render loop).
  const [visibleRange, setVisibleRange] = useState<{ first: number; last: number } | null>(null);
  const [canScrollRight, setCanScrollRight] = useState(false);

  const measure = useCallback(() => {
    const row = rowRef.current;
    if (!row) return;
    const buttons = Array.from(row.querySelectorAll<HTMLElement>('button'));
    const rowRect = row.getBoundingClientRect();
    let first = -1;
    let last = -1;
    buttons.forEach((button, index) => {
      const rect = button.getBoundingClientRect();
      if (rect.right > rowRect.left && rect.left < rowRect.right) {
        if (first < 0) first = index;
        last = index;
      }
    });

    setVisibleRange((previous) => {
      if (first < 0) return previous === null ? previous : null;
      if (previous && previous.first === first && previous.last === last) return previous;
      return { first, last };
    });
    setCanScrollRight(row.scrollWidth - row.clientWidth - row.scrollLeft > 1);
  }, []);

  // rAF-throttled: getBoundingClientRect on every scroll tick is what makes a
  // rail stutter on ArkWeb, so measurement happens at most once per frame.
  const handleScroll = () => {
    if (frameRef.current !== null) return;
    frameRef.current = requestAnimationFrame(() => {
      frameRef.current = null;
      measure();
    });
  };

  useEffect(() => {
    measure();
    return () => {
      if (frameRef.current !== null) {
        cancelAnimationFrame(frameRef.current);
        frameRef.current = null;
      }
    };
  }, [measure]);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    window.addEventListener('resize', measure);
    return () => window.removeEventListener('resize', measure);
  }, [measure]);

  // Keep the selected group fully visible when switching groups from a
  // clipped right edge (same behavior the compact chip row had; no smooth
  // scrolling on purpose — OHOS webview janks on stacked scroll animations).
  useEffect(() => {
    const row = rowRef.current;
    const selected = row?.querySelector<HTMLElement>('[aria-pressed="true"]');
    if (!row || !selected) return;
    // `offsetLeft` is measured against the nav because it is `relative`: without
    // an own containing block the offsetParent is the floating inspector panel
    // (EditorView `absolute bottom-0`), which added its padding and pushed the
    // last groups off their real position (M8).
    const left = selected.offsetLeft;
    const right = left + selected.offsetWidth;
    if (left - EDGE_MARGIN < row.scrollLeft) {
      row.scrollLeft = Math.max(0, left - EDGE_MARGIN);
    } else if (right + EDGE_MARGIN > row.scrollLeft + row.clientWidth) {
      row.scrollLeft = right + EDGE_MARGIN - row.clientWidth;
    }
    // Re-measure after the programmatic scroll so the fade/aria state matches
    // the new position in the same commit (no waiting for a scroll event).
    measure();
  }, [activeGroup, measure]);

  return (
    // The fade lives on this wrapper rather than on the scroll container: a
    // ::after inside `overflow-x-auto` would scroll away with the content.
    <div className={clsx('relative w-full', canScrollRight && 'phone-rail-fade')}>
      <nav
        ref={rowRef}
        aria-label={t('editor.adjustments.title')}
        onScroll={handleScroll}
        className="phone-inspector-rail relative flex w-full shrink-0 items-stretch gap-1 overflow-x-auto rounded-full bg-surface px-1.5 py-1"
      >
        {PHONE_TOOL_GROUPS.map((group, index) => {
          const isActive = group.id === activeGroup;
          const Icon = group.icon;
          // Fully clipped items are dropped from the a11y tree: the OHOS uitest
          // dump reports them as degenerate [0,0][0,0] nodes that confuse screen
          // readers and automation (L-a11y-rail). They stay in the DOM and stay
          // tappable after a swipe, and the active group is always scrolled into
          // view, so nothing reachable ever disappears.
          const isClipped = visibleRange !== null && (index < visibleRange.first || index > visibleRange.last);

          return (
            <button
              key={group.id}
              type="button"
              // 60px visual height, icon 20 + 11px label (P2 §2.1 group bar).
              // min-w-12 (48px) keeps up to 8 groups readable without clipping.
              className={clsx(
                'relative flex h-15 min-w-12 shrink-0 flex-col items-center justify-center gap-0.5 rounded-full px-1 transition-colors duration-150 select-none',
                isActive ? 'text-accent' : 'text-text-secondary active:text-text-primary',
              )}
              aria-pressed={isActive}
              aria-hidden={isClipped || undefined}
              tabIndex={isClipped ? -1 : undefined}
              onClick={() => onTapGroup(group.id)}
            >
              <Icon size={16} className="shrink-0" />
              <span className="max-w-full truncate px-0.5 text-[11px] leading-none font-medium">
                {t(group.labelKey)}
              </span>
              {/* Non-color selection cue: accent color alone would fail
                  WCAG 1.4.1, so the open group also carries a 2px underline. */}
              {isActive && (
                <span
                  aria-hidden="true"
                  className="absolute bottom-1.5 left-1/2 h-0.5 w-4 -translate-x-1/2 rounded-full bg-accent"
                />
              )}
            </button>
          );
        })}
      </nav>
    </div>
  );
}
