import { useEffect, useRef } from 'react';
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

/**
 * Bottom group rail of the phone editor inspector (P2 §3.1 band ⑤): pill
 * container, icon-over-label buttons, horizontally scrollable, selected =
 * accent color only — no background block or indicator strip.
 */
export function PhoneInspectorGroupBar({ activeGroup, onTapGroup }: PhoneInspectorGroupBarProps) {
  const { t } = useTranslation();
  const rowRef = useRef<HTMLDivElement | null>(null);

  // Keep the selected group fully visible when switching groups from a
  // clipped right edge (same behavior the compact chip row had; no smooth
  // scrolling on purpose — OHOS webview janks on stacked scroll animations).
  useEffect(() => {
    const row = rowRef.current;
    const selected = row?.querySelector<HTMLElement>('[aria-current="true"]');
    if (!row || !selected) return;
    const left = selected.offsetLeft;
    const right = left + selected.offsetWidth;
    if (left < row.scrollLeft) {
      row.scrollLeft = Math.max(0, left - 8);
    } else if (right > row.scrollLeft + row.clientWidth) {
      row.scrollLeft = right - row.clientWidth + 8;
    }
  }, [activeGroup]);

  return (
    <nav
      ref={rowRef}
      aria-label={t('editor.adjustments.title')}
      className="phone-inspector-rail flex w-full shrink-0 items-stretch gap-1 overflow-x-auto custom-scrollbar rounded-full bg-surface px-1.5 py-1"
    >
      {PHONE_TOOL_GROUPS.map((group) => {
        const isActive = group.id === activeGroup;
        const Icon = group.icon;

        return (
          <button
            key={group.id}
            // 60px visual height, icon 20 + 11px label (P2 §2.1 group bar).
            // min-w-12 (48px) keeps up to 8 groups readable without clipping.
            className={clsx(
              'flex h-15 min-w-12 shrink-0 flex-col items-center justify-center gap-0.5 rounded-full px-1 transition-colors duration-150 select-none',
              isActive ? 'text-accent' : 'text-text-secondary active:text-text-primary',
            )}
            aria-current={isActive ? 'true' : undefined}
            onClick={() => onTapGroup(group.id)}
          >
            <Icon size={20} className="shrink-0" />
            <span className="max-w-full truncate px-0.5 text-[11px] leading-none font-medium">{t(group.labelKey)}</span>
          </button>
        );
      })}
    </nav>
  );
}
