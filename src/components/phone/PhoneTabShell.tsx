import { useCallback, useEffect, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';
import {
  Images,
  FolderHeart,
  Settings,
  Camera,
  Plus,
  Trash2,
  Copy,
  ClipboardPaste,
  FileInput,
  X,
  Star,
  MoreHorizontal,
  PenLine,
} from 'lucide-react';

import { useUIStore } from '../../store/useUIStore';
import { useLibraryStore } from '../../store/useLibraryStore';
import { useEditorStore } from '../../store/useEditorStore';
import { AlbumItem, Album, ImageFlag } from '../../types/library';
import { FLAG_ICONS } from '../../utils/imageFlags';
import { PhoneTab } from '../../types/ui';

// Shared flag glyphs (utils/imageFlags) so the batch menu reads exactly like
// the desktop flag toggles (Flag / Ban) instead of inventing local icons.
const PickFlagIcon = FLAG_ICONS[ImageFlag.Pick];
const RejectFlagIcon = FLAG_ICONS[ImageFlag.Reject];

interface PhoneTabButtonProps {
  Icon: React.ComponentType<{ size?: number; className?: string }>;
  isActive: boolean;
  label: string;
  onClick(): void;
}

const PhoneTabButton = ({ Icon, isActive, label, onClick }: PhoneTabButtonProps) => (
  <button
    className={clsx(
      // 56px tall touch target on a 44px minimum budget; the pill bar is the
      // only fixed navigation on the phone layout, so targets stay generous.
      'flex-1 min-w-0 h-14 flex flex-col items-center justify-center gap-1 rounded-full transition-colors duration-150 select-none',
      isActive ? 'text-accent' : 'text-text-secondary active:text-text-primary',
    )}
    aria-current={isActive ? 'page' : undefined}
    onClick={onClick}
  >
    <Icon size={22} className="shrink-0" />
    <span className="text-[11px] leading-none font-medium max-w-full truncate px-1">{label}</span>
  </button>
);

interface PhoneBatchButtonProps {
  Icon: React.ComponentType<{ size?: number; className?: string }>;
  label: string;
  onClick(): void;
  disabled?: boolean;
  destructive?: boolean;
  /** Set for a button that opens a menu (screen readers then announce it). */
  ariaHaspopup?: 'menu';
  ariaExpanded?: boolean;
}

// Same icon-over-label anatomy as PhoneTabButton so the batch bar reads as the
// same container with different content (CamRAW pattern: the tab bar itself
// is replaced by the batch actions during multi-select).
const PhoneBatchButton = ({
  Icon,
  label,
  onClick,
  disabled = false,
  destructive = false,
  ariaHaspopup,
  ariaExpanded,
}: PhoneBatchButtonProps) => (
  <button
    className={clsx(
      // Natural width + `shrink-0`: the labels are 4-char CJK strings, and
      // splitting the pill equally (flex-1) left each button ~51px wide, which
      // truncated "复制设置"/"粘贴设置" to "复制…"/"粘贴…". The row scrolls
      // instead when the actions do not fit.
      'shrink-0 h-14 px-3 flex flex-col items-center justify-center gap-1 rounded-full transition-colors duration-150 select-none',
      disabled
        ? 'text-text-secondary opacity-40 cursor-not-allowed'
        : destructive
          ? 'text-red-400 active:text-red-500'
          : 'text-text-secondary active:text-text-primary',
    )}
    aria-haspopup={ariaHaspopup}
    aria-expanded={ariaExpanded}
    disabled={disabled}
    onClick={() => !disabled && onClick()}
  >
    <Icon size={22} className="shrink-0" />
    <span className="text-[11px] leading-none font-medium max-w-full truncate px-1">{label}</span>
  </button>
);

interface PhoneAlbumsTabProps {
  onSelectAlbum(album: Album): void;
  onNewAlbum(): void;
}

function PhoneAlbumsTab({ onSelectAlbum, onNewAlbum }: PhoneAlbumsTabProps) {
  const { t } = useTranslation();
  const albumTree = useLibraryStore((s) => s.albumTree);
  const imageList = useLibraryStore((s) => s.imageList);
  const imageRatings = useLibraryStore((s) => s.imageRatings);

  // Smart collection counts (P2 §9 S7): rating stars — filter views, not new
  // storage. Buckets are cumulative (rating >= n), matching the library's own
  // rating filter operator (`library.header.viewOptions.ratingOperator.gte`)
  // — "★★★★" means "4 stars and up", so the bucket that ends up tappable
  // shows the same number of images the filter will then render.
  // Scope is the whole library (`imageList`), which is what a smart collection
  // is; the grid underneath may show a narrower album/folder/filter slice.
  const ratingCounts = useMemo(() => {
    const counts: Record<number, number> = { 1: 0, 2: 0, 3: 0, 4: 0, 5: 0 };
    imageList.forEach((img) => {
      const rating = imageRatings[img.path] || 0;
      if (rating < 1) return;
      for (let star = 1; star <= Math.min(rating, 5); star++) counts[star]++;
    });
    return counts;
  }, [imageList, imageRatings]);

  // Read-only for now: there is no per-rating filter callback in
  // PhoneTabShellProps yet (see the rating-filter gap in the port report), so
  // these render as statistics — no button, no pressed state, nothing that
  // promises a tap will do something.
  const smartCollections = [
    { id: 5, label: '★★★★★', labelKey: 'library.filters.rating.fiveOnly', count: ratingCounts[5] },
    { id: 4, label: '★★★★', labelKey: 'library.filters.rating.fourAndUp', count: ratingCounts[4] },
    { id: 3, label: '★★★', labelKey: 'library.filters.rating.threeAndUp', count: ratingCounts[3] },
    { id: 2, label: '★★', labelKey: 'library.filters.rating.twoAndUp', count: ratingCounts[2] },
    { id: 1, label: '★', labelKey: 'library.filters.rating.oneAndUp', count: ratingCounts[1] },
  ] as const;

  const renderItem = useCallback(
    (item: AlbumItem, depth: number): React.ReactNode =>
      item.type === 'album' ? (
        <button
          key={item.id}
          className={clsx(
            'w-full min-h-14 flex items-center gap-3 px-4 rounded-xl bg-surface text-left',
            'active:bg-card-active transition-colors select-none',
          )}
          style={depth > 0 ? { paddingLeft: 16 + depth * 16 } : undefined}
          onClick={() => onSelectAlbum(item)}
        >
          <FolderHeart size={20} className="text-text-secondary shrink-0" />
          <span className="flex-1 min-w-0 truncate text-text-primary font-medium">{item.name}</span>
          <span className="text-text-secondary text-sm shrink-0">{item.images.length}</span>
        </button>
      ) : (
        <div key={item.id} className="flex flex-col gap-1">
          <div
            className="text-text-secondary text-xs font-semibold uppercase tracking-wide px-4 pt-3"
            style={depth > 0 ? { paddingLeft: 16 + depth * 16 } : undefined}
          >
            {item.name}
          </div>
          <div className="flex flex-col gap-1.5 px-2">{item.children.map((child) => renderItem(child, depth + 1))}</div>
        </div>
      ),
    [onSelectAlbum],
  );

  return (
    <div className="flex-1 min-h-0 flex flex-col gap-3 p-3">
      <div className="flex items-center justify-between px-1">
        <h1 className="text-2xl font-bold text-text-primary truncate">{t('library.folders.sections.albums')}</h1>
        <button
          className={clsx(
            'h-12 w-12 rounded-full bg-surface text-text-primary flex items-center justify-center shrink-0',
            'active:bg-card-active transition-colors select-none',
          )}
          data-tooltip={t('contextMenus.albums.newAlbum')}
          onClick={onNewAlbum}
        >
          <Plus size={22} />
        </button>
      </div>

      {/* Smart collections (P2 §9 S7): rating cards above the album tree */}
      <div className="flex flex-col gap-1">
        <div className="text-text-secondary text-xs font-semibold uppercase tracking-wide px-1 pt-1">
          {t('contextMenus.editor.rating')}
        </div>
        <div className="phone-inspector-rail flex items-center gap-1.5 overflow-x-auto custom-scrollbar pb-1">
          {smartCollections.map((sc) => (
            <div
              key={sc.id}
              role="group"
              aria-label={t(sc.labelKey)}
              className="flex h-12 min-w-14 shrink-0 flex-col items-center justify-center gap-0.5 rounded-xl bg-surface px-2"
            >
              <span aria-hidden className="text-sm leading-none">
                {sc.label}
              </span>
              <span className="text-[11px] text-text-secondary leading-none tabular-nums">{sc.count}</span>
            </div>
          ))}
        </div>
      </div>

      {albumTree.length === 0 ? (
        <div className="flex-1 flex flex-col items-center justify-center gap-2 pb-16 text-center">
          {/* Empty-state composition mirrors PhoneMasks (56px circle + 24px icon +
              title + CTA): the previous bare 40px icon read oversized against
              every other phone screen's 20-24px functional band. */}
          <div className="flex h-14 w-14 items-center justify-center rounded-full bg-surface">
            <FolderHeart size={24} className="text-text-secondary" />
          </div>
          <div className="text-sm font-semibold text-text-primary">{t('library.folders.sections.albums')}</div>
          <button
            className="mt-2 h-12 px-6 rounded-full bg-accent text-button-text font-medium active:opacity-80 transition-opacity"
            onClick={onNewAlbum}
          >
            {t('contextMenus.albums.newAlbum')}
          </button>
        </div>
      ) : (
        <div className="flex-1 min-h-0 overflow-y-auto custom-scrollbar flex flex-col gap-1.5 pb-4">
          {albumTree.map((item) => renderItem(item, 0))}
        </div>
      )}
    </div>
  );
}

interface PhoneTabShellProps {
  /** Gallery tab content — the library grid (LibraryView). */
  children: React.ReactNode;
  /** Opens the tapped album and switches back to the gallery tab. */
  onSelectAlbum(album: Album): void;
  /** Opens the create-album modal (reuses the desktop flow). */
  onNewAlbum(): void;
  /** Renders the "me" tab content (PhoneSettings) — keeps App-level wiring here. */
  renderSettings(): React.ReactNode;
  /** Renders the "connect" tab content (TetheringPanel, phone re-layout). */
  renderTethering(): React.ReactNode;
  /** Whether the tethering backend is compiled in (fifth tab visibility). */
  tetheringSupported: boolean;
  /** Hide the floating pill nav while the library splash gate is up (no
      roots mounted yet): the tabs would advertise albums/tethering/settings
      pages that cannot meaningfully exist pre-root, and the splash already
      carries its own settings gear (user feedback 2026-12-02). */
  hideNav?: boolean;
  /** Batch bar actions (gallery tab with an active multi-selection). */
  onBatchDelete(): void;
  onBatchExport(): void;
  onBatchCopy(): void;
  onBatchPaste(): void;
  /** Batch "more" menu actions (P2 §9 S7). */
  onBatchRate(rating: number, paths: Array<string>): void;
  onBatchSetFlag(flag: string, paths: Array<string>): void;
  onBatchRenameFiles(paths: Array<string>): void;
  /** Exits the selection (same chain as the library header cancel button). */
  onClearSelection(): void;
}

/**
 * Bottom tab shell for the OHOS phone (compact) library layout —
 * docs/porting/HARMONYOS_PHONE_LAYOUT.md §3. Four tabs in a floating pill bar
 * (CamRAW pattern: icon + label, selected = accent color only, the bar never
 * grows a background block or indicator strip):
 *
 * - Gallery  — the existing LibraryView (grid + selection + import)
 * - Albums   — user albums from the library store, tap opens one
 * - Presets  — the presets panel as a full-width browse/manage page
 * - Settings — app settings
 *
 * The shell only switches views; the library data flow underneath keeps its
 * state because every tab keeps the gallery mounted (`hidden`), so switching
 * back never reloads the grid.
 */
export default function PhoneTabShell({
  children,
  onSelectAlbum,
  onNewAlbum,
  renderSettings,
  renderTethering,
  tetheringSupported,
  hideNav = false,
  onBatchDelete,
  onBatchExport,
  onBatchCopy,
  onBatchPaste,
  onBatchRate,
  onBatchSetFlag,
  onBatchRenameFiles,
  onClearSelection,
}: PhoneTabShellProps) {
  const { t } = useTranslation();
  const phoneTab = useUIStore((s) => s.phoneTab);
  const setUI = useUIStore((s) => s.setUI);
  const multiSelectedPaths = useLibraryStore((s) => s.multiSelectedPaths);
  const totalImages = useLibraryStore((s) => s.imageList.length);
  // Reactive so the paste action enables as soon as adjustments are copied.
  const hasCopiedAdjustments = useEditorStore((s) => s.copiedAdjustments !== null);

  const setTab = (tab: PhoneTab) => setUI({ phoneTab: tab });
  const [moreMenuOpen, setMoreMenuOpen] = useState(false);

  // Splash gate (no roots): pin the content to the gallery tab so a persisted
  // or ghost-switched phoneTab can never strand the user on a root-less page
  // while the nav is hidden.
  const effectiveTab: PhoneTab = hideNav ? 'gallery' : phoneTab;

  // Tethering tab (docs/porting/OHOS_USB_TETHERING_PLAN.md §4.4): fifth tab, only when
  // the backend ships the feature; falls out cleanly on non-tethering builds.
  const tabs: Array<{ id: PhoneTab; label: string; Icon: React.ComponentType<{ size?: number; className?: string }> }> =
    [
      { id: 'gallery', label: t('library.header.title'), Icon: Images },
      { id: 'albums', label: t('library.folders.sections.albums'), Icon: FolderHeart },
      ...(tetheringSupported ? [{ id: 'connect' as PhoneTab, label: t('tethering.title'), Icon: Camera }] : []),
      { id: 'me', label: t('settings.title'), Icon: Settings },
    ];

  // CamRAW pattern: while images are selected on the gallery tab, the very
  // same pill container becomes the batch action bar — navigation stays one
  // "cancel" tap away and never competes with the actions for space.
  const isBatchMode = phoneTab === 'gallery' && multiSelectedPaths.length > 0;

  // Leaving multi-select unmounts the whole batch bar (menu included) but not
  // this state, so without the reset the next multi-select would pop the menu
  // open on its own.
  useEffect(() => {
    if (!isBatchMode) setMoreMenuOpen(false);
  }, [isBatchMode]);

  return (
    <div className="relative flex flex-col flex-1 min-h-0 h-full">
      {/* Keep every tab mounted; hide the inactive ones so the library grid
          (and its thumbnail pipeline) never remounts on tab switches.
          All tab content runs the FULL height: the pill nav floats over it
          (absolute, below), so the gallery grid scrolls edge-to-edge behind
          the nav — the grid only adds a spacer row (gridBottomPadding) so the
          last thumbnails can be scrolled up above the pill. */}
      <div className={clsx('flex-1 min-h-0', effectiveTab === 'gallery' ? 'flex flex-col' : 'hidden')}>{children}</div>
      {effectiveTab === 'albums' && (
        <div className="flex-1 min-h-0 flex flex-col pb-20">
          <PhoneAlbumsTab onSelectAlbum={onSelectAlbum} onNewAlbum={onNewAlbum} />
        </div>
      )}
      {effectiveTab === 'connect' && (
        <div className="flex-1 min-h-0 flex flex-col overflow-y-auto custom-scrollbar pb-20">{renderTethering()}</div>
      )}
      {effectiveTab === 'me' && <div className="flex-1 min-h-0 flex flex-col">{renderSettings()}</div>}

      {!hideNav && (
        <nav
          className={clsx(
            // Floating pill (user design: the nav hovers OVER the page, the
            // image area extends behind it to the full screen).
            'absolute bottom-0 inset-x-0 mx-2 rounded-full bg-surface border border-border-color/20',
            'shadow-[0_4px_20px_rgba(0,0,0,0.18)] flex items-stretch p-1 z-40 pointer-events-auto',
          )}
          aria-label={isBatchMode ? t('library.header.selectItems') : t('library.header.title')}
        >
          {isBatchMode ? (
            <>
              <button
                className="h-14 w-14 shrink-0 flex items-center justify-center rounded-full text-text-secondary active:text-text-primary transition-colors"
                data-tooltip={t('library.header.cancel')}
                onClick={onClearSelection}
              >
                <X size={22} />
              </button>
              <div className="flex-1 min-w-0 flex flex-col items-center justify-center px-1">
                <span className="text-[11px] leading-none font-semibold text-text-primary tabular-nums truncate">
                  {multiSelectedPaths.length} / {totalImages}
                </span>
              </div>
              {/* Action row scrolls as a unit: with natural-width buttons the
                five actions no longer fit by squeezing (which truncated the
                labels), so overflow becomes a horizontal scroll instead. */}
              <div className="phone-inspector-rail flex min-w-0 flex-1 items-stretch gap-1 overflow-x-auto">
                <PhoneBatchButton Icon={Trash2} label={t('settings.data.delete')} onClick={onBatchDelete} destructive />
                <PhoneBatchButton Icon={Copy} label={t('ui.bottomBar.tooltips.copySettings')} onClick={onBatchCopy} />
                <PhoneBatchButton
                  Icon={ClipboardPaste}
                  label={t('ui.bottomBar.tooltips.pasteSettings')}
                  onClick={onBatchPaste}
                  disabled={!hasCopiedAdjustments}
                />
                <PhoneBatchButton Icon={FileInput} label={t('ui.bottomBar.tooltips.export')} onClick={onBatchExport} />
                <PhoneBatchButton
                  Icon={MoreHorizontal}
                  label={t('phone.batch.more')}
                  onClick={() => setMoreMenuOpen(!moreMenuOpen)}
                  ariaHaspopup="menu"
                  ariaExpanded={moreMenuOpen}
                />
              </div>
              {moreMenuOpen && (
                <>
                  {/* Outside-tap catcher: a transparent layer between the bar and
                    the menu closes the menu on any touch that misses it (no
                    document listener to leak across mounts). */}
                  <div aria-hidden className="fixed inset-0 z-30" onClick={() => setMoreMenuOpen(false)} />
                  <div
                    role="menu"
                    aria-label={t('phone.batch.more')}
                    className="absolute bottom-14 right-2 z-40 flex flex-col gap-1 rounded-2xl bg-bg-primary p-2 shadow-[0_4px_24px_rgba(0,0,0,0.5)]"
                  >
                    <div
                      role="group"
                      aria-label={t('contextMenus.editor.rating')}
                      className="flex items-center gap-1 px-2 pb-1"
                    >
                      {[1, 2, 3, 4, 5].map((star) => (
                        <button
                          key={star}
                          type="button"
                          role="menuitem"
                          aria-label={t('ui.bottomBar.tooltips.rateStars', { count: star })}
                          className="flex h-9 w-9 items-center justify-center rounded-full text-text-secondary transition-colors active:bg-surface"
                          onClick={() => {
                            onBatchRate(star, multiSelectedPaths);
                            setMoreMenuOpen(false);
                          }}
                        >
                          <Star size={16} />
                        </button>
                      ))}
                    </div>
                    <button
                      type="button"
                      role="menuitem"
                      className="flex min-h-10 items-center gap-2 rounded-xl px-3 text-sm text-text-primary transition-colors active:bg-surface"
                      onClick={() => {
                        onBatchSetFlag(ImageFlag.Pick, multiSelectedPaths);
                        setMoreMenuOpen(false);
                      }}
                    >
                      {/* Same glyph pair as the desktop flag toggles (Flag / Ban). */}
                      <PickFlagIcon size={16} className="text-accent" />
                      {t('contextMenus.editor.flagPick')}
                    </button>
                    <button
                      type="button"
                      role="menuitem"
                      className="flex min-h-10 items-center gap-2 rounded-xl px-3 text-sm text-text-primary transition-colors active:bg-surface"
                      onClick={() => {
                        onBatchSetFlag(ImageFlag.Reject, multiSelectedPaths);
                        setMoreMenuOpen(false);
                      }}
                    >
                      <RejectFlagIcon size={16} className="text-text-secondary" />
                      {t('contextMenus.editor.flagReject')}
                    </button>
                    <button
                      type="button"
                      role="menuitem"
                      className="flex min-h-10 items-center gap-2 rounded-xl px-3 text-sm text-text-primary transition-colors active:bg-surface"
                      onClick={() => {
                        onBatchRenameFiles(multiSelectedPaths);
                        setMoreMenuOpen(false);
                      }}
                    >
                      <PenLine size={16} className="text-text-secondary" />
                      {t('editor.ai.actions.rename')}
                    </button>
                  </div>
                </>
              )}
            </>
          ) : (
            tabs.map(({ id, label, Icon }) => (
              <PhoneTabButton
                key={id}
                Icon={Icon}
                label={label}
                isActive={phoneTab === id}
                onClick={() => setTab(id)}
              />
            ))
          )}
        </nav>
      )}
    </div>
  );
}
