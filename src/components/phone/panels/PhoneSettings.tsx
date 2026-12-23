import { Fragment, useCallback, useEffect, useId, useMemo, useState } from 'react';
import {
  ArrowBigUp,
  ArrowLeft,
  Bookmark,
  Camera,
  ChevronDown,
  ChevronRight,
  Cloud,
  Cpu,
  Database,
  ExternalLink as ExternalLinkIcon,
  HeartHandshake,
  Image as ImageIcon,
  Info,
  Keyboard,
  Monitor,
  Mouse,
  MousePointerClick,
  Move,
  Palette,
  Plus,
  Scaling,
  Server,
  Settings as SettingsIcon,
  SlidersHorizontal,
  Sparkles,
  Tags,
  Touchpad,
  Trash2,
  Unplug,
  Wand2,
  Wifi,
  WifiOff,
  X,
} from 'lucide-react';
import type { LucideIcon } from 'lucide-react';
import { invoke } from '@tauri-apps/api/core';
import { getVersion } from '@tauri-apps/api/app';
import { open as openDialog } from '@tauri-apps/plugin-dialog';
import { relaunch } from '@tauri-apps/plugin-process';
import { AnimatePresence, motion, Variants } from 'framer-motion';
import clsx from 'clsx';
import { useTranslation } from 'react-i18next';
import type { ParseKeys } from 'i18next';

import Button from '../../ui/Button';
import ConfirmModal from '../../modals/ConfirmModal';
import Dropdown, { OptionItem } from '../../ui/Dropdown';
import Input from '../../ui/Input';
import Slider from '../../ui/Slider';
import Switch from '../../ui/Switch';
import Text from '../../ui/Text';
import ImmichSettings from '../../immich/ImmichSettings';
import AiModelsSettings from '../../panel/settings/AiModelsSettings';
import DataManagementSettings from '../../panel/settings/DataManagementSettings';
import DefaultAdjustmentsSettings from '../../panel/settings/DefaultAdjustmentsSettings';
import EditInAppsSettings from '../../panel/settings/EditInAppsSettings';
import { getAgreementDocument, type AgreementDocKind } from '../../AgreementGate';
import { Invokes } from '../../../types/invokes';
import { TextColors, TextVariants } from '../../../types/typography';
import { Theme } from '../../../types/settings';
import { useOsPlatform } from '../../../hooks/useOsPlatform';
import { useDisplayStatus } from '../../../hooks/useDisplayStatus';
import { useSettingsStore } from '../../../store/useSettingsStore';
import { DEFAULT_SPEED_EDIT_ADJUSTMENTS, SPEED_EDIT_ADJUSTMENTS } from '../../../utils/adjustments';
import {
  formatKeyCode,
  getDefaultCombo,
  KeybindDefinition,
  KEYBIND_DEFINITIONS,
  KEYBIND_SECTIONS,
  normalizeCombo,
} from '../../../utils/keyboardUtils';
import { openExternalUrl } from '../../../utils/externalLinks';
import { revokeOhosFolderGrants } from '../../../utils/ohosGrants';
import {
  fetchOhosPrivacyState,
  isPrivacyHostingMissing,
  ohosConsentOf,
  platformPrivacyLinks,
  requestOhosPrivacyConsent,
  revokeOhosPrivacyConsent,
} from '../../../utils/ohosPrivacy';
import { applyUiScale, clampUiScale, getDevicePixelRatio, UI_SCALE_PRESETS } from '../../../utils/displayScale';
import { THEMES, DEFAULT_THEME_ID, ThemeProps } from '../../../utils/themes';

// Option tables and static content mirror the desktop SettingsPanel.tsx —
// keep the two in sync when a setting is added or an option list changes.
const EXECUTE_TIMEOUT = 3000;
const DEFAULT_BASELINE_EXPOSURE = 0.7;
const DISPLAY_STATUS_INTERVAL = 3000;

const PREVIEW_SPACE_NAMES: Record<string, string> = {
  displayP3: 'Display P3',
  adobeRgb: 'Adobe RGB',
  rec2020: 'Rec. 2020',
};

const resolutions: OptionItem<number>[] = [
  { value: 720, label: '720px' },
  { value: 1280, label: '1280px' },
  { value: 1920, label: '1920px' },
  { value: 2560, label: '2560px' },
  { value: 3840, label: '3840px' },
];

const smallThumbnailResolutions: OptionItem<number>[] = [
  { value: 240, label: '240px' },
  { value: 360, label: '360px' },
  { value: 480, label: '480px' },
  { value: 640, label: '640px' },
  { value: 720, label: '720px' },
];

const mediumThumbnailResolutions: OptionItem<number>[] = [
  { value: 720, label: '720px' },
  { value: 1024, label: '1024px' },
  { value: 1280, label: '1280px' },
  { value: 1440, label: '1440px' },
  { value: 1920, label: '1920px' },
];

const exportMemoryLimits: OptionItem<number>[] = [
  { value: 50, label: '50%' },
  { value: 65, label: '65%' },
  { value: 80, label: '80%' },
  { value: 90, label: '90%' },
];

const zoomMultiplierOptions: OptionItem<number>[] = [
  { value: 1.0, label: '1.0x (Native)' },
  { value: 0.75, label: '0.75x' },
  { value: 0.5, label: '0.50x (Half)' },
  { value: 0.25, label: '0.25x' },
];

const THANKS_CREDITS: Array<{ name: string; url: string; description: ParseKeys }> = [
  {
    name: 'rawler',
    url: 'https://github.com/dnglab/dnglab/tree/main/rawler',
    description: 'settings.thanks.list.rawler',
  },
  { name: 'lensfun', url: 'https://lensfun.github.io/', description: 'settings.thanks.list.lensfun' },
  {
    name: 'spektrafilm',
    url: 'https://github.com/andreavolpato/spektrafilm',
    description: 'settings.thanks.list.spektrafilm',
  },
  { name: 'NegPy', url: 'https://github.com/marcinz606/NegPy', description: 'settings.thanks.list.negpy' },
  { name: 'LaMa', url: 'https://github.com/advimman/lama', description: 'settings.thanks.list.lama' },
  {
    name: 'Segment Anything',
    url: 'https://github.com/facebookresearch/segment-anything',
    description: 'settings.thanks.list.sam2',
  },
  {
    name: 'EfficientSAM3',
    url: 'https://github.com/SimonZeng7108/efficientsam3',
    description: 'settings.thanks.list.efficientsam3',
  },
  { name: 'BiRefNet', url: 'https://github.com/ZhengPeng7/BiRefNet', description: 'settings.thanks.list.birefnet' },
  {
    name: 'MediaPipe',
    url: 'https://github.com/google-ai-edge/mediapipe',
    description: 'settings.thanks.list.mediapipe',
  },
  {
    name: 'Depth Anything V2',
    url: 'https://github.com/DepthAnything/Depth-Anything-V2',
    description: 'settings.thanks.list.depth',
  },
  { name: 'nind-denoise', url: 'https://github.com/trougnouf/nind-denoise', description: 'settings.thanks.list.nind' },
  {
    name: '2xBHI_small_span_pretrain',
    url: 'https://github.com/Phhofm/models/releases/tag/2xBHI_small_span_pretrain',
    description: 'settings.thanks.list.span',
  },
  { name: 'libgphoto2', url: 'http://gphoto.org/', description: 'settings.thanks.list.libgphoto2' },
  {
    name: 'darktable & co.',
    url: 'https://github.com/darktable-org/darktable',
    description: 'settings.thanks.list.darktable',
  },
];

const SPEED_EDIT_KEY_ROWS = [
  {
    offset: '',
    keys: [
      { code: 'KeyQ', label: 'settings.controls.speedEdit.keys.previousImage' },
      { code: 'KeyW', label: 'settings.controls.speedEdit.keys.hold' },
      { code: 'KeyE', label: 'settings.controls.speedEdit.keys.nextImage' },
      { code: 'KeyR', label: 'settings.controls.speedEdit.keys.reset' },
    ],
  },
  {
    offset: 'ml-4',
    keys: [
      { code: 'KeyA', label: 'settings.controls.speedEdit.keys.previousAdjustment' },
      { code: 'KeyS', label: null },
      { code: 'KeyD', label: 'settings.controls.speedEdit.keys.nextAdjustment' },
    ],
  },
  {
    offset: 'ml-12',
    keys: [
      { code: 'KeyZ', label: null },
      { code: 'KeyX', label: null },
      { code: 'KeyC', label: 'settings.controls.speedEdit.keys.copy' },
      { code: 'KeyV', label: 'settings.controls.speedEdit.keys.paste' },
    ],
  },
] as const;

const SPEED_EDIT_ARROW_ROWS = [
  { offset: 'ml-[70px]', keys: [{ code: 'ArrowUp', label: null }] },
  {
    offset: '',
    keys: [
      { code: 'ArrowLeft', label: 'settings.controls.speedEdit.keys.stepDown' },
      { code: 'ArrowDown', label: null },
      { code: 'ArrowRight', label: 'settings.controls.speedEdit.keys.stepUp' },
    ],
  },
] as const;

const SPEED_EDIT_GESTURES = [
  { icon: Move, label: 'settings.controls.speedEdit.gestures.drag', isPrimary: true },
  { icon: ArrowBigUp, label: 'settings.controls.speedEdit.gestures.fine', isPrimary: false },
  { icon: MousePointerClick, label: 'settings.controls.speedEdit.gestures.doubleClick', isPrimary: false },
] as const;

interface GpuFallbacks {
  backend: { failed: string; using: string; retryPending: boolean } | null;
  rawDecodingMegapixels: number | null;
  rawDecodingUnavailable: boolean;
}

interface TestStatus {
  message: string;
  success: boolean | null;
  testing: boolean;
}

interface ConfirmModalState {
  confirmText: string;
  confirmVariant: string;
  isOpen: boolean;
  message: string;
  onConfirm(): void;
  title: string;
}

interface MyLens {
  maker: string;
  model: string;
}

interface OhosAiNpuStatus {
  available: boolean;
  model: string;
  sizeBytes: number;
}

/** Sub-page identifiers of the in-tab navigation stack. */
type PhoneSettingsPage =
  | 'root'
  | 'general'
  | 'ai'
  | 'defaults'
  | 'lenses'
  | 'immich'
  | 'tagging'
  | 'engine'
  | 'display'
  | 'preprocess'
  | 'models'
  | 'editin'
  | 'data'
  | 'controls'
  | 'about'
  | 'thanks';

export interface PhoneSettingsProps {
  appSettings: any;
  onBack(): void;
  onLibraryRefresh(): void;
  onSettingsChange(settings: any): Promise<void>;
  rootPaths: string[];
}

/* ---------------------------------------------------------------------------
 * Design-language primitives (phone space): full-width row cards, 44px+ touch
 * targets, icon chips, uppercase group labels — the same vocabulary as the
 * albums tab (PhoneTabShell) and the editor sheets.
 * ------------------------------------------------------------------------- */

const SectionLabel = ({ children }: { children: React.ReactNode }) => (
  <div className="text-text-secondary text-xs font-semibold uppercase tracking-wide px-1 pt-1">{children}</div>
);

/** Group of rows in one rounded card, dividers between siblings. */
const RowCard = ({ children }: { children: React.ReactNode }) => (
  <div className="rounded-2xl bg-surface overflow-hidden [&>*+*]:border-t [&>*+*]:border-border-color/50">
    {children}
  </div>
);

interface NavRowProps {
  icon: LucideIcon;
  label: string;
  /** Small secondary text on the right (current value / status). */
  value?: string;
  onClick(): void;
}

/** Drill-in row: icon chip + label + optional value + chevron. */
const NavRow = ({ icon: Icon, label, value, onClick }: NavRowProps) => (
  <button
    className="w-full min-h-14 flex items-center gap-3 px-4 text-left active:bg-card-active transition-colors select-none"
    onClick={onClick}
  >
    <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-accent/15 text-accent">
      <Icon size={18} />
    </span>
    <span className="flex-1 min-w-0 truncate text-text-primary font-medium">{label}</span>
    {value && <span className="text-text-secondary text-sm truncate max-w-[40%] shrink-0">{value}</span>}
    <ChevronRight size={18} className="text-text-secondary shrink-0" />
  </button>
);

interface ToggleRowProps {
  checked: boolean;
  description?: string;
  disabled?: boolean;
  id?: string;
  label: string;
  onChange(checked: boolean): void;
}

/** Switch row: text tap toggles via the shared input id, 56px touch row. */
const ToggleRow = ({ checked, description, disabled, id, label, onChange }: ToggleRowProps) => {
  const generatedId = useId();
  const inputId = id ?? generatedId;
  return (
    <div className={clsx('flex min-h-14 items-center gap-3 px-4 py-3 select-none', disabled && 'opacity-50')}>
      <label
        className={clsx('flex-1 min-w-0', !disabled && 'cursor-pointer active:text-accent transition-colors')}
        htmlFor={inputId}
      >
        <span className="block text-text-primary font-medium">{label}</span>
        {description && <span className="block text-text-secondary text-xs mt-0.5">{description}</span>}
      </label>
      <Switch checked={checked} className="shrink-0" disabled={disabled} id={inputId} label="" onChange={onChange} />
    </div>
  );
};

interface BlockRowProps {
  children: React.ReactNode;
  description?: string;
  label: string;
  status?: string | null;
  statusAction?: { label: string; onClick(): void } | null;
}

/** Stacked row: label (+description) on top, control full-width below. */
const BlockRow = ({ children, description, label, status, statusAction }: BlockRowProps) => (
  <div className="px-4 py-3.5">
    <Text variant={TextVariants.heading} className="block">
      {label}
    </Text>
    {description && (
      <Text variant={TextVariants.small} className="mt-1 block">
        {description}
      </Text>
    )}
    <div className="mt-3">{children}</div>
    {status && (
      <Text variant={TextVariants.small} className="mt-2 block">
        {status}
        {statusAction && (
          <>
            {' '}
            <button className="text-accent focus:outline-none" onClick={statusAction.onClick}>
              {statusAction.label}
            </button>
          </>
        )}
      </Text>
    )}
  </div>
);

/** Segmented pill control — phone twin of the desktop motion "bubble" tabs. */
interface SegmentedOption<T extends string> {
  icon?: LucideIcon;
  id: T;
  label: string;
}

interface SegmentedProps<T extends string> {
  layoutId: string;
  onChange(id: T): void;
  options: Array<SegmentedOption<T>>;
  value: T;
}

function Segmented<T extends string>({ layoutId, onChange, options, value }: SegmentedProps<T>) {
  return (
    <div className="relative flex w-full p-1 bg-bg-primary rounded-full border border-border-color">
      {options.map((option) => {
        const Icon = option.icon;
        const active = value === option.id;
        return (
          <button
            key={option.id}
            className={clsx(
              'relative min-w-0 flex-1 flex items-center justify-center gap-1.5 px-2 py-2 rounded-full text-sm font-medium transition-colors select-none',
              active ? 'text-button-text' : 'text-text-primary active:text-text-secondary',
            )}
            style={{ WebkitTapHighlightColor: 'transparent' }}
            onClick={() => onChange(option.id)}
          >
            {active && (
              <motion.span
                layoutId={layoutId}
                className="absolute inset-0 z-0 bg-accent rounded-full"
                transition={{ type: 'spring', bounce: 0.2, duration: 0.6 }}
              />
            )}
            <span className="relative z-10 flex min-w-0 items-center justify-center">
              {Icon && <Icon size={16} className="mr-1.5 shrink-0" />}
              <span className="truncate">{option.label}</span>
            </span>
          </button>
        );
      })}
    </div>
  );
}

/* ---------------------------------------------------------------------------
 * Leaf components
 * ------------------------------------------------------------------------- */

/**
 * OHOS only: the CANN `.om` denoise model is a per-SoC sideload artifact —
 * same live status probe as the desktop panel (SettingsPanel.tsx).
 */
const OhosNpuModelStatus = ({ backend }: { backend: string }) => {
  const { t } = useTranslation();
  const [status, setStatus] = useState<OhosAiNpuStatus | null>(null);

  useEffect(() => {
    let cancelled = false;
    invoke<OhosAiNpuStatus>(Invokes.GetOhosAiNpuStatus)
      .then((value) => {
        if (!cancelled) setStatus(value);
      })
      .catch(() => {
        if (!cancelled) setStatus({ available: false, model: '', sizeBytes: 0 });
      });
    return () => {
      cancelled = true;
    };
  }, []);

  if (status === null) {
    return <Text variant={TextVariants.small}>{t('settings.processing.aiDenoiseNpuModelChecking')}</Text>;
  }

  if (status.available) {
    return (
      <Text variant={TextVariants.small} className="text-green-500">
        {t('settings.processing.aiDenoiseNpuModelReady', {
          model: status.model,
          size: Math.round(status.sizeBytes / (1024 * 1024)),
        })}
      </Text>
    );
  }

  return (
    <Text variant={TextVariants.small} className={backend === 'npu' ? 'text-yellow-500' : undefined}>
      {t('settings.processing.aiDenoiseNpuModelMissing', { model: status.model || 'nind_v2.om' })}
    </Text>
  );
};

interface PhoneKeybindRowProps {
  currentCombo?: string[];
  def: KeybindDefinition;
  isConflicting: boolean;
  onSave(action: string, combo: string[]): void;
  onStartRecording(action: string): void;
  recordingAction: string | null;
  osPlatform: string;
}

/** Keybind row with phone touch targets (the desktop row is py-2 + hover). */
const PhoneKeybindRow = ({
  currentCombo,
  def,
  isConflicting,
  onSave,
  osPlatform,
  recordingAction,
  onStartRecording,
}: PhoneKeybindRowProps) => {
  const { t } = useTranslation();
  const recording = recordingAction === def.action;

  useEffect(() => {
    if (!recording) return;
    const handler = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        // Escape cancels the recording ONLY: stop it from reaching the
        // page-level back-gesture listener, which would also pop the
        // sub-page stack on the same keypress.
        e.stopPropagation();
        onSave(def.action, []);
        onStartRecording('');
        return;
      }
      e.preventDefault();
      const parts = normalizeCombo(e, osPlatform);
      if (parts.length > 0 && !['ctrl', 'shift', 'alt'].includes(parts[parts.length - 1])) {
        onSave(def.action, parts);
        onStartRecording('');
      }
    };
    window.addEventListener('keydown', handler, { capture: true });
    return () => window.removeEventListener('keydown', handler, { capture: true });
  }, [recording, def.action, onSave, onStartRecording, osPlatform]);

  const displayCombo =
    currentCombo !== undefined ? (currentCombo.length ? currentCombo : null) : getDefaultCombo(def, osPlatform);

  return (
    <div className="flex min-h-12 items-center justify-between gap-3 px-4 py-2">
      <Text variant={TextVariants.label} className="min-w-0">
        {t(def.description as ParseKeys)}
      </Text>
      <div className="flex shrink-0 items-center gap-1">
        {isConflicting && <span className="text-yellow-400 text-xs">⚠</span>}
        <button className="flex items-center gap-1 flex-wrap justify-end" onClick={() => onStartRecording(def.action)}>
          {recording ? (
            <span className="px-2.5 py-1.5 text-xs font-semibold bg-bg-primary border border-accent rounded-md animate-pulse text-accent">
              {t('settings.controls.pressKey')}
            </span>
          ) : (
            <span
              className={clsx(
                'px-2.5 py-1.5 text-xs font-semibold bg-bg-primary border rounded-md text-text-primary',
                isConflicting ? 'border-yellow-400' : 'border-border-color',
              )}
            >
              {displayCombo ? (
                displayCombo.map((k) => formatKeyCode(k, osPlatform)).join(' + ')
              ) : (
                <span className="text-text-secondary italic">{t('settings.controls.notAssigned')}</span>
              )}
            </span>
          )}
        </button>
      </div>
    </div>
  );
};

const SpeedEditKey = ({ code, label, osPlatform }: { code: string; label: string | null; osPlatform: string }) => {
  const isHold = code === 'KeyW';
  return (
    <kbd
      className={clsx(
        'flex flex-col items-center justify-center gap-1 w-16 h-14 px-1 rounded-lg border font-sans text-center',
        isHold && 'bg-accent border-accent text-button-text',
        !isHold && label && 'bg-bg-primary border-border-color shadow-[inset_0_-2px_0_rgba(0,0,0,0.25)]',
        !label && 'border-dashed border-border-color text-text-secondary opacity-40',
      )}
    >
      <span className="text-sm font-semibold leading-none">{formatKeyCode(code, osPlatform)}</span>
      {label && (
        <span className={clsx('text-[9px] leading-tight', isHold ? 'text-button-text/80' : 'text-text-secondary')}>
          {label}
        </span>
      )}
    </kbd>
  );
};

const MiniKey = ({ code, osPlatform }: { code: string; osPlatform: string }) => (
  <kbd className="px-1.5 py-0.5 rounded-sm border border-border-color bg-bg-primary font-sans text-[10px] font-semibold">
    {formatKeyCode(code, osPlatform)}
  </kbd>
);

/* ---------------------------------------------------------------------------
 * PhoneSettings — the "me" tab of PhoneTabShell.
 *
 * Design (HARMONYOS phone layout language): the desktop SettingsPanel's
 * four top-level tabs become a native-style root list of grouped drill-in
 * rows; each row opens an in-tab sub-page with its own sticky back header.
 * Heavy feature blocks (default adjustments, AI model registry, data
 * management, edit-in apps, Immich) reuse the shared panel components
 * verbatim — the phone page only provides the navigation shell and re-skins
 * the simple rows (switches/pickers) as touch-sized list rows.
 * ------------------------------------------------------------------------- */

export default function PhoneSettings({
  appSettings,
  onBack,
  onLibraryRefresh,
  onSettingsChange,
  rootPaths,
}: PhoneSettingsProps) {
  // `onBack` is optional in practice: inside the tab shell the pill nav owns
  // leaving the page, but the welcome-splash host (MainLibrary render prop)
  // passes it so the root page grows a back button of its own.
  const { t, i18n } = useTranslation();
  const [page, setPage] = useState<PhoneSettingsPage>('root');

  const [confirmModalState, setConfirmModalState] = useState<ConfirmModalState>({
    confirmText: t('settings.data.modals.confirmClear'),
    confirmVariant: 'primary',
    isOpen: false,
    message: '',
    onConfirm: () => {},
    title: '',
  });
  const [testStatus, setTestStatus] = useState<TestStatus>({ message: '', success: null, testing: false });
  const [isAdvancedProcessingExpanded, setIsAdvancedProcessingExpanded] = useState(false);
  const [recordingAction, setRecordingAction] = useState<string | null>(null);

  const [aiProvider, setAiProvider] = useState(appSettings?.aiProvider || 'cpu');
  const [aiConnectorAddress, setAiConnectorAddress] = useState<string>(appSettings?.aiConnectorAddress || '');
  const [newShortcut, setNewShortcut] = useState('');
  const [newAiTag, setNewAiTag] = useState('');

  const [lensMakers, setLensMakers] = useState<string[]>([]);
  const [lensModels, setLensModels] = useState<string[]>([]);
  const [tempLensMaker, setTempLensMaker] = useState<string>('');
  const [tempLensModel, setTempLensModel] = useState<string>('');

  const osPlatform = useOsPlatform();
  const isOhos = useSettingsStore((s) => s.isOhos);
  const [isWgpuSupported, setIsWgpuSupported] = useState(true);
  useEffect(() => {
    invoke<boolean>(Invokes.IsWgpuRendererSupported)
      .then(setIsWgpuSupported)
      .catch(() => setIsWgpuSupported(false));
  }, []);
  const displayStatus = useDisplayStatus(DISPLAY_STATUS_INTERVAL);
  const [gpuFallbacks, setGpuFallbacks] = useState<GpuFallbacks | null>(null);
  const refreshGpuFallbacks = useCallback(() => {
    invoke<GpuFallbacks>('get_gpu_fallbacks').then(setGpuFallbacks).catch(console.error);
  }, []);
  useEffect(() => {
    refreshGpuFallbacks();
  }, [refreshGpuFallbacks]);
  const resetGpuFallback = async (kind: 'backend' | 'rawDecoding') => {
    await invoke('reset_gpu_fallback', { kind });
    refreshGpuFallbacks();
  };
  const backendName = (backend: string) =>
    t(
      (
        {
          auto: 'settings.processing.backends.auto',
          dx12: 'settings.processing.backends.dx12',
          gl: 'settings.processing.backends.gl',
          metal: 'settings.processing.backends.metal',
          vulkan: 'settings.processing.backends.vulkan',
        } as Record<string, ParseKeys>
      )[backend] ?? 'settings.processing.backends.auto',
    );
  const backendFallback = gpuFallbacks?.backend;
  const rawDecodingUnavailable = gpuFallbacks?.rawDecodingUnavailable ?? false;
  const rawDecodingMegapixels = rawDecodingUnavailable ? null : gpuFallbacks?.rawDecodingMegapixels;

  const displayColorMode = appSettings?.displayColorMode ?? 'auto';
  const displayColorOptions = useMemo<OptionItem<string>[]>(
    () => [
      { value: 'auto', label: t('settings.processing.colorManagement.modeAuto') },
      { value: 'custom', label: t('settings.processing.colorManagement.modeCustom') },
      { value: 'off', label: t('settings.processing.colorManagement.modeOff') },
    ],
    [t],
  );
  const gainMapOptions = useMemo<OptionItem<string>[]>(
    () => [
      { value: 'auto', label: t('settings.processing.hdr.gainMapsAuto') },
      { value: 'never', label: t('settings.processing.hdr.gainMapsNever') },
    ],
    [t],
  );
  const previewGamutOptions = useMemo<OptionItem<string>[]>(() => {
    const space = displayStatus && PREVIEW_SPACE_NAMES[displayStatus.previewSpace];
    return [
      { value: 'srgb', label: t('settings.processing.colorManagement.previewGamutSrgb') },
      {
        value: 'wide',
        label: space
          ? t('settings.processing.colorManagement.previewGamutWideSpace', { space })
          : t('settings.processing.colorManagement.previewGamutWide'),
      },
    ];
  }, [displayStatus, t]);
  const displayColorStatus = useMemo(() => {
    if (!displayStatus || displayColorMode === 'off') return null;
    if (!displayStatus.rendererActive) return t('settings.processing.colorManagement.statusUnavailable');
    const space = PREVIEW_SPACE_NAMES[displayStatus.previewSpace];
    const wideGamut = space ? ` ${t('settings.processing.colorManagement.wideGamut', { space })}` : '';
    switch (displayStatus.colorManagement) {
      case 'profile':
        return t('settings.processing.colorManagement.statusProfile', { name: displayStatus.profileName }) + wideGamut;
      case 'system':
        return t('settings.processing.colorManagement.statusSystem') + wideGamut;
      default:
        if (displayColorMode === 'auto') return t('settings.processing.colorManagement.statusNone');
        return appSettings?.displayIccProfile ? t('settings.processing.colorManagement.statusInvalid') : null;
    }
  }, [displayStatus, displayColorMode, appSettings?.displayIccProfile, t]);
  const pickDisplayProfile = async () => {
    const selected = await openDialog({
      multiple: false,
      filters: [{ name: t('settings.processing.colorManagement.modeCustom'), extensions: ['icc', 'icm'] }],
    });
    if (typeof selected === 'string') {
      onSettingsChange({ ...appSettings, displayIccProfile: selected });
    }
  };

  const [processingSettings, setProcessingSettings] = useState({
    editorPreviewResolution: appSettings?.editorPreviewResolution || 1920,
    smallThumbnailResolution: appSettings?.smallThumbnailResolution || 480,
    mediumThumbnailResolution: appSettings?.mediumThumbnailResolution || 1280,
    rawHighlightCompression: appSettings?.rawHighlightCompression ?? 2.5,
    baselineExposure: appSettings?.baselineExposure ?? DEFAULT_BASELINE_EXPOSURE,
    processingBackend: appSettings?.processingBackend || 'auto',
    linuxGpuOptimization: appSettings?.linuxGpuOptimization ?? false,
    highResZoomMultiplier: appSettings?.highResZoomMultiplier || 1.0,
    useFullDpiRendering: appSettings?.useFullDpiRendering ?? false,
    useWgpuRenderer:
      appSettings?.useWgpuRenderer ?? (osPlatform === 'linux' || osPlatform === 'android' ? false : true),
    thumbnailWorkerThreads: appSettings?.thumbnailWorkerThreads ?? 4,
    imageCacheSize: appSettings?.imageCacheSize ?? 5,
    rawPreprocessingColorNr: appSettings?.rawPreprocessingColorNr ?? 0.5,
    rawPreprocessingSharpening: appSettings?.rawPreprocessingSharpening ?? 0.35,
    applyPreprocessingToNonRaws: appSettings?.applyPreprocessingToNonRaws ?? false,
    useAppleRaw9: appSettings?.useAppleRaw9 ?? false,
    aiDenoiseBackend: appSettings?.aiDenoiseBackend ?? 'cpu',
    removeHotPixels: appSettings?.removeHotPixels ?? true,
  });
  const [restartRequired, setRestartRequired] = useState(false);
  const [dpr, setDpr] = useState(() => getDevicePixelRatio());
  const [viewingDoc, setViewingDoc] = useState<AgreementDocKind | null>(null);
  const [appVersion, setAppVersion] = useState('');

  useEffect(() => {
    getVersion()
      .then(setAppVersion)
      .catch(() => undefined);
  }, []);

  // AppGallery privacy management service state (OHOS only) — same flow and
  // same failure semantics as the desktop About section (docs 6.20).
  const ohosPrivacy = useSettingsStore((s) => s.ohosPrivacy);
  const [privacyBusy, setPrivacyBusy] = useState(false);
  const [privacyRevokeOpen, setPrivacyRevokeOpen] = useState(false);
  const privacyConsent = ohosConsentOf(ohosPrivacy);
  const privacyLinks = platformPrivacyLinks(ohosPrivacy, i18n.language);
  const privacyHostingMissing = isPrivacyHostingMissing(ohosPrivacy);

  useEffect(() => {
    if (!isOhos || page !== 'about') return;
    fetchOhosPrivacyState()
      .then((state) => useSettingsStore.getState().setOhosPrivacy(state))
      .catch(() => undefined);
  }, [isOhos, page]);

  const handleRequestPrivacyConsent = async () => {
    setPrivacyBusy(true);
    const requested = await requestOhosPrivacyConsent();
    const refreshed = await fetchOhosPrivacyState();
    useSettingsStore.getState().setOhosPrivacy(refreshed.ok ? refreshed : requested);
    setPrivacyBusy(false);
  };

  const handleRevokePrivacyConsent = async () => {
    setPrivacyBusy(true);
    const revoked = await revokeOhosPrivacyConsent();
    if (revoked.ok) {
      await revokeOhosFolderGrants();
    }
    const refreshed = await fetchOhosPrivacyState();
    useSettingsStore.getState().setOhosPrivacy(refreshed.ok ? refreshed : revoked);
    setPrivacyBusy(false);
    setPrivacyRevokeOpen(false);
  };

  const exportWorkerThreadOptions = useMemo<OptionItem<number>[]>(
    () => [
      { value: 0, label: t('settings.processing.advanced.auto') },
      ...[1, 2, 3, 4, 6, 8].map((threads) => ({ value: threads, label: String(threads) })),
    ],
    [t],
  );

  const livePreviewQualityOptions = useMemo<OptionItem<string>[]>(
    () => [
      { value: 'high', label: t('settings.processing.qualities.high') },
      { value: 'performance', label: t('settings.processing.qualities.performance') },
    ],
    [t],
  );

  const filteredBackendOptions = useMemo<OptionItem<string>[]>(() => {
    const rawOptions = [
      { value: 'auto', label: t('settings.processing.backends.auto') },
      { value: 'vulkan', label: t('settings.processing.backends.vulkan') },
      { value: 'dx12', label: t('settings.processing.backends.dx12') },
      { value: 'metal', label: t('settings.processing.backends.metal') },
      { value: 'gl', label: t('settings.processing.backends.gl') },
    ];
    const available =
      osPlatform === 'macos'
        ? ['auto', 'metal']
        : osPlatform === 'windows'
          ? ['auto', 'dx12', 'vulkan', 'gl']
          : ['auto', 'vulkan', 'gl'];
    return rawOptions.filter((opt) => available.includes(opt.value));
  }, [t, osPlatform]);

  const denoiseBackendOptions = useMemo<OptionItem<string>[]>(
    () => [
      { value: 'cpu', label: t('settings.processing.aiDenoiseBackendCpu') },
      { value: 'npu', label: t('settings.processing.aiDenoiseBackendNpu') },
    ],
    [t],
  );

  const rawDecodingOptions = useMemo<OptionItem<string>[]>(
    () => [
      { value: 'auto', label: t('settings.processing.rawDecodingOptions.auto') },
      { value: 'gpu', label: t('settings.processing.rawDecodingOptions.gpu') },
      { value: 'cpu', label: t('settings.processing.rawDecodingOptions.cpu') },
    ],
    [t],
  );

  const linearRawOptions = useMemo<OptionItem<string>[]>(
    () => [
      { value: 'auto', label: t('settings.processing.preprocessing.linearOptions.auto') },
      { value: 'gamma', label: t('settings.processing.preprocessing.linearOptions.gamma') },
      { value: 'skip_calib', label: t('settings.processing.preprocessing.linearOptions.skip_calib') },
      { value: 'gamma_skip_calib', label: t('settings.processing.preprocessing.linearOptions.gamma_skip_calib') },
    ],
    [t],
  );

  const tonemapperOptions = useMemo<OptionItem<string>[]>(
    () => [
      { value: 'agx', label: t('settings.processing.preprocessing.tonemapperOptions.agx') },
      { value: 'basic', label: t('settings.processing.preprocessing.tonemapperOptions.basic') },
    ],
    [t],
  );

  const fontOptions = useMemo<OptionItem<string>[]>(
    () => [
      { value: 'poppins', label: t('settings.general.poppins') },
      { value: 'system', label: t('settings.general.system') },
    ],
    [t],
  );

  const uiScaleOptions = useMemo<OptionItem<number>[]>(() => {
    const presetNames: Record<number, string> = {
      0.8: t('settings.general.uiScaleCompact'),
      1: t('settings.general.uiScaleDefault'),
      1.25: t('settings.general.uiScaleLarge'),
    };
    return UI_SCALE_PRESETS.map((scale) => {
      const percent = `${Math.round(scale * 100)}%`;
      return { value: scale, label: presetNames[scale] ? `${percent} · ${presetNames[scale]}` : percent };
    });
  }, [t]);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const updateDpr = () => setDpr(getDevicePixelRatio());
    const mediaQuery = window.matchMedia(`(resolution: ${window.devicePixelRatio}dppx)`);
    mediaQuery.addEventListener('change', updateDpr);
    window.addEventListener('resize', updateDpr);
    return () => {
      mediaQuery.removeEventListener('change', updateDpr);
      window.removeEventListener('resize', updateDpr);
    };
  }, []);

  const customAiTags = Array.from(new Set<string>(appSettings?.customAiTags || []));
  const taggingShortcuts = Array.from(new Set<string>(appSettings?.taggingShortcuts || []));
  const speedEditAdjustments: string[] = appSettings?.speedEditAdjustments ?? DEFAULT_SPEED_EDIT_ADJUSTMENTS;

  useEffect(() => {
    if (appSettings?.aiConnectorAddress !== aiConnectorAddress) {
      setAiConnectorAddress(appSettings?.aiConnectorAddress || '');
    }
    if (appSettings?.aiProvider !== aiProvider) {
      setAiProvider(appSettings?.aiProvider || 'cpu');
    }
    setProcessingSettings({
      editorPreviewResolution: appSettings?.editorPreviewResolution || 1920,
      smallThumbnailResolution: appSettings?.smallThumbnailResolution || 480,
      mediumThumbnailResolution: appSettings?.mediumThumbnailResolution || 1280,
      rawHighlightCompression: appSettings?.rawHighlightCompression ?? 2.5,
      baselineExposure: appSettings?.baselineExposure ?? DEFAULT_BASELINE_EXPOSURE,
      processingBackend: appSettings?.processingBackend || 'auto',
      linuxGpuOptimization: appSettings?.linuxGpuOptimization ?? false,
      highResZoomMultiplier: appSettings?.highResZoomMultiplier || 1.0,
      useFullDpiRendering: appSettings?.useFullDpiRendering ?? false,
      useWgpuRenderer:
        appSettings?.useWgpuRenderer ?? (osPlatform === 'linux' || osPlatform === 'android' ? false : true),
      thumbnailWorkerThreads: appSettings?.thumbnailWorkerThreads ?? 4,
      imageCacheSize: appSettings?.imageCacheSize ?? 5,
      rawPreprocessingColorNr: appSettings?.rawPreprocessingColorNr ?? 0.5,
      rawPreprocessingSharpening: appSettings?.rawPreprocessingSharpening ?? 0.35,
      applyPreprocessingToNonRaws: appSettings?.applyPreprocessingToNonRaws ?? false,
      useAppleRaw9: appSettings?.useAppleRaw9 ?? false,
      aiDenoiseBackend: appSettings?.aiDenoiseBackend ?? 'cpu',
      removeHotPixels: appSettings?.removeHotPixels ?? true,
    });
    setRestartRequired(false);
  }, [appSettings, osPlatform]);

  useEffect(() => {
    invoke<string[]>('get_lensfun_makers').then(setLensMakers).catch(console.error);
  }, []);

  const handleProcessingSettingChange = async (key: string, value: any) => {
    setProcessingSettings((prev) => ({ ...prev, [key]: value }));

    if (
      key === 'processingBackend' ||
      key === 'linuxGpuOptimization' ||
      key === 'useWgpuRenderer' ||
      key === 'thumbnailWorkerThreads'
    ) {
      setRestartRequired(true);
    } else {
      await onSettingsChange({ ...appSettings, [key]: value });
      if (
        key === 'rawHighlightCompression' ||
        key === 'rawPreprocessingColorNr' ||
        key === 'rawPreprocessingSharpening' ||
        key === 'applyPreprocessingToNonRaws' ||
        key === 'useAppleRaw9' ||
        key === 'removeHotPixels'
      ) {
        await invoke('clear_image_caches');
      }
    }
  };

  const handleSaveAndRelaunch = async () => {
    await onSettingsChange({ ...appSettings, ...processingSettings });
    await relaunch();
  };

  const handleProviderChange = (provider: string) => {
    setAiProvider(provider);
    onSettingsChange({ ...appSettings, aiProvider: provider });
  };

  const handlePreviewModeChange = (mode: 'static' | 'dynamic') => {
    onSettingsChange({ ...appSettings, enableZoomHifi: mode === 'dynamic' });
  };

  const handleTempMakerChange = (maker: string) => {
    setTempLensMaker(maker);
    setTempLensModel('');
    setLensModels([]);
    if (maker) {
      invoke('get_lensfun_lenses_for_maker', { maker })
        .then((l: any) => setLensModels(l))
        .catch(console.error);
    }
  };

  const handleAddLens = () => {
    if (tempLensMaker && tempLensModel) {
      const currentLenses: MyLens[] = appSettings?.myLenses || [];
      if (!currentLenses.some((l) => l.maker === tempLensMaker && l.model === tempLensModel)) {
        const newLenses = [...currentLenses, { maker: tempLensMaker, model: tempLensModel }];
        newLenses.sort((a, b) => {
          const makerComp = a.maker.localeCompare(b.maker);
          if (makerComp !== 0) return makerComp;
          return a.model.localeCompare(b.model);
        });
        onSettingsChange({ ...appSettings, myLenses: newLenses });
        setTempLensMaker('');
        setTempLensModel('');
        setLensModels([]);
      }
    }
  };

  const handleRemoveLens = (index: number) => {
    const currentLenses: MyLens[] = appSettings?.myLenses || [];
    const newLenses = [...currentLenses];
    newLenses.splice(index, 1);
    onSettingsChange({ ...appSettings, myLenses: newLenses });
  };

  const effectiveRootPaths = rootPaths?.length > 0 ? rootPaths : appSettings?.rootFolders || [];

  const shortcutTagVariants: Variants = {
    visible: { opacity: 1, scale: 1, transition: { type: 'spring', stiffness: 500, damping: 30 } },
    exit: { opacity: 0, scale: 0.8, transition: { duration: 0.15 } },
  };

  const handleTestConnection = async () => {
    if (!aiConnectorAddress) return;
    setTestStatus({ testing: true, message: t('settings.processing.ai.connector.testing'), success: null });
    try {
      await invoke(Invokes.TestAIConnectorConnection, { address: aiConnectorAddress });
      setTestStatus({ testing: false, message: t('settings.processing.ai.connector.success'), success: true });
    } catch (err) {
      setTestStatus({ testing: false, message: t('settings.processing.ai.connector.failed'), success: false });
      console.error('AI Connector connection test failed:', err);
    } finally {
      setTimeout(() => setTestStatus({ testing: false, message: '', success: null }), EXECUTE_TIMEOUT);
    }
  };

  const closeConfirmModal = () => setConfirmModalState((prev) => ({ ...prev, isOpen: false }));

  const handleAddShortcut = () => {
    const parsedTags = newShortcut
      .split(',')
      .map((s) => s.trim().toLowerCase())
      .filter((s) => s.length > 0);
    if (parsedTags.length > 0) {
      const uniqueShortcuts = Array.from(new Set([...taggingShortcuts, ...parsedTags])).sort();
      onSettingsChange({ ...appSettings, taggingShortcuts: uniqueShortcuts });
    }
    setNewShortcut('');
  };

  const handleRemoveShortcut = (shortcutToRemove: string) => {
    onSettingsChange({ ...appSettings, taggingShortcuts: taggingShortcuts.filter((s) => s !== shortcutToRemove) });
  };

  const handleAddAiTag = () => {
    const parsedTags = newAiTag
      .split(',')
      .map((s) => s.trim().toLowerCase())
      .filter((s) => s.length > 0);
    if (parsedTags.length > 0) {
      const uniqueTags = Array.from(new Set([...customAiTags, ...parsedTags])).sort();
      onSettingsChange({ ...appSettings, customAiTags: uniqueTags });
    }
    setNewAiTag('');
  };

  const handleRemoveAiTag = (tagToRemove: string) => {
    onSettingsChange({ ...appSettings, customAiTags: customAiTags.filter((tag) => tag !== tagToRemove) });
  };

  const handleKeybindSave = (action: string, combo: string[]) => {
    onSettingsChange({ ...appSettings, keybinds: { ...(appSettings?.keybinds || {}), [action]: combo } });
  };

  const conflictingKeys = useMemo(() => {
    const map = new Map<string, Set<string>>();
    const userKb = appSettings?.keybinds || {};
    for (const def of KEYBIND_DEFINITIONS) {
      const userCombo = userKb[def.action];
      const effective = userCombo?.length
        ? userCombo
        : userCombo === undefined
          ? getDefaultCombo(def, osPlatform)
          : null;
      if (!effective) continue;
      const key = effective.join('+');
      if (!map.has(key)) map.set(key, new Set());
      map.get(key)!.add(def.action);
    }
    const keys = new Set<string>();
    for (const [, actions] of map) {
      if (actions.size > 1) actions.forEach((k) => keys.add(k));
    }
    return keys;
  }, [appSettings?.keybinds, osPlatform]);

  const aiProviderOptions = useMemo<Array<SegmentedOption<string>>>(
    () => [
      { id: 'cpu', label: t('settings.processing.ai.providers.cpu'), icon: Cpu },
      // OHOS: no self-hosted AI connector — generative replace is desktop-only
      // (docs/porting/HARMONYOS_PORTING.md §6.32).
      ...(!isOhos
        ? [{ id: 'ai-connector', label: t('settings.processing.ai.providers.aiConnector'), icon: Server }]
        : []),
      { id: 'ai-free', label: t('settings.processing.ai.providers.aiFree'), icon: Unplug },
    ],
    [t, isOhos],
  );

  const goRoot = useCallback(() => setPage('root'), []);

  // Back gesture / Esc pops the sub-page stack before leaving the tab. The
  // OHOS back chain (useAndroidBackHandler) dispatches a synthetic Escape on
  // `window` as its last step — this listener sits exactly there. Deliberately
  // NOT a UI-store token: phone state tokens are gate-restricted to the four
  // published ones, so the stack stays local to phone space.
  useEffect(() => {
    if (page === 'root') return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      // A keybind row recording consumes Escape itself (capture phase,
      // stopPropagation); this guard covers any recorder that forgets to.
      if (recordingAction) return;
      event.stopPropagation();
      goRoot();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [page, goRoot, recordingAction]);

  // Welcome-splash host: there the root page is an overlay over the splash, so
  // the back gesture (synthetic Escape from the OHOS back chain) must dismiss
  // it via onBack. Inside the tab shell onBack is undefined and the pill nav
  // owns navigation.
  useEffect(() => {
    if (!onBack || page !== 'root') return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      event.stopPropagation();
      onBack();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [onBack, page]);

  /* -------------------------------------------------------------------------
   * Sub-page chrome
   * ----------------------------------------------------------------------- */

  const subPage = (title: string, content: React.ReactNode) => (
    <div className="flex-1 min-h-0 flex flex-col">
      <div className="shrink-0 flex items-center gap-2 px-2 pt-2 pb-2 bg-bg-secondary/95 backdrop-blur-sm">
        <button
          aria-label={t('settings.tooltips.goHome')}
          className="h-11 w-11 shrink-0 rounded-full bg-surface flex items-center justify-center text-text-primary active:bg-card-active transition-colors select-none"
          onClick={goRoot}
        >
          <ArrowLeft size={20} />
        </button>
        <h1 className="flex-1 min-w-0 truncate text-xl font-bold text-text-primary">{title}</h1>
      </div>
      <div key={title} className="flex-1 min-h-0 overflow-y-auto custom-scrollbar">
        <div className="flex flex-col gap-3 p-3 pt-1 pb-24">{content}</div>
      </div>
    </div>
  );

  /* -------------------------------------------------------------------------
   * Root page
   * ----------------------------------------------------------------------- */

  const themeLabel = useMemo(() => {
    const id = appSettings?.theme || DEFAULT_THEME_ID;
    if (id === Theme.System) return t('settings.themes.system');
    const theme = THEMES.find((item: ThemeProps) => item.id === id);
    return theme ? t(theme.name as ParseKeys) : id;
  }, [appSettings?.theme, t]);

  const languageLabel = useMemo(() => {
    const names: Record<string, string> = {
      en: 'English',
      ca: 'Català',
      de: 'Deutsch',
      es: 'Español',
      fr: 'Français',
      it: 'Italiano',
      nl: 'Nederlands',
      pl: 'Polski',
      pt: 'Português',
      sv: 'Svenska',
      ru: 'Русский',
      uk: 'Українська',
      ja: '日本語',
      ko: '한국어',
      cs: 'Čeština',
      lt: 'Lietuvių',
      'zh-CN': '简体中文',
      'zh-TW': '繁體中文',
    };
    return names[appSettings?.language || 'en'] ?? appSettings?.language;
  }, [appSettings?.language]);

  const languageOptions = useMemo<OptionItem<string>[]>(
    () =>
      [
        ['en', 'English'],
        ['ca', 'Català'],
        ['de', 'Deutsch'],
        ['es', 'Español'],
        ['fr', 'Français'],
        ['it', 'Italiano'],
        ['nl', 'Nederlands'],
        ['pl', 'Polski'],
        ['pt', 'Português'],
        ['sv', 'Svenska'],
        ['ru', 'Русский'],
        ['uk', 'Українська'],
        ['ja', '日本語'],
        ['ko', '한국어'],
        ['cs', 'Čeština'],
        ['lt', 'Lietuvių'],
        ['zh-CN', '简体中文'],
        ['zh-TW', '繁體中文'],
      ].map(([value, label]) => ({ value, label })),
    [],
  );

  const rootPage = () => (
    <div className="flex-1 min-h-0 flex flex-col">
      <div className="shrink-0 flex items-center gap-2 px-2 pt-3 pb-1">
        {onBack && (
          <button
            aria-label={t('settings.tooltips.goHome')}
            className="h-11 w-11 shrink-0 rounded-full bg-surface flex items-center justify-center text-text-primary active:bg-card-active transition-colors select-none"
            onClick={onBack}
          >
            <ArrowLeft size={20} />
          </button>
        )}
        <h1 className="flex-1 min-w-0 truncate text-2xl font-bold text-text-primary">{t('settings.title')}</h1>
      </div>
      <div className="flex-1 min-h-0 overflow-y-auto custom-scrollbar">
        <div className="flex flex-col gap-4 p-3 pb-24">
          {/* App identity card */}
          <div className="rounded-2xl bg-surface px-4 py-4 flex items-center gap-3">
            <span className="flex h-14 w-14 shrink-0 items-center justify-center rounded-full bg-accent text-button-text">
              <Camera size={26} />
            </span>
            <span className="min-w-0">
              <span className="block text-lg font-bold text-text-primary leading-tight">LightRaw</span>
              {appVersion && (
                <span className="block text-text-secondary text-sm mt-0.5">
                  {t('library.splash.version', { version: appVersion })}
                </span>
              )}
            </span>
          </div>

          <div className="flex flex-col gap-1.5">
            <SectionLabel>{t('settings.categories.general')}</SectionLabel>
            <RowCard>
              <NavRow
                icon={Palette}
                label={t('settings.general.title')}
                value={`${themeLabel} · ${languageLabel}`}
                onClick={() => setPage('general')}
              />
              <NavRow
                icon={Sparkles}
                label={t('settings.processing.ai.title')}
                value={t(
                  (appSettings?.aiProvider === 'ai-free'
                    ? 'settings.processing.ai.providers.aiFree'
                    : appSettings?.aiProvider === 'ai-connector'
                      ? 'settings.processing.ai.providers.aiConnector'
                      : 'settings.processing.ai.providers.cpu') as ParseKeys,
                )}
                onClick={() => setPage('ai')}
              />
              <NavRow
                icon={SlidersHorizontal}
                label={t('settings.processing.defaultAdjustments.title')}
                onClick={() => setPage('defaults')}
              />
              <NavRow icon={Camera} label={t('settings.lenses.title')} onClick={() => setPage('lenses')} />
              <NavRow icon={Cloud} label={t('immich.settings.title')} onClick={() => setPage('immich')} />
              <NavRow icon={Tags} label={t('settings.tagging.title')} onClick={() => setPage('tagging')} />
            </RowCard>
          </div>

          <div className="flex flex-col gap-1.5">
            <SectionLabel>{t('settings.categories.processing')}</SectionLabel>
            <RowCard>
              <NavRow icon={Cpu} label={t('settings.processing.title')} onClick={() => setPage('engine')} />
              <NavRow
                icon={Monitor}
                label={t('settings.processing.display.title')}
                onClick={() => setPage('display')}
              />
              <NavRow
                icon={Wand2}
                label={t('settings.processing.preprocessing.title')}
                onClick={() => setPage('preprocess')}
              />
              <NavRow icon={SettingsIcon} label={t('settings.aiModels.title')} onClick={() => setPage('models')} />
              <NavRow
                icon={ExternalLinkIcon}
                label={t('settings.processing.editIn.title')}
                onClick={() => setPage('editin')}
              />
              <NavRow icon={Database} label={t('settings.data.title')} onClick={() => setPage('data')} />
            </RowCard>
          </div>

          <div className="flex flex-col gap-1.5">
            <SectionLabel>{t('settings.categories.shortcuts')}</SectionLabel>
            <RowCard>
              <NavRow
                icon={MousePointerClick}
                label={t('settings.categories.shortcuts')}
                onClick={() => setPage('controls')}
              />
            </RowCard>
          </div>

          <div className="flex flex-col gap-1.5">
            <SectionLabel>{t('settings.categories.about')}</SectionLabel>
            <RowCard>
              <NavRow icon={Info} label={t('settings.categories.about')} onClick={() => setPage('about')} />
              <NavRow icon={HeartHandshake} label={t('settings.thanks.title')} onClick={() => setPage('thanks')} />
            </RowCard>
          </div>
        </div>
      </div>
    </div>
  );

  /* -------------------------------------------------------------------------
   * Sub-pages
   * ----------------------------------------------------------------------- */

  const generalPage = () =>
    subPage(
      t('settings.general.title'),
      <>
        <RowCard>
          <BlockRow label={t('settings.general.theme')} description={t('settings.general.themeDesc')}>
            <Dropdown
              onChange={(value: any) => onSettingsChange({ ...appSettings, theme: value })}
              options={[
                { value: Theme.System, label: t('settings.themes.system') },
                ...THEMES.map((theme: ThemeProps) => ({ value: theme.id, label: t(theme.name as ParseKeys) })),
              ]}
              value={appSettings?.theme || DEFAULT_THEME_ID}
              triggerClassName="bg-bg-primary"
            />
          </BlockRow>
          <BlockRow label={t('settings.language')} description={t('settings.languageDesc')}>
            <Dropdown
              onChange={(value: any) => onSettingsChange({ ...appSettings, language: value })}
              options={languageOptions}
              value={appSettings?.language || 'en'}
              triggerClassName="bg-bg-primary"
            />
          </BlockRow>
          <BlockRow label={t('settings.general.font')} description={t('settings.general.fontDesc')}>
            <Dropdown
              onChange={(value: any) => onSettingsChange({ ...appSettings, fontFamily: value })}
              options={fontOptions}
              value={appSettings?.fontFamily || 'poppins'}
              triggerClassName="bg-bg-primary"
            />
          </BlockRow>
          <BlockRow label={t('settings.general.uiScale')} description={t('settings.general.uiScaleDesc')}>
            <Dropdown
              onChange={(value: number) => {
                onSettingsChange({ ...appSettings, uiScale: value });
                applyUiScale(value);
              }}
              options={uiScaleOptions}
              value={clampUiScale(appSettings?.uiScale)}
              triggerClassName="bg-bg-primary"
            />
          </BlockRow>
        </RowCard>

        <RowCard>
          <ToggleRow
            checked={appSettings?.enableXmpSync ?? true}
            description={t('settings.general.xmpSyncDesc')}
            id="phone-enable-xmp-sync-toggle"
            label={t('settings.general.xmpSync')}
            onChange={(checked) => {
              const newSettings = { ...appSettings, enableXmpSync: checked };
              if (!checked) newSettings.createXmpIfMissing = false;
              onSettingsChange(newSettings);
            }}
          />
          {(appSettings?.enableXmpSync ?? true) && (
            <ToggleRow
              checked={appSettings?.createXmpIfMissing ?? false}
              description={t('settings.general.createXmpDesc')}
              id="phone-create-xmp-missing-toggle"
              label={t('settings.general.createXmp')}
              onChange={(checked) => onSettingsChange({ ...appSettings, createXmpIfMissing: checked })}
            />
          )}
          <ToggleRow
            checked={appSettings?.enableFolderImageCounts ?? false}
            description={t('settings.general.folderImageCountsDesc')}
            id="phone-folder-image-counts-toggle"
            label={t('settings.general.folderImageCounts')}
            onChange={(checked) => onSettingsChange({ ...appSettings, enableFolderImageCounts: checked })}
          />
          <ToggleRow
            checked={appSettings?.editorNeutralGreyBg ?? false}
            description={t('settings.general.neutralGreyCanvasDesc')}
            id="phone-neutral-grey-bg-toggle"
            label={t('settings.general.neutralGreyCanvas')}
            onChange={(checked) => onSettingsChange({ ...appSettings, editorNeutralGreyBg: checked })}
          />
          <ToggleRow
            checked={appSettings?.displayEditIcon ?? true}
            description={t('settings.general.displayEditIconDesc')}
            id="phone-display-edit-icon-toggle"
            label={t('settings.general.displayEditIcon')}
            onChange={(checked) => onSettingsChange({ ...appSettings, displayEditIcon: checked })}
          />
          <ToggleRow
            checked={appSettings?.enableFocusMode ?? false}
            description={t('settings.general.focusModeDesc')}
            id="phone-focus-mode-toggle"
            label={t('settings.general.focusMode')}
            onChange={(checked) => onSettingsChange({ ...appSettings, enableFocusMode: checked })}
          />
          <ToggleRow
            checked={appSettings?.enableToolFocusMode ?? false}
            description={t('settings.general.toolFocusModeDesc')}
            id="phone-tool-focus-mode-toggle"
            label={t('settings.general.toolFocusMode')}
            onChange={(checked) => onSettingsChange({ ...appSettings, enableToolFocusMode: checked })}
          />
          <ToggleRow
            checked={appSettings?.hideCollapsedPanels ?? false}
            description={t('settings.general.hideCollapsedPanelsDesc')}
            id="phone-hide-collapsed-panels-toggle"
            label={t('settings.general.hideCollapsedPanels')}
            onChange={(checked) => onSettingsChange({ ...appSettings, hideCollapsedPanels: checked })}
          />
          {/* Desktop Linux only: OHOS reports osPlatform 'linux' too, and its
            window is always system-managed — never show the titlebar toggle
            on the phone (AGENTS cfg vocabulary, frontend equivalent). */}
          {osPlatform === 'linux' && !isOhos && (
            <ToggleRow
              checked={appSettings?.decorations ?? true}
              description={t('settings.general.nativeTitlebarDesc')}
              id="phone-native-titlebar-toggle"
              label={t('settings.general.nativeTitlebar')}
              onChange={(checked) => onSettingsChange({ ...appSettings, decorations: checked })}
            />
          )}
        </RowCard>
      </>,
    );

  const aiPage = () =>
    subPage(
      t('settings.processing.ai.title'),
      <>
        <RowCard>
          <div className="px-4 py-3.5">
            <Text variant={TextVariants.small}>{t('settings.processing.ai.description')}</Text>
            <div className="mt-3">
              <Segmented
                layoutId="phone-ai-provider-switch-bubble"
                onChange={handleProviderChange}
                options={aiProviderOptions}
                value={aiProvider}
              />
            </div>
          </div>
        </RowCard>

        <AnimatePresence mode="wait">
          {aiProvider === 'cpu' && (
            <motion.div
              key="phone-ai-cpu"
              initial={{ opacity: 0, x: 10 }}
              animate={{ opacity: 1, x: 0 }}
              exit={{ opacity: 0, x: -10 }}
              transition={{ duration: 0.2 }}
            >
              <RowCard>
                <div className="px-4 py-3.5">
                  <Text variant={TextVariants.heading}>{t('settings.processing.ai.cpu.title')}</Text>
                  <Text variant={TextVariants.small} className="mt-1 block">
                    {t('settings.processing.ai.cpu.description')}
                  </Text>
                  <Text as="ul" variant={TextVariants.small} className="mt-3 space-y-1 list-disc list-inside">
                    <li>{t('settings.processing.ai.cpu.feature1')}</li>
                    <li>{t('settings.processing.ai.cpu.feature2')}</li>
                    <li>{t('settings.processing.ai.cpu.feature3')}</li>
                  </Text>
                </div>
                {(osPlatform === 'windows' || osPlatform === 'macos') && (
                  <ToggleRow
                    checked={appSettings?.aiGpuAcceleration ?? true}
                    description={t('settings.processing.ai.cpu.gpuAccelerationDesc')}
                    id="phone-ai-gpu-acceleration-toggle"
                    label={t('settings.processing.ai.cpu.gpuAcceleration')}
                    onChange={(checked) => onSettingsChange({ ...appSettings, aiGpuAcceleration: checked })}
                  />
                )}
              </RowCard>
            </motion.div>
          )}

          {aiProvider === 'ai-free' && (
            <motion.div
              key="phone-ai-free"
              initial={{ opacity: 0, x: 10 }}
              animate={{ opacity: 1, x: 0 }}
              exit={{ opacity: 0, x: -10 }}
              transition={{ duration: 0.2 }}
            >
              <RowCard>
                <div className="px-4 py-3.5">
                  <Text variant={TextVariants.heading}>{t('settings.processing.ai.aiFree.title')}</Text>
                  <Text variant={TextVariants.small} className="mt-1 block">
                    {t('settings.processing.ai.aiFree.description')}
                  </Text>
                  <Text as="ul" variant={TextVariants.small} className="mt-3 space-y-1 list-disc list-inside">
                    <li>{t('settings.processing.ai.aiFree.feature1')}</li>
                    <li>{t('settings.processing.ai.aiFree.feature2')}</li>
                    <li>{t('settings.processing.ai.aiFree.feature3')}</li>
                  </Text>
                </div>
              </RowCard>
            </motion.div>
          )}

          {aiProvider === 'ai-connector' && (
            <motion.div
              key="phone-ai-connector"
              initial={{ opacity: 0, x: 10 }}
              animate={{ opacity: 1, x: 0 }}
              exit={{ opacity: 0, x: -10 }}
              transition={{ duration: 0.2 }}
            >
              <RowCard>
                <div className="px-4 py-3.5">
                  <Text variant={TextVariants.heading}>{t('settings.processing.ai.connector.title')}</Text>
                  <Text variant={TextVariants.small} className="mt-1 block">
                    {t('settings.processing.ai.connector.description')}
                  </Text>
                  <Text as="ul" variant={TextVariants.small} className="mt-3 space-y-1 list-disc list-inside">
                    <li>{t('settings.processing.ai.connector.feature1')}</li>
                    <li>{t('settings.processing.ai.connector.feature2')}</li>
                    <li>{t('settings.processing.ai.connector.feature3')}</li>
                  </Text>
                </div>
                <BlockRow
                  label={t('settings.processing.ai.connector.address')}
                  description={t('settings.processing.ai.connector.addressDesc')}
                >
                  <div className="flex items-center gap-2">
                    <Input
                      className="grow"
                      id="phone-ai-connector-address"
                      onBlur={() => onSettingsChange({ ...appSettings, aiConnectorAddress: aiConnectorAddress })}
                      onChange={(e: any) => setAiConnectorAddress(e.target.value)}
                      onKeyDown={(e: any) => e.stopPropagation()}
                      placeholder="127.0.0.1:8188"
                      type="text"
                      value={aiConnectorAddress}
                      bgClassName="bg-bg-primary"
                    />
                    <Button
                      className="w-28 shrink-0"
                      disabled={testStatus.testing || !aiConnectorAddress}
                      onClick={handleTestConnection}
                    >
                      {testStatus.testing
                        ? t('settings.processing.ai.connector.testing')
                        : t('settings.processing.ai.connector.test')}
                    </Button>
                  </div>
                  {testStatus.message && (
                    <Text
                      color={testStatus.success ? TextColors.success : TextColors.error}
                      className="mt-2 flex items-center gap-2"
                    >
                      {testStatus.success === true && <Wifi size={16} />}
                      {testStatus.success === false && <WifiOff size={16} />}
                      {testStatus.message}
                    </Text>
                  )}
                </BlockRow>
              </RowCard>
            </motion.div>
          )}
        </AnimatePresence>

        <RowCard>
          <NavRow icon={SettingsIcon} label={t('settings.aiModels.title')} onClick={() => setPage('models')} />
        </RowCard>
      </>,
    );

  const defaultsPage = () =>
    subPage(
      t('settings.processing.defaultAdjustments.title'),
      <div className="rounded-2xl bg-surface p-4">
        <DefaultAdjustmentsSettings appSettings={appSettings} onSettingsChange={onSettingsChange} />
      </div>,
    );

  const lensesPage = () =>
    subPage(
      t('settings.lenses.title'),
      <>
        <Text variant={TextVariants.small} className="px-1">
          {t('settings.lenses.description')}
        </Text>
        <RowCard>
          <div className="px-4 py-3.5 space-y-3">
            <Text variant={TextVariants.heading}>{t('settings.lenses.addNew')}</Text>
            <Dropdown
              options={lensMakers.map((m) => ({ label: m, value: m }))}
              value={tempLensMaker}
              onChange={handleTempMakerChange}
              placeholder={t('settings.lenses.manufacturerPlaceholder')}
              triggerClassName="bg-bg-primary"
            />
            <Dropdown
              options={lensModels.map((m) => ({ label: m, value: m }))}
              value={tempLensModel}
              onChange={setTempLensModel}
              placeholder={t('settings.lenses.modelPlaceholder')}
              disabled={!tempLensMaker}
              triggerClassName="bg-bg-primary"
            />
            <button
              className="w-full h-11 rounded-full bg-accent text-button-text font-medium active:opacity-80 transition-opacity disabled:opacity-50 flex items-center justify-center gap-1"
              disabled={!tempLensMaker || !tempLensModel}
              onClick={handleAddLens}
            >
              <Plus size={16} />
              {t('settings.lenses.addButton')}
            </button>
          </div>
        </RowCard>

        <div className="flex flex-col gap-1.5">
          <SectionLabel>{t('settings.lenses.saved')}</SectionLabel>
          {(!appSettings?.myLenses || appSettings.myLenses.length === 0) && (
            <Text variant={TextVariants.small} className="italic px-1">
              {t('settings.lenses.noLenses')}
            </Text>
          )}
          {(appSettings?.myLenses || []).length > 0 && (
            <RowCard>
              {(appSettings?.myLenses || []).map((lens: MyLens, index: number) => (
                <div
                  key={`${lens.maker}-${lens.model}-${index}`}
                  className="flex min-h-14 items-center gap-3 px-4 py-2"
                >
                  <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-accent/15 text-accent">
                    <Bookmark size={16} />
                  </span>
                  <span className="flex-1 min-w-0">
                    <span className="block truncate text-text-primary font-medium">{lens.model}</span>
                    <span className="block truncate text-text-secondary text-xs">{lens.maker}</span>
                  </span>
                  <button
                    aria-label={t('settings.lenses.removeTooltip')}
                    className="h-11 w-11 shrink-0 flex items-center justify-center rounded-full text-text-secondary active:text-red-400 active:bg-card-active transition-colors"
                    onClick={() => handleRemoveLens(index)}
                  >
                    <Trash2 size={18} />
                  </button>
                </div>
              ))}
            </RowCard>
          )}
        </div>
      </>,
    );

  // ImmichSettings renders its own desktop card (p-6 bg-surface rounded-xl) —
  // inside the phone page background that reads as a card already.
  const immichPage = () => subPage(t('immich.settings.title'), <ImmichSettings />);

  const taggingPage = () =>
    subPage(
      t('settings.tagging.title'),
      <>
        <RowCard>
          <ToggleRow
            checked={appSettings?.enableAiTagging ?? false}
            description={t('settings.tagging.aiTaggingDesc')}
            id="phone-ai-tagging-toggle"
            label={t('settings.tagging.aiTagging')}
            onChange={(checked) => onSettingsChange({ ...appSettings, enableAiTagging: checked })}
          />
          {(appSettings?.enableAiTagging ?? false) && (
            <>
              <BlockRow label={t('settings.tagging.maxAiTags')} description={t('settings.tagging.maxAiTagsDesc')}>
                <Slider
                  label={t('settings.tagging.amount')}
                  min={1}
                  max={20}
                  step={1}
                  value={appSettings?.aiTagCount ?? 10}
                  defaultValue={10}
                  onChange={(e: any) => onSettingsChange({ ...appSettings, aiTagCount: parseInt(e.target.value) })}
                />
              </BlockRow>
              <BlockRow label={t('settings.tagging.customList')} description={t('settings.tagging.customListDesc')}>
                <div className="flex flex-wrap gap-2 p-2 bg-bg-primary rounded-md min-h-10 border border-border-color mb-2 items-center">
                  <AnimatePresence>
                    {customAiTags.length > 0 ? (
                      customAiTags.map((tag: string) => (
                        <motion.div
                          key={tag}
                          layout
                          variants={shortcutTagVariants}
                          initial={false}
                          animate="visible"
                          exit="exit"
                          onClick={() => handleRemoveAiTag(tag)}
                          className="flex items-center gap-1 bg-surface px-2 py-1.5 rounded-full active:bg-card-active cursor-pointer"
                        >
                          <Text variant={TextVariants.label} color={TextColors.primary}>
                            {tag}
                          </Text>
                          <X size={14} />
                        </motion.div>
                      ))
                    ) : (
                      <Text variant={TextVariants.small} className="px-1 italic select-none">
                        {t('settings.tagging.noCustomTags')}
                      </Text>
                    )}
                  </AnimatePresence>
                </div>
                <div className="flex items-center gap-2">
                  <div className="relative flex-1">
                    <Input
                      type="text"
                      value={newAiTag}
                      onChange={(e: any) => setNewAiTag(e.target.value)}
                      onKeyDown={(e: any) => {
                        e.stopPropagation();
                        if (e.key === 'Enter') {
                          e.preventDefault();
                          handleAddAiTag();
                        }
                      }}
                      placeholder={t('settings.tagging.addCustomPlaceholder')}
                      className="pr-10"
                      bgClassName="bg-bg-primary"
                    />
                    <button
                      aria-label={t('settings.tagging.addCustomTooltip')}
                      className="absolute right-1 top-1/2 -translate-y-1/2 p-2 rounded-full text-text-secondary active:text-text-primary active:bg-surface"
                      onClick={handleAddAiTag}
                    >
                      <Plus size={18} />
                    </button>
                  </div>
                  <button
                    aria-label={t('settings.tagging.clearCustomTooltip')}
                    className="p-3 text-text-secondary active:text-red-400 rounded-full transition-colors disabled:opacity-50"
                    disabled={customAiTags.length === 0}
                    onClick={() => onSettingsChange({ ...appSettings, customAiTags: [] })}
                  >
                    <Trash2 size={18} />
                  </button>
                </div>
              </BlockRow>
            </>
          )}
        </RowCard>

        <RowCard>
          <BlockRow label={t('settings.tagging.shortcuts')} description={t('settings.tagging.shortcutsDesc')}>
            <div className="flex flex-wrap gap-2 p-2 bg-bg-primary rounded-md min-h-10 border border-border-color mb-2 items-center">
              <AnimatePresence>
                {taggingShortcuts.length > 0 ? (
                  taggingShortcuts.map((shortcut: string) => (
                    <motion.div
                      key={shortcut}
                      layout
                      variants={shortcutTagVariants}
                      initial={false}
                      animate="visible"
                      exit="exit"
                      onClick={() => handleRemoveShortcut(shortcut)}
                      className="flex items-center gap-1 bg-surface px-2 py-1.5 rounded-full active:bg-card-active cursor-pointer"
                    >
                      <Text variant={TextVariants.label} color={TextColors.primary}>
                        {shortcut}
                      </Text>
                      <X size={14} />
                    </motion.div>
                  ))
                ) : (
                  <Text variant={TextVariants.small} className="px-1 italic select-none">
                    {t('settings.tagging.noShortcuts')}
                  </Text>
                )}
              </AnimatePresence>
            </div>
            <div className="flex items-center gap-2">
              <div className="relative flex-1">
                <Input
                  type="text"
                  value={newShortcut}
                  onChange={(e: any) => setNewShortcut(e.target.value)}
                  onKeyDown={(e: any) => {
                    e.stopPropagation();
                    if (e.key === 'Enter') {
                      e.preventDefault();
                      handleAddShortcut();
                    }
                  }}
                  placeholder={t('settings.tagging.addShortcutsPlaceholder')}
                  className="pr-10"
                  bgClassName="bg-bg-primary"
                />
                <button
                  aria-label={t('settings.tagging.addShortcutTooltip')}
                  className="absolute right-1 top-1/2 -translate-y-1/2 p-2 rounded-full text-text-secondary active:text-text-primary active:bg-surface"
                  onClick={handleAddShortcut}
                >
                  <Plus size={18} />
                </button>
              </div>
              <button
                aria-label={t('settings.tagging.clearShortcutsTooltip')}
                className="p-3 text-text-secondary active:text-red-400 rounded-full transition-colors disabled:opacity-50"
                disabled={taggingShortcuts.length === 0}
                onClick={() => onSettingsChange({ ...appSettings, taggingShortcuts: [] })}
              >
                <Trash2 size={18} />
              </button>
            </div>
          </BlockRow>
        </RowCard>
      </>,
    );

  const enginePage = () =>
    subPage(
      t('settings.processing.title'),
      <>
        <RowCard>
          <BlockRow label={t('settings.processing.previewStrategy')}>
            <Segmented
              layoutId="phone-preview-mode-switch-bubble"
              onChange={handlePreviewModeChange}
              options={[
                { id: 'static', label: t('settings.processing.modes.static'), icon: ImageIcon },
                { id: 'dynamic', label: t('settings.processing.modes.dynamic'), icon: Scaling },
              ]}
              value={appSettings?.enableZoomHifi ? 'dynamic' : 'static'}
            />
            {/* The mode description lives INSIDE this row: as a separate RowCard
              child it would pick up the card's sibling divider and read as an
              unrelated section. */}
            <Text variant={TextVariants.small} className="mt-3 block">
              {(appSettings?.enableZoomHifi ?? true)
                ? t('settings.processing.dynamicDesc')
                : t('settings.processing.staticDesc')}
            </Text>
          </BlockRow>
          {!(appSettings?.enableZoomHifi ?? true) ? (
            <BlockRow label={t('settings.processing.previewRes')} description={t('settings.processing.previewResDesc')}>
              <Dropdown
                onChange={(value: any) => handleProcessingSettingChange('editorPreviewResolution', value)}
                options={resolutions}
                value={processingSettings.editorPreviewResolution}
                triggerClassName="bg-bg-primary"
              />
            </BlockRow>
          ) : (
            <>
              <BlockRow
                label={t('settings.processing.renderScale')}
                description={t('settings.processing.renderScaleDesc')}
              >
                <Dropdown
                  onChange={(value: any) => handleProcessingSettingChange('highResZoomMultiplier', value)}
                  options={zoomMultiplierOptions}
                  value={processingSettings.highResZoomMultiplier}
                  triggerClassName="bg-bg-primary"
                />
              </BlockRow>
              <ToggleRow
                checked={processingSettings.useFullDpiRendering}
                description={
                  dpr > 1
                    ? t('settings.processing.highDpiDesc', { dpr: dpr.toFixed(1) })
                    : t('settings.processing.highDpiDescStandard')
                }
                disabled={dpr <= 1}
                id="phone-full-dpi-rendering-toggle"
                label={t('settings.processing.highDpi')}
                onChange={(checked) => handleProcessingSettingChange('useFullDpiRendering', checked)}
              />
            </>
          )}
          <ToggleRow
            checked={appSettings?.enableLivePreviews ?? true}
            description={t('settings.processing.livePreviewsDesc')}
            id="phone-live-previews-toggle"
            label={t('settings.processing.livePreviews')}
            onChange={(checked) => {
              onSettingsChange({ ...appSettings, enableLivePreviews: checked });
            }}
          />
          {(appSettings?.enableLivePreviews ?? true) && (
            <BlockRow
              label={t('settings.processing.livePreviewQuality')}
              description={t('settings.processing.livePreviewQualityDesc')}
            >
              <Dropdown
                onChange={(value: any) => onSettingsChange({ ...appSettings, livePreviewQuality: value })}
                options={livePreviewQualityOptions}
                value={appSettings?.livePreviewQuality === 'performance' ? 'performance' : 'high'}
                triggerClassName="bg-bg-primary"
              />
            </BlockRow>
          )}
        </RowCard>

        <RowCard>
          <BlockRow
            label={t('settings.processing.smallThumbnailRes')}
            description={t('settings.processing.smallThumbnailResDesc')}
          >
            <Dropdown
              onChange={(value: any) => handleProcessingSettingChange('smallThumbnailResolution', value)}
              options={smallThumbnailResolutions}
              value={processingSettings.smallThumbnailResolution}
              triggerClassName="bg-bg-primary"
            />
          </BlockRow>
          <BlockRow
            label={t('settings.processing.mediumThumbnailRes')}
            description={t('settings.processing.mediumThumbnailResDesc')}
          >
            <Dropdown
              onChange={(value: any) => handleProcessingSettingChange('mediumThumbnailResolution', value)}
              value={processingSettings.mediumThumbnailResolution}
              options={mediumThumbnailResolutions}
              triggerClassName="bg-bg-primary"
            />
          </BlockRow>
          <ToggleRow
            checked={appSettings?.alwaysDecodeRawThumbnails ?? false}
            description={t('settings.processing.alwaysDecodeRawDesc')}
            id="phone-always-decode-raw-thumbnails-toggle"
            label={t('settings.processing.alwaysDecodeRaw')}
            onChange={(checked) => onSettingsChange({ ...appSettings, alwaysDecodeRawThumbnails: checked })}
          />
        </RowCard>

        <RowCard>
          <ToggleRow
            checked={processingSettings.useWgpuRenderer}
            description={
              osPlatform === 'android'
                ? t('settings.processing.wgpuDescAndroid')
                : osPlatform === 'linux'
                  ? isWgpuSupported
                    ? t('settings.processing.wgpuDescLinuxExperimental')
                    : t('settings.processing.wgpuDescLinuxX11')
                  : t('settings.processing.wgpuDescRecommended')
            }
            disabled={osPlatform === 'android' || !isWgpuSupported}
            id="phone-wgpu-renderer-toggle"
            label={t('settings.processing.wgpu')}
            onChange={(checked) => handleProcessingSettingChange('useWgpuRenderer', checked)}
          />
          {/* OpenHarmony renders through Vulkan only — no backend choice there. */}
          {!isOhos && (
            <BlockRow
              label={t('settings.processing.backend')}
              description={t('settings.processing.backendDesc')}
              status={
                backendFallback
                  ? backendFallback.retryPending
                    ? t('settings.processing.backendFallbackRetryPending', {
                        failed: backendName(backendFallback.failed),
                      })
                    : t('settings.processing.backendFallback', {
                        failed: backendName(backendFallback.failed),
                        using: backendName(backendFallback.using),
                      })
                  : null
              }
              statusAction={
                backendFallback && !backendFallback.retryPending
                  ? {
                      label: t('settings.processing.backendFallbackRetry', {
                        failed: backendName(backendFallback.failed),
                      }),
                      onClick: () => resetGpuFallback('backend'),
                    }
                  : null
              }
            >
              <Dropdown
                onChange={(value: any) => handleProcessingSettingChange('processingBackend', value)}
                options={filteredBackendOptions}
                value={
                  filteredBackendOptions.some((option) => option.value === processingSettings.processingBackend)
                    ? processingSettings.processingBackend
                    : 'auto'
                }
                triggerClassName="bg-bg-primary"
              />
            </BlockRow>
          )}
          {isOhos && (
            <BlockRow
              label={t('settings.processing.aiDenoiseBackend')}
              description={t('settings.processing.aiDenoiseBackendDesc')}
            >
              <Dropdown
                onChange={(value: string) => handleProcessingSettingChange('aiDenoiseBackend', value)}
                options={denoiseBackendOptions}
                value={
                  denoiseBackendOptions.some((option) => option.value === processingSettings.aiDenoiseBackend)
                    ? processingSettings.aiDenoiseBackend
                    : 'cpu'
                }
                triggerClassName="bg-bg-primary"
              />
            </BlockRow>
          )}
          {isOhos && (
            <BlockRow
              label={t('settings.processing.aiDenoiseNpuModel')}
              description={t('settings.processing.aiDenoiseNpuModelDesc')}
            >
              <OhosNpuModelStatus backend={processingSettings.aiDenoiseBackend} />
            </BlockRow>
          )}
          <BlockRow
            label={t('settings.processing.rawDecoding')}
            description={t('settings.processing.rawDecodingDesc')}
            status={
              rawDecodingUnavailable
                ? t('settings.processing.rawDecodingUnavailable')
                : rawDecodingMegapixels
                  ? t('settings.processing.rawDecodingFallback', {
                      megapixels: Math.round(rawDecodingMegapixels),
                    })
                  : null
            }
            statusAction={
              rawDecodingMegapixels
                ? {
                    label: t('settings.processing.rawDecodingFallbackRetry'),
                    onClick: () => resetGpuFallback('rawDecoding'),
                  }
                : null
            }
          >
            <Dropdown
              onChange={(value: string) => onSettingsChange({ ...appSettings, rawDecoding: value })}
              options={rawDecodingOptions}
              value={appSettings?.rawDecoding ?? 'auto'}
              triggerClassName="bg-bg-primary"
            />
          </BlockRow>
          {osPlatform !== 'macos' && osPlatform !== 'windows' && (
            <ToggleRow
              checked={processingSettings.linuxGpuOptimization}
              description={t('settings.processing.linuxCompatDesc')}
              id="phone-gpu-compat-toggle"
              label={t('settings.processing.linuxCompat')}
              onChange={(checked) => handleProcessingSettingChange('linuxGpuOptimization', checked)}
            />
          )}
        </RowCard>

        <RowCard>
          <button
            className="w-full min-h-14 flex items-center justify-between gap-3 px-4 active:bg-card-active transition-colors select-none"
            onClick={() => setIsAdvancedProcessingExpanded((expanded) => !expanded)}
          >
            <span className="flex min-w-0 items-center gap-2 text-text-primary font-medium">
              <SettingsIcon size={16} className="shrink-0 text-accent" />
              <span className="truncate">{t('settings.processing.advanced.title')}</span>
            </span>
            <span className="shrink-0 text-text-secondary">
              {isAdvancedProcessingExpanded ? <ChevronDown size={18} /> : <ChevronRight size={18} />}
            </span>
          </button>
          <AnimatePresence initial={false}>
            {isAdvancedProcessingExpanded && (
              <motion.div
                initial={{ height: 0, opacity: 0 }}
                animate={{ height: 'auto', opacity: 1 }}
                exit={{ height: 0, opacity: 0 }}
                transition={{ duration: 0.25, ease: [0.4, 0, 0.2, 1] }}
                className="overflow-hidden"
              >
                <div className="border-t border-border-color/50">
                  <BlockRow
                    label={t('settings.processing.workerThreads')}
                    description={t('settings.processing.workerThreadsDesc')}
                  >
                    <Slider
                      label={t('settings.processing.threads')}
                      min={2}
                      max={10}
                      step={1}
                      value={processingSettings.thumbnailWorkerThreads}
                      defaultValue={4}
                      onChange={(e: any) =>
                        handleProcessingSettingChange('thumbnailWorkerThreads', parseInt(e.target.value))
                      }
                      fillOrigin="min"
                    />
                  </BlockRow>
                  <BlockRow
                    label={t('settings.processing.imageCache')}
                    description={t('settings.processing.imageCacheDesc')}
                  >
                    <Slider
                      label={t('settings.processing.images')}
                      min={2}
                      max={10}
                      step={1}
                      value={processingSettings.imageCacheSize}
                      defaultValue={5}
                      onChange={(e: any) => handleProcessingSettingChange('imageCacheSize', parseInt(e.target.value))}
                      fillOrigin="min"
                    />
                  </BlockRow>
                  <BlockRow
                    label={t('settings.processing.advanced.exportThreads')}
                    description={t('settings.processing.advanced.exportThreadsDesc')}
                  >
                    <Dropdown
                      onChange={(value: any) => onSettingsChange({ ...appSettings, exportWorkerThreads: value })}
                      options={exportWorkerThreadOptions}
                      value={appSettings?.exportWorkerThreads ?? 0}
                      triggerClassName="bg-bg-primary"
                    />
                  </BlockRow>
                  <BlockRow
                    label={t('settings.processing.advanced.exportMemoryLimit')}
                    description={t('settings.processing.advanced.exportMemoryLimitDesc')}
                  >
                    <Dropdown
                      onChange={(value: any) => onSettingsChange({ ...appSettings, exportMemoryLimit: value })}
                      options={exportMemoryLimits}
                      value={appSettings?.exportMemoryLimit ?? 80}
                      triggerClassName="bg-bg-primary"
                    />
                  </BlockRow>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </RowCard>

        {restartRequired && (
          <div className="rounded-2xl bg-blue-900/10 border border-blue-500/50 p-4 flex flex-col gap-3">
            <div className="flex items-center gap-3 text-text-primary">
              <Info size={18} className="shrink-0 text-blue-400" />
              <Text variant={TextVariants.small}>{t('settings.processing.restartRequired')}</Text>
            </div>
            <button
              className="h-11 w-full rounded-full bg-accent text-button-text font-medium active:opacity-80 transition-opacity"
              onClick={handleSaveAndRelaunch}
            >
              {t('settings.processing.saveRelaunch')}
            </button>
          </div>
        )}
      </>,
    );

  const displayPage = () =>
    subPage(
      t('settings.processing.display.title'),
      <RowCard>
        <BlockRow
          label={t('settings.processing.colorManagement.profile')}
          description={t('settings.processing.colorManagement.profileDesc')}
          status={displayColorStatus}
        >
          <Dropdown
            onChange={(value: any) => onSettingsChange({ ...appSettings, displayColorMode: value })}
            options={displayColorOptions}
            value={displayColorMode}
            triggerClassName="bg-bg-primary"
          />
          {/* The ICC file picker rides tauri-plugin-dialog, which is OHOS-excluded
            (rfd has no OpenHarmony backend) — hide the dead button there. */}
          {displayColorMode === 'custom' && !isOhos && (
            <div className="mt-3 flex items-center gap-3">
              <Button className="bg-surface" onClick={pickDisplayProfile}>
                {t('settings.processing.colorManagement.chooseProfile')}
              </Button>
              {appSettings?.displayIccProfile && (
                <Text variant={TextVariants.small} className="truncate">
                  {appSettings.displayIccProfile.split(/[\\/]/).pop()}
                </Text>
              )}
            </div>
          )}
        </BlockRow>
        {displayColorMode !== 'off' && (
          <BlockRow
            label={t('settings.processing.colorManagement.previewGamut')}
            description={t('settings.processing.colorManagement.previewGamutDesc')}
          >
            <Dropdown
              onChange={(value: string) => onSettingsChange({ ...appSettings, wideGamutPreview: value === 'wide' })}
              options={previewGamutOptions}
              value={appSettings?.wideGamutPreview ? 'wide' : 'srgb'}
              triggerClassName="bg-bg-primary"
            />
          </BlockRow>
        )}
        <BlockRow
          label={t('settings.processing.hdr.gainMaps')}
          description={t('settings.processing.hdr.gainMapsDesc')}
          status={
            displayStatus
              ? !displayStatus.hdrSupported
                ? t('settings.processing.hdr.statusUnsupported')
                : displayStatus.hdrActive
                  ? t('settings.processing.hdr.statusActive')
                  : t('settings.processing.hdr.statusInactive')
              : null
          }
        >
          <Dropdown
            onChange={(value: string) => onSettingsChange({ ...appSettings, gainMapMode: value as 'auto' | 'never' })}
            options={gainMapOptions}
            value={appSettings?.gainMapMode ?? 'auto'}
            triggerClassName="bg-bg-primary"
          />
        </BlockRow>
      </RowCard>,
    );

  const preprocessPage = () =>
    subPage(
      t('settings.processing.preprocessing.title'),
      <>
        <RowCard>
          <ToggleRow
            checked={processingSettings.removeHotPixels}
            description={t('settings.processing.preprocessing.hotPixelsDesc')}
            id="phone-hot-pixels-toggle"
            label={t('settings.processing.preprocessing.hotPixels')}
            onChange={(checked) => handleProcessingSettingChange('removeHotPixels', checked)}
          />
          <BlockRow
            label={t('settings.processing.preprocessing.colorNr')}
            description={t('settings.processing.preprocessing.colorNrDesc')}
          >
            <Slider
              label={t('settings.tagging.amount')}
              min={0}
              max={1.0}
              step={0.05}
              value={processingSettings.rawPreprocessingColorNr}
              defaultValue={0.5}
              onChange={(e: any) =>
                handleProcessingSettingChange('rawPreprocessingColorNr', parseFloat(e.target.value))
              }
              fillOrigin="min"
            />
          </BlockRow>
          <BlockRow
            label={t('settings.processing.preprocessing.sharpening')}
            description={t('settings.processing.preprocessing.sharpeningDesc')}
          >
            <Slider
              label={t('settings.tagging.amount')}
              min={0}
              max={1.0}
              step={0.05}
              value={processingSettings.rawPreprocessingSharpening}
              defaultValue={0.35}
              onChange={(e: any) =>
                handleProcessingSettingChange('rawPreprocessingSharpening', parseFloat(e.target.value))
              }
              fillOrigin="min"
            />
          </BlockRow>
          <ToggleRow
            checked={processingSettings.applyPreprocessingToNonRaws}
            description={t('settings.processing.preprocessing.applyPreprocessingDesc')}
            id="phone-preprocessing-non-raws-toggle"
            label={t('settings.processing.preprocessing.applyPreprocessing')}
            onChange={(checked) => handleProcessingSettingChange('applyPreprocessingToNonRaws', checked)}
          />
        </RowCard>

        <RowCard>
          <BlockRow
            label={t('settings.processing.preprocessing.linearRaw')}
            description={t('settings.processing.preprocessing.linearRawDesc')}
          >
            <Dropdown
              onChange={(value: any) => onSettingsChange({ ...appSettings, linearRawMode: value })}
              options={linearRawOptions}
              value={appSettings?.linearRawMode || 'auto'}
              triggerClassName="bg-bg-primary"
            />
          </BlockRow>
          <ToggleRow
            checked={appSettings?.enableBaselineExposure ?? true}
            description={t('settings.processing.preprocessing.baselineExposureDesc')}
            id="phone-baseline-exposure-toggle"
            label={t('settings.processing.preprocessing.baselineExposure')}
            onChange={(checked) => onSettingsChange({ ...appSettings, enableBaselineExposure: checked })}
          />
          {(appSettings?.enableBaselineExposure ?? true) && (
            <BlockRow
              label={t('settings.processing.preprocessing.baselineExposureAmount')}
              description={t('settings.processing.preprocessing.baselineExposureAmountDesc')}
            >
              <Slider
                label={t('settings.tagging.amount')}
                min={0}
                max={2}
                step={0.05}
                value={processingSettings.baselineExposure}
                defaultValue={DEFAULT_BASELINE_EXPOSURE}
                onChange={(e) => handleProcessingSettingChange('baselineExposure', Number(e.target.value))}
                fillOrigin="min"
                suffix=" EV"
              />
            </BlockRow>
          )}
          <ToggleRow
            checked={appSettings?.compensateHighlightPreservation ?? true}
            description={t('settings.processing.preprocessing.highlightPreservationDesc')}
            id="phone-highlight-preservation-toggle"
            label={t('settings.processing.preprocessing.highlightPreservation')}
            onChange={(checked) => onSettingsChange({ ...appSettings, compensateHighlightPreservation: checked })}
          />
          <ToggleRow
            checked={appSettings?.tonemapperOverrideEnabled ?? false}
            description={t('settings.processing.preprocessing.tonemapperOverrideDesc')}
            id="phone-tonemapper-override-toggle"
            label={t('settings.processing.preprocessing.tonemapperOverride')}
            onChange={(checked) => onSettingsChange({ ...appSettings, tonemapperOverrideEnabled: checked })}
          />
          {(appSettings?.tonemapperOverrideEnabled ?? false) && (
            <>
              <BlockRow
                label={t('settings.processing.preprocessing.defaultRawTonemapper')}
                description={t('settings.processing.preprocessing.defaultRawTonemapperDesc')}
              >
                <Dropdown
                  onChange={(value: any) => onSettingsChange({ ...appSettings, defaultRawTonemapper: value })}
                  options={tonemapperOptions}
                  value={appSettings?.defaultRawTonemapper || 'agx'}
                  triggerClassName="bg-bg-primary"
                />
              </BlockRow>
              <BlockRow
                label={t('settings.processing.preprocessing.defaultNonRawTonemapper')}
                description={t('settings.processing.preprocessing.defaultNonRawTonemapperDesc')}
              >
                <Dropdown
                  onChange={(value: any) => onSettingsChange({ ...appSettings, defaultNonRawTonemapper: value })}
                  options={tonemapperOptions}
                  value={appSettings?.defaultNonRawTonemapper || 'basic'}
                  triggerClassName="bg-bg-primary"
                />
              </BlockRow>
            </>
          )}
        </RowCard>
      </>,
    );

  const modelsPage = () =>
    subPage(
      t('settings.aiModels.title'),
      <div className="rounded-2xl bg-surface p-4">
        <AiModelsSettings
          appSettings={appSettings}
          onSettingsChange={onSettingsChange}
          onRequestConfirm={(request) =>
            setConfirmModalState({ ...request, confirmVariant: 'destructive', isOpen: true })
          }
        />
      </div>,
    );

  const editInPage = () =>
    subPage(
      t('settings.processing.editIn.title'),
      <div className="rounded-2xl bg-surface p-4">
        <EditInAppsSettings appSettings={appSettings} onSettingsChange={onSettingsChange} />
      </div>,
    );

  const dataPage = () =>
    subPage(
      t('settings.data.title'),
      <div className="rounded-2xl bg-surface p-4">
        <DataManagementSettings
          appSettings={appSettings}
          onLibraryRefresh={onLibraryRefresh}
          onManageModels={() => setPage('models')}
          onRequestConfirm={(request) =>
            setConfirmModalState({ ...request, confirmVariant: 'destructive', isOpen: true })
          }
          onSettingsChange={onSettingsChange}
          rootPaths={effectiveRootPaths}
        />
      </div>,
    );

  const controlsPage = () =>
    subPage(
      t('settings.categories.shortcuts'),
      <>
        <RowCard>
          <BlockRow label={t('settings.controls.optimization')} description={t('settings.controls.optimizationDesc')}>
            <Segmented
              layoutId="phone-canvas-input-mode-bubble"
              onChange={(mode) => onSettingsChange({ ...appSettings, canvasInputMode: mode })}
              options={[
                { id: 'mouse', label: t('settings.controls.modes.mouse'), icon: Mouse },
                { id: 'trackpad', label: t('settings.controls.modes.trackpad'), icon: Touchpad },
              ]}
              value={(appSettings?.canvasInputMode as 'mouse' | 'trackpad') || 'mouse'}
            />
          </BlockRow>
          <BlockRow label={t('settings.controls.zoom')} description={t('settings.controls.zoomDesc')}>
            <Slider
              label={t('settings.controls.speed')}
              min={0.1}
              max={3.0}
              step={0.1}
              value={appSettings?.zoomSpeedMultiplier ?? 1.0}
              defaultValue={1.0}
              onChange={(e: any) =>
                onSettingsChange({ ...appSettings, zoomSpeedMultiplier: parseFloat(e.target.value) })
              }
              fillOrigin="min"
            />
          </BlockRow>
          <ToggleRow
            checked={appSettings?.zoomPhotoToPixelClick ?? false}
            description={t('settings.controls.zoomClickInfo')}
            id="phone-zoom-photo-to-pixel-click"
            label={t('settings.controls.zoomClick')}
            onChange={(checked) => onSettingsChange({ ...appSettings, zoomPhotoToPixelClick: checked })}
          />
        </RowCard>

        <div className="flex flex-col gap-1.5">
          <SectionLabel>{t('settings.controls.speedEdit.title')}</SectionLabel>
          <RowCard>
            <div className="px-4 py-4">
              <div className="flex flex-wrap items-end gap-6">
                {[SPEED_EDIT_KEY_ROWS, SPEED_EDIT_ARROW_ROWS].map((rows) => (
                  <div className="space-y-1.5" key={rows[0].keys[0].code}>
                    {rows.map(({ offset, keys }) => (
                      <div className={clsx('flex gap-1.5', offset)} key={keys[0].code}>
                        {keys.map(({ code, label }) => (
                          <SpeedEditKey code={code} key={code} label={label && t(label)} osPlatform={osPlatform} />
                        ))}
                      </div>
                    ))}
                  </div>
                ))}
              </div>
              <div className="flex flex-wrap gap-2 mt-4">
                {SPEED_EDIT_GESTURES.map(({ icon: Icon, label, isPrimary }) => (
                  <span
                    className={clsx(
                      'flex items-center gap-1.5 px-2.5 py-1.5 rounded-full text-xs',
                      isPrimary ? 'bg-accent text-button-text font-semibold' : 'bg-bg-primary text-text-secondary',
                    )}
                    key={label}
                  >
                    <Icon size={14} />
                    {t(label)}
                  </span>
                ))}
              </div>
            </div>
            <BlockRow label={t('settings.controls.speedEdit.adjustments')}>
              <div className="flex flex-wrap items-center gap-1.5 mb-4 text-xs">
                <MiniKey code="KeyA" osPlatform={osPlatform} />
                {SPEED_EDIT_ADJUSTMENTS.filter(({ id }) => speedEditAdjustments.includes(id)).map(
                  ({ id, label }, index) => (
                    <Fragment key={id}>
                      {index > 0 && <ChevronRight size={12} className="text-text-secondary" />}
                      <span className="px-2 py-0.5 rounded-full bg-bg-primary">{t(label)}</span>
                    </Fragment>
                  ),
                )}
                <MiniKey code="KeyD" osPlatform={osPlatform} />
              </div>
              <div className="flex flex-col gap-3">
                {SPEED_EDIT_ADJUSTMENTS.map(({ id, label }) => (
                  <Switch
                    checked={speedEditAdjustments.includes(id)}
                    id={`phone-speed-edit-${id}`}
                    key={id}
                    label={t(label)}
                    onChange={(checked) =>
                      onSettingsChange({
                        ...appSettings,
                        speedEditAdjustments: checked
                          ? [...speedEditAdjustments, id]
                          : speedEditAdjustments.filter((item) => item !== id),
                      })
                    }
                  />
                ))}
              </div>
            </BlockRow>
          </RowCard>
        </div>

        <div className="flex flex-col gap-1.5">
          <SectionLabel>
            <span className="flex items-center gap-1.5">
              <Keyboard size={12} /> {t('settings.controls.keyboardTitle')}
            </span>
          </SectionLabel>
          {KEYBIND_SECTIONS.map((section) => {
            const sectionDefs = KEYBIND_DEFINITIONS.filter((d) => d.section === section.id);
            const userKb = appSettings?.keybinds || {};
            return (
              <div className="flex flex-col gap-1.5" key={section.id}>
                <Text variant={TextVariants.heading} className="px-1">
                  {t(section.label as ParseKeys)}
                </Text>
                <RowCard>
                  {sectionDefs.map((def) => (
                    <PhoneKeybindRow
                      key={def.action}
                      def={def}
                      currentCombo={userKb[def.action]}
                      osPlatform={osPlatform}
                      onSave={handleKeybindSave}
                      recordingAction={recordingAction}
                      onStartRecording={setRecordingAction}
                      isConflicting={conflictingKeys.has(def.action)}
                    />
                  ))}
                </RowCard>
              </div>
            );
          })}
          <button
            className="h-11 w-full rounded-full bg-surface text-text-primary font-medium active:bg-card-active transition-colors select-none"
            onClick={() => onSettingsChange({ ...appSettings, keybinds: {} })}
          >
            {t('settings.controls.resetDefaults')}
          </button>
        </div>
      </>,
    );

  const aboutPage = () =>
    subPage(
      t('settings.about.title'),
      <>
        <RowCard>
          {isOhos ? (
            <>
              <BlockRow label={t('settings.privacy.status')} description={t('settings.privacy.managedNotice')}>
                <Text variant={TextVariants.small} color={TextColors.secondary}>
                  {privacyConsent === 'granted'
                    ? t('settings.privacy.statusGranted')
                    : privacyConsent === 'denied'
                      ? t('settings.privacy.statusDenied')
                      : privacyHostingMissing
                        ? t('settings.privacy.notIntegrated')
                        : t('settings.privacy.statusUnknown')}
                </Text>
              </BlockRow>
              {privacyLinks.map((link) => (
                <button
                  key={link.url}
                  className="w-full min-h-14 flex items-center gap-3 px-4 text-left active:bg-card-active transition-colors select-none"
                  onClick={() => openExternalUrl(link.url)}
                >
                  <span className="flex-1 min-w-0 truncate text-text-primary font-medium">{t(link.labelKey)}</span>
                  <span className="text-accent text-sm shrink-0">{t('settings.about.view')}</span>
                  <ChevronRight size={18} className="text-text-secondary shrink-0" />
                </button>
              ))}
              <div className="px-4 py-3.5 flex flex-col gap-3">
                <div>
                  <Text variant={TextVariants.heading}>{t('settings.privacy.requestConsent')}</Text>
                  <Text variant={TextVariants.small} className="mt-1 block">
                    {t('settings.privacy.requestConsentDesc')}
                  </Text>
                </div>
                {/* Disabled rather than hidden when the hosted statement is not in
                  use — same discoverability contract as desktop (docs 6.20). */}
                <button
                  className="h-11 w-full rounded-full bg-bg-primary border border-border-color text-text-primary font-medium active:bg-card-active transition-colors disabled:opacity-50"
                  disabled={privacyBusy || privacyHostingMissing}
                  onClick={handleRequestPrivacyConsent}
                >
                  {t('settings.privacy.requestConsent')}
                </button>
                <div>
                  <Text variant={TextVariants.heading}>{t('settings.privacy.revoke')}</Text>
                  <Text variant={TextVariants.small} className="mt-1 block">
                    {t('settings.privacy.revokeDesc')}
                  </Text>
                </div>
                <button
                  className="h-11 w-full rounded-full bg-bg-primary border border-red-500/50 text-red-400 font-medium active:bg-card-active transition-colors disabled:opacity-50"
                  disabled={privacyBusy || privacyHostingMissing}
                  onClick={() => setPrivacyRevokeOpen(true)}
                >
                  {t('settings.privacy.revoke')}
                </button>
              </div>
            </>
          ) : (
            <>
              <BlockRow label={t('settings.about.privacyPolicy')} description={t('settings.about.privacyPolicyDesc')}>
                <Button
                  className="bg-surface"
                  onClick={() => setViewingDoc(viewingDoc === 'privacy' ? null : 'privacy')}
                >
                  {t('settings.about.view')}
                </Button>
              </BlockRow>
              <BlockRow label={t('settings.about.userAgreement')} description={t('settings.about.userAgreementDesc')}>
                <Button className="bg-surface" onClick={() => setViewingDoc(viewingDoc === 'terms' ? null : 'terms')}>
                  {t('settings.about.view')}
                </Button>
              </BlockRow>
            </>
          )}
          <button
            className="w-full min-h-14 flex items-center gap-3 px-4 text-left active:bg-card-active transition-colors select-none"
            onClick={() => openExternalUrl('https://www.gnu.org/licenses/agpl-3.0.en.html')}
          >
            <span className="flex-1 min-w-0">
              <span className="block truncate text-text-primary font-medium">
                {t('settings.about.openSourceLicense')}
              </span>
              <span className="block truncate text-text-secondary text-xs">{t('settings.about.licenseDesc')}</span>
            </span>
            <span className="text-accent text-sm shrink-0">{t('settings.about.view')}</span>
            <ChevronRight size={18} className="text-text-secondary shrink-0" />
          </button>
          <button
            className="w-full min-h-14 flex items-center gap-3 px-4 text-left active:bg-card-active transition-colors select-none"
            onClick={() => openExternalUrl('https://github.com/Saberlion/LightRaw')}
          >
            <span className="flex-1 min-w-0">
              <span className="block truncate text-text-primary font-medium">{t('settings.about.sourceCode')}</span>
              <span className="block truncate text-text-secondary text-xs">{t('settings.about.sourceCodeDesc')}</span>
            </span>
            <span className="text-accent text-sm shrink-0">GitHub</span>
            <ChevronRight size={18} className="text-text-secondary shrink-0" />
          </button>
        </RowCard>

        <AnimatePresence>
          {viewingDoc && !isOhos && (
            <motion.div
              initial={{ opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: 'auto' }}
              exit={{ opacity: 0, height: 0 }}
              transition={{ duration: 0.2 }}
              className="overflow-hidden"
            >
              <div className="rounded-2xl bg-surface p-4">
                <Text variant={TextVariants.heading} className="mb-2 block">
                  {t(viewingDoc === 'privacy' ? 'settings.about.privacyPolicy' : 'settings.about.userAgreement')}
                </Text>
                <div className="max-h-80 overflow-y-auto custom-scrollbar bg-bg-primary rounded-md p-4">
                  <Text className="whitespace-pre-wrap leading-relaxed">
                    {getAgreementDocument(viewingDoc, i18n.language)}
                  </Text>
                </div>
              </div>
            </motion.div>
          )}
        </AnimatePresence>

        <Text variant={TextVariants.small} color={TextColors.secondary} className="px-1">
          {t('settings.about.agplNotice')}
        </Text>
      </>,
    );

  const thanksPage = () =>
    subPage(
      t('settings.thanks.title'),
      <>
        <Text variant={TextVariants.small} className="px-1">
          {t('settings.thanks.description')}
        </Text>
        <RowCard>
          {THANKS_CREDITS.map((credit) => (
            <button
              key={credit.name}
              className="w-full min-h-14 flex items-center gap-3 px-4 py-2 text-left active:bg-card-active transition-colors select-none"
              onClick={() => openExternalUrl(credit.url)}
            >
              <span className="flex-1 min-w-0">
                <span className="block truncate text-accent font-semibold">{credit.name}</span>
                <span className="block truncate text-text-secondary text-xs">{t(credit.description)}</span>
              </span>
              <ExternalLinkIcon size={16} className="text-text-secondary shrink-0" />
            </button>
          ))}
          <div className="px-4 py-3">
            <span className="block text-accent font-semibold">{t('settings.thanks.list.youLabel')}</span>
            <span className="block text-text-secondary text-xs mt-0.5">{t('settings.thanks.list.you')}</span>
          </div>
        </RowCard>
      </>,
    );

  /* -------------------------------------------------------------------------
   * Page switch. `page` swaps synchronously (no deferred value needed: only
   * one sub-page is ever mounted, and the slide animation is transform-only).
   * Pages are thunks: building all sixteen JSX trees on every render would
   * rebuild the ~60-row keybind list and every hidden toggle on each switch
   * flip (vercel-react-best-practices: memoize/defer expensive derived
   * renders), so only the active page's tree is constructed.
   * ----------------------------------------------------------------------- */

  const pages: Record<PhoneSettingsPage, () => React.ReactNode> = {
    root: rootPage,
    general: generalPage,
    ai: aiPage,
    defaults: defaultsPage,
    lenses: lensesPage,
    immich: immichPage,
    tagging: taggingPage,
    engine: enginePage,
    display: displayPage,
    preprocess: preprocessPage,
    models: modelsPage,
    editin: editInPage,
    data: dataPage,
    controls: controlsPage,
    about: aboutPage,
    thanks: thanksPage,
  };

  return (
    <>
      <ConfirmModal {...confirmModalState} onClose={closeConfirmModal} />
      {/* AppGallery privacy consent revocation (OHOS About sub-page). */}
      <ConfirmModal
        isOpen={privacyRevokeOpen}
        title={t('settings.privacy.revoke')}
        message={t('settings.privacy.revokeConfirm')}
        confirmVariant="destructive"
        confirmText={t('settings.privacy.revoke')}
        onConfirm={handleRevokePrivacyConsent}
        onClose={() => setPrivacyRevokeOpen(false)}
      />
      <div className="flex-1 min-h-0 flex flex-col text-text-primary">
        <AnimatePresence initial={false} mode="wait">
          <motion.div
            key={page}
            className="flex-1 min-h-0 flex flex-col"
            initial={{ opacity: 0, x: 24 }}
            animate={{ opacity: 1, x: 0 }}
            exit={{ opacity: 0, x: -24 }}
            transition={{ duration: 0.18, ease: 'easeOut' }}
          >
            {pages[page]()}
          </motion.div>
        </AnimatePresence>
      </div>
    </>
  );
}
