import type { ShortcutAction } from '../utils/keyboardUtils';

export const GLOBAL_KEYS = [
  ' ',
  'ArrowUp',
  'ArrowDown',
  'ArrowLeft',
  'ArrowRight',
  'f',
  'b',
  'a',
  's',
  'd',
  'r',
  'm',
  'k',
  'p',
  'i',
  'e',
  '0',
  '1',
  '2',
  '3',
  '4',
  '5',
  'Enter',
];

export const OPTION_SEPARATOR = 'separator';

// Bottom tab shell for the OHOS phone (compact) library layout — see
// docs/porting/HARMONYOS_PHONE_LAYOUT.md §3. Tabs are view-level only: the library
// data flow keeps running underneath, switching tabs never remounts it.
//
// Presets are deliberately NOT a tab. The shared PresetsPanel gates its whole
// list on a selected image (every card renders a live preview of the current
// photo), so on the home screen it could only ever render "no image selected".
// Presets stay in the editor's inspector group, where an image is selected —
// matching PetalClip / Huawei Gallery, which keep filters inside the editor.
export type PhoneTab = 'gallery' | 'albums' | 'connect' | 'me';

// Phone editor inspector groups (docs/porting/HARMONYOS_PHONE_UI_P2.md §3.3). The
// compact editor drives its whole bottom sheet from this group rail instead of
// mounting the desktop panels.
export type PhoneToolGroup =
  | 'light'
  | 'color'
  | 'detail'
  | 'effect'
  | 'curve'
  | 'preset'
  | 'mask'
  | 'crop'
  // Transitional legacy groups: their P2 replacements ship in later
  // milestones (info → M2 photo-info sheet, ai → M2/M3 tool action states,
  // export → M4 export sheet). Removing them early would lose reachability.
  | 'info'
  | 'ai'
  | 'export';

/** Responsive layout bucket computed by App from the viewport + device class.
 * Published through the UI store so non-visual consumers (the back-gesture
 * chain) can tell whether the phone inspector is actually on screen instead of
 * re-deriving the breakpoint rules. */
export type LayoutMode = 'compact' | 'wide' | 'full';

export interface PhoneInspectorState {
  group: PhoneToolGroup;
  /** Active tool/parameter id within the group (group-local). */
  tool: string;
  /** Sheet collapsed to the group strip. Lives in the store (not in the mount
   * host's local state) so the back-gesture chain can collapse the inspector
   * before it falls through to exiting the editor. */
  collapsed: boolean;
}

// Bottom sheets opened from the phone editor (P2 §4). One at a time; the
// back-gesture chain (useAndroidBackHandler) closes it before anything else.
export type PhoneSheet = 'hsl' | 'grading' | 'photoInfo' | 'export' | null;

export enum Panel {
  Adjustments = 'adjustments',
  Ai = 'ai',
  Crop = 'crop',
  Export = 'export',
  Lut = 'lut',
  Masks = 'masks',
  Metadata = 'metadata',
  Presets = 'presets',
  History = 'history',
  FolderTree = 'folderTree',
  Tethering = 'tethering',
  Filmstrip = 'filmstrip',
  MediaPool = 'mediaPool',
  Inspector = 'inspector',
  Effects = 'effects',
  Captions = 'captions',
  Mixer = 'mixer',
}

export type PanelRegion = 'leftTop' | 'leftBottom' | 'rightTop' | 'rightBottom';

export interface Option {
  color?: string;
  disabled?: boolean;
  icon?: any;
  isDestructive?: boolean;
  label?: string;
  onClick?(): void;
  onRightClick?(): void;
  shortcut?: ShortcutAction;
  submenu?: any;
  tooltip?: string;
  type?: string;
}

export enum Orientation {
  Horizontal = 'horizontal',
  Vertical = 'vertical',
}

export interface UiVisibility {
  filmstrip: boolean;
  leftPanel: boolean;
  rightPanel: boolean;
  quickFilter?: boolean;
  dockedQuickFilter?: boolean;
}

export interface CollapsibleSectionsState {
  basic: boolean;
  color: boolean;
  curves: boolean;
  details: boolean;
  effects: boolean;
}
