import {
  Aperture,
  Box,
  CloudFog,
  Contrast,
  Crop,
  Droplet,
  Droplets,
  FileInput,
  Focus,
  Grid3x3,
  Info,
  Layers,
  Lightbulb,
  Moon,
  Paintbrush,
  Palette,
  Plus,
  Rainbow,
  Sparkles,
  Spline,
  Sun,
  SunDim,
  SunMedium,
  SwatchBook,
  Thermometer,
  Triangle,
  WandSparkles,
  Minus,
  type LucideIcon,
} from 'lucide-react';
import type { ParseKeys } from 'i18next';

import { Panel, PhoneSheet, PhoneToolGroup } from '../../../types/ui';
import { Adjustments } from '../../../utils/adjustments';

// Phone inspector group + tool definitions (docs/porting/HARMONYOS_PHONE_UI_P2.md
// §3.3 + PetalClip benchmark §7 A1-A3). Ranges are mirrored from the
// desktop adjustment components (Basic/Color/Details/Effects) — the shared
// components stay untouched, so the constants are duplicated here on
// purpose; any desktop range change must be mirrored (same trade-off as the
// standalone export sheet, §8.3).

export interface PhoneSliderTool {
  kind: 'slider';
  id: string;
  labelKey: ParseKeys;
  /** Direct scalar key on the adjustments object. */
  key: keyof Adjustments;
  min: number;
  max: number;
  step: number;
  /** PHONE_SLIDER_TRACKS id for a semantic gradient track. */
  track?: string;
  /** Canvas center marker to activate while the slider area is touched. */
  centerMarker?: 'vignette';
  /** Semantic icon for the tool chip (PetalClip benchmark §7 A2). */
  icon: LucideIcon;
}

export interface PhoneWbTool {
  kind: 'wb';
  id: string;
  labelKey: ParseKeys;
  icon: LucideIcon;
}

export interface PhoneSectionTool {
  kind: 'section';
  id: string;
  labelKey: ParseKeys;
  /** Renders the shared adjustment section (transitionally inline). */
  section: 'color' | 'details' | 'effects' | 'curves';
  /** Render ONLY this sub-section of the shared section (first-class entry
   * for a buried tool, denoise-chip precedent BUG-2026-12-01-10). Forwarded
   * to the shared panel; unset renders the whole section as before. */
  onlyTool?: string;
  /** With onlyTool='spatial': render ONLY this SpatialEffect block as its own
   * sub-section (split chips: 镜头模糊 / 重新打光 / 雾). */
  onlySubTool?: 'lensBlur' | 'relight' | 'fog';
  icon: LucideIcon;
  /** Section tools render full shared adjustment sections inline — they
   * need a taller panel than slider tools. */
  panelHeightRatio?: number;
  /** Upper bound for the MEASURED height (fraction of viewport). Long shared
   * sections are scrollable lists: without a ceiling they would expand the
   * panel to the global 85% cap and hide the preview the user is editing.
   * Defaults to the global cap. */
  panelMaxRatio?: number;
}

export interface PhonePanelTool {
  kind: 'panel';
  id: string;
  labelKey: ParseKeys;
  panel: Panel;
  icon: LucideIcon;
}

export interface PhoneSheetTool {
  kind: 'sheet';
  id: string;
  labelKey: ParseKeys;
  /** Bottom sheet opened when the tool is selected (P2 §4). */
  sheet: 'hsl' | 'grading' | 'photoInfo' | 'export';
  icon: LucideIcon;
}

export interface PhoneMasksTool {
  kind: 'masks';
  id: string;
  labelKey: ParseKeys;
  icon: LucideIcon;
}

/** Phone-native repair surface (2026-12-02 redesign): replaces the inline
 * desktop AIPanel with the PhoneMasks-style card rail + op chips + creation
 * rails. Keeps Panel.Ai as the canvas interaction panel (isAiEditing). */
export interface PhoneRepairTool {
  kind: 'repair';
  id: string;
  labelKey: ParseKeys;
  icon: LucideIcon;
}

/** Auto-adjust tool (PetalClip benchmark §7 A3): first chip in the light
 * group, one tap triggers handleAutoAdjustments(). */
export interface PhoneAutoTool {
  kind: 'auto';
  id: string;
  labelKey: ParseKeys;
  icon: LucideIcon;
}

/** AI denoise as a first-class tool (BUG-2026-12-01-10): the shared Details
 * section buried it four taps + a scroll deep; this renders the toggle,
 * progress and amount/detail sliders directly. */
export interface PhoneDenoiseTool {
  kind: 'denoise';
  id: string;
  labelKey: ParseKeys;
  icon: LucideIcon;
}

export type PhoneTool =
  | PhoneSliderTool
  | PhoneWbTool
  | PhoneSectionTool
  | PhonePanelTool
  | PhoneSheetTool
  | PhoneMasksTool
  | PhoneRepairTool
  | PhoneAutoTool
  | PhoneDenoiseTool;

export interface PhoneToolGroupDef {
  id: PhoneToolGroup;
  labelKey: ParseKeys;
  icon: LucideIcon;
  tools: PhoneTool[];
  /** Panel height as a fraction of viewport height. Taller groups (curves,
   * sections with inline adjustment sections) need more space than the
   * default slider groups. Defaults to 0.38. */
  panelHeightRatio?: number;
  /** Ceiling for the measured height (see PhoneSectionTool.panelMaxRatio).
   * Groups whose content is a scrollable list set this so the preview stays
   * visible; groups with a fixed-size widget (curves) leave it unset. */
  panelMaxRatio?: number;
}

export const PHONE_TOOL_GROUPS: PhoneToolGroupDef[] = [
  {
    id: 'light',
    labelKey: 'editor.adjustments.sections.basic',
    icon: Sun,
    panelHeightRatio: 0.26, // slider + tone mapper + Auto chip = compact content
    tools: [
      // Auto-adjust as first chip (PetalClip benchmark §7 A3): always visible,
      // one tap triggers AI auto-adjust. Long-press opens the mode context
      // menu (same as desktop) via the shared hook.
      { kind: 'auto', id: 'auto', labelKey: 'editor.adjustments.tooltips.autoAdjust', icon: WandSparkles },
      {
        kind: 'slider',
        id: 'exposure',
        labelKey: 'adjustments.basic.exposure',
        key: 'exposure',
        min: -5,
        max: 5,
        step: 0.01,
        icon: Sun,
      },
      {
        kind: 'slider',
        id: 'contrast',
        labelKey: 'adjustments.basic.contrast',
        key: 'contrast',
        min: -100,
        max: 100,
        step: 1,
        icon: Contrast,
      },
      {
        kind: 'slider',
        id: 'highlights',
        labelKey: 'adjustments.basic.highlights',
        key: 'highlights',
        min: -100,
        max: 100,
        step: 1,
        icon: SunDim,
      },
      {
        kind: 'slider',
        id: 'shadows',
        labelKey: 'adjustments.basic.shadows',
        key: 'shadows',
        min: -100,
        max: 100,
        step: 1,
        icon: Moon,
      },
      {
        kind: 'slider',
        id: 'whites',
        labelKey: 'adjustments.basic.whites',
        key: 'whites',
        min: -100,
        max: 100,
        step: 1,
        icon: Plus,
      },
      {
        kind: 'slider',
        id: 'blacks',
        labelKey: 'adjustments.basic.blacks',
        key: 'blacks',
        min: -100,
        max: 100,
        step: 1,
        icon: Minus,
      },
      {
        kind: 'slider',
        id: 'brightness',
        labelKey: 'adjustments.basic.brightness',
        key: 'brightness',
        min: -5,
        max: 5,
        step: 0.01,
        icon: SunMedium,
      },
    ],
  },
  {
    id: 'color',
    labelKey: 'editor.adjustments.sections.color',
    icon: Palette,
    panelHeightRatio: 0.28, // WB chips + slider + tool rail = slightly taller than light
    tools: [
      { kind: 'wb', id: 'wb', labelKey: 'adjustments.color.whiteBalance', icon: Thermometer },
      {
        kind: 'slider',
        id: 'vibrance',
        labelKey: 'adjustments.color.vibrance',
        key: 'vibrance',
        min: -100,
        max: 100,
        step: 1,
        icon: Droplet,
      },
      {
        kind: 'slider',
        id: 'saturation',
        labelKey: 'adjustments.color.saturation',
        key: 'saturation',
        min: -100,
        max: 100,
        step: 1,
        icon: Droplets,
      },
      {
        kind: 'slider',
        id: 'hue',
        labelKey: 'adjustments.color.hue',
        key: 'hue',
        min: -180,
        max: 180,
        step: 1,
        icon: Rainbow,
      },
      { kind: 'sheet', id: 'hsl', labelKey: 'adjustments.color.colorMixer', sheet: 'hsl', icon: Palette },
      { kind: 'sheet', id: 'grading', labelKey: 'adjustments.color.colorGrading', sheet: 'grading', icon: Sparkles },
      {
        kind: 'section',
        id: 'color-all',
        labelKey: 'phone.inspector.moreTools',
        section: 'color',
        icon: Plus,
        panelHeightRatio: 0.62,
        panelMaxRatio: 0.62, // long shared section: scroll instead of hiding the preview
      },
    ],
  },
  {
    id: 'detail',
    labelKey: 'editor.adjustments.sections.details',
    icon: Aperture,
    panelHeightRatio: 0.26, // slider + tool rail = same compact as light
    tools: [
      // AI denoise first-class (BUG-2026-12-01-10): was 4 taps + scroll deep
      // inside the shared Details section.
      { kind: 'denoise', id: 'denoise', labelKey: 'adjustments.details.aiDenoise', icon: Sparkles },
      {
        kind: 'slider',
        id: 'clarity',
        labelKey: 'adjustments.details.clarity',
        key: 'clarity',
        min: -100,
        max: 100,
        step: 1,
        icon: Focus,
      },
      {
        kind: 'slider',
        id: 'dehaze',
        labelKey: 'adjustments.details.dehaze',
        key: 'dehaze',
        min: -100,
        max: 100,
        step: 1,
        icon: CloudFog,
      },
      {
        kind: 'slider',
        id: 'structure',
        labelKey: 'adjustments.details.structure',
        key: 'structure',
        min: -100,
        max: 100,
        step: 1,
        icon: Grid3x3,
      },
      {
        kind: 'slider',
        id: 'sharpness',
        labelKey: 'adjustments.details.sharpness',
        key: 'sharpness',
        min: -100,
        max: 100,
        step: 1,
        icon: Triangle,
      },
      {
        kind: 'section',
        id: 'details-all',
        labelKey: 'phone.inspector.moreTools',
        section: 'details',
        icon: Plus,
        panelHeightRatio: 0.58,
        panelMaxRatio: 0.58, // long shared section: scroll instead of hiding the preview
      },
    ],
  },
  {
    id: 'effect',
    labelKey: 'editor.adjustments.sections.effects',
    icon: Sparkles,
    panelHeightRatio: 0.26, // slider + tool rail = same compact as light
    tools: [
      // AI spatial split into three first-class chips (2026-12-03): 镜头模糊 /
      // 重新打光 / 雾 each render ONLY their own block of the shared spatial
      // sub-section (onlyTool + onlySubTool), denoise-chip precedent
      // (BUG-2026-12-01-10). Depth/normal-map generation logic stays shared.
      {
        kind: 'section',
        id: 'lensBlur',
        labelKey: 'adjustments.effects.lensBlur',
        section: 'effects',
        onlyTool: 'spatial',
        onlySubTool: 'lensBlur',
        icon: Aperture,
        panelHeightRatio: 0.58,
        panelMaxRatio: 0.62, // scrollable inline section: cap so the preview stays visible
      },
      {
        kind: 'section',
        id: 'relight',
        labelKey: 'adjustments.effects.relight',
        section: 'effects',
        onlyTool: 'spatial',
        onlySubTool: 'relight',
        icon: Lightbulb,
        panelHeightRatio: 0.58,
        panelMaxRatio: 0.62,
      },
      {
        kind: 'section',
        id: 'spatial',
        labelKey: 'adjustments.effects.fog',
        section: 'effects',
        onlyTool: 'spatial',
        onlySubTool: 'fog',
        icon: CloudFog,
        panelHeightRatio: 0.5,
        panelMaxRatio: 0.62,
      },
      {
        kind: 'slider',
        id: 'glow',
        labelKey: 'adjustments.effects.glow',
        key: 'glowAmount',
        min: 0,
        max: 100,
        step: 1,
        icon: Sparkles,
      },
      {
        kind: 'slider',
        id: 'halation',
        labelKey: 'adjustments.effects.halation',
        key: 'halationAmount',
        min: 0,
        max: 100,
        step: 1,
        icon: SunDim,
      },
      {
        kind: 'slider',
        id: 'flare',
        labelKey: 'adjustments.effects.lightFlares',
        key: 'flareAmount',
        min: 0,
        max: 100,
        step: 1,
        icon: Sun,
      },
      {
        kind: 'slider',
        id: 'grain',
        labelKey: 'adjustments.effects.grain',
        key: 'grainAmount',
        min: 0,
        max: 100,
        step: 1,
        icon: Grid3x3,
      },
      {
        kind: 'slider',
        id: 'vignette',
        labelKey: 'adjustments.effects.vignette',
        key: 'vignetteAmount',
        min: -100,
        max: 100,
        step: 1,
        centerMarker: 'vignette',
        icon: Moon,
      },
      {
        kind: 'section',
        id: 'effects-all',
        labelKey: 'phone.inspector.moreTools',
        section: 'effects',
        icon: Plus,
        panelHeightRatio: 0.6,
        panelMaxRatio: 0.6, // long shared section: scroll instead of hiding the preview
      },
    ],
  },
  {
    id: 'curve',
    labelKey: 'editor.adjustments.sections.curves',
    icon: Spline,
    panelHeightRatio: 0.64, // full CurveGraph point mode: mt-2 + channel row + aspect-square canvas (371 CSS ≈ full content width) + paddings ≈ 1329px measured — 0.60/0.56 still clipped the canvas bottom
    tools: [
      {
        kind: 'section',
        id: 'curves',
        labelKey: 'editor.adjustments.sections.curves',
        section: 'curves',
        icon: Spline,
      },
    ],
  },
  {
    id: 'preset',
    labelKey: 'editor.switcher.tooltips.presets',
    icon: SwatchBook,
    panelHeightRatio: 0.42, // preset/LUT grids (empty state is just a + button; full grid at 42% is enough)
    tools: [
      // LUT chip FIRST (user order request 2026-12-05): the phone form of the
      // 预设/LUT segment from the layout design (docs/porting/HARMONYOS_PHONE_LAYOUT.md
      // §4, P2 §10 S8). Renders the shared LutPanel UNCHANGED through the
      // generic panel path (PhoneInspector renderPanel -> App.tsx case
      // Panel.Lut); the same LUT data/state as the desktop rail panel (one
      // LUTControl, one store). With two tools the group shows the tool rail
      // (PhoneInspector renders it when tools.length > 1); being first, the
      // group also LANDS on LUT (defaultToolFor = first non-auto tool).
      // Icon: isometric cube per the design note (camraw-ref-3-lut.md —
      // 等轴测立方体, not the small label icon). Custom-LUT import stays gated
      // off on OHOS INSIDE LUTControl (canImportLuts = !isOhos,
      // BUG-2026-11-28-05) — built-in LUTs unaffected.
      {
        kind: 'panel',
        id: 'lut',
        labelKey: 'ui.lut.label',
        panel: Panel.Lut,
        icon: Box,
      },
      {
        kind: 'panel',
        id: 'presets',
        labelKey: 'editor.switcher.tooltips.presets',
        panel: Panel.Presets,
        icon: SwatchBook,
      },
    ],
  },
  {
    id: 'mask',
    labelKey: 'editor.switcher.tooltips.masks',
    icon: Layers,
    panelHeightRatio: 0.5, // mask cards + ops rows + opacity/brush sliders
    // With a mask selected the content is a long list (cards + op chips +
    // brush sliders + the container's local adjustment sections). Measured,
    // that reaches the global 85% cap and hides the preview — but masking is
    // exactly the workflow that needs to see the image. Cap it and let the
    // list scroll.
    panelMaxRatio: 0.62,
    tools: [{ kind: 'masks', id: 'masks', labelKey: 'editor.switcher.tooltips.masks', icon: Layers }],
  },
  {
    id: 'crop',
    labelKey: 'editor.switcher.tooltips.crop',
    icon: Crop,
    // Measured on device (Mate 80, 420x907dp): the shared CropPanel's full
    // content is ~558 CSS px (title + 10 ratio chips + width/height + rotation
    // slider + orientation buttons) — it cannot fit next to a visible preview
    // on a 907px viewport, so the panel scrolls (the vertical scroller keeps a
    // visible thin scrollbar). Image visibility wins for a crop tool: 0.56 puts
    // the panel top at ~1197px, just clear of a 4:3 preview that ends at
    // ~1122px, whereas 0.62 overlapped it and the 0.72 needed to show every
    // control would cover ~46% of the image.
    panelHeightRatio: 0.56,
    tools: [
      {
        kind: 'panel',
        id: 'crop',
        labelKey: 'editor.switcher.tooltips.crop',
        panel: Panel.Crop,
        icon: Crop,
      },
    ],
  },
  {
    id: 'info',
    labelKey: 'editor.switcher.tooltips.info',
    icon: Info,
    tools: [{ kind: 'sheet', id: 'info', labelKey: 'editor.switcher.tooltips.info', sheet: 'photoInfo', icon: Info }],
  },
  {
    id: 'ai',
    labelKey: 'editor.switcher.tooltips.inpaint',
    icon: Paintbrush,
    panelHeightRatio: 0.48, // brush controls + clone/heal + settings
    tools: [
      {
        kind: 'repair',
        id: 'repair',
        labelKey: 'editor.switcher.tooltips.inpaint',
        icon: Paintbrush,
      },
    ],
  },
  {
    id: 'export',
    labelKey: 'editor.switcher.tooltips.export',
    icon: FileInput,
    tools: [
      {
        kind: 'sheet',
        id: 'export',
        labelKey: 'editor.switcher.tooltips.export',
        sheet: 'export',
        icon: FileInput,
      },
    ],
  },
];

export const getPhoneToolGroup = (id: PhoneToolGroup): PhoneToolGroupDef =>
  PHONE_TOOL_GROUPS.find((group) => group.id === id) ?? PHONE_TOOL_GROUPS[0];

/** Panel height clamps (CSS px). The floating inspector is sized from the
 * MEASURED content height (PhoneInspector publishes it through the UI store);
 * these bounds keep a degenerate measurement from collapsing the strip or
 * covering the whole preview. */
export const PHONE_PANEL_MIN_HEIGHT = 220;
export const PHONE_PANEL_MAX_HEIGHT = 850;
/** Fallback height fraction while nothing has been measured yet (first paint
 * of a group, before ResizeObserver reports). */
export const PHONE_PANEL_DEFAULT_RATIO = 0.38;
/** Collapsed state: rating row + group strip only. */
export const PHONE_PANEL_COLLAPSED_HEIGHT = 124;

/** Tool a group lands on when switched to: the first real parameter surface.
 * `auto` is a one-tap action chip, not a band ①② parameter tool — landing on
 * it shows an action button where the user expects a slider (the store's
 * cold-start default is 'exposure' for exactly this reason). */
export const defaultToolFor = (id: PhoneToolGroup): string => {
  const tools = getPhoneToolGroup(id).tools;
  return (tools.find((tool) => tool.kind !== 'auto') ?? tools[0]).id;
};

/** Sheet a tool opens, if any. Opening a sheet is event-driven: the tap
 * handlers call this and write `phoneSheet` in the same update. An effect
 * keyed on the tool object cannot work — the defs are module constants, so
 * the reference never changes (re-tapping the same chip would not re-open the
 * sheet) and it fires spuriously on mount (re-opening a sheet the user closed
 * the last time they were in the editor). */
export const sheetForTool = (group: PhoneToolGroup, toolId: string): PhoneSheet => {
  const tool = getPhoneToolGroup(group).tools.find((candidate) => candidate.id === toolId);
  return tool && tool.kind === 'sheet' ? tool.sheet : null;
};
