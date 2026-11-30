import {
  Aperture,
  Crop,
  FileInput,
  Info,
  Layers,
  Paintbrush,
  Palette,
  Sparkles,
  Spline,
  Sun,
  SwatchBook,
  type LucideIcon,
} from 'lucide-react';
import type { ParseKeys } from 'i18next';

import { Panel, PhoneToolGroup } from '../../../types/ui';
import { Adjustments } from '../../../utils/adjustments';

// Phone inspector group + tool definitions (docs/HARMONYOS_PHONE_UI_P2.md
// 搂3.3). Ranges are mirrored from the desktop adjustment components
// (Basic/Color/Details/Effects) 鈥?the shared components stay untouched, so
// the constants are duplicated here on purpose; any desktop range change
// must be mirrored (same trade-off as the standalone export sheet, 搂8.3).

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
}

export interface PhoneWbTool {
  kind: 'wb';
  id: string;
  labelKey: ParseKeys;
}

export interface PhoneSectionTool {
  kind: 'section';
  id: string;
  labelKey: ParseKeys;
  /** Renders the shared adjustment section (transitionally inline). */
  section: 'color' | 'details' | 'effects' | 'curves';
}

export interface PhonePanelTool {
  kind: 'panel';
  id: string;
  labelKey: ParseKeys;
  panel: Panel;
}

export interface PhoneSheetTool {
  kind: 'sheet';
  id: string;
  labelKey: ParseKeys;
  /** Bottom sheet opened when the tool is selected (P2 §4). */
  sheet: 'hsl' | 'grading' | 'photoInfo' | 'export';
}

export interface PhoneMasksTool {
  kind: 'masks';
  id: string;
  labelKey: ParseKeys;
}

export type PhoneTool =
  | PhoneSliderTool
  | PhoneWbTool
  | PhoneSectionTool
  | PhonePanelTool
  | PhoneSheetTool
  | PhoneMasksTool;

export interface PhoneToolGroupDef {
  id: PhoneToolGroup;
  labelKey: ParseKeys;
  icon: LucideIcon;
  tools: PhoneTool[];
}

export const PHONE_TOOL_GROUPS: PhoneToolGroupDef[] = [
  {
    id: 'light',
    labelKey: 'editor.adjustments.sections.basic',
    icon: Sun,
    tools: [
      {
        kind: 'slider',
        id: 'exposure',
        labelKey: 'adjustments.basic.exposure',
        key: 'exposure',
        min: -5,
        max: 5,
        step: 0.01,
      },
      {
        kind: 'slider',
        id: 'contrast',
        labelKey: 'adjustments.basic.contrast',
        key: 'contrast',
        min: -100,
        max: 100,
        step: 1,
      },
      {
        kind: 'slider',
        id: 'highlights',
        labelKey: 'adjustments.basic.highlights',
        key: 'highlights',
        min: -100,
        max: 100,
        step: 1,
      },
      {
        kind: 'slider',
        id: 'shadows',
        labelKey: 'adjustments.basic.shadows',
        key: 'shadows',
        min: -100,
        max: 100,
        step: 1,
      },
      {
        kind: 'slider',
        id: 'whites',
        labelKey: 'adjustments.basic.whites',
        key: 'whites',
        min: -100,
        max: 100,
        step: 1,
      },
      {
        kind: 'slider',
        id: 'blacks',
        labelKey: 'adjustments.basic.blacks',
        key: 'blacks',
        min: -100,
        max: 100,
        step: 1,
      },
      {
        kind: 'slider',
        id: 'brightness',
        labelKey: 'adjustments.basic.brightness',
        key: 'brightness',
        min: -5,
        max: 5,
        step: 0.01,
      },
    ],
  },
  {
    id: 'color',
    labelKey: 'editor.adjustments.sections.color',
    icon: Palette,
    tools: [
      { kind: 'wb', id: 'wb', labelKey: 'adjustments.color.whiteBalance' },
      {
        kind: 'slider',
        id: 'vibrance',
        labelKey: 'adjustments.color.vibrance',
        key: 'vibrance',
        min: -100,
        max: 100,
        step: 1,
      },
      {
        kind: 'slider',
        id: 'saturation',
        labelKey: 'adjustments.color.saturation',
        key: 'saturation',
        min: -100,
        max: 100,
        step: 1,
      },
      { kind: 'slider', id: 'hue', labelKey: 'adjustments.color.hue', key: 'hue', min: -180, max: 180, step: 1 },
      { kind: 'sheet', id: 'hsl', labelKey: 'adjustments.color.colorMixer', sheet: 'hsl' },
      { kind: 'sheet', id: 'grading', labelKey: 'adjustments.color.colorGrading', sheet: 'grading' },
      { kind: 'section', id: 'color-all', labelKey: 'phone.inspector.moreTools', section: 'color' },
    ],
  },
  {
    id: 'detail',
    labelKey: 'editor.adjustments.sections.details',
    icon: Aperture,
    tools: [
      {
        kind: 'slider',
        id: 'clarity',
        labelKey: 'adjustments.details.clarity',
        key: 'clarity',
        min: -100,
        max: 100,
        step: 1,
      },
      {
        kind: 'slider',
        id: 'dehaze',
        labelKey: 'adjustments.details.dehaze',
        key: 'dehaze',
        min: -100,
        max: 100,
        step: 1,
      },
      {
        kind: 'slider',
        id: 'structure',
        labelKey: 'adjustments.details.structure',
        key: 'structure',
        min: -100,
        max: 100,
        step: 1,
      },
      {
        kind: 'slider',
        id: 'sharpness',
        labelKey: 'adjustments.details.sharpness',
        key: 'sharpness',
        min: -100,
        max: 100,
        step: 1,
      },
      { kind: 'section', id: 'details-all', labelKey: 'phone.inspector.moreTools', section: 'details' },
    ],
  },
  {
    id: 'effect',
    labelKey: 'editor.adjustments.sections.effects',
    icon: Sparkles,
    tools: [
      {
        kind: 'slider',
        id: 'glow',
        labelKey: 'adjustments.effects.glow',
        key: 'glowAmount',
        min: 0,
        max: 100,
        step: 1,
      },
      {
        kind: 'slider',
        id: 'halation',
        labelKey: 'adjustments.effects.halation',
        key: 'halationAmount',
        min: 0,
        max: 100,
        step: 1,
      },
      {
        kind: 'slider',
        id: 'flare',
        labelKey: 'adjustments.effects.lightFlares',
        key: 'flareAmount',
        min: 0,
        max: 100,
        step: 1,
      },
      {
        kind: 'slider',
        id: 'grain',
        labelKey: 'adjustments.effects.grain',
        key: 'grainAmount',
        min: 0,
        max: 100,
        step: 1,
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
      },
      { kind: 'section', id: 'effects-all', labelKey: 'phone.inspector.moreTools', section: 'effects' },
    ],
  },
  {
    id: 'curve',
    labelKey: 'editor.adjustments.sections.curves',
    icon: Spline,
    tools: [{ kind: 'section', id: 'curves', labelKey: 'editor.adjustments.sections.curves', section: 'curves' }],
  },
  {
    id: 'preset',
    labelKey: 'editor.switcher.tooltips.presets',
    icon: SwatchBook,
    tools: [{ kind: 'panel', id: 'presets', labelKey: 'editor.switcher.tooltips.presets', panel: Panel.Presets }],
  },
  {
    id: 'mask',
    labelKey: 'editor.switcher.tooltips.masks',
    icon: Layers,
    tools: [{ kind: 'masks', id: 'masks', labelKey: 'editor.switcher.tooltips.masks' }],
  },
  {
    id: 'crop',
    labelKey: 'editor.switcher.tooltips.crop',
    icon: Crop,
    tools: [{ kind: 'panel', id: 'crop', labelKey: 'editor.switcher.tooltips.crop', panel: Panel.Crop }],
  },
  {
    id: 'info',
    labelKey: 'editor.switcher.tooltips.info',
    icon: Info,
    tools: [{ kind: 'sheet', id: 'info', labelKey: 'editor.switcher.tooltips.info', sheet: 'photoInfo' }],
  },
  {
    id: 'ai',
    labelKey: 'editor.switcher.tooltips.inpaint',
    icon: Paintbrush,
    tools: [{ kind: 'panel', id: 'ai', labelKey: 'editor.switcher.tooltips.inpaint', panel: Panel.Ai }],
  },
  {
    id: 'export',
    labelKey: 'editor.switcher.tooltips.export',
    icon: FileInput,
    tools: [{ kind: 'sheet', id: 'export', labelKey: 'editor.switcher.tooltips.export', sheet: 'export' }],
  },
];

export const getPhoneToolGroup = (id: PhoneToolGroup): PhoneToolGroupDef =>
  PHONE_TOOL_GROUPS.find((group) => group.id === id) ?? PHONE_TOOL_GROUPS[0];

/** Tool remembered per group switch: falls back to the group's first tool. */
export const defaultToolFor = (id: PhoneToolGroup): string => getPhoneToolGroup(id).tools[0].id;
