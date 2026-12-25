import { Theme } from '../types/settings';

export interface ThemeProps {
  cssVariables: any;
  id: Theme;
  name: string;
  splashImage: string;
}

export const THEMES: Array<ThemeProps> = [
  {
    id: Theme.Dark,
    name: 'settings.themes.dark',
    splashImage: '/splash-dark.jpg',
    cssVariables: {
      '--app-bg-primary': 'rgb(24, 24, 24)',
      '--app-bg-secondary': 'rgb(35, 35, 35)',
      '--app-surface': 'rgb(28, 28, 28)',
      '--app-surface-secondary': 'rgb(43, 43, 43)',
      '--app-card-active': 'rgb(43, 43, 43)',
      '--app-button-text': 'rgb(0, 0, 0)',
      '--app-text-primary': 'rgb(232, 234, 237)',
      '--app-text-secondary': 'rgb(158, 158, 158)',
      '--app-accent': 'rgb(255, 255, 255)',
      '--app-border-color': 'rgb(45, 45, 45)',
      '--app-hover-color': 'rgb(255, 255, 255)',
      '--app-menu-hover': 'rgb(24, 24, 24)',
      '--app-color-scheme': 'dark',
    },
  },
  {
    id: Theme.Light,
    name: 'settings.themes.light',
    splashImage: '/splash-light.jpg',
    cssVariables: {
      '--app-bg-primary': 'rgb(238, 238, 238)',
      '--app-bg-secondary': 'rgb(255, 255, 255)',
      '--app-surface': 'rgb(236, 236, 236)',
      '--app-surface-secondary': 'rgb(232, 232, 232)',
      '--app-card-active': 'rgb(250, 250, 250)',
      '--app-button-text': 'rgb(255, 255, 255)',
      '--app-text-primary': 'rgb(20, 20, 20)',
      '--app-text-secondary': 'rgb(90, 90, 90)',
      '--app-accent': 'rgb(176, 114, 80)',
      '--app-border-color': 'rgb(212, 212, 212)',
      '--app-hover-color': 'rgb(176, 114, 80)',
      '--app-menu-hover': 'rgb(220, 220, 220)',
      '--app-color-scheme': 'light',
    },
  },
  {
    id: Theme.Grey,
    name: 'settings.themes.grey',
    splashImage: '/splash-grey.jpg',
    cssVariables: {
      '--app-bg-primary': 'rgb(112, 112, 112)',
      '--app-bg-secondary': 'rgb(118, 118, 118)',
      '--app-surface': 'rgb(108, 108, 108)',
      '--app-surface-secondary': 'rgb(125, 125, 125)',
      '--app-card-active': 'rgb(133, 133, 133)',
      '--app-button-text': 'rgb(45, 45, 45)',
      '--app-text-primary': 'rgb(250, 250, 250)',
      '--app-text-secondary': 'rgb(200, 200, 200)',
      '--app-accent': 'rgb(220, 220, 220)',
      '--app-border-color': 'rgb(138, 138, 138)',
      '--app-hover-color': 'rgb(220, 220, 220)',
      '--app-menu-hover': 'rgb(124, 124, 124)',
      '--app-color-scheme': 'dark',
    },
  },
];

export const DEFAULT_THEME_ID = Theme.System;

export const systemThemeQuery = () => window.matchMedia('(prefers-color-scheme: light)');

// Theme.System has no cssVariables of its own; it resolves to Dark/Light from
// the OS color scheme (OHOS bridge event or prefers-color-scheme elsewhere).
export const resolveThemeId = (themeId: string | undefined | null, isSystemDark?: boolean | null): Theme => {
  if (themeId && themeId !== Theme.System) return themeId as Theme;
  const dark = typeof isSystemDark === 'boolean' ? isSystemDark : !systemThemeQuery().matches;
  return dark ? Theme.Dark : Theme.Light;
};

// Canonical light-appearance check for components that receive the RAW
// settings theme (which may be 'system'). Consumers used to hand-roll
// `theme === Theme.Light` id lists, which silently misclassified the DEFAULT
// 'system' theme as dark (white-on-light curve grid, faint histogram, wrong
// waveform polarity).
//
// Lightness is derived from the palette that will actually be applied, not
// from an id list: the Theme enum carries ids (snow/arctic/blue/sepia/
// muted-green) that THEMES has no palette for, and useAppInitialization then
// leaves the previously applied variables untouched — an id list would happily
// claim "light" for a palette that is not on screen.
const isLightColor = (color: string): boolean => {
  const match = /rgba?\(([^)]+)\)/.exec(color);
  if (!match) return false;
  const [r, g, b] = match[1].split(',').map((part) => Number(part.trim()) || 0);
  // >140 puts Light (245) on the light side and Grey (112, light-on-dark text)
  // plus Dark (24) on the dark side, matching the previous id-list behaviour.
  return 0.2126 * r + 0.7152 * g + 0.0722 * b > 140;
};

export const isLightThemeId = (themeId: string | undefined | null, isSystemDark: boolean | null): boolean => {
  const resolved = resolveThemeId(themeId ?? '', isSystemDark);
  const palette = THEMES.find((candidate) => candidate.id === resolved);
  if (palette) return isLightColor(String(palette.cssVariables['--app-bg-primary'] ?? ''));
  // No palette for this id: whatever is currently applied is what the user sees.
  if (typeof document !== 'undefined') {
    const applied = getComputedStyle(document.documentElement).getPropertyValue('--app-bg-primary');
    if (applied.trim()) return isLightColor(applied);
  }
  return false;
};
