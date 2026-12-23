// Semantic gradient tracks for the phone inspector's single-parameter slider
// (docs/porting/HARMONYOS_PHONE_UI_P2.md §3.4). Phone-owned visual assets only: the
// gradients mirror the bidirectional-parameter semantics of the shared
// `trackClassName` usages in the desktop color panel, but nothing shared is
// modified. Keys are tool ids from `../groups`.
export const PHONE_SLIDER_TRACKS: Record<string, string> = {
  // Cool -> neutral -> warm (relative and Kelvin temperature axes).
  temperature: 'bg-[linear-gradient(to_right,#4e7fd0_0%,#c8cdd2_50%,#e9a04a_100%)]',
  // Green -> neutral -> magenta (tint axis).
  tint: 'bg-[linear-gradient(to_right,#3fa65b_0%,#c8cdd2_50%,#c64fa6_100%)]',
};
