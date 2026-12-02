import { Mask } from '../types/masks';
import type { AiPatch } from './adjustments';

/** Patch sub-mask types that carry exactly one sub-mask which IS the patch
 * (clone/heal/liquify/retouch): the desktop panel hides the component list
 * for them and the phone sheets target the single sub-mask directly.
 * Lives in utils (not AIPanel) so phone consumers do not statically pull the
 * whole desktop AI panel into their chunk graph (2026-12-03 bundle split). */
export const STANDALONE_MASK_TYPES: Mask[] = [Mask.Clone, Mask.Heal, Mask.Liquify, Mask.Retouch];

export const isStandaloneMask = (type?: Mask): boolean => Boolean(type && STANDALONE_MASK_TYPES.includes(type));

export const isStandaloneContainer = (container?: AiPatch | null): boolean =>
  Boolean(container?.subMasks?.length === 1 && isStandaloneMask(container.subMasks[0].type));
