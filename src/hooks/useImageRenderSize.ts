import { useState, useLayoutEffect } from 'react';

export interface ImageDimensions {
  height: number;
  width: number;
}

export interface RenderSize {
  containerHeight: number;
  containerWidth: number;
  height: number;
  offsetX: number;
  offsetY: number;
  scale: number;
  width: number;
}

const DEFAULT_SIZE: RenderSize = {
  width: 0,
  height: 0,
  scale: 1,
  offsetX: 0,
  offsetY: 0,
  containerWidth: 0,
  containerHeight: 0,
};

export type CanvasVerticalAlign = 'center' | 'top';

/**
 * Vertical offset of a `contentHeight` box inside a `containerHeight` viewport.
 * Single source of truth for the anchor: the fitted preview, the crop-view
 * preview layer and the crop frame rect must all agree, or the crop frame
 * visibly floats off the image it is supposed to frame.
 */
export const getVerticalOffset = (
  containerHeight: number,
  contentHeight: number,
  verticalAlign: CanvasVerticalAlign,
): number => (verticalAlign === 'top' ? 0 : (containerHeight - contentHeight) / 2);

const resolveFitOptions = (
  verticalAlignOrFitFrame: CanvasVerticalAlign | ImageDimensions | null | undefined,
  fitFrameOrVerticalAlign: CanvasVerticalAlign | ImageDimensions | null | undefined,
): { verticalAlign: CanvasVerticalAlign; fitFrame: ImageDimensions | null } => {
  const verticalAlign =
    typeof verticalAlignOrFitFrame === 'string'
      ? verticalAlignOrFitFrame
      : typeof fitFrameOrVerticalAlign === 'string'
        ? fitFrameOrVerticalAlign
        : 'center';
  const fitFrame =
    typeof verticalAlignOrFitFrame === 'string'
      ? ((fitFrameOrVerticalAlign as ImageDimensions | null | undefined) ?? null)
      : (verticalAlignOrFitFrame ?? null);
  return { verticalAlign, fitFrame };
};

export const getFitRenderSize = (
  containerWidth: number,
  containerHeight: number,
  imgWidth: number,
  imgHeight: number,
  verticalAlignOrFitFrame: CanvasVerticalAlign | ImageDimensions | null = 'center',
  fitFrameOrVerticalAlign?: ImageDimensions | CanvasVerticalAlign | null,
): RenderSize => {
  const { verticalAlign, fitFrame } = resolveFitOptions(verticalAlignOrFitFrame, fitFrameOrVerticalAlign);

  if (fitFrame) {
    const scale = Math.min(containerWidth / fitFrame.width, containerHeight / fitFrame.height);
    const width = imgWidth * scale;
    const height = imgHeight * scale;
    return {
      width,
      height,
      scale,
      offsetX: (containerWidth - width) / 2,
      offsetY: getVerticalOffset(containerHeight, height, verticalAlign),
      containerWidth,
      containerHeight,
    };
  }

  const imageAspectRatio = imgWidth / imgHeight;
  const containerAspectRatio = containerWidth / containerHeight;

  let width, height;
  if (imageAspectRatio > containerAspectRatio) {
    width = containerWidth;
    height = containerWidth / imageAspectRatio;
  } else {
    height = containerHeight;
    width = containerHeight * imageAspectRatio;
  }

  const offsetX = (containerWidth - width) / 2;
  // 'top' anchors the fitted image to the container's top edge instead of
  // centring it. Tall/narrow viewports (phone portrait) leave a large band
  // under a landscape photo when centred; anchoring top keeps the preview next
  // to the toolbar while the container stays full height, so pinch-zoom and
  // pan still have the whole viewport to work with. Everything downstream
  // (transform bounds, mask/crop overlays, ROI) reads offsetY, so this single
  // value keeps the whole pipeline consistent.
  const offsetY = getVerticalOffset(containerHeight, height, verticalAlign);

  return { width, height, scale: width / imgWidth, offsetX, offsetY, containerWidth, containerHeight };
};

export const useImageRenderSize = (
  containerRef: React.RefObject<HTMLElement | null>,
  imageDimensions: ImageDimensions | null,
  verticalAlignOrFitFrame: CanvasVerticalAlign | ImageDimensions | null = 'center',
  fitFrameOrVerticalAlign?: ImageDimensions | CanvasVerticalAlign | null,
) => {
  const [renderSize, setRenderSize] = useState<RenderSize>(DEFAULT_SIZE);
  const imgWidth = imageDimensions?.width;
  const imgHeight = imageDimensions?.height;
  const { verticalAlign, fitFrame } = resolveFitOptions(verticalAlignOrFitFrame, fitFrameOrVerticalAlign);
  const frameWidth = fitFrame?.width;
  const frameHeight = fitFrame?.height;

  useLayoutEffect(() => {
    const container = containerRef.current;

    if (!container || !imgWidth || !imgHeight) {
      setRenderSize(DEFAULT_SIZE);
      return;
    }

    const updateSize = () => {
      setRenderSize(
        getFitRenderSize(
          container.clientWidth,
          container.clientHeight,
          imgWidth,
          imgHeight,
          verticalAlign,
          frameWidth && frameHeight ? { width: frameWidth, height: frameHeight } : null,
        ),
      );
    };

    updateSize();

    const resizeObserver = new ResizeObserver(() => {
      updateSize();
    });

    resizeObserver.observe(container);

    return () => resizeObserver.disconnect();
  }, [containerRef, imgWidth, imgHeight, verticalAlign, frameWidth, frameHeight]);

  return renderSize;
};
