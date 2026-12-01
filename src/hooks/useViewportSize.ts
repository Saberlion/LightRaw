import { useEffect, useState } from 'react';

export interface ViewportSize {
  width: number;
  height: number;
}

const readViewport = (): ViewportSize => {
  if (typeof window === 'undefined') return { width: 0, height: 0 };
  // visualViewport is the authoritative source on mobile webviews: it shrinks
  // when the soft keyboard shows and excludes the browser/OS chrome, which
  // window.innerHeight does not on every platform. Falling back keeps desktop
  // and any webview without the API working.
  return {
    width: Math.round(window.visualViewport?.width ?? window.innerWidth),
    height: Math.round(window.visualViewport?.height ?? window.innerHeight),
  };
};

/**
 * Viewport size in CSS px, shared by every layout that reserves space against
 * the visible viewport (App's compact panel height, EditorView's canvas
 * height). Both used to track their own source — App via visualViewport,
 * EditorView via window.innerHeight — which disagree on OHOS whenever the soft
 * keyboard or the navigation bar is involved, so the panel and the canvas
 * drifted apart. One hook, one source of truth.
 */
export function useViewportSize(): ViewportSize {
  const [size, setSize] = useState<ViewportSize>(readViewport);

  useEffect(() => {
    const update = () =>
      setSize((prev) => {
        const next = readViewport();
        return next.width === prev.width && next.height === prev.height ? prev : next;
      });

    const visual = window.visualViewport;
    if (visual) {
      visual.addEventListener('resize', update);
      // visualViewport also fires scroll when the layout viewport stays put but
      // the visual one pans (keyboard); height changes surface there too.
      visual.addEventListener('scroll', update);
    }
    window.addEventListener('resize', update);
    window.addEventListener('orientationchange', update);

    return () => {
      if (visual) {
        visual.removeEventListener('resize', update);
        visual.removeEventListener('scroll', update);
      }
      window.removeEventListener('resize', update);
      window.removeEventListener('orientationchange', update);
    };
  }, []);

  return size;
}
