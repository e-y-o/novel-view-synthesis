/**
 * Sessions made before M3 (or with an older layer version) have no background layer: ask the server to build it
 * and attach it to the live renderer once it is ready. Never shows an error: the viewer works without the layer.
 */
import { fetchBackground, type PreviewMeta } from "../gl/assets";
import type { BackgroundLayerAssets } from "../gl";
import { getBackgroundState, requestBackground, type BackgroundState } from "../api/sessions";

export interface BackfillDeps {
  request: (id: string) => Promise<{ state: string }>;
  state: (id: string) => Promise<BackgroundState>;
  fetchLayer: (baseUrl: string, meta: PreviewMeta) => Promise<BackgroundLayerAssets | null>;
  sleep: (ms: number) => Promise<void>;
}

const DEFAULT_DEPS: BackfillDeps = {
  request: requestBackground,
  state: getBackgroundState,
  fetchLayer: (baseUrl, meta) => fetchBackground(baseUrl, meta),
  sleep: (ms) => new Promise((r) => setTimeout(r, ms)),
};

export const BACKFILL_POLL_MS = 1000;
export const BACKFILL_MAX_POLLS = 120;

/**
 * Request, wait for and fetch the layer. `meta` is re-read from the server once the state is `ready` (the one the
 * viewer holds predates the layer). Resolves with the layer or `null` (failed, timed out, cancelled).
 * `isCancelled` lets the caller stop polling when the viewer is gone.
 */
export async function backfillBackground(
  id: string,
  assetsBase: string,
  loadMeta: () => Promise<PreviewMeta>,
  isCancelled: () => boolean,
  deps: BackfillDeps = DEFAULT_DEPS,
): Promise<BackgroundLayerAssets | null> {
  try {
    await deps.request(id);
    for (let i = 0; i < BACKFILL_MAX_POLLS; i += 1) {
      if (isCancelled()) return null;
      const state = await deps.state(id);
      if (state === "ready") {
        const meta = await loadMeta();
        return isCancelled() ? null : await deps.fetchLayer(assetsBase, meta);
      }
      if (state === "failed") return null;
      await deps.sleep(BACKFILL_POLL_MS);
    }
  } catch (e) {
    console.warn("background backfill failed; keeping the flat backdrop:", e);
  }
  return null;
}
