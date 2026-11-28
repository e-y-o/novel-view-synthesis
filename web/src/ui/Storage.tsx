import { useEffect, useState } from "preact/hooks";
import { clearCache, getCacheStatus, type CacheStatus } from "../api/sessions";

export const formatBytes = (n: number): string =>
  n >= 1e9
    ? `${(n / 1e9).toFixed(1)} GB`
    : n >= 1e6
      ? `${(n / 1e6).toFixed(0)} MB`
      : `${Math.round(n / 1e3)} kB`;

/** Depth cache size and a "Clear cache" button. Clearing only removes saved depth; photos stay and recompute it. */
export function Storage() {
  const [status, setStatus] = useState<CacheStatus | null>(null);
  useEffect(() => {
    void getCacheStatus().then(setStatus, () => undefined);
  }, []);
  if (!status) return null;
  return (
    <section class="storage" aria-label="Storage">
      <h2>Storage</h2>
      <p class="small muted" data-testid="cache-size">
        Saved depth: {formatBytes(status.bytes)} of {formatBytes(status.max_bytes)} (
        {status.entries} photos)
      </p>
      <button
        type="button"
        class="btn"
        onClick={() => void clearCache().then(setStatus, () => undefined)}
        title="Removes the saved depth of all photos. Your photos stay; their depth is recomputed (about 2 s) when you open them."
        data-testid="clear-cache"
      >
        Clear cache
      </button>
    </section>
  );
}
