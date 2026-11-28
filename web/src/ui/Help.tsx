import { signal } from "@preact/signals";
import { useEffect } from "preact/hooks";
import { SHORTCUTS } from "./shortcuts";

export const helpOpen = signal(false);

/** `?` toggles a small, non-modal shortcuts list; Esc or the button closes it. */
export function Help() {
  useEffect(() => {
    const onKey = (e: KeyboardEvent): void => {
      const t = e.target as HTMLElement | null;
      if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT"))
        return;
      if (e.key === "?") helpOpen.value = !helpOpen.value;
      else if (e.key === "Escape" && helpOpen.value) helpOpen.value = false;
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  if (!helpOpen.value) return null;
  return (
    <div class="help" role="dialog" aria-label="Keyboard shortcuts" data-testid="help">
      <h2>Controls</h2>
      <dl>
        {SHORTCUTS.map((s) => (
          <div key={s.keys}>
            <dt>{s.keys}</dt>
            <dd>{s.action}</dd>
          </div>
        ))}
      </dl>
      <button type="button" class="btn" onClick={() => (helpOpen.value = false)}>
        Close
      </button>
    </div>
  );
}
