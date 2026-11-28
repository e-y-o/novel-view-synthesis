import { signal } from "@preact/signals";

/** Non-blocking notices about the display: CPU rendering, a reset context. */
export const glNotice = signal<{ kind: "software" | "reset"; text: string } | null>(null);
let softwareDismissed = false;

export const SOFTWARE_TEXT =
  "Your browser is rendering with the CPU; the preview will be slow. Enable hardware acceleration.";
export const RESET_TEXT = "Display was reset. The preview was restored with your camera unchanged.";

export function showSoftwareNotice(): void {
  if (!softwareDismissed) glNotice.value = { kind: "software", text: SOFTWARE_TEXT };
}
export function showResetNotice(): void {
  glNotice.value = { kind: "reset", text: RESET_TEXT };
}
export function clearGlNotice(): void {
  glNotice.value = null;
}

export function GlNotice() {
  const n = glNotice.value;
  if (!n) return null;
  return (
    <div class="banner info gl-notice" role="status" data-testid={`gl-notice-${n.kind}`}>
      <div class="banner-text">
        <span>{n.text}</span>
      </div>
      <div class="banner-actions">
        <button
          type="button"
          class="btn"
          onClick={() => {
            if (n.kind === "software") softwareDismissed = true;
            glNotice.value = null;
          }}
        >
          Dismiss
        </button>
      </div>
    </div>
  );
}
