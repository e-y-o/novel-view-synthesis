import { useState } from "preact/hooks";
import type { PreviewMeta } from "../gl/assets";
import { applyFocalLength, view } from "../state/session";
import { checkFocalMm, currentMm, horizontalFovDeg, sourceText } from "./focal";

/** The focal-length chip as a button with a small popover: value and source, a field in mm, Apply and Reset. */
export function FocalPopover({ meta }: { meta: PreviewMeta }) {
  const [open, setOpen] = useState(false);
  const mm = currentMm(meta.f_px_source, meta.width, meta.height);
  const [text, setText] = useState(String(mm));
  const error = checkFocalMm(text);
  const fov = error ? null : horizontalFovDeg(Number(text), meta.width, meta.height);
  const id = view.value.id;
  const overridden = meta.intrinsics.source === "override";
  const apply = (): void => {
    if (error || !id) return;
    setOpen(false);
    void applyFocalLength(id, { focal_35mm: Number(text) });
  };
  const reset = (): void => {
    if (!id) return;
    setOpen(false);
    void applyFocalLength(id, { reset: true });
  };
  return (
    <span class="focal">
      <button
        type="button"
        class="btn chip-button"
        aria-expanded={open}
        aria-controls="focal-pop"
        onClick={() => {
          setText(String(mm));
          setOpen(!open);
        }}
        data-testid="focal-button"
      >
        Focal length
      </button>
      {open && (
        <div
          id="focal-pop"
          class="popover"
          role="group"
          aria-label="Focal length"
          data-testid="focal-pop"
          onKeyDown={(e) => {
            if (e.key === "Escape") setOpen(false);
          }}
        >
          <p class="small">
            Now {mm} mm equivalent, {sourceText(meta.intrinsics.source, meta.intrinsics.assumed)}.
          </p>
          <label class="field">
            <span>35 mm equivalent (mm)</span>
            <input
              type="number"
              min={8}
              max={1200}
              step="any"
              value={text}
              onInput={(e) => setText(e.currentTarget.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") apply();
              }}
              aria-invalid={error !== null}
              aria-describedby="focal-help"
              data-testid="focal-input"
            />
          </label>
          <p id="focal-help" class="small muted" data-testid="focal-help">
            {error ??
              `Horizontal field of view ${fov?.toFixed(1)}°. The photo is analysed again (about 2 s).`}
          </p>
          <div class="row">
            <button
              type="button"
              class="btn primary"
              disabled={error !== null}
              onClick={apply}
              data-testid="focal-apply"
            >
              Apply
            </button>
            <button
              type="button"
              class="btn"
              disabled={!overridden}
              onClick={reset}
              data-testid="focal-reset"
            >
              Reset to EXIF / estimate
            </button>
          </div>
        </div>
      )}
    </span>
  );
}
