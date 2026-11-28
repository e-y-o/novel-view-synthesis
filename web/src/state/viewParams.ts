/** The current virtual camera settings (FOV; relief joins in T09). The panel (T10) writes it; coverage, limits and renders follow. */
import { signal } from "@preact/signals";
import { defaultView, type ViewParams } from "../camera";

export const viewParams = signal<ViewParams>(defaultView());
