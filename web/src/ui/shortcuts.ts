/** One source of truth for the controls list: the `?` help and (checked by a test) the README table. */
export const SHORTCUTS: { keys: string; action: string }[] = [
  { keys: "Drag", action: "Orbit around the pivot" },
  { keys: "Right-drag / Shift-drag", action: "Pan" },
  { keys: "Scroll / pinch", action: "Dolly" },
  { keys: "Arrow keys", action: "Orbit (the preview must be focused)" },
  { keys: "+ / -", action: "Dolly in / out" },
  { keys: "Double-click / 0 / Home", action: "Reset the view" },
  { keys: "P / Alt + double-click", action: "Pick the pivot" },
  { keys: "H", action: "Show or hide the holes overlay" },
  { keys: "Enter", action: "Render at full resolution" },
  { keys: "G", action: "Generate: fill the missing areas" },
  { keys: "Esc", action: "Cancel a running generation" },
  { keys: "Space (hold)", action: "Compare with the last render" },
  { keys: "Home (on a slider)", action: "Reset the slider" },
  { keys: "?", action: "This list" },
];
