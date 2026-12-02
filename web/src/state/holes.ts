/** "Show holes" toggle: hatch over what the generator will have to invent. Default off, remembered. */
import { signal } from "@preact/signals";

export const HOLES_KEY = "nvs.showHoles";

export function loadHolesSetting(storage: Pick<Storage, "getItem"> | null): boolean {
  try {
    return storage?.getItem(HOLES_KEY) === "1";
  } catch {
    return false; // storage blocked (private mode): the toggle still works for this visit
  }
}

export function saveHolesSetting(storage: Pick<Storage, "setItem"> | null, on: boolean): void {
  try {
    storage?.setItem(HOLES_KEY, on ? "1" : "0");
  } catch {
    /* ignore */
  }
}

const storage = (): Storage | null => {
  try {
    return typeof localStorage === "undefined" ? null : localStorage;
  } catch {
    return null;
  }
};

export const showHoles = signal(loadHolesSetting(storage()));

export function setShowHoles(on: boolean): void {
  showHoles.value = on;
  saveHolesSetting(storage(), on);
}

export const toggleHoles = (): void => setShowHoles(!showHoles.value);

/** What the overlay legend says, in the order it is drawn. */
export const HOLE_LEGEND = [
  { id: "invented", label: "Will be invented", hatch: "red, rising to the right" },
  { id: "outside", label: "Outside the photo", hatch: "blue, falling to the right" },
] as const;
