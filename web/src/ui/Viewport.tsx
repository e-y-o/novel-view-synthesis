import { effect, signal, untracked } from "@preact/signals";
import { useEffect, useRef, useState } from "preact/hooks";
import {
  CameraController,
  attachControllerInput,
  medianDepthAround,
  type OrbitParams,
} from "../camera";
import { assetUrl, getSession } from "../api/sessions";
import { backfillBackground } from "../state/background";
import { PreviewRenderer, RendererUnsupportedError, fetchAssets } from "../gl";
import { showError } from "../state/session";
import { holdCompare, renderState, showResult, startRender } from "../state/render";
import { generating, outcome as genOutcome, startGenerate } from "../state/infill";
import { orbitKeyOf } from "./GeneratePanel";
import { showHoles, toggleHoles } from "../state/holes";
import { ViewerLogic } from "../state/viewer";
import { viewParams } from "../state/viewParams";
import { pivotForRelief } from "../camera";
import { GlNotice, clearGlNotice, showResetNotice, showSoftwareNotice } from "./GlNotice";

/** The live controller and pose, for the panel (reset button, pose readout, pick toggle). */
export const controllerSignal = signal<CameraController | null>(null);
export const poseSignal = signal<OrbitParams | null>(null);
export const pickModeSignal = signal(false);
/** Where the last pivot was picked (CSS pixels in the canvas), for the fading ring. */
export const pivotMarker = signal<{ x: number; y: number; n: number } | null>(null);
let markerCount = 0;

interface Props {
  id: string;
  /** Original file name, for the download name. */
  filename: string;
  /** Mesh columns: 512 = 1×, 1024 = 2×. The renderer is rebuilt when it changes. */
  meshCols: number;
}

/**
 * The 3D preview: renderer + controller on one canvas. Owns every resource it creates and frees them when the
 * session or the quality changes or the component unmounts.
 */
export function Viewport({ id, filename, meshCols }: Props) {
  const nameRef = useRef(filename);
  nameRef.current = filename;
  const filenameOf = (): string => nameRef.current;
  const canvas = useRef<HTMLCanvasElement>(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    const el = canvas.current;
    if (!el) return;
    let cancelled = false;
    let renderer: PreviewRenderer | null = null;
    let controller: CameraController | null = null;
    let logic: ViewerLogic | null = null;
    let keyCleanup: (() => void) | null = null;
    let detach: (() => void) | null = null;
    let observer: ResizeObserver | null = null;
    let stopHoles: (() => void) | null = null;
    let stopView: (() => void) | null = null;
    let stopLock: (() => void) | null = null;
    setReady(false);

    (async () => {
      try {
        renderer = new PreviewRenderer(el, {
          meshCols,
          debug: new URLSearchParams(location.search).has("gpu"), // GPU timer queries (benchmarks)
        });
        if (renderer.capabilities.software) showSoftwareNotice();
        renderer.setContextListener((state) => {
          if (state === "restored") showResetNotice();
        });
        const assets = await fetchAssets(assetUrl(id, "").replace(/\/$/, ""));
        if (cancelled) return;
        await renderer.loadAssets(assets);
        const r = renderer;
        const sync = (): void => {
          const fit = r.layout;
          if (fit && controller) {
            controller.setViewport(el.width, assets.meta.f_px_preview * fit.scale);
          }
        };
        controller = new CameraController({
          pivotZ: assets.meta.pivot_z,
          onChange: (orbit, camera) => {
            poseSignal.value = orbit;
            r.setCamera(camera); // requests one draw
            logic?.onChange(orbit, camera);
          },
          onCommit: (orbit) => void logic?.onCommit(orbit),
          onPivotPicked: (x, y) => {
            const k = el.clientWidth ? el.width / el.clientWidth : 1;
            markerCount += 1;
            const n = markerCount;
            pivotMarker.value = { x: x / k, y: y / k, n };
            window.setTimeout(() => {
              if (pivotMarker.value?.n === n) pivotMarker.value = null;
            }, 800);
          },
          onPickMode: (on) => {
            pickModeSignal.value = on;
            el.style.cursor = on ? "crosshair" : "grab";
          },
          depthAt: (x, y) => {
            const p = r.canvasToImage(x, y);
            return p
              ? medianDepthAround(
                  assets.depth,
                  assets.sky,
                  assets.meta.preview_width,
                  assets.meta.preview_height,
                  p[0],
                  p[1],
                )
              : null;
          },
        });
        logic = new ViewerLogic(id, controller);
        detach = attachControllerInput(controller, el);
        // Enter renders the current view; Space held compares with the last result (no scrolling).
        const c = controller;
        const onKeyDown = (e: KeyboardEvent): void => {
          if (e.ctrlKey || e.metaKey || e.altKey) return;
          if (generating.value) return; // locked while generating (Esc is handled by the panel)
          if ((e.key === "h" || e.key === "H") && !e.repeat) {
            e.preventDefault();
            toggleHoles();
          } else if ((e.key === "g" || e.key === "G") && !e.repeat) {
            e.preventDefault();
            void startGenerate(id, c.camera, c.orbit, filenameOf(), orbitKeyOf(c.orbit));
          } else if (e.key === "Enter" && !e.repeat) {
            e.preventDefault();
            void startRender(id, c.camera, c.orbit, filenameOf());
          } else if (e.key === " " && (renderState.value.outcome || genOutcome.value)) {
            e.preventDefault();
            holdCompare.value = true;
          }
        };
        const onKeyUp = (e: KeyboardEvent): void => {
          if (e.key === " ") holdCompare.value = false;
        };
        const onBlur = (): void => {
          holdCompare.value = false;
        };
        const onDown = (): void => r.setInteracting(true);
        const onUp = (): void => r.setInteracting(false);
        el.addEventListener("pointerdown", onDown);
        window.addEventListener("pointerup", onUp);
        window.addEventListener("pointercancel", onUp);
        el.addEventListener("keydown", onKeyDown);
        el.addEventListener("keyup", onKeyUp);
        el.addEventListener("blur", onBlur);
        keyCleanup = () => {
          el.removeEventListener("pointerdown", onDown);
          window.removeEventListener("pointerup", onUp);
          window.removeEventListener("pointercancel", onUp);
          el.removeEventListener("keydown", onKeyDown);
          el.removeEventListener("keyup", onKeyUp);
          el.removeEventListener("blur", onBlur);
          holdCompare.value = false;
        };
        // the camera is locked while a generation runs: no pointer, no keys, no focus
        stopLock = effect(() => {
          const locked = generating.value;
          el.inert = locked;
          if (locked && document.activeElement === el) el.blur();
        });
        // the hatch is hidden while a rendered result covers the viewport
        stopHoles = effect(() => {
          const resultShown =
            Boolean(renderState.value.outcome) && (showResult.value || holdCompare.value);
          r.setOptions({ showHoles: showHoles.value && !resultShown });
        });
        // virtual camera settings (FOV, relief): renderer options, orbit pivot map, coverage and limits follow
        const pivotRef = assets.meta.pivot_z;
        let firstView = true; // the viewer logic already probes at creation
        stopView = effect(() => {
          const v = viewParams.value; // the only tracked read: everything below must not subscribe
          untracked(() => {
            r.setOptions({ fScale: v.fScale, relief: v.relief });
            controller?.setPivotMap(
              v.relief === 1 ? null : (z) => pivotForRelief(z, pivotRef, v.relief),
            );
            if (firstView) firstView = false;
            else logic?.viewChanged();
          });
        });
        observer = new ResizeObserver(() => {
          r.resize();
          sync();
        });
        observer.observe(el);
        r.resize();
        sync();
        r.setCamera(controller.camera);
        if (new URLSearchParams(location.search).has("e2e")) {
          // Test hook (browser tests only, opt-in by URL): lets them drive and read the live viewer.
          (window as unknown as { __nvs?: unknown }).__nvs = {
            renderer: r,
            controller,
            canvas: el,
          };
        }
        if (!assets.background) {
          // an M2-era session: build the layer on the server and attach it when ready (no banner either way)
          void backfillBackground(
            id,
            assetUrl(id, "").replace(/\/$/, ""),
            async () => {
              const detail = await getSession(id);
              if (!detail.meta) throw new Error("session has no meta");
              return detail.meta;
            },
            () => cancelled,
          ).then((layer) => {
            if (layer && !cancelled) r.setBackground(layer);
          });
        }
        controllerSignal.value = controller;
        poseSignal.value = controller.orbit;
        pickModeSignal.value = false;
        setReady(true);
      } catch (e) {
        if (cancelled) return;
        if (e instanceof RendererUnsupportedError) showError("webgl_unsupported", 0, e.message, id);
        else showError("preview_failed", 0, e instanceof Error ? e.message : String(e), id);
      }
    })();

    return () => {
      cancelled = true;
      stopHoles?.();
      stopView?.();
      stopLock?.();
      detach?.();
      keyCleanup?.();
      delete (window as unknown as { __nvs?: unknown }).__nvs;
      logic?.dispose();
      observer?.disconnect();
      controller?.dispose();
      renderer?.dispose();
      controllerSignal.value = null;
      poseSignal.value = null;
      clearGlNotice();
    };
  }, [id, meshCols]);

  return (
    <>
      <canvas
        ref={canvas}
        class={`viewport-canvas${ready ? " ready" : ""}`}
        role="application"
        aria-roledescription="3D preview"
        aria-label="3D preview of your photo. Drag to orbit, scroll to zoom, double-click to reset, arrow keys to orbit."
      />
      <GlNotice />
      {pivotMarker.value && (
        <span
          class="pivot-marker"
          style={{ left: `${pivotMarker.value.x}px`, top: `${pivotMarker.value.y}px` }}
          data-testid="pivot-marker"
          aria-hidden="true"
        />
      )}
    </>
  );
}
