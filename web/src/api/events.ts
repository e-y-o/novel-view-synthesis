/** WebSocket event stream (`/api/events`, `/api/sessions/<id>/events`) with automatic reconnect. */

export type ServerEvent =
  | {
      type: "status";
      worker: "starting" | "ready" | "error";
      detail: string;
      /** Infill worker: `off` (idle exit or not started), `starting`, `ready` (model resident), `busy`. */
      infill?: "off" | "starting" | "ready" | "busy";
    }
  | { type: "analyze.progress"; session: string; phase: string; pct: number }
  | { type: "ready"; session: string }
  | { type: "background.ready"; session: string }
  | { type: "background.failed"; session: string; code: string }
  | { type: "infill.queued"; session: string; job: string }
  | {
      type: "infill.progress";
      session: string;
      job: string;
      stage: "compose" | "plan" | "load_model" | "crop" | "save";
      pct?: number;
      crop?: number;
      crops?: number;
      step?: number;
      steps?: number;
      eta_s?: number;
      /** Set while the out-of-memory ladder or the pre-flight check does something. */
      note?: string;
      est_s?: number;
      warnings?: string[];
      /** Plan stage: the output size and the stand-in image (available from here on). */
      size?: [number, number];
      fill_url?: string;
      /** Latent preview of the crop being generated: `box` is `[x, y, w, h]` in output pixels. */
      preview?: { box: [number, number, number, number]; jpeg_b64: string };
    }
  | {
      type: "infill.done";
      session: string;
      job: string;
      url: string;
      fill_url: string;
      mask_url: string;
      ms: Record<string, number | number[]>;
      seed?: number;
    }
  | { type: "infill.cancelled"; session: string; job: string }
  | { type: "error"; session?: string; job?: string; code: string; message: string };

export interface EventsOptions {
  onEvent: (event: ServerEvent) => void;
  onOpen?: () => void;
  onClose?: () => void;
  /** Reconnect delays in ms; the last one repeats. */
  backoffMs?: readonly number[];
  /** Injectable for tests. */
  socketFactory?: (url: string) => WebSocket;
}

export interface EventsConnection {
  close(): void;
}

export function wsUrl(path: string, loc: Pick<Location, "protocol" | "host"> = location): string {
  return `${loc.protocol === "https:" ? "wss:" : "ws:"}//${loc.host}${path}`;
}

export function parseEvent(data: unknown): ServerEvent | null {
  if (typeof data !== "string") return null;
  try {
    const value: unknown = JSON.parse(data);
    if (
      typeof value === "object" &&
      value !== null &&
      typeof (value as { type?: unknown }).type === "string"
    ) {
      return value as ServerEvent;
    }
  } catch {
    /* ignore malformed frames */
  }
  return null;
}

export function connectEvents(path: string, options: EventsOptions): EventsConnection {
  const backoff = options.backoffMs ?? [500, 1000, 2000, 5000];
  const make = options.socketFactory ?? ((url: string) => new WebSocket(url));
  let socket: WebSocket | null = null;
  let attempt = 0;
  let closed = false;
  let timer: ReturnType<typeof setTimeout> | undefined;

  const open = (): void => {
    socket = make(wsUrl(path));
    socket.onopen = () => {
      attempt = 0;
      options.onOpen?.();
    };
    socket.onmessage = (message) => {
      const event = parseEvent(message.data);
      if (event) options.onEvent(event);
    };
    socket.onclose = () => {
      options.onClose?.();
      if (closed) return;
      const delay = backoff[Math.min(attempt, backoff.length - 1)] ?? 1000;
      attempt += 1;
      timer = setTimeout(open, delay);
    };
  };
  open();

  return {
    close() {
      closed = true;
      if (timer !== undefined) clearTimeout(timer);
      socket?.close();
    },
  };
}
