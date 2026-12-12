import type {
  AppMode,
  BinaryFrame,
  ConnectionStatus,
  EngineeringConfig,
  HelloMessage,
  ParticlesFrame,
  Preset3DId,
  PresetId,
  ProbeData,
  SessionState,
  SurfaceFrame,
  TelemetryMessage,
} from "./types";

const FRAME_MAGIC = 0x4f524541; // "AERO" little-endian
const HEADER_SIZE = 40;

export const FRAME_TYPE_FIELD_U8 = 1;
export const FRAME_TYPE_FIELD_F32 = 2;
export const FRAME_TYPE_OBSTACLE_U8 = 3;
export const FRAME_TYPE_PARTICLES_F32 = 4;
export const FRAME_TYPE_SURFACE_U8 = 5;

export interface SimClientCallbacks {
  onStatus: (status: ConnectionStatus) => void;
  onHello: (hello: HelloMessage) => void;
  onStateAck: (state: SessionState, historyCleared?: boolean) => void;
  onHistoryCleared: () => void;
  onFieldFrame: (frame: BinaryFrame) => void;
  onObstacleFrame: (frame: BinaryFrame) => void;
  onParticlesFrame?: (frame: ParticlesFrame) => void;
  onSurfaceFrame?: (frame: SurfaceFrame) => void;
  onTelemetry: (telemetry: TelemetryMessage) => void;
  onProbeResult: (probe: ProbeData) => void;
  onRtt: (rttMs: number) => void;
}

export interface PresetUpdatePayload {
  preset: PresetId;
  naca_code?: string;
  aoa_deg?: number;
  size_ratio?: number;
  reset_flow?: boolean;
}

export interface Preset3DUpdatePayload {
  preset_3d: Preset3DId;
  naca_code?: string;
  pitch_deg?: number;
  yaw_deg?: number;
  roll_deg?: number;
  size_ratio?: number;
  span_ratio?: number;
  reset_flow?: boolean;
}

export function parseParticlesFrame(buffer: ArrayBuffer): ParticlesFrame | null {
  if (buffer.byteLength < HEADER_SIZE) return null;
  const view = new DataView(buffer);
  if (view.getUint32(0, true) !== FRAME_MAGIC) return null;
  if (view.getUint16(6, true) !== FRAME_TYPE_PARTICLES_F32) return null;
  const count = view.getUint32(8, true);
  const cols = view.getUint32(12, true);
  const step = view.getUint32(16, true);
  const computeMs = view.getFloat32(32, true);
  const seq = view.getUint32(36, true);
  const floatsNeeded = count * cols;
  if (cols !== 4 || buffer.byteLength < HEADER_SIZE + floatsNeeded * 4) return null;
  const data = new Float32Array(buffer, HEADER_SIZE, floatsNeeded);
  return { count, step, computeMs, seq, byteLength: buffer.byteLength, data };
}

export function parseSurfaceFrame(buffer: ArrayBuffer): SurfaceFrame | null {
  if (buffer.byteLength < HEADER_SIZE) return null;
  const view = new DataView(buffer);
  if (view.getUint32(0, true) !== FRAME_MAGIC) return null;
  if (view.getUint16(6, true) !== FRAME_TYPE_SURFACE_U8) return null;
  const count = view.getUint32(8, true);
  const step = view.getUint32(16, true);
  const modeId = view.getUint32(20, true);
  const minVal = view.getFloat32(24, true);
  const maxVal = view.getFloat32(28, true);
  const computeMs = view.getFloat32(32, true);
  const seq = view.getUint32(36, true);
  if (buffer.byteLength < HEADER_SIZE + count) return null;
  const data = new Uint8Array(buffer, HEADER_SIZE, count);
  return {
    count,
    modeId,
    minVal,
    maxVal,
    step,
    computeMs,
    seq,
    byteLength: buffer.byteLength,
    data,
  };
}

export function parseBinaryFrame(buffer: ArrayBuffer): BinaryFrame | null {
  if (buffer.byteLength < HEADER_SIZE) return null;
  const view = new DataView(buffer);
  const magic = view.getUint32(0, true);
  if (magic !== FRAME_MAGIC) return null;

  const version = view.getUint16(4, true);
  const frameType = view.getUint16(6, true);
  const width = view.getUint32(8, true);
  const height = view.getUint32(12, true);
  const step = view.getUint32(16, true);
  const fieldId = view.getUint32(20, true);
  const minVal = view.getFloat32(24, true);
  const maxVal = view.getFloat32(28, true);
  const computeMs = view.getFloat32(32, true);
  const seq = view.getUint32(36, true);

  const expected = width * height;
  if (
    (frameType === FRAME_TYPE_FIELD_U8 || frameType === FRAME_TYPE_OBSTACLE_U8) &&
    buffer.byteLength < HEADER_SIZE + expected
  ) {
    return null;
  }

  const payload = new Uint8Array(buffer, HEADER_SIZE, expected);
  return {
    version,
    frameType,
    width,
    height,
    step,
    fieldId,
    minVal,
    maxVal,
    computeMs,
    seq,
    byteLength: buffer.byteLength,
    payload,
  };
}

export class SimWebSocketClient {
  private ws: WebSocket | null = null;
  private callbacks: SimClientCallbacks;
  private reconnectTimer: number | null = null;
  private pingTimer: number | null = null;
  private closedByUser = false;
  private reconnectDelayMs = 400;
  private smoothedRttMs: number | null = null;

  constructor(callbacks: SimClientCallbacks) {
    this.callbacks = callbacks;
  }

  private getWsUrl(): string {
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${protocol}//${window.location.host}/ws/sim`;
  }

  connect(): void {
    this.closedByUser = false;
    this.openSocket("connecting");
  }

  disconnect(): void {
    this.closedByUser = true;
    this.clearTimers();
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
    this.callbacks.onStatus("disconnected");
  }

  private openSocket(initialStatus: ConnectionStatus): void {
    this.clearTimers();
    this.callbacks.onStatus(initialStatus);

    const ws = new WebSocket(this.getWsUrl());
    ws.binaryType = "arraybuffer";
    this.ws = ws;

    ws.onopen = () => {
      this.reconnectDelayMs = 400;
      this.callbacks.onStatus("connected");
      this.sendPing();
      this.pingTimer = window.setInterval(() => this.sendPing(), 1000);
    };

    ws.onmessage = (event: MessageEvent) => {
      if (event.data instanceof ArrayBuffer) {
        if (event.data.byteLength >= HEADER_SIZE) {
          const fType = new DataView(event.data).getUint16(6, true);
          if (fType === FRAME_TYPE_PARTICLES_F32) {
            const pFrame = parseParticlesFrame(event.data);
            if (pFrame) this.callbacks.onParticlesFrame?.(pFrame);
            return;
          }
          if (fType === FRAME_TYPE_SURFACE_U8) {
            const sFrame = parseSurfaceFrame(event.data);
            if (sFrame) this.callbacks.onSurfaceFrame?.(sFrame);
            return;
          }
        }
        const frame = parseBinaryFrame(event.data);
        if (!frame) return;
        if (frame.frameType === FRAME_TYPE_FIELD_U8) {
          this.callbacks.onFieldFrame(frame);
        } else if (frame.frameType === FRAME_TYPE_OBSTACLE_U8) {
          this.callbacks.onObstacleFrame(frame);
        }
        return;
      }

      if (typeof event.data === "string") {
        try {
          const msg = JSON.parse(event.data);
          switch (msg.type) {
            case "hello":
              this.callbacks.onHello(msg as HelloMessage);
              break;
            case "state_ack":
              this.callbacks.onStateAck(
                msg.state as SessionState,
                Boolean(msg.history_cleared),
              );
              break;
            case "history_cleared":
              this.callbacks.onHistoryCleared();
              break;
            case "telemetry":
              this.callbacks.onTelemetry(msg as TelemetryMessage);
              break;
            case "probe_result":
              this.callbacks.onProbeResult(msg.data as ProbeData);
              break;
            case "pong": {
              const sent = Number(msg.client_ts);
              if (Number.isFinite(sent)) {
                const rawRtt = Math.max(0.05, performance.now() - sent);
                this.smoothedRttMs =
                  this.smoothedRttMs === null
                    ? rawRtt
                    : this.smoothedRttMs * 0.65 + rawRtt * 0.35;
                this.callbacks.onRtt(this.smoothedRttMs);
              }
              break;
            }
          }
        } catch {
          // Ignore malformed JSON messages
        }
      }
    };

    ws.onclose = () => {
      this.clearTimers();
      this.ws = null;
      if (this.closedByUser) return;
      this.callbacks.onStatus("reconnecting");
      this.reconnectTimer = window.setTimeout(() => {
        this.reconnectDelayMs = Math.min(3000, this.reconnectDelayMs * 1.5);
        this.openSocket("reconnecting");
      }, this.reconnectDelayMs);
    };

    ws.onerror = () => {
      ws.close();
    };
  }

  private clearTimers(): void {
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.pingTimer !== null) {
      window.clearInterval(this.pingTimer);
      this.pingTimer = null;
    }
  }

  private sendJson(payload: Record<string, unknown>): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(payload));
    }
  }

  private sendPing(): void {
    this.sendJson({ type: "ping", client_ts: performance.now() });
  }

  setMode(mode: AppMode): void {
    this.sendJson({ type: "set_mode", mode });
  }

  setEngineering(
    config: Partial<EngineeringConfig>,
    applyBenchmark = false,
  ): void {
    this.sendJson({
      type: "set_engineering",
      config,
      apply_benchmark: applyBenchmark,
    });
  }

  clearHistory(): void {
    this.sendJson({ type: "clear_history" });
  }

  setSolver(solver: string): void {
    this.sendJson({ type: "set_solver", solver });
  }

  setParams(params: Record<string, unknown>): void {
    this.sendJson({ type: "set_params", params });
  }

  setPreset(payload: PresetUpdatePayload): void {
    this.sendJson({ type: "set_preset", ...payload });
  }

  setPreset3D(payload: Preset3DUpdatePayload): void {
    this.sendJson({ type: "set_preset_3d", ...payload });
  }

  brush(
    x0: number,
    y0: number,
    x1: number,
    y1: number,
    radius: number,
    erase: boolean,
  ): void {
    this.sendJson({ type: "brush", x0, y0, x1, y1, radius, erase });
  }

  clearObstacles(): void {
    this.sendJson({ type: "clear_obstacles" });
  }

  resize(width: number, height: number, depth?: number): void {
    this.sendJson(
      depth !== undefined
        ? { type: "resize", width, height, depth }
        : { type: "resize", width, height },
    );
  }

  reset(): void {
    this.sendJson({ type: "reset" });
  }

  stepOnce(): void {
    this.sendJson({ type: "step_once" });
  }

  probe(x: number, y: number): void {
    this.sendJson({ type: "probe", x, y });
  }
}
