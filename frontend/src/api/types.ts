export type ConnectionStatus =
  | "connecting"
  | "connected"
  | "reconnecting"
  | "disconnected";

export interface RuntimeInfo {
  arch: string;
  device_label: string;
  is_gpu: boolean;
  taichi_version: string;
  python_version: string;
  machine: string;
}

export interface FieldSpec {
  name: string;
  field_id: number;
  label: string;
  units: string;
  default_colormap: ColormapId;
  diverging: boolean;
}

export interface SolverInfo {
  name: string;
  label: string;
  description: string;
  dimension: number;
  width: number;
  height: number;
  fields: FieldSpec[];
}

export interface SolverParams {
  flow_speed: number;
  vortex_strength: number;
  shedding_freq: number;
  radius_ratio: number;
  [key: string]: number | boolean | string;
}

export interface SessionState {
  active_field: string;
  paused: boolean;
  target_fps: number;
  substeps: number;
  params: SolverParams;
}

export interface HelloMessage {
  type: "hello";
  protocol_version: number;
  runtime: RuntimeInfo;
  solver: SolverInfo;
  state: SessionState;
}

export interface StateAckMessage {
  type: "state_ack";
  state: SessionState;
}

export interface TelemetryMessage {
  type: "telemetry";
  step: number;
  grid: [number, number];
  paused: boolean;
  active_field: string;
  server_fps: number;
  compute_ms: number;
  encode_ms: number;
  frame_bytes: number;
  metrics: {
    sim_time_s?: number;
    dynamic_pressure_pa?: number;
    cells?: number;
    [key: string]: number | undefined;
  };
}

export interface ProbeData {
  x: number;
  y: number;
  phys_y: number;
  is_solid: boolean;
  speed: number;
  vorticity: number;
  pressure: number;
}

export interface BinaryFrame {
  version: number;
  frameType: number;
  width: number;
  height: number;
  step: number;
  fieldId: number;
  minVal: number;
  maxVal: number;
  computeMs: number;
  seq: number;
  byteLength: number;
  payload: Uint8Array;
}

export type ColormapId = "turbo" | "viridis" | "rdbu" | "inferno" | "smoke";
