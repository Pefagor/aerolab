export type ConnectionStatus =
  | "connecting"
  | "connected"
  | "reconnecting"
  | "disconnected";

export type ToolMode = "probe" | "brush" | "eraser";

export type PresetId = "cylinder" | "naca" | "square" | "wedge" | "empty";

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
  u_inlet?: number;
  viscosity?: number;
  smoke_lines?: number;
  preset?: PresetId;
  naca_code?: string;
  aoa_deg?: number;
  size_ratio?: number;
  [key: string]: number | boolean | string | undefined;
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
  stage?: number;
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
    reynolds?: number;
    tau?: number;
    mach_lattice?: number;
    max_speed?: number;
    solid_cells?: number;
    char_length?: number;
    cells?: number;
    [key: string]: number | undefined;
  };
}

export interface ProbeData {
  x: number;
  y: number;
  phys_y: number;
  is_solid: boolean;
  ux?: number;
  uy?: number;
  speed: number;
  vorticity: number;
  pressure: number;
  smoke?: number;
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
