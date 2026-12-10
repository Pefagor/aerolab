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

export interface SolverCatalogItem {
  name: string;
  short_label: string;
  label: string;
  description: string;
  dimension: number;
  supports_brush: boolean;
  is_steady: boolean;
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
  supports_brush?: boolean;
  supports_presets?: boolean;
  is_steady?: boolean;
  default_substeps?: number;
  width: number;
  height: number;
  fields: FieldSpec[];
}

export interface SolverParams {
  u_inlet?: number;
  viscosity?: number;
  smagorinsky_cs?: number;
  vorticity_eps?: number;
  pressure_iters?: number;
  n_panels?: number;
  streamline_count?: number;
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
  available_solvers?: SolverCatalogItem[];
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
    max_nu_t?: number;
    max_div?: number;
    cl?: number;
    cl_pressure?: number;
    cm_c4?: number;
    cp_min?: number;
    cp_max?: number;
    n_panels?: number;
    cp_upper?: Array<[number, number]>;
    cp_lower?: Array<[number, number]>;
    solid_cells?: number;
    char_length?: number;
    cells?: number;
    [key: string]: unknown;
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
  nu_t?: number;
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
