export type ConnectionStatus =
  | "connecting"
  | "connected"
  | "reconnecting"
  | "disconnected";

export type AppMode = "sandbox" | "engineering";

export type FluidPresetId = "air" | "water" | "benchmark_re100" | "custom";

export type ToolMode = "probe" | "brush" | "eraser";

export type PresetId = "cylinder" | "naca" | "square" | "wedge" | "empty";

export type Preset3DId =
  | "sphere"
  | "wing"
  | "ahmed"
  | "rocket"
  | "box"
  | "cylinder"
  | "custom_mesh"
  | "empty";

export type SliceAxis = "xy" | "xz" | "yz";

export type SurfaceMode = "cp" | "speed" | "solid";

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
  depth?: number;
  grid_3d?: [number, number, number];
  n_particles?: number;
  fields: FieldSpec[];
}

export interface EngineeringConfig {
  u_si: number;
  rho_si: number;
  nu_si: number;
  length_si: number;
  fluid_preset: FluidPresetId;
}

export interface UnitMapping {
  re_target: number;
  re_effective: number;
  u_lat: number;
  nu_lat: number;
  tau: number;
  mach_lattice: number;
  dx_m: number;
  dt_s: number;
  vel_scale: number;
  pressure_scale: number;
  vorticity_scale: number;
  force_scale: number;
  q_dyn_si: number;
  stability_status: "ok" | "warning";
  stability_message: string;
  is_clamped: boolean;
  ref_area_m2?: number;
  force_units?: string;
}

export interface EngineeringPayload {
  config: EngineeringConfig;
  mapping: UnitMapping;
}

export interface HistoryPoint {
  step: number;
  t_s: number;
  cd: number;
  cl: number;
  cs?: number;
  l_over_d: number;
  fx_si: number;
  fy_si: number;
  fz_si?: number;
  residual: number;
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
  preset_3d?: Preset3DId;
  naca_code?: string;
  aoa_deg?: number;
  pitch_deg?: number;
  yaw_deg?: number;
  roll_deg?: number;
  size_ratio?: number;
  span_ratio?: number;
  slice_axis?: SliceAxis;
  slice_pos?: number;
  slice_index?: number;
  depth?: number;
  [key: string]: number | boolean | string | undefined;
}

export interface SessionState {
  mode?: AppMode;
  active_field: string;
  paused: boolean;
  target_fps: number;
  substeps: number;
  params: SolverParams;
  engineering?: EngineeringPayload;
  custom_mesh_name?: string | null;
  mesh_version?: number;
  surface_mode?: SurfaceMode;
  stream_particles?: boolean;
  has_custom_brush?: boolean;
}

export interface HelloMessage {
  type: "hello";
  protocol_version: number;
  stage?: number;
  runtime: RuntimeInfo;
  available_solvers?: SolverCatalogItem[];
  solver: SolverInfo;
  state: SessionState;
  history?: HistoryPoint[];
}

export interface StateAckMessage {
  type: "state_ack";
  state: SessionState;
  history_cleared?: boolean;
}

export interface TelemetryMessage {
  type: "telemetry";
  step: number;
  grid: number[];
  mode?: AppMode;
  paused: boolean;
  active_field: string;
  server_fps: number;
  compute_ms: number;
  encode_ms: number;
  frame_bytes: number;
  engineering?: EngineeringPayload;
  history_point?: HistoryPoint | null;
  mesh_version?: number;
  custom_mesh_name?: string | null;
  surface_mode?: SurfaceMode;
  metrics: {
    reynolds?: number;
    tau?: number;
    mach_lattice?: number;
    max_speed?: number;
    max_nu_t?: number;
    max_div?: number;
    cd?: number;
    cl?: number;
    cs?: number;
    cl_pressure?: number;
    l_over_d?: number;
    cd_avg?: number;
    cl_avg?: number;
    cs_avg?: number;
    l_over_d_avg?: number;
    fx_si?: number;
    fy_si?: number;
    fz_si?: number;
    residual?: number;
    strouhal?: number | null;
    sim_time_s?: number;
    cm_c4?: number;
    cp_min?: number;
    cp_max?: number;
    n_panels?: number;
    cp_upper?: Array<[number, number]>;
    cp_lower?: Array<[number, number]>;
    solid_cells?: number;
    char_length?: number;
    ref_area?: number;
    frontal_area?: number;
    slice_axis?: SliceAxis;
    slice_index?: number;
    cells?: number;
    [key: string]: unknown;
  };
}

export interface ProbeData {
  x: number;
  y: number;
  z?: number;
  phys_y?: number;
  is_solid: boolean;
  ux?: number;
  uy?: number;
  uz?: number;
  speed: number;
  vorticity: number;
  pressure: number;
  smoke?: number;
  nu_t?: number;
  speed_si?: number;
  ux_si?: number;
  uy_si?: number;
  uz_si?: number;
  pressure_si?: number;
  vorticity_si?: number;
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

export interface ParticlesFrame {
  count: number;
  step: number;
  computeMs: number;
  seq: number;
  byteLength: number;
  data: Float32Array; // interleaved [x, y, z, speed] length = count * 4
}

export interface SurfaceFrame {
  count: number;
  modeId: number; // 0 = cp, 1 = speed
  minVal: number;
  maxVal: number;
  step: number;
  computeMs: number;
  seq: number;
  byteLength: number;
  data: Uint8Array;
}

export type ColormapId = "turbo" | "viridis" | "rdbu" | "inferno" | "smoke";
