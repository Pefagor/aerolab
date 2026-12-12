import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import type {
  AppMode,
  BinaryFrame,
  ColormapId,
  FieldSpec,
  ParticlesFrame,
  SliceAxis,
  SurfaceFrame,
  SurfaceMode,
  UnitMapping,
} from "../api/types";
import type { ThemeMode } from "../components/WorkbenchToolbar";
import {
  COLORMAPS,
  dilateFluidIntoSolidRgba,
  renderScalarFieldToRgba,
} from "../viewport2d/colormaps";

export interface Viewport3DProps {
  latestFieldRef: React.MutableRefObject<BinaryFrame | null>;
  latestObstacleRef: React.MutableRefObject<BinaryFrame | null>;
  latestParticlesRef: React.MutableRefObject<ParticlesFrame | null>;
  latestSurfaceRef: React.MutableRefObject<SurfaceFrame | null>;
  canvasExportRef: React.MutableRefObject<HTMLCanvasElement | null>;
  captureTriggerRef: React.MutableRefObject<(() => void) | null>;
  paintTriggerRef: React.MutableRefObject<(() => void) | null>;
  particlesTriggerRef: React.MutableRefObject<(() => void) | null>;
  surfaceTriggerRef: React.MutableRefObject<(() => void) | null>;
  theme: ThemeMode;
  mode: AppMode;
  unitMapping: UnitMapping | undefined;
  colormapId: ColormapId;
  smoothRendering: boolean;
  fieldSpec: FieldSpec | undefined;
  grid3d: [number, number, number];
  sliceAxis: SliceAxis;
  sliceIndex: number;
  meshVersion: number;
  paused: boolean;
  uInlet: number;
  showSlice: boolean;
  sliceOpacity: number;
  showObstacle3D: boolean;
  surfaceMode: SurfaceMode;
  showParticles: boolean;
  showStreamlines: boolean;
  onSwitchTo2DSlice: () => void;
}

type CameraPreset = "iso" | "xy" | "xz" | "yz";

const STREAK_HISTORY = 7; // K-frame ring buffer -> 6 aerodynamic segments per tracer particle
const MAX_PARTICLES = 4096;
const MAX_JUMP_SQ = 36.0; // Break streakline segment if particle respawned (>6 cells jump)

function formatTick(value: number): string {
  const abs = Math.abs(value);
  if (abs >= 1000) return value.toFixed(0);
  if (abs >= 100) return value.toFixed(1);
  if (abs >= 10) return value.toFixed(1);
  if (abs >= 1) return value.toFixed(2);
  if (abs >= 0.01) return value.toFixed(3);
  if (abs === 0) return "0.00";
  return value.toFixed(4);
}

function getDisplayScale(
  mode: AppMode,
  fieldName: string | undefined,
  defaultUnits: string,
  mp: UnitMapping | undefined,
): { factor: number; units: string } {
  if (mode !== "engineering" || !mp || !fieldName) {
    return { factor: 1, units: defaultUnits };
  }
  if (fieldName === "speed") return { factor: mp.vel_scale, units: "м/с" };
  if (fieldName === "pressure") return { factor: mp.pressure_scale, units: "Па" };
  if (fieldName === "vorticity") return { factor: mp.vorticity_scale, units: "1/с" };
  if (fieldName === "q_criterion")
    return { factor: mp.vorticity_scale * mp.vorticity_scale, units: "1/с²" };
  return { factor: 1, units: defaultUnits };
}

export function Viewport3D({
  latestFieldRef,
  latestObstacleRef,
  latestParticlesRef,
  latestSurfaceRef,
  canvasExportRef,
  captureTriggerRef,
  paintTriggerRef,
  particlesTriggerRef,
  surfaceTriggerRef,
  theme,
  mode,
  unitMapping,
  colormapId,
  smoothRendering,
  fieldSpec,
  grid3d,
  sliceAxis,
  sliceIndex,
  meshVersion,
  paused,
  uInlet,
  showSlice,
  sliceOpacity,
  showObstacle3D,
  surfaceMode,
  showParticles,
  showStreamlines,
  onSwitchTo2DSlice,
}: Viewport3DProps) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [webglError, setWebglError] = useState<string | null>(null);
  const [bounds, setBounds] = useState<{ min: number; max: number }>({
    min: -0.02,
    max: 0.02,
  });
  const [surfaceBounds, setSurfaceBounds] = useState<{
    min: number;
    max: number;
    modeId: number;
  }>({ min: -1.6, max: 1.2, modeId: 0 });
  const [streamlineCount, setStreamlineCount] = useState<number>(0);

  const [nx, ny, nz] = grid3d;

  // Live refs read by Three.js updaters without re-creating the WebGL context
  const propsRef = useRef({
    colormapId,
    smoothRendering,
    nx,
    ny,
    nz,
    sliceAxis,
    sliceIndex,
    showSlice,
    sliceOpacity,
    showObstacle3D,
    surfaceMode,
    showParticles,
    showStreamlines,
    uInlet,
    theme,
  });
  propsRef.current = {
    colormapId,
    smoothRendering,
    nx,
    ny,
    nz,
    sliceAxis,
    sliceIndex,
    showSlice,
    sliceOpacity,
    showObstacle3D,
    surfaceMode,
    showParticles,
    showStreamlines,
    uInlet,
    theme,
  };

  // Three.js scene handles persisted across React renders
  const threeRef = useRef<{
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    renderer: THREE.WebGLRenderer;
    controls: OrbitControls;
    keyLight: THREE.DirectionalLight;
    tunnelGroup: THREE.Group;
    obstacleMesh: THREE.Mesh;
    obstacleMat: THREE.MeshStandardMaterial;
    isoUniforms: {
      uIsobarStrength: { value: number };
      uIsobarSteps: { value: number };
    };
    sliceMesh: THREE.Mesh;
    sliceMat: THREE.MeshBasicMaterial;
    sliceTexture: THREE.DataTexture | null;
    sliceRgba: Uint8Array | null;
    sliceTexW: number;
    sliceTexH: number;
    streaksObj: THREE.LineSegments;
    resetStreakHistory: () => void;
    streamlinesObj: THREE.LineSegments;
    applySliceFrame: () => void;
    applyParticlesFrame: () => void;
    applySurfaceFrame: () => void;
    syncObstacleMaterialMode: () => void;
    rebuildTunnelFrame: () => void;
    setCameraPreset: (preset: CameraPreset) => void;
  } | null>(null);

  // Initialize Three.js WebGLRenderer, IBL studio lighting, shadows, and scene objects once
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: false,
        powerPreference: "high-performance",
      });
    } catch (err) {
      setWebglError(
        err instanceof Error ? err.message : "Не удалось инициализировать WebGL.",
      );
      return;
    }

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.NeutralToneMapping;
    renderer.toneMappingExposure = 1.0;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    const initW = Math.max(300, container.clientWidth);
    const initH = Math.max(200, container.clientHeight);
    renderer.setSize(initW, initH);
    container.appendChild(renderer.domElement);
    canvasExportRef.current = renderer.domElement;

    const scene = new THREE.Scene();
    const isDark = propsRef.current.theme === "dark";
    scene.background = new THREE.Color(isDark ? 0x16191e : 0xf4f6f8);

    // Subtle matte studio IBL reflection (RoomEnvironment via PMREM)
    const pmrem = new THREE.PMREMGenerator(renderer);
    const roomEnv = new RoomEnvironment();
    const envRT = pmrem.fromScene(roomEnv, 0.04);
    scene.environment = envRT.texture;
    scene.environmentIntensity = isDark ? 0.30 : 0.42;
    roomEnv.dispose();
    pmrem.dispose();

    const camera = new THREE.PerspectiveCamera(40, initW / initH, 0.5, 1400);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.minDistance = 16;
    controls.maxDistance = 460;
    controls.target.set(0, 0, 0);

    // Clean scientific wind-tunnel studio lighting + soft ground shadow
    const hemi = new THREE.HemisphereLight(0xffffff, 0x8b95a5, 0.65);
    scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xffffff, 1.35);
    keyLight.position.set(28, 120, 54);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(1024, 1024);
    keyLight.shadow.bias = -0.0005;
    keyLight.shadow.normalBias = 0.04;
    keyLight.shadow.radius = 2.4;
    scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0xd8e2f0, 0.42);
    fillLight.position.set(-90, -28, -72);
    scene.add(fillLight);

    // 1. Wind-tunnel domain wireframe + matte shadow-receiving floor + grid + inlet arrows
    const tunnelGroup = new THREE.Group();
    scene.add(tunnelGroup);

    const rebuildTunnelFrame = () => {
      while (tunnelGroup.children.length > 0) {
        const child = tunnelGroup.children.pop()!;
        if ("geometry" in child && (child as THREE.Mesh).geometry) {
          (child as THREE.Mesh).geometry.dispose();
        }
        if ("material" in child && (child as THREE.Mesh).material) {
          const mat = (child as THREE.Mesh).material;
          if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
          else mat.dispose();
        }
      }

      const { nx: curNx, ny: curNy, nz: curNz, theme: curTheme } = propsRef.current;
      const dark = curTheme === "dark";

      // Update directional light shadow frustum to tightly frame current tunnel volume
      const halfSpan = Math.max(curNx, curNz) * 0.62;
      keyLight.position.set(curNx * 0.25, curNy * 2.1, curNz * 0.95);
      keyLight.shadow.camera.left = -halfSpan;
      keyLight.shadow.camera.right = halfSpan;
      keyLight.shadow.camera.top = halfSpan;
      keyLight.shadow.camera.bottom = -halfSpan;
      keyLight.shadow.camera.near = 10;
      keyLight.shadow.camera.far = curNy * 5.0 + 120;
      keyLight.shadow.camera.updateProjectionMatrix();

      // Matte shadow-receiving wind-tunnel floor plane at y = -curNy/2
      const yFloor = -curNy * 0.5;
      const floorGeo = new THREE.PlaneGeometry(curNx, curNz);
      const floorMat = new THREE.ShadowMaterial({
        opacity: dark ? 0.30 : 0.16,
      });
      const floorMesh = new THREE.Mesh(floorGeo, floorMat);
      floorMesh.rotation.x = -Math.PI / 2;
      floorMesh.position.y = yFloor + 0.04;
      floorMesh.receiveShadow = true;
      tunnelGroup.add(floorMesh);

      // Subtle matte tinted base plate beneath the floor grid for visual grounding
      const baseGeo = new THREE.PlaneGeometry(curNx, curNz);
      const baseMat = new THREE.MeshBasicMaterial({
        color: dark ? 0x1b1f26 : 0xe9edf2,
        transparent: true,
        opacity: dark ? 0.55 : 0.50,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const baseMesh = new THREE.Mesh(baseGeo, baseMat);
      baseMesh.rotation.x = -Math.PI / 2;
      baseMesh.position.y = yFloor;
      tunnelGroup.add(baseMesh);

      // Domain wireframe box
      const boxGeo = new THREE.BoxGeometry(curNx, curNy, curNz);
      const edgesGeo = new THREE.EdgesGeometry(boxGeo);
      boxGeo.dispose();
      const boxMat = new THREE.LineBasicMaterial({
        color: dark ? 0x4b5563 : 0x9aa3b2,
        transparent: true,
        opacity: dark ? 0.65 : 0.80,
      });
      tunnelGroup.add(new THREE.LineSegments(edgesGeo, boxMat));

      // Floor reference grid lines at y = -curNy/2 + 0.06
      const gridVerts: number[] = [];
      const yGrid = yFloor + 0.06;
      const stepX = Math.max(8, Math.round(curNx / 12));
      const stepZ = Math.max(6, Math.round(curNz / 6));
      for (let x = -curNx * 0.5; x <= curNx * 0.5 + 0.01; x += stepX) {
        gridVerts.push(x, yGrid, -curNz * 0.5, x, yGrid, curNz * 0.5);
      }
      for (let z = -curNz * 0.5; z <= curNz * 0.5 + 0.01; z += stepZ) {
        gridVerts.push(-curNx * 0.5, yGrid, z, curNx * 0.5, yGrid, z);
      }
      const gridGeo = new THREE.BufferGeometry();
      gridGeo.setAttribute(
        "position",
        new THREE.Float32BufferAttribute(gridVerts, 3),
      );
      const gridMat = new THREE.LineBasicMaterial({
        color: dark ? 0x2f3744 : 0xcdd5e0,
        transparent: true,
        opacity: 0.78,
      });
      tunnelGroup.add(new THREE.LineSegments(gridGeo, gridMat));

      // Subtle inlet flow direction arrows (+X) along the left face
      const arrowLen = Math.max(6, curNx * 0.075);
      const arrowHead = arrowLen * 0.28;
      const arrowVerts: number[] = [];
      const xStart = -curNx * 0.5 - arrowLen * 1.25;
      for (const fy of [-0.26, 0, 0.26]) {
        for (const fz of [-0.26, 0.26]) {
          const ay = fy * curNy;
          const az = fz * curNz;
          const xEnd = xStart + arrowLen;
          arrowVerts.push(xStart, ay, az, xEnd, ay, az);
          arrowVerts.push(xEnd, ay, az, xEnd - arrowHead, ay + arrowHead * 0.5, az);
          arrowVerts.push(xEnd, ay, az, xEnd - arrowHead, ay - arrowHead * 0.5, az);
        }
      }
      const arrowGeo = new THREE.BufferGeometry();
      arrowGeo.setAttribute(
        "position",
        new THREE.Float32BufferAttribute(arrowVerts, 3),
      );
      const arrowMat = new THREE.LineBasicMaterial({
        color: dark ? 0x5c9be0 : 0x1d5fa7,
        transparent: true,
        opacity: 0.85,
      });
      tunnelGroup.add(new THREE.LineSegments(arrowGeo, arrowMat));

      // Crisp small XYZ axis triad at front-bottom-left corner
      const axisOrigin = new THREE.Vector3(
        -curNx * 0.5,
        -curNy * 0.5,
        curNz * 0.5,
      );
      const axisLen = Math.max(8, curNy * 0.24);
      const axesHelper = new THREE.AxesHelper(axisLen);
      axesHelper.position.copy(axisOrigin);
      tunnelGroup.add(axesHelper);
    };

    // 2. Smooth Shaded 3D CAD/STL Obstacle Mesh with Live Surface Cp & Screen-Space Isobars
    const isoUniforms = {
      uIsobarStrength: {
        value: propsRef.current.surfaceMode === "cp" ? 0.30 : 0.0,
      },
      uIsobarSteps: { value: 14.0 },
    };

    const obstacleMat = new THREE.MeshStandardMaterial({
      color: propsRef.current.surfaceMode === "solid"
        ? isDark
          ? 0x9aa4b4
          : 0x5c6675
        : 0xffffff,
      vertexColors: propsRef.current.surfaceMode !== "solid",
      roughness: 0.46,
      metalness: 0.08,
      flatShading: false,
    });
    obstacleMat.onBeforeCompile = (shader) => {
      shader.uniforms.uIsobarStrength = isoUniforms.uIsobarStrength;
      shader.uniforms.uIsobarSteps = isoUniforms.uIsobarSteps;
      shader.vertexShader = shader.vertexShader
        .replace(
          "#include <common>",
          `#include <common>
attribute float aSurfaceScalar;
varying float vSurfaceScalar;`,
        )
        .replace(
          "#include <begin_vertex>",
          `#include <begin_vertex>
vSurfaceScalar = aSurfaceScalar;`,
        );
      shader.fragmentShader = shader.fragmentShader
        .replace(
          "#include <common>",
          `#include <common>
uniform float uIsobarStrength;
uniform float uIsobarSteps;
varying float vSurfaceScalar;`,
        )
        .replace(
          "#include <color_fragment>",
          `#include <color_fragment>
if (uIsobarStrength > 0.001) {
  float isoVal = vSurfaceScalar * uIsobarSteps;
  float fw = max(fwidth(isoVal), 1e-4);
  float distToLine = abs(fract(isoVal - 0.5) - 0.5) / fw;
  float lineMask = 1.0 - smoothstep(0.55, 1.35, distToLine);
  diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.08, 0.10, 0.14), lineMask * uIsobarStrength);
}`,
        );
    };
    obstacleMat.customProgramCacheKey = () => "aerolab-cad-surface-isobars-v1";

    const initObstacleGeo = new THREE.BufferGeometry();
    initObstacleGeo.setAttribute(
      "position",
      new THREE.BufferAttribute(new Float32Array(0), 3),
    );
    initObstacleGeo.setAttribute(
      "normal",
      new THREE.BufferAttribute(new Float32Array(0), 3),
    );
    initObstacleGeo.setAttribute(
      "color",
      new THREE.BufferAttribute(new Float32Array(0), 3),
    );
    initObstacleGeo.setAttribute(
      "aSurfaceScalar",
      new THREE.BufferAttribute(new Float32Array(0), 1),
    );
    const obstacleMesh = new THREE.Mesh(initObstacleGeo, obstacleMat);
    obstacleMesh.castShadow = true;
    obstacleMesh.receiveShadow = true;
    scene.add(obstacleMesh);

    // 3. Movable Semi-Transparent 2D Scalar Slice Plane (bilinear halo-free)
    const sliceMat = new THREE.MeshBasicMaterial({
      transparent: true,
      opacity: propsRef.current.sliceOpacity,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const sliceMesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), sliceMat);
    sliceMesh.renderOrder = 2;
    scene.add(sliceMesh);

    // 4. Velocity-Aligned 3D Particle Streaklines (K-frame ring buffer, zero extra WS bytes)
    const maxSegs = MAX_PARTICLES * (STREAK_HISTORY - 1);
    const streakPos = new Float32Array(maxSegs * 6);
    const streakCol = new Float32Array(maxSegs * 6);
    const streaksGeo = new THREE.BufferGeometry();
    streaksGeo.setAttribute("position", new THREE.BufferAttribute(streakPos, 3));
    streaksGeo.setAttribute("color", new THREE.BufferAttribute(streakCol, 3));
    streaksGeo.setDrawRange(0, 0);
    const streaksMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.86,
      depthWrite: false,
    });
    const streaksObj = new THREE.LineSegments(streaksGeo, streaksMat);
    streaksObj.renderOrder = 3;
    scene.add(streaksObj);

    const histPos = new Float32Array(STREAK_HISTORY * MAX_PARTICLES * 3);
    const histSpd = new Float32Array(STREAK_HISTORY * MAX_PARTICLES);
    let histHead = 0;
    let histFilled = 0;
    let lastParticleCount = 0;
    let lastParticleStep = -1;

    const resetStreakHistory = () => {
      histHead = 0;
      histFilled = 0;
      lastParticleCount = 0;
      lastParticleStep = -1;
      streaksGeo.setDrawRange(0, 0);
    };

    // 5. GPU 3D Streamlines (binary endpoint)
    const streamlinesMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.88,
      depthWrite: false,
    });
    const streamlinesObj = new THREE.LineSegments(
      new THREE.BufferGeometry(),
      streamlinesMat,
    );
    streamlinesObj.renderOrder = 4;
    scene.add(streamlinesObj);

    const setCameraPreset = (preset: CameraPreset) => {
      const { nx: curNx, ny: curNy, nz: curNz } = propsRef.current;
      const dist = Math.max(curNx, curNy, curNz) * 1.42;
      controls.target.set(0, 0, 0);
      if (preset === "xy") {
        camera.position.set(0, 0, dist);
      } else if (preset === "xz") {
        camera.position.set(0, dist, 0.01);
      } else if (preset === "yz") {
        camera.position.set(dist * 0.95, curNy * 0.08, 0);
      } else {
        camera.position.set(dist * 0.56, dist * 0.40, dist * 0.78);
      }
      controls.update();
    };

    const syncObstacleMaterialMode = () => {
      const { surfaceMode: sMode, theme: curTheme } = propsRef.current;
      const dark = curTheme === "dark";
      const useVertexColors = sMode !== "solid";
      let needsRecompile = false;
      if (obstacleMat.vertexColors !== useVertexColors) {
        obstacleMat.vertexColors = useVertexColors;
        needsRecompile = true;
      }
      if (useVertexColors) {
        obstacleMat.color.setHex(0xffffff);
        obstacleMat.roughness = 0.50;
      } else {
        obstacleMat.color.setHex(dark ? 0x9aa4b4 : 0x5c6675);
        obstacleMat.roughness = 0.44;
      }
      isoUniforms.uIsobarStrength.value = sMode === "cp" ? 0.30 : 0.0;
      if (needsRecompile) {
        obstacleMat.needsUpdate = true;
      }
    };

    const stateObj = {
      scene,
      camera,
      renderer,
      controls,
      keyLight,
      tunnelGroup,
      obstacleMesh,
      obstacleMat,
      isoUniforms,
      sliceMesh,
      sliceMat,
      sliceTexture: null as THREE.DataTexture | null,
      sliceRgba: null as Uint8Array | null,
      sliceTexW: 0,
      sliceTexH: 0,
      streaksObj,
      resetStreakHistory,
      streamlinesObj,
      applySliceFrame: () => {},
      applyParticlesFrame: () => {},
      applySurfaceFrame: () => {},
      syncObstacleMaterialMode,
      rebuildTunnelFrame,
      setCameraPreset,
    };

    stateObj.applySliceFrame = () => {
      const field = latestFieldRef.current;
      if (!field) return;
      const {
        colormapId: cmapId,
        smoothRendering: smooth,
        nx: curNx,
        ny: curNy,
        nz: curNz,
        sliceAxis: ax,
        sliceIndex: sIdx,
        showSlice: vis,
        sliceOpacity: opac,
      } = propsRef.current;

      sliceMesh.visible = vis;
      sliceMat.opacity = opac;

      const { width, height } = field;
      if (
        !stateObj.sliceTexture ||
        stateObj.sliceTexW !== width ||
        stateObj.sliceTexH !== height
      ) {
        if (stateObj.sliceTexture) stateObj.sliceTexture.dispose();
        const rgba = new Uint8Array(width * height * 4);
        const tex = new THREE.DataTexture(rgba, width, height, THREE.RGBAFormat);
        tex.flipY = true;
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.generateMipmaps = false;
        stateObj.sliceRgba = rgba;
        stateObj.sliceTexture = tex;
        stateObj.sliceTexW = width;
        stateObj.sliceTexH = height;
        sliceMat.map = tex;
        sliceMat.needsUpdate = true;
      }

      const filter = smooth ? THREE.LinearFilter : THREE.NearestFilter;
      if (stateObj.sliceTexture.magFilter !== filter) {
        stateObj.sliceTexture.magFilter = filter;
        stateObj.sliceTexture.minFilter = filter;
        stateObj.sliceTexture.needsUpdate = true;
      }

      const obsFrame = latestObstacleRef.current;
      const obsMask =
        obsFrame && obsFrame.width === width && obsFrame.height === height
          ? obsFrame.payload
          : null;
      const lut = COLORMAPS[cmapId].lut;
      renderScalarFieldToRgba(
        field.payload,
        obsMask,
        width,
        height,
        lut,
        stateObj.sliceRgba!,
        false,
      );
      // Dilate fluid RGB into 1-ring solid pixels BEFORE zeroing alpha -> zero dark bilinear halo!
      if (obsMask && stateObj.sliceRgba) {
        dilateFluidIntoSolidRgba(stateObj.sliceRgba, obsMask, width, height, true);
      }
      stateObj.sliceTexture.needsUpdate = true;

      if (ax === "xz") {
        sliceMesh.scale.set(curNx, curNz, 1);
        sliceMesh.rotation.set(Math.PI / 2, 0, 0);
        sliceMesh.position.set(0, sIdx + 0.5 - curNy * 0.5, 0);
      } else if (ax === "yz") {
        sliceMesh.scale.set(curNz, curNy, 1);
        sliceMesh.rotation.set(0, -Math.PI / 2, 0);
        sliceMesh.position.set(sIdx + 0.5 - curNx * 0.5, 0, 0);
      } else {
        sliceMesh.scale.set(curNx, curNy, 1);
        sliceMesh.rotation.set(0, 0, 0);
        sliceMesh.position.set(0, 0, sIdx + 0.5 - curNz * 0.5);
      }

      setBounds((prev) =>
        prev.min === field.minVal && prev.max === field.maxVal
          ? prev
          : { min: field.minVal, max: field.maxVal },
      );
    };

    stateObj.applySurfaceFrame = () => {
      const sFrame = latestSurfaceRef.current;
      const { surfaceMode: sMode } = propsRef.current;
      if (!sFrame || sMode === "solid") return;
      const geo = obstacleMesh.geometry;
      const posAttr = geo.attributes.position as THREE.BufferAttribute | undefined;
      const colAttr = geo.attributes.color as THREE.BufferAttribute | undefined;
      const scaAttr = geo.attributes.aSurfaceScalar as THREE.BufferAttribute | undefined;
      if (!posAttr || !colAttr || !scaAttr) return;
      const nVerts = posAttr.count;
      if (nVerts === 0 || sFrame.count !== nVerts) return;

      // Diverging RdBu for pressure Cp, Turbo for near-wall speed (linear-sRGB for Three.js)
      const linLut =
        sFrame.modeId === 1
          ? COLORMAPS.turbo.lutLinearRgb
          : COLORMAPS.rdbu.lutLinearRgb;
      const src = sFrame.data;
      const colArr = colAttr.array as Float32Array;
      const scaArr = scaAttr.array as Float32Array;
      const inv255 = 1.0 / 255.0;

      for (let i = 0; i < nVerts; i++) {
        const q = src[i];
        const lOff = q * 3;
        const dOff = i * 3;
        colArr[dOff] = linLut[lOff];
        colArr[dOff + 1] = linLut[lOff + 1];
        colArr[dOff + 2] = linLut[lOff + 2];
        scaArr[i] = q * inv255;
      }

      colAttr.needsUpdate = true;
      scaAttr.needsUpdate = true;

      setSurfaceBounds((prev) =>
        prev.min === sFrame.minVal &&
        prev.max === sFrame.maxVal &&
        prev.modeId === sFrame.modeId
          ? prev
          : { min: sFrame.minVal, max: sFrame.maxVal, modeId: sFrame.modeId },
      );
    };

    stateObj.applyParticlesFrame = () => {
      const pFrame = latestParticlesRef.current;
      const {
        nx: curNx,
        ny: curNy,
        nz: curNz,
        showParticles: vis,
        uInlet: uRef,
      } = propsRef.current;
      streaksObj.visible = vis;
      if (!pFrame || !vis) return;

      const count = Math.min(pFrame.count, MAX_PARTICLES);
      if (count !== lastParticleCount || pFrame.step < lastParticleStep) {
        histHead = 0;
        histFilled = 0;
        lastParticleCount = count;
      }

      // Only push a new history slot when simulation actually advanced (avoid collapsing trails on pause)
      const shouldPush = histFilled === 0 || pFrame.step !== lastParticleStep;
      const hx = curNx * 0.5;
      const hy = curNy * 0.5;
      const hz = curNz * 0.5;

      if (shouldPush) {
        lastParticleStep = pFrame.step;
        histHead = (histHead + 1) % STREAK_HISTORY;
        if (histFilled < STREAK_HISTORY) histFilled++;

        const data = pFrame.data;
        const slotPosBase = histHead * MAX_PARTICLES * 3;
        const slotSpdBase = histHead * MAX_PARTICLES;
        for (let i = 0; i < count; i++) {
          const sOff = i * 4;
          const dOff = slotPosBase + i * 3;
          histPos[dOff] = data[sOff] - hx;
          histPos[dOff + 1] = data[sOff + 1] - hy;
          histPos[dOff + 2] = data[sOff + 2] - hz;
          histSpd[slotSpdBase + i] = data[sOff + 3];
        }
      }

      const invSpeedMax = 1.0 / Math.max(0.03, uRef * 1.6);
      const linLut = COLORMAPS.turbo.lutLinearRgb;
      let segVerts = 0;

      if (histFilled === 1) {
        // First single frame: emit crisp short streamwise tracer dashes so paused frames remain visible
        const slotPosBase = histHead * MAX_PARTICLES * 3;
        const slotSpdBase = histHead * MAX_PARTICLES;
        for (let i = 0; i < count; i++) {
          const pOff = slotPosBase + i * 3;
          const x = histPos[pOff];
          const y = histPos[pOff + 1];
          const z = histPos[pOff + 2];
          const spd = histSpd[slotSpdBase + i];
          const lIdx = Math.round(Math.min(1, Math.max(0, spd * invSpeedMax)) * 255) * 3;
          const r = linLut[lIdx];
          const g = linLut[lIdx + 1];
          const b = linLut[lIdx + 2];
          const vOff = segVerts * 3;
          streakPos[vOff] = x;
          streakPos[vOff + 1] = y;
          streakPos[vOff + 2] = z;
          streakPos[vOff + 3] = x - 0.7;
          streakPos[vOff + 4] = y;
          streakPos[vOff + 5] = z;
          streakCol[vOff] = r;
          streakCol[vOff + 1] = g;
          streakCol[vOff + 2] = b;
          streakCol[vOff + 3] = r * 0.55;
          streakCol[vOff + 4] = g * 0.55;
          streakCol[vOff + 5] = b * 0.55;
          segVerts += 2;
        }
      } else {
        // Build multi-segment velocity-aligned streaklines from newest -> oldest
        const nSteps = histFilled - 1;
        for (let i = 0; i < count; i++) {
          for (let k = 0; k < nSteps; k++) {
            const sNew = (histHead - k + STREAK_HISTORY) % STREAK_HISTORY;
            const sOld = (histHead - k - 1 + STREAK_HISTORY) % STREAK_HISTORY;
            const pNew = sNew * MAX_PARTICLES * 3 + i * 3;
            const pOld = sOld * MAX_PARTICLES * 3 + i * 3;

            const x0 = histPos[pNew];
            const y0 = histPos[pNew + 1];
            const z0 = histPos[pNew + 2];
            const x1 = histPos[pOld];
            const y1 = histPos[pOld + 1];
            const z1 = histPos[pOld + 2];

            const dx = x0 - x1;
            const dy = y0 - y1;
            const dz = z0 - z1;
            if (dx * dx + dy * dy + dz * dz > MAX_JUMP_SQ) {
              break; // Particle respawned at inlet: cut streak cleanly
            }

            const spd0 = histSpd[sNew * MAX_PARTICLES + i];
            const spd1 = histSpd[sOld * MAX_PARTICLES + i];
            const l0 = Math.round(Math.min(1, Math.max(0, spd0 * invSpeedMax)) * 255) * 3;
            const l1 = Math.round(Math.min(1, Math.max(0, spd1 * invSpeedMax)) * 255) * 3;

            // Gently attenuate tail luminance so streaks read directionally
            const fade0 = 1.0 - 0.52 * (k / Math.max(1, STREAK_HISTORY - 1));
            const fade1 = 1.0 - 0.52 * ((k + 1) / Math.max(1, STREAK_HISTORY - 1));

            const vOff = segVerts * 3;
            streakPos[vOff] = x0;
            streakPos[vOff + 1] = y0;
            streakPos[vOff + 2] = z0;
            streakPos[vOff + 3] = x1;
            streakPos[vOff + 4] = y1;
            streakPos[vOff + 5] = z1;

            streakCol[vOff] = linLut[l0] * fade0;
            streakCol[vOff + 1] = linLut[l0 + 1] * fade0;
            streakCol[vOff + 2] = linLut[l0 + 2] * fade0;
            streakCol[vOff + 3] = linLut[l1] * fade1;
            streakCol[vOff + 4] = linLut[l1 + 1] * fade1;
            streakCol[vOff + 5] = linLut[l1 + 2] * fade1;
            segVerts += 2;
          }
        }
      }

      streaksGeo.setDrawRange(0, segVerts);
      (streaksGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
      (streaksGeo.attributes.color as THREE.BufferAttribute).needsUpdate = true;
    };

    threeRef.current = stateObj;
    rebuildTunnelFrame();
    setCameraPreset("iso");
    syncObstacleMaterialMode();

    // Register direct GPU update triggers (zero React re-renders per binary WS frame)
    paintTriggerRef.current = () => stateObj.applySliceFrame();
    particlesTriggerRef.current = () => stateObj.applyParticlesFrame();
    surfaceTriggerRef.current = () => stateObj.applySurfaceFrame();
    captureTriggerRef.current = () => renderer.render(scene, camera);

    // Paint any already-buffered frames immediately
    stateObj.applySliceFrame();
    stateObj.applyParticlesFrame();
    stateObj.applySurfaceFrame();

    const resizeObserver = new ResizeObserver(() => {
      const w = Math.max(100, container.clientWidth);
      const h = Math.max(100, container.clientHeight);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    resizeObserver.observe(container);

    let rafId = 0;
    const animate = () => {
      rafId = window.requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      window.cancelAnimationFrame(rafId);
      resizeObserver.disconnect();
      paintTriggerRef.current = null;
      particlesTriggerRef.current = null;
      surfaceTriggerRef.current = null;
      captureTriggerRef.current = null;
      canvasExportRef.current = null;
      controls.dispose();
      envRT.dispose();
      obstacleMesh.geometry.dispose();
      obstacleMat.dispose();
      sliceMesh.geometry.dispose();
      sliceMat.dispose();
      if (stateObj.sliceTexture) stateObj.sliceTexture.dispose();
      streaksGeo.dispose();
      streaksMat.dispose();
      streamlinesObj.geometry.dispose();
      streamlinesMat.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
      threeRef.current = null;
    };
  }, [
    canvasExportRef,
    captureTriggerRef,
    latestFieldRef,
    latestObstacleRef,
    latestParticlesRef,
    latestSurfaceRef,
    paintTriggerRef,
    particlesTriggerRef,
    surfaceTriggerRef,
  ]);

  // Sync theme, IBL intensity, domain box, and floor shadow receiver when theme or 3D grid changes
  useEffect(() => {
    const t = threeRef.current;
    if (!t) return;
    const isDark = theme === "dark";
    t.scene.background = new THREE.Color(isDark ? 0x16191e : 0xf4f6f8);
    t.scene.environmentIntensity = isDark ? 0.30 : 0.42;
    t.syncObstacleMaterialMode();
    t.rebuildTunnelFrame();
  }, [theme, nx, ny, nz]);

  // Reset streakline ring buffer when 3D domain or obstacle changes
  useEffect(() => {
    threeRef.current?.resetStreakHistory();
  }, [meshVersion, nx, ny, nz]);

  // Sync visibility, opacity, surface Cp mode, colormap, and slice position immediately
  useEffect(() => {
    const t = threeRef.current;
    if (!t) return;
    t.obstacleMesh.visible = showObstacle3D;
    t.streaksObj.visible = showParticles;
    t.streamlinesObj.visible = showStreamlines;
    t.syncObstacleMaterialMode();
    t.applySliceFrame();
    t.applyParticlesFrame();
    t.applySurfaceFrame();
  }, [
    colormapId,
    smoothRendering,
    sliceAxis,
    sliceIndex,
    showSlice,
    sliceOpacity,
    showObstacle3D,
    surfaceMode,
    showParticles,
    showStreamlines,
    nx,
    ny,
    nz,
  ]);

  // Fetch smooth CAD / uploaded STL triangle mesh whenever geometry or grid changes
  useEffect(() => {
    let cancelled = false;
    const fetchMesh = async () => {
      try {
        const resp = await fetch(`/api/3d/obstacle-mesh?v=${meshVersion}`);
        if (!resp.ok || cancelled) return;
        const buf = await resp.arrayBuffer();
        if (cancelled || buf.byteLength < 4) return;
        const nVerts = new DataView(buf).getUint32(0, true);
        const expected = 4 + nVerts * 3 * 4 * 2;
        if (buf.byteLength < expected) return;

        const positions = new Float32Array(buf, 4, nVerts * 3);
        const normals = new Float32Array(buf, 4 + nVerts * 3 * 4, nVerts * 3);

        const t = threeRef.current;
        if (!t) return;

        // Pre-allocate vertex color + aSurfaceScalar buffers for zero-alloc live Cp updates
        const initColors = new Float32Array(nVerts * 3);
        initColors.fill(0.56);
        const initScalars = new Float32Array(nVerts);
        initScalars.fill(0.5);

        const newGeo = new THREE.BufferGeometry();
        newGeo.setAttribute(
          "position",
          new THREE.BufferAttribute(new Float32Array(positions), 3),
        );
        newGeo.setAttribute(
          "normal",
          new THREE.BufferAttribute(new Float32Array(normals), 3),
        );
        newGeo.setAttribute("color", new THREE.BufferAttribute(initColors, 3));
        newGeo.setAttribute(
          "aSurfaceScalar",
          new THREE.BufferAttribute(initScalars, 1),
        );
        newGeo.computeBoundingSphere();

        t.obstacleMesh.geometry.dispose();
        t.obstacleMesh.geometry = newGeo;
        t.applySurfaceFrame();
      } catch {
        // Ignore transient network errors during solver switch
      }
    };
    fetchMesh();
    return () => {
      cancelled = true;
    };
  }, [meshVersion, nx, ny, nz]);

  // Fetch compact binary GPU-integrated 3D streamlines when enabled (with visibility & in-flight guards)
  useEffect(() => {
    const t = threeRef.current;
    if (!showStreamlines) {
      if (t) t.streamlinesObj.visible = false;
      return;
    }

    let cancelled = false;
    let inFlight = false;
    const stepsParam = Math.min(180, Math.max(72, Math.round(nx * 1.15)));

    const fetchStreamlines = async () => {
      if (inFlight || document.hidden) return;
      inFlight = true;
      try {
        const resp = await fetch(
          `/api/3d/streamlines-bin?rows=5&cols=5&steps=${stepsParam}`,
        );
        if (!resp.ok || cancelled) return;
        const buf = await resp.arrayBuffer();
        if (cancelled || buf.byteLength < 16) return;
        const curT = threeRef.current;
        if (!curT) return;

        const dv = new DataView(buf);
        const gx = dv.getUint32(0, true);
        const gy = dv.getUint32(4, true);
        const gz = dv.getUint32(8, true);
        const nLines = dv.getUint32(12, true);
        const lengthsOffset = 16;
        const vertsOffset = lengthsOffset + nLines * 4;
        if (buf.byteLength < vertsOffset) return;

        const lengths = new Uint32Array(buf, lengthsOffset, nLines);
        let segCount = 0;
        let totalPts = 0;
        for (let i = 0; i < nLines; i++) {
          const len = lengths[i];
          totalPts += len;
          if (len >= 2) segCount += len - 1;
        }
        if (buf.byteLength < vertsOffset + totalPts * 16) return;
        const pts = new Float32Array(buf, vertsOffset, totalPts * 4);

        const hx = gx * 0.5;
        const hy = gy * 0.5;
        const hz = gz * 0.5;
        const invMax = 1.0 / Math.max(0.03, propsRef.current.uInlet * 1.6);
        const linLut = COLORMAPS.turbo.lutLinearRgb;

        const posArr = new Float32Array(segCount * 6);
        const colArr = new Float32Array(segCount * 6);
        let ptr = 0;
        let ptCursor = 0;

        for (let l = 0; l < nLines; l++) {
          const len = lengths[l];
          for (let i = 0; i < len - 1; i++) {
            const o0 = (ptCursor + i) * 4;
            const o1 = (ptCursor + i + 1) * 4;
            posArr[ptr] = pts[o0] - hx;
            posArr[ptr + 1] = pts[o0 + 1] - hy;
            posArr[ptr + 2] = pts[o0 + 2] - hz;
            posArr[ptr + 3] = pts[o1] - hx;
            posArr[ptr + 4] = pts[o1 + 1] - hy;
            posArr[ptr + 5] = pts[o1 + 2] - hz;

            const i0 =
              Math.round(Math.min(1, Math.max(0, pts[o0 + 3] * invMax)) * 255) * 3;
            const i1 =
              Math.round(Math.min(1, Math.max(0, pts[o1 + 3] * invMax)) * 255) * 3;
            colArr[ptr] = linLut[i0];
            colArr[ptr + 1] = linLut[i0 + 1];
            colArr[ptr + 2] = linLut[i0 + 2];
            colArr[ptr + 3] = linLut[i1];
            colArr[ptr + 4] = linLut[i1 + 1];
            colArr[ptr + 5] = linLut[i1 + 2];
            ptr += 6;
          }
          ptCursor += len;
        }

        const geo = new THREE.BufferGeometry();
        geo.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
        geo.setAttribute("color", new THREE.BufferAttribute(colArr, 3));
        curT.streamlinesObj.geometry.dispose();
        curT.streamlinesObj.geometry = geo;
        curT.streamlinesObj.visible = propsRef.current.showStreamlines;
        setStreamlineCount(nLines);
      } catch {
        // Ignore transient fetch errors
      } finally {
        inFlight = false;
      }
    };

    fetchStreamlines();
    if (paused) {
      return () => {
        cancelled = true;
      };
    }
    const timer = window.setInterval(fetchStreamlines, 1200);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [showStreamlines, paused, meshVersion, nx, ny, nz]);

  const cmap = COLORMAPS[colormapId];
  const displayScale = getDisplayScale(
    mode,
    fieldSpec?.name,
    fieldSpec?.units ?? "",
    unitMapping,
  );
  const minDisplay = bounds.min * displayScale.factor;
  const maxDisplay = bounds.max * displayScale.factor;
  const ticks = [0, 0.25, 0.5, 0.75, 1].map(
    (t) => minDisplay + t * (maxDisplay - minDisplay),
  );

  const sliceAxisLabel =
    sliceAxis === "xz"
      ? `XZ (y=${sliceIndex}/${ny})`
      : sliceAxis === "yz"
        ? `YZ (x=${sliceIndex}/${nx})`
        : `XY (z=${sliceIndex}/${nz})`;

  const surfaceCmap = surfaceMode === "speed" ? COLORMAPS.turbo : COLORMAPS.rdbu;

  return (
    <div
      className="relative flex min-h-[360px] flex-1 flex-col p-3 select-none lg:min-h-0 lg:overflow-hidden lg:px-5 lg:py-3.5"
      style={{ backgroundColor: "var(--bg-stage)" }}
    >
      <div className="mx-auto flex h-full w-full max-w-[1160px] flex-col gap-2">
        {/* Top 3D Plot Caption + Camera Preset Bar */}
        <div
          className="flex flex-wrap items-center justify-between gap-2 text-[12px]"
          style={{ color: "var(--text-secondary)" }}
        >
          <div className="flex flex-wrap items-baseline gap-2">
            <span
              className="font-semibold"
              style={{ color: "var(--text-primary)" }}
            >
              3D-сцена · {fieldSpec?.label ?? "Поле потока"}
            </span>
            {displayScale.units && (
              <span className="font-mono-tabular text-[11px]">
                [{displayScale.units}]
              </span>
            )}
            <span
              className="font-mono-tabular text-[11px]"
              style={{ color: "var(--text-muted)" }}
            >
              — {nx}×{ny}×{nz} · Срез {sliceAxisLabel}
              {showStreamlines && streamlineCount > 0
                ? ` · ${streamlineCount} линий тока`
                : ""}
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            {/* Quick Camera Views */}
            <div
              className="flex overflow-hidden rounded-[3px] border text-[10.5px]"
              style={{ borderColor: "var(--border)" }}
            >
              {(
                [
                  ["iso", "Изо"],
                  ["xy", "XY"],
                  ["xz", "XZ"],
                  ["yz", "YZ"],
                ] as Array<[CameraPreset, string]>
              ).map(([preset, label], idx) => (
                <button
                  key={preset}
                  type="button"
                  onClick={() => threeRef.current?.setCameraPreset(preset)}
                  className="px-2 py-0.5 transition-colors"
                  style={{
                    backgroundColor: "var(--bg-control)",
                    color: "var(--text-secondary)",
                    borderLeft: idx > 0 ? "1px solid var(--border)" : "none",
                  }}
                  title={`Камера: ${label}`}
                >
                  {label}
                </button>
              ))}
            </div>

            {/* Switch to flat 2D Slice Probe view */}
            <button
              type="button"
              onClick={onSwitchTo2DSlice}
              className="rounded-[3px] border px-2 py-0.5 text-[10.5px] transition-colors"
              style={{
                backgroundColor: "var(--bg-control)",
                borderColor: "var(--border)",
                color: "var(--text-primary)",
              }}
              title="Переключиться на плоский 2D-срез с зондом"
            >
              2D-срез / Зонд
            </button>
          </div>
        </div>

        {/* Interactive Three.js WebGL Stage */}
        <div
          className="relative min-h-[280px] flex-1 overflow-hidden rounded-[2px] border"
          style={{
            borderColor: "var(--border-strong)",
            backgroundColor: "var(--bg-surface)",
          }}
        >
          <div ref={mountRef} className="h-full w-full cursor-grab active:cursor-grabbing" />

          {webglError && (
            <div
              className="absolute inset-0 flex flex-col items-center justify-center gap-2 p-4 text-center text-[12px]"
              style={{
                backgroundColor: "var(--bg-surface)",
                color: "var(--text-secondary)",
              }}
            >
              <span>WebGL недоступен: {webglError}</span>
              <button
                type="button"
                onClick={onSwitchTo2DSlice}
                className="rounded-[3px] border px-3 py-1 text-[11px]"
                style={{
                  backgroundColor: "var(--accent)",
                  borderColor: "var(--accent)",
                  color: "var(--accent-text)",
                }}
              >
                Открыть плоский 2D-срез
              </button>
            </div>
          )}

          {/* Compact Surface Cp / Wall Speed Mini-Scale */}
          {showObstacle3D && surfaceMode !== "solid" && (
            <div
              className="font-mono-tabular pointer-events-none absolute top-2.5 right-2.5 flex items-center gap-2 rounded-[2px] border px-2 py-1 text-[10px]"
              style={{
                backgroundColor: "var(--bg-surface)",
                borderColor: "var(--border)",
                color: "var(--text-secondary)",
                opacity: 0.94,
              }}
            >
              <span className="font-medium" style={{ color: "var(--text-primary)" }}>
                {surfaceMode === "cp" ? "Тело Cp" : "Тело |u|/U∞"}
              </span>
              <span>{surfaceBounds.min.toFixed(1)}</span>
              <span
                className="inline-block h-2 w-18 rounded-[1px] border"
                style={{
                  background: surfaceCmap.cssGradient,
                  borderColor: "rgba(0,0,0,0.22)",
                }}
              />
              <span>
                {surfaceBounds.max > 0 && surfaceMode === "cp"
                  ? `+${surfaceBounds.max.toFixed(1)}`
                  : surfaceBounds.max.toFixed(1)}
              </span>
            </div>
          )}

          {/* Compact Orbit Hint */}
          <div
            className="font-mono-tabular pointer-events-none absolute bottom-2 left-2.5 rounded-[2px] border px-2 py-0.5 text-[10px]"
            style={{
              backgroundColor: "var(--bg-surface)",
              borderColor: "var(--border)",
              color: "var(--text-muted)",
              opacity: 0.9,
            }}
          >
            ЛКМ: вращение · ПКМ: сдвиг · Колесо: масштаб · X (красн.) = поток +U∞
          </div>
        </div>

        {/* Scientific 5-Tick Colorbar Scale */}
        <div
          className="shrink-0 rounded-[2px] border px-3 py-1.5"
          style={{
            backgroundColor: "var(--bg-surface)",
            borderColor: "var(--border)",
          }}
        >
          <div className="flex items-center gap-3">
            <span
              className="w-16 shrink-0 text-[11px] font-medium"
              style={{ color: "var(--text-secondary)" }}
            >
              {cmap.label}
            </span>
            <div className="flex flex-1 flex-col">
              <div
                className="h-2.5 w-full rounded-[1px] border"
                style={{
                  background: cmap.cssGradient,
                  borderColor: "rgba(0,0,0,0.2)",
                }}
              />
              <div className="mt-1 flex justify-between">
                {ticks.map((val, idx) => (
                  <div key={idx} className="flex flex-col items-center">
                    <span
                      className="mb-0.5 block h-1 w-px"
                      style={{ backgroundColor: "var(--border-strong)" }}
                    />
                    <span
                      className="font-mono-tabular text-[10px]"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      {formatTick(val)}
                      {idx === ticks.length - 1 && displayScale.units
                        ? ` ${displayScale.units}`
                        : ""}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
