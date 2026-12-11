import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type {
  AppMode,
  BinaryFrame,
  ColormapId,
  FieldSpec,
  ParticlesFrame,
  SliceAxis,
  UnitMapping,
} from "../api/types";
import type { ThemeMode } from "../components/WorkbenchToolbar";
import { COLORMAPS, renderScalarFieldToRgba } from "../viewport2d/colormaps";

export interface Viewport3DProps {
  latestFieldRef: React.MutableRefObject<BinaryFrame | null>;
  latestObstacleRef: React.MutableRefObject<BinaryFrame | null>;
  latestParticlesRef: React.MutableRefObject<ParticlesFrame | null>;
  canvasExportRef: React.MutableRefObject<HTMLCanvasElement | null>;
  paintTriggerRef: React.MutableRefObject<(() => void) | null>;
  particlesTriggerRef: React.MutableRefObject<(() => void) | null>;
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
  showParticles: boolean;
  showStreamlines: boolean;
  onSwitchTo2DSlice: () => void;
}

type CameraPreset = "iso" | "xy" | "xz" | "yz";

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
  canvasExportRef,
  paintTriggerRef,
  particlesTriggerRef,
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
    tunnelGroup: THREE.Group;
    obstacleMesh: THREE.Mesh;
    obstacleMat: THREE.MeshStandardMaterial;
    sliceMesh: THREE.Mesh;
    sliceMat: THREE.MeshBasicMaterial;
    sliceTexture: THREE.DataTexture | null;
    sliceRgba: Uint8Array | null;
    sliceTexW: number;
    sliceTexH: number;
    particlesPoints: THREE.Points;
    particlesPos: Float32Array;
    particlesCol: Float32Array;
    streamlinesObj: THREE.LineSegments;
    applySliceFrame: () => void;
    applyParticlesFrame: () => void;
    rebuildTunnelFrame: () => void;
    setCameraPreset: (preset: CameraPreset) => void;
  } | null>(null);

  // Initialize Three.js WebGLRenderer, OrbitControls, lights, and scene groups once
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: false,
        preserveDrawingBuffer: true,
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
    const initW = Math.max(300, container.clientWidth);
    const initH = Math.max(200, container.clientHeight);
    renderer.setSize(initW, initH);
    container.appendChild(renderer.domElement);
    canvasExportRef.current = renderer.domElement;

    const scene = new THREE.Scene();
    const isDark = propsRef.current.theme === "dark";
    scene.background = new THREE.Color(isDark ? 0x16191e : 0xf4f6f8);

    const camera = new THREE.PerspectiveCamera(40, initW / initH, 0.5, 1200);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.minDistance = 18;
    controls.maxDistance = 420;
    controls.target.set(0, 0, 0);

    // Clean scientific studio lighting (no dramatic neon or specular glare)
    const hemi = new THREE.HemisphereLight(0xffffff, 0x8b95a5, 1.05);
    scene.add(hemi);
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.15);
    keyLight.position.set(80, 110, 95);
    scene.add(keyLight);
    const fillLight = new THREE.DirectionalLight(0xd8e2f0, 0.45);
    fillLight.position.set(-90, -40, -70);
    scene.add(fillLight);

    // 1. Wind-tunnel domain wireframe + floor grid + axes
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

      // Domain wireframe box
      const boxGeo = new THREE.BoxGeometry(curNx, curNy, curNz);
      const edgesGeo = new THREE.EdgesGeometry(boxGeo);
      boxGeo.dispose();
      const boxMat = new THREE.LineBasicMaterial({
        color: dark ? 0x4b5563 : 0x9aa3b2,
        transparent: true,
        opacity: dark ? 0.7 : 0.85,
      });
      tunnelGroup.add(new THREE.LineSegments(edgesGeo, boxMat));

      // Subtle floor reference grid at y = -curNy/2
      const gridVerts: number[] = [];
      const yFloor = -curNy * 0.5;
      const stepX = Math.max(8, Math.round(curNx / 12));
      const stepZ = Math.max(6, Math.round(curNz / 6));
      for (let x = -curNx * 0.5; x <= curNx * 0.5 + 0.01; x += stepX) {
        gridVerts.push(x, yFloor, -curNz * 0.5, x, yFloor, curNz * 0.5);
      }
      for (let z = -curNz * 0.5; z <= curNz * 0.5 + 0.01; z += stepZ) {
        gridVerts.push(-curNx * 0.5, yFloor, z, curNx * 0.5, yFloor, z);
      }
      const gridGeo = new THREE.BufferGeometry();
      gridGeo.setAttribute(
        "position",
        new THREE.Float32BufferAttribute(gridVerts, 3),
      );
      const gridMat = new THREE.LineBasicMaterial({
        color: dark ? 0x2c333f : 0xd5dbe4,
        transparent: true,
        opacity: 0.75,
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

    // 2. Shaded 3D Obstacle Mesh
    const obstacleMat = new THREE.MeshStandardMaterial({
      color: isDark ? 0x8e99aa : 0x4f5968,
      roughness: 0.68,
      metalness: 0.08,
      flatShading: false,
    });
    const obstacleMesh = new THREE.Mesh(new THREE.BufferGeometry(), obstacleMat);
    scene.add(obstacleMesh);

    // 3. Movable Semi-Transparent 2D Scalar Slice Plane
    const sliceMat = new THREE.MeshBasicMaterial({
      transparent: true,
      opacity: propsRef.current.sliceOpacity,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const sliceMesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), sliceMat);
    sliceMesh.renderOrder = 2;
    scene.add(sliceMesh);

    // 4. Live GPU 3D Tracer Particles
    const maxParticles = 4096;
    const particlesPos = new Float32Array(maxParticles * 3);
    const particlesCol = new Float32Array(maxParticles * 3);
    const particlesGeo = new THREE.BufferGeometry();
    particlesGeo.setAttribute(
      "position",
      new THREE.BufferAttribute(particlesPos, 3),
    );
    particlesGeo.setAttribute(
      "color",
      new THREE.BufferAttribute(particlesCol, 3),
    );
    particlesGeo.setDrawRange(0, 0);
    const particlesMat = new THREE.PointsMaterial({
      size: 1.55,
      sizeAttenuation: true,
      vertexColors: true,
      transparent: true,
      opacity: 0.88,
      depthWrite: false,
    });
    const particlesPoints = new THREE.Points(particlesGeo, particlesMat);
    particlesPoints.renderOrder = 3;
    scene.add(particlesPoints);

    // 5. GPU 3D Streamlines
    const streamlinesMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.85,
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
        camera.position.set(dist * 0.56, dist * 0.42, dist * 0.78);
      }
      controls.update();
    };

    const stateObj = {
      scene,
      camera,
      renderer,
      controls,
      tunnelGroup,
      obstacleMesh,
      obstacleMat,
      sliceMesh,
      sliceMat,
      sliceTexture: null as THREE.DataTexture | null,
      sliceRgba: null as Uint8Array | null,
      sliceTexW: 0,
      sliceTexH: 0,
      particlesPoints,
      particlesPos,
      particlesCol,
      streamlinesObj,
      applySliceFrame: () => {},
      applyParticlesFrame: () => {},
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
      // Make solid interior pixels transparent on the slice so the 3D obstacle shines cleanly
      if (obsMask && stateObj.sliceRgba) {
        const rgba = stateObj.sliceRgba;
        for (let idx = 0; idx < obsMask.length; idx++) {
          if (obsMask[idx] !== 0) {
            rgba[idx * 4 + 3] = 0;
          }
        }
      }
      stateObj.sliceTexture.needsUpdate = true;

      // Position and orient the slice plane inside the centered 3D wind tunnel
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

    stateObj.applyParticlesFrame = () => {
      const pFrame = latestParticlesRef.current;
      const {
        nx: curNx,
        ny: curNy,
        nz: curNz,
        showParticles: vis,
        uInlet: uRef,
      } = propsRef.current;
      particlesPoints.visible = vis;
      if (!pFrame || !vis) return;

      const count = Math.min(pFrame.count, maxParticles);
      const data = pFrame.data;
      const hx = curNx * 0.5;
      const hy = curNy * 0.5;
      const hz = curNz * 0.5;
      const invSpeedMax = 1.0 / Math.max(0.03, uRef * 1.6);
      const lut = COLORMAPS.turbo.lut;

      for (let i = 0; i < count; i++) {
        const sOff = i * 4;
        const dOff = i * 3;
        particlesPos[dOff] = data[sOff] - hx;
        particlesPos[dOff + 1] = data[sOff + 1] - hy;
        particlesPos[dOff + 2] = data[sOff + 2] - hz;

        const norm = Math.min(1, Math.max(0, data[sOff + 3] * invSpeedMax));
        const lutIdx = Math.round(norm * 255) * 4;
        particlesCol[dOff] = lut[lutIdx] / 255;
        particlesCol[dOff + 1] = lut[lutIdx + 1] / 255;
        particlesCol[dOff + 2] = lut[lutIdx + 2] / 255;
      }

      particlesGeo.setDrawRange(0, count);
      (particlesGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
      (particlesGeo.attributes.color as THREE.BufferAttribute).needsUpdate = true;
    };

    threeRef.current = stateObj;
    rebuildTunnelFrame();
    setCameraPreset("iso");

    // Register direct frame triggers (zero React re-renders per binary WS frame)
    paintTriggerRef.current = () => stateObj.applySliceFrame();
    particlesTriggerRef.current = () => stateObj.applyParticlesFrame();

    // Paint any already-buffered frames immediately
    stateObj.applySliceFrame();
    stateObj.applyParticlesFrame();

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
      canvasExportRef.current = null;
      controls.dispose();
      obstacleMesh.geometry.dispose();
      obstacleMat.dispose();
      sliceMesh.geometry.dispose();
      sliceMat.dispose();
      if (stateObj.sliceTexture) stateObj.sliceTexture.dispose();
      particlesGeo.dispose();
      particlesMat.dispose();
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
    latestFieldRef,
    latestObstacleRef,
    latestParticlesRef,
    paintTriggerRef,
    particlesTriggerRef,
  ]);

  // Sync theme, domain box, and camera scale when theme or 3D grid changes
  useEffect(() => {
    const t = threeRef.current;
    if (!t) return;
    const isDark = theme === "dark";
    t.scene.background = new THREE.Color(isDark ? 0x16191e : 0xf4f6f8);
    t.obstacleMat.color.setHex(isDark ? 0x8e99aa : 0x4f5968);
    t.rebuildTunnelFrame();
  }, [theme, nx, ny, nz]);

  // Sync visibility, opacity, colormap, and slice position immediately
  useEffect(() => {
    const t = threeRef.current;
    if (!t) return;
    t.obstacleMesh.visible = showObstacle3D;
    t.particlesPoints.visible = showParticles;
    t.streamlinesObj.visible = showStreamlines;
    t.applySliceFrame();
    t.applyParticlesFrame();
  }, [
    colormapId,
    smoothRendering,
    sliceAxis,
    sliceIndex,
    showSlice,
    sliceOpacity,
    showObstacle3D,
    showParticles,
    showStreamlines,
    nx,
    ny,
    nz,
  ]);

  // Fetch exposed-face 3D obstacle mesh whenever geometry or grid changes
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
        const newGeo = new THREE.BufferGeometry();
        newGeo.setAttribute(
          "position",
          new THREE.BufferAttribute(new Float32Array(positions), 3),
        );
        newGeo.setAttribute(
          "normal",
          new THREE.BufferAttribute(new Float32Array(normals), 3),
        );
        newGeo.computeBoundingSphere();
        t.obstacleMesh.geometry.dispose();
        t.obstacleMesh.geometry = newGeo;
      } catch {
        // Ignore transient network errors during solver switch
      }
    };
    fetchMesh();
    return () => {
      cancelled = true;
    };
  }, [meshVersion, nx, ny, nz]);

  // Fetch GPU-integrated 3D streamlines when enabled (and refresh periodically while running)
  useEffect(() => {
    const t = threeRef.current;
    if (!showStreamlines) {
      if (t) t.streamlinesObj.visible = false;
      return;
    }

    let cancelled = false;
    const fetchStreamlines = async () => {
      try {
        const resp = await fetch("/api/3d/streamlines?rows=5&cols=5&steps=64");
        if (!resp.ok || cancelled) return;
        const body = (await resp.json()) as {
          grid: [number, number, number];
          streamlines: number[][][];
        };
        if (cancelled) return;
        const curT = threeRef.current;
        if (!curT) return;

        const [gx, gy, gz] = body.grid;
        const hx = gx * 0.5;
        const hy = gy * 0.5;
        const hz = gz * 0.5;
        const invMax = 1.0 / Math.max(0.03, propsRef.current.uInlet * 1.6);
        const lut = COLORMAPS.turbo.lut;

        let segCount = 0;
        for (const line of body.streamlines) {
          if (line.length >= 2) segCount += line.length - 1;
        }
        const posArr = new Float32Array(segCount * 6);
        const colArr = new Float32Array(segCount * 6);
        let ptr = 0;
        for (const line of body.streamlines) {
          for (let i = 0; i < line.length - 1; i++) {
            const p0 = line[i];
            const p1 = line[i + 1];
            posArr[ptr] = p0[0] - hx;
            posArr[ptr + 1] = p0[1] - hy;
            posArr[ptr + 2] = p0[2] - hz;
            posArr[ptr + 3] = p1[0] - hx;
            posArr[ptr + 4] = p1[1] - hy;
            posArr[ptr + 5] = p1[2] - hz;

            const n0 = Math.min(1, Math.max(0, p0[3] * invMax));
            const n1 = Math.min(1, Math.max(0, p1[3] * invMax));
            const i0 = Math.round(n0 * 255) * 4;
            const i1 = Math.round(n1 * 255) * 4;
            colArr[ptr] = lut[i0] / 255;
            colArr[ptr + 1] = lut[i0 + 1] / 255;
            colArr[ptr + 2] = lut[i0 + 2] / 255;
            colArr[ptr + 3] = lut[i1] / 255;
            colArr[ptr + 4] = lut[i1 + 1] / 255;
            colArr[ptr + 5] = lut[i1 + 2] / 255;
            ptr += 6;
          }
        }

        const geo = new THREE.BufferGeometry();
        geo.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
        geo.setAttribute("color", new THREE.BufferAttribute(colArr, 3));
        curT.streamlinesObj.geometry.dispose();
        curT.streamlinesObj.geometry = geo;
        curT.streamlinesObj.visible = propsRef.current.showStreamlines;
        setStreamlineCount(body.streamlines.length);
      } catch {
        // Ignore transient fetch errors
      }
    };

    fetchStreamlines();
    if (paused) {
      return () => {
        cancelled = true;
      };
    }
    const timer = window.setInterval(fetchStreamlines, 1400);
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
          <div className="flex items-baseline gap-2">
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
