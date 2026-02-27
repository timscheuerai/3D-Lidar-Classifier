/**
 * viewer.js -- Three.js point-cloud viewer for labelled PLY files.
 *
 * Exports:
 *   initViewer(containerId)                  -- set up scene, camera, renderer, controls
 *   loadPointCloud(arrayBuffer, colorMode)   -- parse PLY, display cloud; returns Set of label ids
 *   setColorMode(mode)                       -- "original" | "labels"
 *   setPointSize(size)                       -- update point size
 *   getPointCloudBuffer()                    -- return the raw PLY ArrayBuffer for download
 *   getPointStats()                          -- return { total, displayed } counts
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// ---- Module state ----
let renderer, scene, camera, controls, points, animId;
let originalColors = null;   // Float32Array (r,g,b per vertex, 0-1)
let labelColors    = null;   // Float32Array
let currentMode    = 'original';
let rawBuffer      = null;   // keep for download
let totalPointCount = 0;
let displayedPointCount = 0;

// Max points to render for smooth interaction.
// Above this threshold we uniformly subsample for display.
const MAX_DISPLAY_POINTS = 500_000;

// 200-colour palette matching backend ScanNet200 CLASS_COLORS (RGB 0-1)
// First 40 hand-tuned for common indoor classes; rest golden-ratio spaced in HSV.
const PALETTE = (function() {
  const base = [
    [0.682,0.780,0.910], [0.769,0.612,0.580], [0.596,0.875,0.541], [0.969,0.714,0.824],
    [1.000,0.596,0.588], [0.859,0.859,0.553], [0.173,0.627,0.173], [1.000,0.498,0.055],
    [0.780,0.780,0.780], [0.620,0.855,0.898], [0.620,0.855,0.898], [0.737,0.741,0.133],
    [1.000,0.843,0.000], [0.549,0.337,0.294], [0.773,0.690,0.835], [0.122,0.467,0.706],
    [1.000,0.498,0.055], [0.580,0.404,0.741], [0.090,0.745,0.812], [0.839,0.153,0.157],
    [0.890,0.467,0.761], [0.969,0.714,0.824], [0.498,0.498,0.498], [1.000,0.271,0.000],
    [1.000,1.000,0.000], [0.173,0.627,0.173], [0.596,0.875,0.541], [0.890,0.467,0.761],
    [0.580,0.404,0.741], [0.769,0.612,0.580], [0.502,0.000,0.502], [0.780,0.780,0.780],
    [0.737,0.741,0.133], [0.859,0.859,0.553], [0.302,0.686,0.290], [1.000,0.733,0.471],
    [0.000,0.749,1.000], [0.969,0.714,0.824], [0.969,0.714,0.824], [0.580,0.404,0.741],
  ];
  // Generate remaining 160 colors using golden ratio HSV spacing
  function hsvToRgb(h, s, v) {
    let r, g, b;
    const i = Math.floor(h * 6);
    const f = h * 6 - i;
    const p = v * (1 - s);
    const q = v * (1 - f * s);
    const t = v * (1 - (1 - f) * s);
    switch (i % 6) {
      case 0: r = v; g = t; b = p; break;
      case 1: r = q; g = v; b = p; break;
      case 2: r = p; g = v; b = t; break;
      case 3: r = p; g = q; b = v; break;
      case 4: r = t; g = p; b = v; break;
      case 5: r = v; g = p; b = q; break;
    }
    return [r, g, b];
  }
  const result = [...base];
  for (let i = 0; result.length < 200; i++) {
    const hue = (i * 0.618033988749895) % 1.0;
    const sat = 0.65 + (i % 3) * 0.15;
    const val = 0.75 + (i % 4) * 0.06;
    result.push(hsvToRgb(hue, Math.min(sat, 1), Math.min(val, 1)));
  }
  return result;
})();

// ---- Public API ----

export function initViewer(containerId) {
  const container = document.getElementById(containerId);
  if (!container) throw new Error(`Container #${containerId} not found`);

  // Clean up previous instance
  if (animId) cancelAnimationFrame(animId);
  if (renderer) {
    renderer.dispose();
    renderer.domElement.remove();
  }

  // Renderer
  renderer = new THREE.WebGLRenderer({ antialias: false }); // no AA for perf
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setClearColor(0x12121c);
  container.appendChild(renderer.domElement);

  // Scene
  scene = new THREE.Scene();
  scene.add(new THREE.AmbientLight(0xffffff, 1));

  // Camera
  camera = new THREE.PerspectiveCamera(60, 1, 0.01, 5000);
  camera.position.set(0, 5, 10);

  // Controls
  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.12;
  controls.screenSpacePanning = true;

  // Sizing
  function resize() {
    const w = container.clientWidth;
    const h = container.clientHeight;
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  window.addEventListener('resize', resize);
  resize();

  // Render loop
  (function loop() {
    animId = requestAnimationFrame(loop);
    controls.update();
    renderer.render(scene, camera);
  })();
}

export function loadPointCloud(arrayBuffer, colorMode = 'original') {
  rawBuffer = arrayBuffer;
  const parsed = parsePLY(arrayBuffer);

  const n = parsed.count;
  totalPointCount = n;

  // Determine if we need to downsample for display
  const step = n > MAX_DISPLAY_POINTS ? Math.ceil(n / MAX_DISPLAY_POINTS) : 1;
  const displayN = Math.ceil(n / step);
  displayedPointCount = displayN;

  if (step > 1) {
    console.log(`Point cloud has ${n.toLocaleString()} points — displaying every ${step}th point (${displayN.toLocaleString()}) for smooth rendering.`);
  }

  // Build downsampled arrays
  const dispPositions = new Float32Array(displayN * 3);
  originalColors = new Float32Array(displayN * 3);
  labelColors    = new Float32Array(displayN * 3);
  const labelSet = new Set();

  let di = 0;
  for (let i = 0; i < n; i += step) {
    const di3 = di * 3;
    const i3 = i * 3;

    dispPositions[di3]     = parsed.positions[i3];
    dispPositions[di3 + 1] = parsed.positions[i3 + 1];
    dispPositions[di3 + 2] = parsed.positions[i3 + 2];

    originalColors[di3]     = parsed.red[i] / 255;
    originalColors[di3 + 1] = parsed.green[i] / 255;
    originalColors[di3 + 2] = parsed.blue[i] / 255;

    const lbl = parsed.label[i];
    labelSet.add(lbl);
    // -1 = unlabelled → dark grey; otherwise use palette
    const c = lbl < 0
      ? [0.15, 0.15, 0.15]
      : PALETTE[((lbl % PALETTE.length) + PALETTE.length) % PALETTE.length];
    labelColors[di3]     = c[0];
    labelColors[di3 + 1] = c[1];
    labelColors[di3 + 2] = c[2];

    di++;
  }

  // Geometry
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(dispPositions, 3));

  const colors = colorMode === 'labels' ? labelColors : originalColors;
  geom.setAttribute('color', new THREE.Float32BufferAttribute(colors.slice(), 3));
  currentMode = colorMode;

  // Remove old cloud
  if (points) {
    scene.remove(points);
    points.geometry.dispose();
    points.material.dispose();
  }

  // Material — slightly larger points when downsampled to fill gaps
  const mat = new THREE.PointsMaterial({
    size: 2,
    vertexColors: true,
    sizeAttenuation: true,
  });

  points = new THREE.Points(geom, mat);
  scene.add(points);

  // Auto-fit camera
  geom.computeBoundingBox();
  geom.computeBoundingSphere();
  const sphere = geom.boundingSphere;
  const center = sphere.center;
  const radius = sphere.radius || 10;

  controls.target.copy(center);
  camera.position.set(center.x + radius * 1.2, center.y + radius * 0.8, center.z + radius * 1.2);
  camera.near = radius * 0.001;
  camera.far  = radius * 20;
  camera.updateProjectionMatrix();
  controls.update();

  // Auto point size heuristic — use displayed count for density calc
  // and bump size slightly when downsampled so gaps aren't visible
  const density = displayN / (radius * radius);
  let autoSize = Math.max(0.5, Math.min(6, radius / Math.sqrt(density) * 2));
  if (step > 1) autoSize = Math.min(8, autoSize * Math.sqrt(step) * 0.8);
  mat.size = autoSize;
  const slider = document.getElementById('point-size-slider');
  if (slider) slider.value = autoSize.toFixed(2);

  return labelSet;
}

export function setColorMode(mode) {
  if (!points) return;
  currentMode = mode;
  const colAttr = points.geometry.getAttribute('color');
  const src = mode === 'labels' ? labelColors : originalColors;
  colAttr.array.set(src);
  colAttr.needsUpdate = true;
}

export function setPointSize(size) {
  if (points) points.material.size = size;
}

export function getPointCloudBuffer() {
  return rawBuffer;
}

export function getPointStats() {
  return { total: totalPointCount, displayed: displayedPointCount };
}

// ---- PLY Parser ----

function parsePLY(buffer) {
  const bytes = new Uint8Array(buffer);

  // Find end of header
  const headerEnd = findHeaderEnd(bytes);
  const headerText = new TextDecoder().decode(bytes.slice(0, headerEnd));
  const dataStart = headerEnd; // points to first byte after "end_header\n"

  const lines = headerText.split('\n').map(l => l.trim()).filter(Boolean);

  // Validate magic
  if (lines[0] !== 'ply') throw new Error('Not a PLY file');

  // Detect format
  let format = 'ascii';
  let vertexCount = 0;
  const properties = []; // { name, type }

  let inVertex = false;
  for (const line of lines) {
    if (line.startsWith('format ')) {
      format = line.split(/\s+/)[1]; // ascii | binary_little_endian | binary_big_endian
    } else if (line.startsWith('element vertex')) {
      vertexCount = parseInt(line.split(/\s+/)[2], 10);
      inVertex = true;
    } else if (line.startsWith('element ')) {
      inVertex = false; // another element (e.g. face) -- stop collecting vertex properties
    } else if (inVertex && line.startsWith('property ')) {
      const parts = line.split(/\s+/);
      properties.push({ type: parts[1], name: parts[2] });
    }
  }

  if (vertexCount === 0) throw new Error('PLY has no vertices');

  // Prepare output arrays
  const positions  = new Float32Array(vertexCount * 3);
  const red        = new Uint8Array(vertexCount);
  const green      = new Uint8Array(vertexCount);
  const blue       = new Uint8Array(vertexCount);
  const label      = new Int32Array(vertexCount);
  const confidence = new Float32Array(vertexCount);

  if (format === 'binary_little_endian') {
    parseBinaryLE(new DataView(buffer, dataStart), vertexCount, properties,
                  positions, red, green, blue, label, confidence);
  } else if (format === 'ascii') {
    parseASCII(headerText, buffer, dataStart, vertexCount, properties,
               positions, red, green, blue, label, confidence);
  } else {
    throw new Error(`Unsupported PLY format: ${format}`);
  }

  return { count: vertexCount, positions, red, green, blue, label, confidence };
}

function findHeaderEnd(bytes) {
  // Search for "end_header\n"
  const target = new TextEncoder().encode('end_header\n');
  for (let i = 0; i < Math.min(bytes.length, 8192); i++) {
    let match = true;
    for (let j = 0; j < target.length; j++) {
      if (bytes[i + j] !== target[j]) { match = false; break; }
    }
    if (match) return i + target.length;
  }
  // Try \r\n variant
  const targetCR = new TextEncoder().encode('end_header\r\n');
  for (let i = 0; i < Math.min(bytes.length, 8192); i++) {
    let match = true;
    for (let j = 0; j < targetCR.length; j++) {
      if (bytes[i + j] !== targetCR[j]) { match = false; break; }
    }
    if (match) return i + targetCR.length;
  }
  throw new Error('Could not find end_header in PLY');
}

// Size in bytes for each PLY property type
function typeSize(t) {
  switch (t) {
    case 'float':   case 'float32': return 4;
    case 'double':  case 'float64': return 8;
    case 'int':     case 'int32':   return 4;
    case 'uint':    case 'uint32':  return 4;
    case 'short':   case 'int16':   return 2;
    case 'ushort':  case 'uint16':  return 2;
    case 'char':    case 'int8':    return 1;
    case 'uchar':   case 'uint8':   return 1;
    default: throw new Error(`Unknown PLY type: ${t}`);
  }
}

function readValue(dv, offset, type) {
  switch (type) {
    case 'float':   case 'float32': return dv.getFloat32(offset, true);
    case 'double':  case 'float64': return dv.getFloat64(offset, true);
    case 'int':     case 'int32':   return dv.getInt32(offset, true);
    case 'uint':    case 'uint32':  return dv.getUint32(offset, true);
    case 'short':   case 'int16':   return dv.getInt16(offset, true);
    case 'ushort':  case 'uint16':  return dv.getUint16(offset, true);
    case 'char':    case 'int8':    return dv.getInt8(offset);
    case 'uchar':   case 'uint8':   return dv.getUint8(offset);
    default: return 0;
  }
}

function parseBinaryLE(dv, count, properties, positions, red, green, blue, label, confidence) {
  // Pre-compute offsets within a single vertex record
  const propOffsets = [];
  let stride = 0;
  for (const p of properties) {
    propOffsets.push({ name: p.name, type: p.type, offset: stride });
    stride += typeSize(p.type);
  }

  // Map property names to their offset entries
  const map = {};
  for (const po of propOffsets) map[po.name] = po;

  let cursor = 0;
  for (let i = 0; i < count; i++) {
    const base = cursor;

    if (map.x) positions[i * 3]     = readValue(dv, base + map.x.offset, map.x.type);
    if (map.y) positions[i * 3 + 1] = readValue(dv, base + map.y.offset, map.y.type);
    if (map.z) positions[i * 3 + 2] = readValue(dv, base + map.z.offset, map.z.type);

    if (map.red)   red[i]   = readValue(dv, base + map.red.offset,   map.red.type);
    if (map.green) green[i] = readValue(dv, base + map.green.offset, map.green.type);
    if (map.blue)  blue[i]  = readValue(dv, base + map.blue.offset,  map.blue.type);

    if (map.label)      label[i]      = readValue(dv, base + map.label.offset,      map.label.type);
    if (map.confidence) confidence[i] = readValue(dv, base + map.confidence.offset, map.confidence.type);

    cursor += stride;
  }
}

function parseASCII(headerText, buffer, dataStart, count, properties, positions, red, green, blue, label, confidence) {
  const text = new TextDecoder().decode(new Uint8Array(buffer, dataStart));
  const dataLines = text.split('\n').filter(l => l.trim().length > 0);

  // Map property names to column indices
  const nameToIdx = {};
  properties.forEach((p, idx) => { nameToIdx[p.name] = idx; });

  for (let i = 0; i < count; i++) {
    if (i >= dataLines.length) break;
    const vals = dataLines[i].trim().split(/\s+/).map(Number);

    if (nameToIdx.x !== undefined) positions[i * 3]     = vals[nameToIdx.x];
    if (nameToIdx.y !== undefined) positions[i * 3 + 1] = vals[nameToIdx.y];
    if (nameToIdx.z !== undefined) positions[i * 3 + 2] = vals[nameToIdx.z];

    if (nameToIdx.red   !== undefined) red[i]   = vals[nameToIdx.red];
    if (nameToIdx.green !== undefined) green[i] = vals[nameToIdx.green];
    if (nameToIdx.blue  !== undefined) blue[i]  = vals[nameToIdx.blue];

    if (nameToIdx.label      !== undefined) label[i]      = vals[nameToIdx.label];
    if (nameToIdx.confidence !== undefined) confidence[i] = vals[nameToIdx.confidence];
  }
}
