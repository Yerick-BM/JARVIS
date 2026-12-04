import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";

// =====================
// THREE.JS SCENE SETUP
// =====================
const canvas = document.getElementById("neural-canvas");
const tooltip = document.getElementById("node-tooltip");

const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.85;

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(48, window.innerWidth / window.innerHeight, 0.1, 150);
camera.position.set(0, 1.4, 8.8);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.minDistance = 2.2;
controls.maxDistance = 26;
controls.autoRotate = true;
controls.autoRotateSpeed = 0.45;

const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const bloomPass = new UnrealBloomPass(
  new THREE.Vector2(window.innerWidth, window.innerHeight),
  0.32,
  0.35,
  0.45
);
composer.addPass(bloomPass);

// Ambient starfield
const bgCount = 340;
const bgPos = new Float32Array(bgCount * 3);
for (let i = 0; i < bgCount; i++) {
  bgPos[i * 3] = (Math.random() - 0.5) * 34;
  bgPos[i * 3 + 1] = (Math.random() - 0.5) * 24;
  bgPos[i * 3 + 2] = (Math.random() - 0.5) * 34;
}
const bgGeo = new THREE.BufferGeometry();
bgGeo.setAttribute("position", new THREE.BufferAttribute(bgPos, 3));
scene.add(
  new THREE.Points(
    bgGeo,
    new THREE.PointsMaterial({ color: 0x1e3a8a, size: 0.055, transparent: true, opacity: 0.45 })
  )
);

// Holographic orbital rings
function makeRing(radius, tube, opacity) {
  return new THREE.Mesh(
    new THREE.TorusGeometry(radius, tube, 8, 120),
    new THREE.MeshBasicMaterial({
      color: 0x00d4ff,
      transparent: true,
      opacity,
      blending: THREE.AdditiveBlending,
    })
  );
}
const ring1 = makeRing(3.9, 0.006, 0.12);
ring1.rotation.x = Math.PI * 0.48;
const ring2 = makeRing(4.5, 0.004, 0.07);
ring2.rotation.x = -Math.PI * 0.36;
ring2.rotation.y = Math.PI * 0.22;
scene.add(ring1, ring2);

// =====================
// REAL FILESYSTEM 3D NEURAL GRAPH
// =====================
const CATEGORY_COLORS = {
  root: 0xcbd5e1,
  dir: 0x3898b8,
  code: 0x34a889,
  doc: 0xc29248,
  media: 0x8b6bb8,
  other: 0x5b84a8,
};

const graphGroup = new THREE.Group();
scene.add(graphGroup);

let graphData = null;
let nodeMeshes = [];
let nodeMap = new Map();
let edgeSegments = [];
let lineGeo = null;
let lineMat = null;
let pulseGeo = null;
let pulseMat = null;
let pulses = [];
let selectedNode = null;
let hoveredMesh = null;
let activePreviewText = "";
let filterQuery = "";

const sphereGeos = {
  root: new THREE.IcosahedronGeometry(0.24, 2),
  dir: new THREE.SphereGeometry(0.115, 16, 16),
  file: new THREE.SphereGeometry(0.068, 12, 12),
};

function clearGraph() {
  while (graphGroup.children.length > 0) {
    const child = graphGroup.children[0];
    graphGroup.remove(child);
    if (child.material && child.material.dispose) child.material.dispose();
  }
  nodeMeshes = [];
  nodeMap.clear();
  edgeSegments = [];
  pulses = [];
  lineGeo = null;
  pulseGeo = null;
  hoveredMesh = null;
}

function makeTextSprite(label, colorHex = "#e2f1ff") {
  const c = document.createElement("canvas");
  c.width = 256;
  c.height = 48;
  const ctx = c.getContext("2d");
  ctx.font = "600 20px Segoe UI, sans-serif";
  ctx.textAlign = "center";
  ctx.fillStyle = colorHex;
  const text = label.length > 18 ? label.slice(0, 17) + "…" : label;
  ctx.fillText(text, 128, 30);
  const tex = new THREE.CanvasTexture(c);
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, opacity: 0.85, depthWrite: false });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(1.25, 0.24, 1);
  return sprite;
}

function layoutAndRenderGraph(data) {
  clearGraph();
  graphData = data;

  const nodes = data.nodes || [];
  const edges = data.edges || [];
  const childrenByParent = new Map();
  for (const n of nodes) {
    if (n.parent_id !== null && n.parent_id !== undefined) {
      if (!childrenByParent.has(n.parent_id)) childrenByParent.set(n.parent_id, []);
      childrenByParent.get(n.parent_id).push(n);
    }
  }

  // Compute 3D spherical neural coordinates by depth
  const posById = new Map();
  const goldenAngle = Math.PI * (3 - Math.sqrt(5));

  for (const n of nodes) {
    if (n.depth === 0) {
      posById.set(n.id, new THREE.Vector3(0, 0, 0));
    }
  }

  const depth1 = childrenByParent.get(0) || [];
  depth1.forEach((n, i) => {
    const y = depth1.length > 1 ? 1 - (i / (depth1.length - 1)) * 2 : 0;
    const rY = Math.sqrt(Math.max(0, 1 - y * y));
    const theta = goldenAngle * i;
    const radius = n.is_dir ? 2.15 : 1.75;
    posById.set(
      n.id,
      new THREE.Vector3(Math.cos(theta) * rY * radius, y * radius, Math.sin(theta) * rY * radius)
    );
  });

  // Depth 2+ clusters radiate outward from their parent folder
  for (const n of nodes) {
    if (n.depth >= 2) {
      const parentPos = posById.get(n.parent_id) || new THREE.Vector3(0, 1, 0);
      const siblings = childrenByParent.get(n.parent_id) || [n];
      const idx = siblings.indexOf(n);
      const dir = parentPos.clone().normalize();
      if (dir.lengthSq() < 0.001) dir.set(0, 1, 0);

      // Build tangent basis around parent direction
      const up = Math.abs(dir.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
      const tangentA = new THREE.Vector3().crossVectors(dir, up).normalize();
      const tangentB = new THREE.Vector3().crossVectors(dir, tangentA).normalize();

      const angle = (idx / Math.max(1, siblings.length)) * Math.PI * 2 + (n.parent_id * 0.7);
      const spread = 0.55 + (idx % 3) * 0.22;
      const radialPush = 1.05 + (idx % 2) * 0.35;

      const p = parentPos
        .clone()
        .addScaledVector(dir, radialPush)
        .addScaledVector(tangentA, Math.cos(angle) * spread)
        .addScaledVector(tangentB, Math.sin(angle) * spread);
      posById.set(n.id, p);
    }
  }

  // Create interactive 3D node meshes
  for (const n of nodes) {
    const basePos = posById.get(n.id) || new THREE.Vector3();
    const color = CATEGORY_COLORS[n.category] ?? CATEGORY_COLORS.other;
    const geo = n.depth === 0 ? sphereGeos.root : n.is_dir ? sphereGeos.dir : sphereGeos.file;
    const mat = new THREE.MeshBasicMaterial({
      color,
      wireframe: n.depth === 0,
      transparent: true,
      opacity: 0.95,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.copy(basePos);
    mesh.userData = { node: n, basePos: basePos.clone(), baseColor: new THREE.Color(color), baseScale: 1 };
    graphGroup.add(mesh);
    nodeMeshes.push(mesh);
    nodeMap.set(n.id, mesh);

    // Add floating holographic label for root and top-level folders
    if (n.depth === 0 || (n.depth === 1 && n.is_dir)) {
      const sprite = makeTextSprite(n.name, n.depth === 0 ? "#ffffff" : "#9be7ff");
      sprite.position.copy(basePos).add(new THREE.Vector3(0, n.depth === 0 ? 0.36 : 0.22, 0));
      mesh.userData.labelSprite = sprite;
      graphGroup.add(sprite);
    }
  }

  // Build synaptic parent-child lines
  edgeSegments = edges.filter((e) => nodeMap.has(e.source) && nodeMap.has(e.target));
  const linePositions = new Float32Array(edgeSegments.length * 6);
  lineGeo = new THREE.BufferGeometry();
  lineGeo.setAttribute("position", new THREE.BufferAttribute(linePositions, 3));
  lineMat = new THREE.LineBasicMaterial({
    color: 0x2b6b8a,
    transparent: true,
    opacity: 0.24,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  graphGroup.add(new THREE.LineSegments(lineGeo, lineMat));

  // Synaptic impulses gliding along real file connections
  const pulseCount = Math.min(80, Math.max(16, edgeSegments.length));
  pulses = Array.from({ length: pulseCount }, () => ({
    edgeIdx: Math.floor(Math.random() * Math.max(1, edgeSegments.length)),
    t: Math.random(),
    speed: 0.008 + Math.random() * 0.015,
    dir: Math.random() > 0.5 ? 1 : -1,
  }));
  const pulsePositions = new Float32Array(pulseCount * 3);
  pulseGeo = new THREE.BufferGeometry();
  pulseGeo.setAttribute("position", new THREE.BufferAttribute(pulsePositions, 3));
  pulseMat = new THREE.PointsMaterial({
    color: 0x94c5df,
    size: 0.07,
    transparent: true,
    opacity: 0.7,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  graphGroup.add(new THREE.Points(pulseGeo, pulseMat));

  // Update Explorer HUD
  document.getElementById("node-count").textContent = `${nodes.length} NODOS`;
  const pathEl = document.getElementById("current-path");
  pathEl.textContent = data.root;
  pathEl.title = data.root;

  renderQuickRoots(data.quick_roots || [], data.root);
  applyNodeFilter();
}

function renderQuickRoots(roots, activeRoot) {
  const container = document.getElementById("quick-roots");
  container.innerHTML = "";
  for (const r of roots) {
    const btn = document.createElement("button");
    btn.className = "root-pill" + (activeRoot.toLowerCase() === r.path.toLowerCase() ? " active" : "");
    btn.textContent = r.label;
    btn.onclick = () => loadFilesystemGraph(r.path);
    container.appendChild(btn);
  }
}

function applyNodeFilter() {
  const q = filterQuery.trim().toLowerCase();
  for (const mesh of nodeMeshes) {
    const n = mesh.userData.node;
    const match = !q || n.name.toLowerCase().includes(q) || n.path.toLowerCase().includes(q);
    mesh.material.opacity = match ? 0.96 : 0.12;
    mesh.userData.baseScale = q && match ? 1.55 : 1.0;
    if (mesh.userData.labelSprite) {
      mesh.userData.labelSprite.material.opacity = match ? 0.88 : 0.1;
    }
  }
}

async function loadFilesystemGraph(path = null, depth = 2) {
  try {
    const base = `/api/fs/graph?depth=${depth}&max_nodes=240`;
    const url = path ? `${base}&path=${encodeURIComponent(path)}` : base;
    const res = await fetch(url);
    const data = await res.json();
    layoutAndRenderGraph(data);
    // Smooth camera fly-in effect when switching folders
    cameraFlyTarget = new THREE.Vector3(0, 1.1, depth === 1 ? 6.4 : 8.6);
  } catch (err) {
    console.error("Failed to load filesystem graph:", err);
  }
}

// =====================
// RAYCASTING (HOVER, CLICK, DOUBLE-CLICK)
// =====================
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
let pointerDownPos = { x: 0, y: 0 };

function updatePointer(e) {
  const rect = canvas.getBoundingClientRect();
  pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
}

canvas.addEventListener("pointermove", (e) => {
  updatePointer(e);
  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObjects(nodeMeshes, false);

  if (hits.length > 0) {
    const mesh = hits[0].object;
    hoveredMesh = mesh;
    canvas.style.cursor = "pointer";
    const n = mesh.userData.node;
    tooltip.innerHTML = `<strong>${n.name}</strong><span class="tt-sub">${n.size_str} · ${n.is_dir ? "Doble clic para entrar" : n.ext || "archivo"}</span>`;
    tooltip.style.left = `${e.clientX}px`;
    tooltip.style.top = `${e.clientY}px`;
    tooltip.classList.remove("hidden");
  } else {
    hoveredMesh = null;
    canvas.style.cursor = "grab";
    tooltip.classList.add("hidden");
  }
});

canvas.addEventListener("pointerdown", (e) => {
  pointerDownPos = { x: e.clientX, y: e.clientY };
});

canvas.addEventListener("pointerup", (e) => {
  const dist = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
  if (dist > 6) return; // was dragging camera
  updatePointer(e);
  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObjects(nodeMeshes, false);
  if (hits.length > 0) {
    openInspector(hits[0].object.userData.node);
  }
});

canvas.addEventListener("dblclick", (e) => {
  updatePointer(e);
  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObjects(nodeMeshes, false);
  if (hits.length > 0) {
    const n = hits[0].object.userData.node;
    if (n.is_dir) {
      loadFilesystemGraph(n.path, 1);
    } else {
      fetch("/api/fs/open", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: n.path }),
      });
    }
  }
});

// =====================
// NODE INSPECTOR PANEL
// =====================
const insPanel = document.getElementById("inspector-panel");
const insBadge = document.getElementById("ins-badge");
const insName = document.getElementById("ins-name");
const insPath = document.getElementById("ins-path");
const insSize = document.getElementById("ins-size");
const insMod = document.getElementById("ins-mod");
const insEnterBtn = document.getElementById("ins-enter-btn");
const insOpenBtn = document.getElementById("ins-open-btn");
const insAskBtn = document.getElementById("ins-ask-btn");
const insPreview = document.getElementById("ins-preview");

async function openInspector(node) {
  selectedNode = node;
  activePreviewText = "";
  insPanel.classList.remove("hidden");
  insBadge.textContent = node.is_dir ? "CARPETA" : (node.ext || "ARCHIVO").toUpperCase();
  insName.textContent = node.name;
  insPath.textContent = node.path;
  insSize.textContent = node.size_str;
  insMod.textContent = node.modified ? `Mod: ${node.modified}` : "";
  insEnterBtn.classList.toggle("hidden", !node.is_dir);
  insPreview.classList.add("hidden");
  insPreview.textContent = "";

  if (!node.is_dir) {
    try {
      const res = await fetch(`/api/fs/preview?path=${encodeURIComponent(node.path)}`);
      const data = await res.json();
      if (data.ok && data.content) {
        activePreviewText = data.content;
        insPreview.textContent = data.content + (data.truncated ? "\n\n... [truncado]" : "");
        insPreview.classList.remove("hidden");
      }
    } catch (e) {
      console.error(e);
    }
  }
}

document.getElementById("ins-close").onclick = () => {
  insPanel.classList.add("hidden");
  selectedNode = null;
};

insEnterBtn.onclick = () => {
  if (selectedNode && selectedNode.is_dir) {
    loadFilesystemGraph(selectedNode.path, 1);
  }
};

insOpenBtn.onclick = async () => {
  if (!selectedNode) return;
  await fetch("/api/fs/open", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path: selectedNode.path }),
  });
};

insAskBtn.onclick = () => {
  if (!selectedNode || !ws || ws.readyState !== WebSocket.OPEN) return;
  let prompt = `Explícame qué es y para qué sirve este ${selectedNode.is_dir ? "directorio" : "archivo"} en mi computadora: ${selectedNode.path}`;
  if (activePreviewText) {
    prompt += `\n\nContenido (fragmento):\n${activePreviewText.slice(0, 1800)}`;
  }
  ws.send(JSON.stringify({ action: "text_query", text: prompt }));
};

document.getElementById("up-btn").onclick = () => {
  if (graphData && graphData.parent) {
    loadFilesystemGraph(graphData.parent);
  }
};

// Live search in PC files
const fsSearch = document.getElementById("fs-search");
const searchResultsBox = document.getElementById("search-results");
let searchTimer = null;

fsSearch.addEventListener("input", () => {
  filterQuery = fsSearch.value;
  applyNodeFilter();
  clearTimeout(searchTimer);
  const q = filterQuery.trim();
  if (q.length < 2) {
    searchResultsBox.classList.add("hidden");
    searchResultsBox.innerHTML = "";
    return;
  }
  searchTimer = setTimeout(async () => {
    try {
      const rootParam = graphData ? `&root=${encodeURIComponent(graphData.root)}` : "";
      const res = await fetch(`/api/fs/search?q=${encodeURIComponent(q)}${rootParam}`);
      const data = await res.json();
      searchResultsBox.innerHTML = "";
      if (!data.results.length) {
        searchResultsBox.classList.add("hidden");
        return;
      }
      for (const item of data.results.slice(0, 12)) {
        const btn = document.createElement("button");
        btn.className = "search-item";
        btn.textContent = `${item.is_dir ? "📁" : "📄"} ${item.name}`;
        btn.title = item.path;
        btn.onclick = () => {
          if (item.is_dir) loadFilesystemGraph(item.path);
          else openInspector({ ...item, size_str: "Archivo", modified: "", ext: item.name.includes(".") ? "." + item.name.split(".").pop() : "" });
        };
        searchResultsBox.appendChild(btn);
      }
      searchResultsBox.classList.remove("hidden");
    } catch (e) {
      console.error(e);
    }
  }, 260);
});

// =====================
// VOICE-REACTIVE ANIMATION LOOP
// =====================
const STATE_THEMES = {
  idle: { line: new THREE.Color(0x2b6b8a), ring: new THREE.Color(0x3898b8), bloom: 0.28, rotSpeed: 0.35 },
  listening: { line: new THREE.Color(0x2f8f73), ring: new THREE.Color(0x34a889), bloom: 0.45, rotSpeed: 0.65 },
  thinking: { line: new THREE.Color(0xa67c37), ring: new THREE.Color(0x6d5699), bloom: 0.5, rotSpeed: 1.4 },
  speaking: { line: new THREE.Color(0x3882a8), ring: new THREE.Color(0x4da8c4), bloom: 0.45, rotSpeed: 0.85 },
};

let currentState = "idle";
let targetAudioLevel = 0.0;
let smoothAudioLevel = 0.0;
let cameraFlyTarget = null;
const clock = new THREE.Clock();

function animate() {
  requestAnimationFrame(animate);
  const t = clock.getElapsedTime();
  smoothAudioLevel += (targetAudioLevel - smoothAudioLevel) * 0.18;

  if (cameraFlyTarget) {
    camera.position.lerp(cameraFlyTarget, 0.08);
    controls.target.lerp(new THREE.Vector3(0, 0, 0), 0.1);
    if (camera.position.distanceTo(cameraFlyTarget) < 0.05) {
      cameraFlyTarget = null;
    }
  }

  const theme = STATE_THEMES[currentState] || STATE_THEMES.idle;
  controls.autoRotateSpeed = hoveredMesh ? 0.05 : theme.rotSpeed;
  controls.update();

  if (lineMat) lineMat.color.lerp(theme.line, 0.06);
  ring1.material.color.lerp(theme.ring, 0.06);
  ring2.material.color.lerp(theme.line, 0.06);
  ring1.rotation.z += 0.003 + smoothAudioLevel * 0.012;
  ring2.rotation.z -= 0.002 + (currentState === "thinking" ? 0.01 : 0);

  bloomPass.strength += (theme.bloom + smoothAudioLevel * 0.28 - bloomPass.strength) * 0.1;

  // Organic breathing + audio-reactive radial pulse on real file nodes
  const audioBoost = smoothAudioLevel * 0.28;
  for (let i = 0; i < nodeMeshes.length; i++) {
    const m = nodeMeshes[i];
    const bp = m.userData.basePos;
    const wave = Math.sin(t * 1.9 + bp.x * 1.4 + bp.y * 1.3) * 0.035 + audioBoost * 0.3;
    const radialScale = 1.0 + wave;
    m.position.set(bp.x * radialScale, bp.y * radialScale, bp.z * radialScale);
    if (m.userData.labelSprite) {
      const yOff = m.userData.node.depth === 0 ? 0.36 : 0.22;
      m.userData.labelSprite.position.set(m.position.x, m.position.y + yOff, m.position.z);
    }

    const isSelected = selectedNode && selectedNode.id === m.userData.node.id;
    const isHovered = hoveredMesh === m;
    const targetScale = (isHovered || isSelected ? 1.7 : m.userData.baseScale) + smoothAudioLevel * 0.35;
    m.scale.lerp(new THREE.Vector3(targetScale, targetScale, targetScale), 0.15);
  }

  // Sync synaptic lines to animated node positions
  if (lineGeo && edgeSegments.length) {
    const posArr = lineGeo.attributes.position.array;
    for (let e = 0; e < edgeSegments.length; e++) {
      const a = nodeMap.get(edgeSegments[e].source).position;
      const b = nodeMap.get(edgeSegments[e].target).position;
      const idx = e * 6;
      posArr[idx] = a.x; posArr[idx + 1] = a.y; posArr[idx + 2] = a.z;
      posArr[idx + 3] = b.x; posArr[idx + 4] = b.y; posArr[idx + 5] = b.z;
    }
    lineGeo.attributes.position.needsUpdate = true;
  }

  // Animate synaptic pulses along file connections
  if (pulseGeo && edgeSegments.length) {
    const speedMult = currentState === "thinking" ? 3.0 : currentState === "speaking" ? 2.0 : 1.0;
    const pAttr = pulseGeo.attributes.position;
    for (let i = 0; i < pulses.length; i++) {
      const p = pulses[i];
      p.t += p.speed * speedMult * p.dir;
      if (p.t > 1 || p.t < 0) {
        p.edgeIdx = Math.floor(Math.random() * edgeSegments.length);
        p.t = p.dir > 0 ? 0 : 1;
      }
      const edge = edgeSegments[p.edgeIdx];
      const a = nodeMap.get(edge.source).position;
      const b = nodeMap.get(edge.target).position;
      pAttr.setXYZ(i, a.x + (b.x - a.x) * p.t, a.y + (b.y - a.y) * p.t, a.z + (b.z - a.z) * p.t);
    }
    pAttr.needsUpdate = true;
  }

  composer.render();
}
animate();

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  composer.setSize(window.innerWidth, window.innerHeight);
});

// =====================
// JARVIS WEBSOCKET HUD
// =====================
const connDot = document.getElementById("conn-dot");
const modelSelect = document.getElementById("model-select");
const wakeBtn = document.getElementById("wake-btn");
const clearBtn = document.getElementById("clear-btn");
const statePill = document.getElementById("state-pill");
const stateText = document.getElementById("state-text");
const userLine = document.getElementById("user-line");
const jarvisLine = document.getElementById("jarvis-line");
const chatForm = document.getElementById("chat-form");
const textInput = document.getElementById("text-input");
const micBtn = document.getElementById("mic-btn");
const stopBtn = document.getElementById("stop-btn");
const telCpu = document.getElementById("tel-cpu");
const telRam = document.getElementById("tel-ram");
const telTts = document.getElementById("tel-tts");
const telStt = document.getElementById("tel-stt");

let ws = null;
let streamingResponse = "";

function updateWakeUI(enabled, available) {
  if (!available) {
    wakeBtn.classList.remove("active");
    wakeBtn.innerHTML = `<span class="btn-dot"></span> HEY JARVIS: N/A`;
    return;
  }
  wakeBtn.classList.toggle("active", Boolean(enabled));
  wakeBtn.innerHTML = `<span class="btn-dot"></span> HEY JARVIS: ${enabled ? "ON" : "OFF"}`;
}

function setUIState(state, detail) {
  currentState = state;
  statePill.setAttribute("data-state", state);
  const labels = {
    idle: 'ESPERANDO "HEY JARVIS"',
    listening: "ESCUCHANDO...",
    thinking: "PROCESANDO...",
    speaking: "HABLANDO...",
  };
  stateText.textContent = (detail || labels[state] || state).toUpperCase();
  if (state === "idle") targetAudioLevel = 0;
}

async function loadModels() {
  try {
    const res = await fetch("/api/models");
    const data = await res.json();
    modelSelect.innerHTML = "";
    const models = data.models.length ? data.models : [data.active];
    for (const m of models) {
      const opt = document.createElement("option");
      opt.value = m;
      opt.textContent = m;
      if (m === data.active) opt.selected = true;
      modelSelect.appendChild(opt);
    }
  } catch (e) {
    console.error("Error loading models", e);
  }
}

function connectWS() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);

  ws.onopen = () => {
    connDot.classList.remove("offline");
    loadModels();
  };

  ws.onclose = () => {
    connDot.classList.add("offline");
    setTimeout(connectWS, 2000);
  };

  ws.onmessage = (event) => {
    const msg = JSON.parse(event.data);
    switch (msg.type) {
      case "init":
        setUIState(msg.state || "idle");
        updateWakeUI(msg.wake_enabled, msg.wake_available);
        telTts.textContent = `TTS: ${(msg.tts_engine || "--").toUpperCase()}`;
        break;
      case "state":
        setUIState(msg.state, msg.detail);
        break;
      case "level":
        targetAudioLevel = msg.level || 0;
        break;
      case "transcript":
        userLine.textContent = `Tú: ${msg.text}`;
        streamingResponse = "";
        jarvisLine.textContent = "";
        break;
      case "response_chunk":
        streamingResponse += msg.token;
        jarvisLine.textContent = streamingResponse;
        break;
      case "response_done":
        jarvisLine.textContent = msg.text;
        break;
      case "wake_status":
        updateWakeUI(msg.enabled, msg.available);
        break;
      case "telemetry":
        if (msg.data) {
          telCpu.textContent = `CPU: ${msg.data.cpu}%`;
          telRam.textContent = `RAM: ${msg.data.ram_percent}% (${msg.data.ram_used_gb}GB)`;
        }
        telTts.textContent = `TTS: ${(msg.tts_engine || "--").toUpperCase()}`;
        telStt.textContent = `STT: ${(msg.stt_device || "--").toUpperCase()}`;
        updateWakeUI(msg.wake_enabled, msg.wake_available);
        break;
      case "info":
        jarvisLine.textContent = msg.message;
        break;
      case "error":
        jarvisLine.textContent = `Error: ${msg.message}`;
        break;
      case "ui_navigate":
        loadFilesystemGraph(msg.path, 1);
        break;
      case "ui_inspect":
        (async () => {
          await loadFilesystemGraph(msg.parent, 1);
          const match = nodeMeshes.find((m) => m.userData.node.path.toLowerCase() === msg.path.toLowerCase());
          if (match) {
            openInspector(match.userData.node);
          } else {
            openInspector({
              id: -1,
              name: msg.name,
              path: msg.path,
              is_dir: false,
              size_str: "Archivo",
              modified: "",
              ext: msg.name.includes(".") ? "." + msg.name.split(".").pop() : "",
            });
          }
        })();
        break;
    }
  };
}

chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = textInput.value.trim();
  if (!text || !ws || ws.readyState !== WebSocket.OPEN) return;
  ws.send(JSON.stringify({ action: "text_query", text }));
  textInput.value = "";
});

micBtn.addEventListener("click", () => {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ action: "trigger_listen" }));
});

stopBtn.addEventListener("click", () => {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ action: "interrupt" }));
});

wakeBtn.addEventListener("click", () => {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ action: "toggle_wakeword" }));
});

clearBtn.addEventListener("click", () => {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ action: "clear_history" }));
    userLine.textContent = "";
  }
});

modelSelect.addEventListener("change", () => {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ action: "set_model", model: modelSelect.value }));
  }
});

connectWS();
loadFilesystemGraph();

// =====================
// VOICE CLONE (F5-TTS) MODAL & WAV RECORDER
// =====================
const ttsSelect = document.getElementById("tts-select");
const voiceModal = document.getElementById("voice-modal");
const voiceModalBtn = document.getElementById("voice-modal-btn");
const voiceModalClose = document.getElementById("voice-modal-close");
const recVoiceBtn = document.getElementById("rec-voice-btn");
const voiceFileInput = document.getElementById("voice-file-input");
const testVoiceBtn = document.getElementById("test-voice-btn");
const saveVoiceBtn = document.getElementById("save-voice-btn");
const voiceRecStatus = document.getElementById("voice-rec-status");
const voiceRefText = document.getElementById("voice-ref-text");

let pendingWavBlob = null;

async function refreshVoiceStatus() {
  try {
    const res = await fetch("/api/voice/status");
    const st = await res.json();
    ttsSelect.value = st.preferred_engine || "piper";
    if (st.ref_text && !voiceRefText.value) voiceRefText.value = st.ref_text;
    const parts = [];
    parts.push(st.has_f5_model ? "Modelo F5-Spanish listo" : "F5-Spanish descargando...");
    parts.push(st.has_ref_audio ? "Tu voz guardada" : "Sin muestra de voz aún");
    voiceRecStatus.textContent = parts.join(" · ");
  } catch (e) {
    console.error(e);
  }
}

ttsSelect.addEventListener("change", async () => {
  const res = await fetch("/api/tts/engine", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ engine: ttsSelect.value }),
  });
  const data = await res.json();
  ttsSelect.value = data.engine === "f5_tts" ? "f5_tts" : "piper";
  telTts.textContent = `TTS: ${(data.engine || "--").toUpperCase()}`;
});

voiceModalBtn.onclick = () => {
  voiceModal.classList.remove("hidden");
  refreshVoiceStatus();
};

voiceModalClose.onclick = () => {
  voiceModal.classList.add("hidden");
};

voiceFileInput.addEventListener("change", () => {
  const f = voiceFileInput.files?.[0];
  if (f) {
    pendingWavBlob = f;
    voiceRecStatus.textContent = `Archivo listo: ${f.name} (${(f.size / 1024).toFixed(1)} KB)`;
  }
});

function encodeWavPCM16(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);
  let offset = 44;
  for (let i = 0; i < samples.length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

recVoiceBtn.onclick = async () => {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const ctx = new AudioContext({ sampleRate: 24000 });
    const src = ctx.createMediaStreamSource(stream);
    const proc = ctx.createScriptProcessor(4096, 1, 1);
    const chunks = [];
    proc.onaudioprocess = (e) => {
      chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
    };
    src.connect(proc);
    proc.connect(ctx.destination);

    recVoiceBtn.disabled = true;
    let sec = 8;
    voiceRecStatus.textContent = `Grabando... habla claro (${sec}s)`;
    const timer = setInterval(() => {
      sec -= 1;
      if (sec > 0) voiceRecStatus.textContent = `Grabando... habla claro (${sec}s)`;
    }, 1000);

    setTimeout(async () => {
      clearInterval(timer);
      proc.disconnect();
      src.disconnect();
      stream.getTracks().forEach((t) => t.stop());
      const total = chunks.reduce((acc, c) => acc + c.length, 0);
      const merged = new Float32Array(total);
      let pos = 0;
      for (const c of chunks) {
        merged.set(c, pos);
        pos += c.length;
      }
      pendingWavBlob = encodeWavPCM16(merged, ctx.sampleRate);
      await ctx.close();
      recVoiceBtn.disabled = false;
      voiceRecStatus.textContent = `Grabación lista (${(pendingWavBlob.size / 1024).toFixed(1)} KB). Haz clic en Guardar.`;
    }, 8000);
  } catch (err) {
    voiceRecStatus.textContent = `Error de micrófono: ${err.message}`;
    recVoiceBtn.disabled = false;
  }
};

saveVoiceBtn.onclick = async () => {
  if (!pendingWavBlob) {
    voiceRecStatus.textContent = "Primero graba o sube un archivo .wav.";
    return;
  }
  saveVoiceBtn.disabled = true;
  voiceRecStatus.textContent = "Subiendo y procesando muestra (transcripción automática si está vacío)...";
  try {
    const fd = new FormData();
    fd.append("file", pendingWavBlob, "mi_voz.wav");
    fd.append("ref_text", voiceRefText.value.trim());
    const res = await fetch("/api/voice/upload", { method: "POST", body: fd });
    const data = await res.json();
    if (data.ref_text) voiceRefText.value = data.ref_text;
    ttsSelect.value = data.tts_engine === "f5_tts" ? "f5_tts" : "piper";
    telTts.textContent = `TTS: ${(data.tts_engine || "--").toUpperCase()}`;
    voiceRecStatus.textContent = data.clone_ready
      ? "¡Voz guardada y F5-TTS activado!"
      : "Voz guardada (esperando descarga del modelo F5-Spanish).";
  } catch (err) {
    voiceRecStatus.textContent = `Error al guardar: ${err.message}`;
  } finally {
    saveVoiceBtn.disabled = false;
  }
};

testVoiceBtn.onclick = async () => {
  await fetch("/api/voice/test", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({}),
  });
};

refreshVoiceStatus();
