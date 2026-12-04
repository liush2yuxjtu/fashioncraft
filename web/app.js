// FashionCraft Atelier FreeSewing.js parametric drafting + FashionCraft WASM 3D draping
// running in a dedicated Web Worker with a daylight studio WebGL2 stage.

import {
  FREESEWING_DESIGNS,
  draftFreeSewingToFashionCraft,
} from "./freesewing-bridge.js";

const SWATCHES = [
  { name: "Indigo Navy", rgb: [30, 56, 98] },
  { name: "Vermilion Red", rgb: [188, 62, 46] },
  { name: "Pine Green", rgb: [44, 68, 58] },
  { name: "Warm Chalk", rgb: [228, 224, 214] },
  { name: "Charcoal", rgb: [44, 46, 52] },
  { name: "Cobalt", rgb: [42, 92, 168] },
];

const el = (id) => document.getElementById(id);

const ui = {
  atelier: el("atelier"),
  statusText: el("status-text"),
  errorBanner: el("error-banner"),
  btnPlay: el("btn-play"),
  btnStep: el("btn-step"),
  btnReset: el("btn-reset"),
  exportSelect: el("export-select"),
  fsDesign: el("fs-design"),
  fsDesc: el("fs-desc"),
  fsFabric: el("fs-fabric"),
  fsOptions: el("fs-options"),
  swatchRow: el("swatch-row"),
  fcPreset: el("fc-preset"),
  fcDesc: el("fc-desc"),
  specEditor: el("spec-editor"),
  fileImport: el("file-import"),
  btnApplySpec: el("btn-apply-spec"),
  chkUseAvatar: el("chk-use-avatar"),
  rngGender: el("rng-gender"),
  rngHeight: el("rng-height"),
  rngWeight: el("rng-weight"),
  valGender: el("val-gender"),
  valHeight: el("val-height"),
  valWeight: el("val-weight"),
  btnApplyBody: el("btn-apply-body"),
  bmHeight: el("bm-height"),
  bmBust: el("bm-bust"),
  bmWaist: el("bm-waist"),
  bmHip: el("bm-hip"),
  bmArm: el("bm-arm"),
  mGap: el("m-gap"),
  mSteps: el("m-steps"),
  mMesh: el("m-mesh"),
  btnCheck: el("btn-check"),
  btnComfort: el("btn-comfort"),
  diagOutput: el("diag-output"),
  chkAvatarVis: el("chk-avatar-vis"),
  chkWireframe: el("chk-wireframe"),
  btnFrame: el("btn-frame"),
  stageHint: el("stage-hint"),
  progressRail: el("progress-rail"),
  progressFill: el("progress-fill"),
  patternTitle: el("pattern-title"),
  patternMeta: el("pattern-meta"),
  svgPreview: el("svg-preview"),
  canvas: el("gl-canvas"),
};

function showError(msg) {
  ui.errorBanner.textContent = String(msg);
  ui.errorBanner.hidden = false;
  ui.statusText.textContent = "Error";
}

function clearError() {
  ui.errorBanner.hidden = true;
}

function downloadBlob(data, filename, mime) {
  const blob = new Blob([data], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// --- Async RPC client for sim-worker.js ---

class SimClient {
  constructor() {
    this.worker = new Worker("./sim-worker.js", { type: "module" });
    this.seq = 0;
    this.pending = new Map();
    this.worker.onmessage = (e) => {
      const { id, ok, result, error } = e.data;
      const entry = this.pending.get(id);
      if (!entry) return;
      this.pending.delete(id);
      if (ok) entry.resolve(result);
      else entry.reject(new Error(error));
    };
    this.worker.onerror = (err) => {
      showError(`Simulation worker error: ${err.message || err}`);
    };
  }

  call(type, data) {
    const id = ++this.seq;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ id, type, data });
    });
  }
}

// --- Minimal Mat4 helpers (column-major, right-handed Y-up) ---

function mat4Perspective(fovyRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovyRad * 0.5);
  const nf = 1.0 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) * nf, -1,
    0, 0, 2 * far * near * nf, 0,
  ]);
}

function mat4LookAt(eye, target, up) {
  let zx = eye[0] - target[0];
  let zy = eye[1] - target[1];
  let zz = eye[2] - target[2];
  let len = Math.hypot(zx, zy, zz) || 1;
  zx /= len; zy /= len; zz /= len;

  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  len = Math.hypot(xx, xy, xz) || 1;
  xx /= len; xy /= len; xz /= len;

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  return new Float32Array([
    xx, yx, zx, 0,
    xy, yy, zy, 0,
    xz, yz, zz, 0,
    -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
    -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
    -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
    1,
  ]);
}

function mat4Multiply(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[0 * 4 + r] * b[c * 4 + 0] +
        a[1 * 4 + r] * b[c * 4 + 1] +
        a[2 * 4 + r] * b[c * 4 + 2] +
        a[3 * 4 + r] * b[c * 4 + 3];
    }
  }
  return out;
}

// --- Daylight Studio WebGL2 Viewport ---

class DaylightViewport {
  constructor(canvas) {
    this.canvas = canvas;
    this.gl = canvas.getContext("webgl2", { antialias: true, alpha: true, preserveDrawingBuffer: true });
    this.camera = { yaw: 0.34, pitch: 0.12, distance: 1.75, target: [0, 1.12, 0] };
    this.cloth = null;
    this.avatar = null;
    this.wireframe = false;
    this.showAvatar = true;
    this.lastClothPositions = null;

    if (!this.gl) {
      showError("WebGL2 is unavailable in this browser; 2D pattern view and exports remain available.");
      return;
    }
    this._initShaders();
    this._initGrid();
    this._bindControls();
  }

  _compile(type, src) {
    const gl = this.gl;
    const shader = gl.createShader(type);
    gl.shaderSource(shader, src);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(shader) || "Shader compile failed");
    }
    return shader;
  }

  _link(vsSrc, fsSrc) {
    const gl = this.gl;
    const p = gl.createProgram();
    gl.attachShader(p, this._compile(gl.VERTEX_SHADER, vsSrc));
    gl.attachShader(p, this._compile(gl.FRAGMENT_SHADER, fsSrc));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(p) || "Program link failed");
    }
    return p;
  }

  _initShaders() {
    const meshVs = `#version 300 es
      layout(location = 0) in vec3 a_pos;
      layout(location = 1) in vec3 a_norm;
      layout(location = 2) in vec3 a_color;
      uniform mat4 u_mvp;
      out vec3 v_norm;
      out vec3 v_pos;
      out vec3 v_color;
      void main() {
        v_pos = a_pos;
        v_norm = a_norm;
        v_color = a_color;
        gl_Position = u_mvp * vec4(a_pos, 1.0);
      }
    `;
    const meshFs = `#version 300 es
      precision highp float;
      in vec3 v_norm;
      in vec3 v_pos;
      in vec3 v_color;
      uniform vec3 u_override_color;
      uniform float u_use_vertex_color;
      uniform float u_sheen;
      uniform vec3 u_eye;
      out vec4 out_color;
      void main() {
        vec3 n = normalize(v_norm);
        if (!gl_FrontFacing) n = -n;
        vec3 base = mix(u_override_color, v_color, u_use_vertex_color);
        if (!gl_FrontFacing) base *= 0.80;

        // Soft 3-point daylight studio lighting
        vec3 keyDir = normalize(vec3(0.52, 0.78, 0.68));
        vec3 fillDir = normalize(vec3(-0.72, 0.35, 0.35));
        vec3 rimDir = normalize(vec3(-0.25, 0.55, -0.82));

        float key = max(dot(n, keyDir), 0.0);
        float fill = max(dot(n, fillDir), 0.0);
        float rim = max(dot(n, rimDir), 0.0);
        float hemi = mix(0.30, 0.52, n.y * 0.5 + 0.5);

        vec3 v = normalize(u_eye - v_pos);
        float ndv = max(dot(n, v), 0.0);
        // Subtle woven-fabric grazing sheen
        float fresnel = pow(1.0 - ndv, 3.2) * u_sheen;
        vec3 h = normalize(keyDir + v);
        float spec = pow(max(dot(n, h), 0.0), 22.0) * (0.06 + u_sheen * 0.14);

        vec3 light = vec3(hemi)
          + vec3(1.00, 0.98, 0.95) * (key * 0.62)
          + vec3(0.88, 0.93, 1.00) * (fill * 0.26)
          + vec3(1.00, 0.98, 0.96) * (rim * 0.18);

        vec3 col = base * light + vec3(spec) + mix(base, vec3(1.0), 0.45) * fresnel;
        // Gentle sRGB tone polish
        col = col / (vec3(1.0) + col * 0.18);
        out_color = vec4(col, 1.0);
      }
    `;
    this.meshProgram = this._link(meshVs, meshFs);
    this.uMvp = this.gl.getUniformLocation(this.meshProgram, "u_mvp");
    this.uOverrideColor = this.gl.getUniformLocation(this.meshProgram, "u_override_color");
    this.uUseVertexColor = this.gl.getUniformLocation(this.meshProgram, "u_use_vertex_color");
    this.uSheen = this.gl.getUniformLocation(this.meshProgram, "u_sheen");
    this.uEye = this.gl.getUniformLocation(this.meshProgram, "u_eye");

    const lineVs = `#version 300 es
      layout(location = 0) in vec3 a_pos;
      uniform mat4 u_mvp;
      void main() {
        gl_Position = u_mvp * vec4(a_pos, 1.0);
      }
    `;
    const lineFs = `#version 300 es
      precision highp float;
      uniform vec4 u_color;
      out vec4 out_color;
      void main() {
        out_color = u_color;
      }
    `;
    this.lineProgram = this._link(lineVs, lineFs);
    this.uLineMvp = this.gl.getUniformLocation(this.lineProgram, "u_mvp");
    this.uLineColor = this.gl.getUniformLocation(this.lineProgram, "u_color");
  }

  _initGrid() {
    const gl = this.gl;
    const lines = [];
    const extent = 1.4;
    const step = 0.2;
    for (let i = -7; i <= 7; i++) {
      const p = i * step;
      lines.push(-extent, 0, p, extent, 0, p);
      lines.push(p, 0, -extent, p, 0, extent);
    }
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(lines), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
    this.grid = { vao, count: lines.length / 3 };
  }

  _uploadMesh(prev, positions, normals, indices, colors) {
    const gl = this.gl;
    if (!gl) return null;
    if (prev) {
      gl.deleteVertexArray(prev.vao);
      gl.deleteBuffer(prev.posBuf);
      gl.deleteBuffer(prev.normBuf);
      gl.deleteBuffer(prev.colBuf);
      gl.deleteBuffer(prev.idxBuf);
      if (prev.wireBuf) gl.deleteBuffer(prev.wireBuf);
    }
    if (!positions.length || !indices.length) return null;

    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);

    const posBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, positions, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    const normBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, normBuf);
    gl.bufferData(gl.ARRAY_BUFFER, normals, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

    const colBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, colBuf);
    gl.bufferData(gl.ARRAY_BUFFER, colors || new Float32Array(positions.length), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 0, 0);

    const idxBuf = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);

    const wire = new Uint32Array(indices.length * 2);
    for (let i = 0, w = 0; i < indices.length; i += 3) {
      const a = indices[i], b = indices[i + 1], c = indices[i + 2];
      wire[w++] = a; wire[w++] = b;
      wire[w++] = b; wire[w++] = c;
      wire[w++] = c; wire[w++] = a;
    }
    const wireBuf = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, wireBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, wire, gl.STATIC_DRAW);

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
    gl.bindVertexArray(null);

    return { vao, posBuf, normBuf, colBuf, idxBuf, wireBuf, count: indices.length, wireCount: wire.length };
  }

  setScene(scene) {
    if (!this.gl) return;
    this.lastClothPositions = scene.clothPositions;
    this.cloth = this._uploadMesh(
      this.cloth,
      scene.clothPositions,
      scene.clothNormals,
      scene.clothIndices,
      scene.clothColors
    );
    this.avatar = this._uploadMesh(
      this.avatar,
      scene.avatarPositions,
      scene.avatarNormals,
      scene.avatarIndices,
      null
    );
    this.render();
  }

  updateCloth(positions, normals) {
    if (!this.gl || !this.cloth) return;
    this.lastClothPositions = positions;
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.cloth.posBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, positions);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.cloth.normBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, normals);
    this.render();
  }

  frameGarment() {
    const pos = this.lastClothPositions;
    if (!pos || !pos.length) return;
    let minY = Infinity;
    let maxY = -Infinity;
    for (let i = 1; i < pos.length; i += 3) {
      if (pos[i] < minY) minY = pos[i];
      if (pos[i] > maxY) maxY = pos[i];
    }
    const midY = (minY + maxY) * 0.5 + 0.04;
    const span = Math.max(maxY - minY, 0.78);
    this.camera.target = [0, midY, 0];
    this.camera.distance = Math.max(1.75, span * 2.45);
    this.camera.yaw = 0.28;
    this.camera.pitch = 0.08;
    this.render();
  }

  _bindControls() {
    let dragging = false;
    let panning = false;
    let lastX = 0;
    let lastY = 0;
    this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());
    this.canvas.addEventListener("pointerdown", (e) => {
      dragging = true;
      panning = e.button === 2 || e.shiftKey;
      lastX = e.clientX;
      lastY = e.clientY;
      this.canvas.setPointerCapture(e.pointerId);
    });
    this.canvas.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      if (panning) {
        const scale = this.camera.distance * 0.0018;
        this.camera.target[1] += dy * scale;
        this.camera.target[0] -= dx * scale * Math.cos(this.camera.yaw);
        this.camera.target[2] -= dx * scale * Math.sin(this.camera.yaw);
      } else {
        this.camera.yaw -= dx * 0.008;
        this.camera.pitch = Math.max(-1.25, Math.min(1.25, this.camera.pitch + dy * 0.008));
      }
      this.render();
    });
    const end = () => { dragging = false; };
    this.canvas.addEventListener("pointerup", end);
    this.canvas.addEventListener("pointercancel", end);
    this.canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.camera.distance = Math.max(0.55, Math.min(5.0, this.camera.distance * (1 + e.deltaY * 0.001)));
      this.render();
    }, { passive: false });
    window.addEventListener("resize", () => this.render());
  }

  render() {
    const gl = this.gl;
    if (!gl) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    gl.viewport(0, 0, w, h);
    gl.enable(gl.DEPTH_TEST);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    const { yaw, pitch, distance, target } = this.camera;
    const eye = [
      target[0] + distance * Math.cos(pitch) * Math.sin(yaw),
      target[1] + distance * Math.sin(pitch),
      target[2] + distance * Math.cos(pitch) * Math.cos(yaw),
    ];
    const proj = mat4Perspective((38 * Math.PI) / 180, w / h, 0.05, 40.0);
    const view = mat4LookAt(eye, target, [0, 1, 0]);
    const mvp = mat4Multiply(proj, view);

    // Subtle studio floor grid
    gl.useProgram(this.lineProgram);
    gl.uniformMatrix4fv(this.uLineMvp, false, mvp);
    gl.uniform4f(this.uLineColor, 0.72, 0.70, 0.66, 0.55);
    gl.bindVertexArray(this.grid.vao);
    gl.drawArrays(gl.LINES, 0, this.grid.count);

    gl.useProgram(this.meshProgram);
    gl.uniformMatrix4fv(this.uMvp, false, mvp);
    gl.uniform3fv(this.uEye, eye);

    if (this.showAvatar && this.avatar) {
      // Matte alabaster dress-form mannequin
      gl.uniform3f(this.uOverrideColor, 0.84, 0.81, 0.77);
      gl.uniform1f(this.uUseVertexColor, 0.0);
      gl.uniform1f(this.uSheen, 0.04);
      gl.bindVertexArray(this.avatar.vao);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.avatar.idxBuf);
      gl.drawElements(gl.TRIANGLES, this.avatar.count, gl.UNSIGNED_INT, 0);
    }

    if (this.cloth) {
      gl.uniform3f(this.uOverrideColor, 0.20, 0.32, 0.52);
      gl.uniform1f(this.uUseVertexColor, 1.0);
      gl.uniform1f(this.uSheen, 0.16);
      gl.bindVertexArray(this.cloth.vao);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.cloth.idxBuf);
      gl.drawElements(gl.TRIANGLES, this.cloth.count, gl.UNSIGNED_INT, 0);

      if (this.wireframe) {
        gl.useProgram(this.lineProgram);
        gl.uniformMatrix4fv(this.uLineMvp, false, mvp);
        gl.uniform4f(this.uLineColor, 0.08, 0.08, 0.08, 0.35);
        gl.bindVertexArray(this.cloth.vao);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.cloth.wireBuf);
        gl.drawElements(gl.LINES, this.cloth.wireCount, gl.UNSIGNED_INT, 0);
      }
    }
    gl.bindVertexArray(null);
  }
}

// --- Atelier State & Orchestration ---

const sim = new SimClient();
const viewport = new DaylightViewport(ui.canvas);

const state = {
  version: "",
  activeMode: "freesewing", // "freesewing" | "spec"
  fsDesignId: "teagan",
  fsFabricId: "jersey",
  fsColorRgb: SWATCHES[0].rgb,
  fsOptionValues: {},
  lastFreeSewingSvg: "",
  lastBodyMeasurements: null,
  fcPresets: [],
  playing: false,
  stepping: false,
  runGeneration: 0,
};

function setControlsEnabled(enabled) {
  for (const c of [
    ui.btnPlay, ui.btnStep, ui.btnReset, ui.exportSelect,
    ui.fsDesign, ui.fsFabric, ui.fcPreset, ui.btnApplySpec,
    ui.btnApplyBody, ui.btnCheck, ui.btnComfort, ui.btnFrame,
  ]) {
    c.disabled = !enabled;
  }
}

function currentBodyJson() {
  if (!ui.chkUseAvatar.checked) {
    return JSON.stringify({ mode: "none" });
  }
  return JSON.stringify({
    mode: "mannequin",
    gender: Number(ui.rngGender.value),
    height_cm: Number(ui.rngHeight.value),
    weight: Number(ui.rngWeight.value),
  });
}

function updateBodyMeasurementsUI(bm) {
  if (!bm) {
    ui.bmHeight.textContent = "--";
    ui.bmBust.textContent = "--";
    ui.bmWaist.textContent = "--";
    ui.bmHip.textContent = "--";
    ui.bmArm.textContent = "--";
    return;
  }
  state.lastBodyMeasurements = bm;
  ui.bmHeight.textContent = `${bm.height_cm} cm`;
  ui.bmBust.textContent = `${bm.bust_cm} cm`;
  ui.bmWaist.textContent = `${bm.waist_cm} cm`;
  ui.bmHip.textContent = `${bm.hip_cm} cm`;
  ui.bmArm.textContent = `${bm.arm_cm} cm`;
}

function updateReadouts(summary, report) {
  if (summary) {
    ui.mSteps.textContent = String(summary.total_steps);
    ui.mGap.textContent = `${(summary.max_seam_gap_m * 1000).toFixed(1)} mm`;
    ui.mMesh.textContent = `${summary.vertices.toLocaleString()}v`;
    updateBodyMeasurementsUI(summary.body_measurements);
  }
  if (report) {
    ui.mSteps.textContent = String(report.total_steps);
    ui.mGap.textContent = `${(report.max_seam_gap_m * 1000).toFixed(1)} mm`;
  }
}

function stopDrape() {
  state.playing = false;
  ui.btnPlay.textContent = "Drape";
  ui.progressRail.hidden = true;
}

async function runSteppingLoop(maxSteps = Infinity) {
  if (state.stepping) return;
  const gen = state.runGeneration;
  state.stepping = true;
  ui.progressRail.hidden = false;
  let done = 0;

  try {
    while ((state.playing || done < maxSteps) && gen === state.runGeneration) {
      if (!state.playing && done >= maxSteps) break;
      const batch = maxSteps !== Infinity ? Math.min(2, maxSteps - done) : 1;
      ui.statusText.textContent = "Draping cloth…";
      const res = await sim.call("step", { count: batch });
      if (gen !== state.runGeneration) break;

      viewport.updateCloth(res.clothPositions, res.clothNormals);
      updateReadouts(null, res.report);
      done += batch;

      if (maxSteps !== Infinity) {
        ui.progressFill.style.width = `${Math.min(100, Math.round((done / maxSteps) * 100))}%`;
        if (done >= maxSteps) break;
      } else {
        const pct = Math.max(8, Math.min(100, 100 - res.report.max_seam_gap_m * 180));
        ui.progressFill.style.width = `${pct}%`;
      }
      if (window.__FASHIONCRAFT_STUDIO__) {
        window.__FASHIONCRAFT_STUDIO__.lastStep = res.report;
      }
    }
  } catch (err) {
    stopDrape();
    showError(err);
  } finally {
    state.stepping = false;
    if (!state.playing) {
      ui.progressRail.hidden = true;
      ui.statusText.textContent = `Ready · v${state.version}`;
    }
  }
}

function renderSwatches() {
  ui.swatchRow.innerHTML = "";
  for (const s of SWATCHES) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "swatch" + (s.rgb === state.fsColorRgb ? " active" : "");
    btn.style.backgroundColor = `rgb(${s.rgb[0]}, ${s.rgb[1]}, ${s.rgb[2]})`;
    btn.title = s.name;
    btn.setAttribute("aria-label", s.name);
    btn.addEventListener("click", () => {
      state.fsColorRgb = s.rgb;
      renderSwatches();
      loadFreeSewingDesign(true);
    });
    ui.swatchRow.appendChild(btn);
  }
}

function renderFreeSewingOptionSliders(design) {
  ui.fsOptions.innerHTML = "";
  for (const opt of design.options) {
    const val = state.fsOptionValues[opt.key] ?? opt.default;
    const wrap = document.createElement("div");
    wrap.className = "slider-field";

    const head = document.createElement("div");
    head.className = "slider-head";
    const lbl = document.createElement("label");
    lbl.textContent = opt.label;
    const out = document.createElement("span");
    out.className = "num";
    out.textContent = opt.fmt(val);
    head.append(lbl, out);

    const input = document.createElement("input");
    input.type = "range";
    input.min = String(opt.min);
    input.max = String(opt.max);
    input.step = String(opt.step);
    input.value = String(val);
    input.addEventListener("input", () => {
      const next = Number(input.value);
      state.fsOptionValues[opt.key] = next;
      out.textContent = opt.fmt(next);
    });
    input.addEventListener("change", () => {
      loadFreeSewingDesign(true);
    });

    wrap.append(head, input);
    ui.fsOptions.appendChild(wrap);
  }
}

async function loadFreeSewingDesign(autoDrape = true) {
  clearError();
  stopDrape();
  const gen = ++state.runGeneration;
  ui.statusText.textContent = "Drafting FreeSewing pattern…";

  try {
    const design = FREESEWING_DESIGNS.find((d) => d.id === state.fsDesignId) || FREESEWING_DESIGNS[0];
    ui.fsDesc.textContent = design.description;

    const bodyEstimate = state.lastBodyMeasurements || {
      height_cm: Number(ui.rngHeight.value),
      bust_cm: 88 + (Number(ui.rngWeight.value) - 0.5) * 18,
      waist_cm: 70 + (Number(ui.rngWeight.value) - 0.5) * 18,
      hip_cm: 94 + (Number(ui.rngWeight.value) - 0.5) * 18,
      arm_cm: Number(ui.rngHeight.value) * 0.335,
    };

    const drafted = draftFreeSewingToFashionCraft({
      designId: design.id,
      bodyCm: bodyEstimate,
      options: state.fsOptionValues,
      fabricId: state.fsFabricId,
      colorRgb: state.fsColorRgb,
    });

    state.activeMode = "freesewing";
    state.lastFreeSewingSvg = drafted.freesewingSvg;
    ui.patternTitle.textContent = design.label;
    ui.patternMeta.textContent = "FreeSewing.js (MIT) · Unfolded seamlines";
    ui.svgPreview.innerHTML = drafted.freesewingSvg;

    const scene = await sim.call("load", {
      source: "template",
      json: JSON.stringify(drafted.template),
      bodyJson: currentBodyJson(),
      simOptionsJson: JSON.stringify({ iterations: 12 }),
    });
    if (gen !== state.runGeneration) return;

    viewport.setScene(scene);
    viewport.frameGarment();
    updateReadouts(scene.summary, null);
    ui.diagOutput.textContent = JSON.stringify(scene.summary, null, 2);
    ui.statusText.textContent = `Ready · v${state.version}`;

    window.__FASHIONCRAFT_STUDIO__ = {
      ready: true,
      mode: "freesewing",
      design: design.id,
      version: state.version,
      summary: scene.summary,
    };

    // Sew and drape the FreeSewing panels onto the mannequin automatically in the background worker!
    if (autoDrape) {
      await runSteppingLoop(12);
    }
  } catch (err) {
    showError(err);
  }
}

async function loadFashionCraftSpec(rawJson, autoDrape = true) {
  clearError();
  stopDrape();
  const gen = ++state.runGeneration;
  ui.statusText.textContent = "Compiling FashionCraft spec…";

  try {
    const parsed = JSON.parse(rawJson);
    const source = parsed && Array.isArray(parsed.panels) && Array.isArray(parsed.fabrics) ? "template" : "spec";
    const scene = await sim.call("load", {
      source,
      json: rawJson,
      bodyJson: currentBodyJson(),
      simOptionsJson: JSON.stringify({ iterations: 12 }),
    });
    if (gen !== state.runGeneration) return;

    state.activeMode = "spec";
    state.lastFreeSewingSvg = "";
    ui.patternTitle.textContent = scene.summary.name || "FashionCraft pattern";
    ui.patternMeta.textContent = "FashionCraft parametric compiler · Rest geometry";
    ui.svgPreview.innerHTML = scene.patternSvg;

    viewport.setScene(scene);
    viewport.frameGarment();
    updateReadouts(scene.summary, null);
    ui.diagOutput.textContent = JSON.stringify(scene.summary, null, 2);
    ui.statusText.textContent = `Ready · v${state.version}`;

    window.__FASHIONCRAFT_STUDIO__ = {
      ready: true,
      mode: "spec",
      version: state.version,
      summary: scene.summary,
    };

    if (autoDrape) {
      await runSteppingLoop(10);
    }
  } catch (err) {
    showError(err);
  }
}

// --- UI Event Wiring ---

document.querySelectorAll(".seg-item").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".seg-item").forEach((b) => {
      b.classList.toggle("active", b === btn);
      b.setAttribute("aria-selected", String(b === btn));
    });
    ui.atelier.dataset.layout = btn.dataset.layout;
    requestAnimationFrame(() => viewport.render());
  });
});

document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => {
      b.classList.toggle("active", b === btn);
      b.setAttribute("aria-selected", String(b === btn));
    });
    const tab = btn.dataset.tab;
    el("pane-freesewing").hidden = tab !== "freesewing";
    el("pane-spec").hidden = tab !== "spec";
    el("pane-body").hidden = tab !== "body";
  });
});

ui.fsDesign.addEventListener("change", () => {
  const design = FREESEWING_DESIGNS.find((d) => d.id === ui.fsDesign.value);
  if (!design) return;
  state.fsDesignId = design.id;
  state.fsFabricId = design.defaultFabric;
  state.fsOptionValues = {};
  ui.fsFabric.value = design.defaultFabric;
  const match = SWATCHES.find((s) => s.rgb.join() === design.defaultColor.join());
  if (match) state.fsColorRgb = match.rgb;
  renderSwatches();
  renderFreeSewingOptionSliders(design);
  loadFreeSewingDesign(true);
});

ui.fsFabric.addEventListener("change", () => {
  state.fsFabricId = ui.fsFabric.value;
  loadFreeSewingDesign(true);
});

ui.fcPreset.addEventListener("change", () => {
  const preset = state.fcPresets.find((p) => p.id === ui.fcPreset.value);
  if (!preset) return;
  ui.fcDesc.textContent = preset.description;
  ui.specEditor.value = JSON.stringify(preset.spec, null, 2);
  loadFashionCraftSpec(ui.specEditor.value, true);
});

ui.btnApplySpec.addEventListener("click", () => {
  loadFashionCraftSpec(ui.specEditor.value.trim(), true);
});

ui.rngGender.addEventListener("input", () => {
  ui.valGender.textContent = Number(ui.rngGender.value).toFixed(2);
});
ui.rngHeight.addEventListener("input", () => {
  ui.valHeight.textContent = `${ui.rngHeight.value} cm`;
});
ui.rngWeight.addEventListener("input", () => {
  ui.valWeight.textContent = Number(ui.rngWeight.value).toFixed(2);
});

ui.btnApplyBody.addEventListener("click", () => {
  state.lastBodyMeasurements = null;
  if (state.activeMode === "freesewing") loadFreeSewingDesign(true);
  else loadFashionCraftSpec(ui.specEditor.value.trim(), true);
});

ui.btnPlay.addEventListener("click", () => {
  if (state.playing) {
    stopDrape();
  } else {
    state.playing = true;
    ui.btnPlay.textContent = "Pause";
    runSteppingLoop(Infinity);
  }
});

ui.btnStep.addEventListener("click", () => {
  stopDrape();
  runSteppingLoop(5);
});

ui.btnReset.addEventListener("click", async () => {
  stopDrape();
  state.runGeneration++;
  clearError();
  try {
    const res = await sim.call("reset");
    viewport.updateCloth(res.clothPositions, res.clothNormals);
    updateReadouts(res.summary, null);
  } catch (err) {
    showError(err);
  }
});

ui.chkAvatarVis.addEventListener("change", () => {
  viewport.showAvatar = ui.chkAvatarVis.checked;
  viewport.render();
});

ui.chkWireframe.addEventListener("change", () => {
  viewport.wireframe = ui.chkWireframe.checked;
  viewport.render();
});

ui.btnFrame.addEventListener("click", () => viewport.frameGarment());

ui.btnCheck.addEventListener("click", async () => {
  try {
    const res = await sim.call("check");
    ui.diagOutput.textContent = JSON.stringify(res.report, null, 2);
  } catch (err) {
    showError(err);
  }
});

ui.btnComfort.addEventListener("click", async () => {
  try {
    const res = await sim.call("comfort");
    ui.diagOutput.textContent = JSON.stringify(res.report, null, 2);
  } catch (err) {
    showError(err);
  }
});

ui.exportSelect.addEventListener("change", async () => {
  const kind = ui.exportSelect.value;
  ui.exportSelect.value = "";
  if (!kind) return;
  clearError();
  try {
    if (kind === "fs-svg") {
      if (!state.lastFreeSewingSvg) {
        throw new Error("Switch to a FreeSewing pattern first to export its technical SVG.");
      }
      downloadBlob(state.lastFreeSewingSvg, `freesewing-${state.fsDesignId}.svg`, "image/svg+xml");
      return;
    }
    const res = await sim.call("export", { kind, includeAvatar: ui.chkAvatarVis.checked });
    if (kind === "glb") downloadBlob(res.bytes, "fashioncraft-drape.glb", "model/gltf-binary");
    if (kind === "obj") downloadBlob(res.text, "fashioncraft-drape.obj", "text/plain");
    if (kind === "svg") downloadBlob(res.text, "fashioncraft-pattern.svg", "image/svg+xml");
    if (kind === "dxf") downloadBlob(res.text, "fashioncraft-pattern.dxf", "application/dxf");
    if (kind === "json") downloadBlob(res.text, "fashioncraft-template.json", "application/json");
  } catch (err) {
    showError(err);
  }
});

ui.fileImport.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  clearError();
  try {
    const text = await file.text();
    const json = file.name.toLowerCase().endsWith(".dxf")
      ? (await sim.call("importDxf", { dxfText: text })).templateJson
      : text;
    ui.specEditor.value = json;
    await loadFashionCraftSpec(json, true);
  } catch (err) {
    showError(err);
  } finally {
    ui.fileImport.value = "";
  }
});

async function bootstrap() {
  try {
    const initRes = await sim.call("init");
    state.version = initRes.version;
    state.fcPresets = initRes.presets;

    // Populate FreeSewing selector
    ui.fsDesign.innerHTML = "";
    for (const d of FREESEWING_DESIGNS) {
      const opt = document.createElement("option");
      opt.value = d.id;
      opt.textContent = d.label;
      ui.fsDesign.appendChild(opt);
    }
    ui.fsDesign.value = state.fsDesignId;

    // Populate FashionCraft spec selector
    ui.fcPreset.innerHTML = "";
    for (const p of state.fcPresets) {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = p.label;
      ui.fcPreset.appendChild(opt);
    }
    if (state.fcPresets.length) {
      ui.fcPreset.value = state.fcPresets[0].id;
      ui.fcDesc.textContent = state.fcPresets[0].description;
      ui.specEditor.value = JSON.stringify(state.fcPresets[0].spec, null, 2);
    }

    const firstDesign = FREESEWING_DESIGNS[0];
    state.fsFabricId = firstDesign.defaultFabric;
    ui.fsFabric.value = firstDesign.defaultFabric;
    renderSwatches();
    renderFreeSewingOptionSliders(firstDesign);
    setControlsEnabled(true);

    // Start immediately with FreeSewing Teagan drafted & draped live in the background worker.
    await loadFreeSewingDesign(true);
  } catch (err) {
    showError(
      `Failed to initialize WebAssembly studio.\n` +
      `Build the bundle first with: ./scripts/build-wasm.sh\n\n` +
      `Details: ${err}`
    );
  }
}

bootstrap();
