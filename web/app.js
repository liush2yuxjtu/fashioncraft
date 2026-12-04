// FashionCraft WebAssembly Studio (zero-dependency WebGL2 viewer + 2D pattern pane).

const el = (id) => document.getElementById(id);

const ui = {
  status: el("status-pill"),
  error: el("error-banner"),
  presetSelect: el("preset-select"),
  presetDesc: el("preset-desc"),
  specEditor: el("spec-editor"),
  fileImport: el("file-import"),
  chkUseAvatar: el("chk-use-avatar"),
  chkAvatarVis: el("chk-avatar-vis"),
  chkWireframe: el("chk-wireframe"),
  rngGender: el("rng-gender"),
  rngHeight: el("rng-height"),
  rngWeight: el("rng-weight"),
  valGender: el("val-gender"),
  valHeight: el("val-height"),
  valWeight: el("val-weight"),
  btnPlay: el("btn-play"),
  btnStep1: el("btn-step1"),
  btnStep10: el("btn-step10"),
  btnReset: el("btn-reset"),
  btnFrame: el("btn-frame"),
  btnDraft: el("btn-draft"),
  btnCheck: el("btn-check"),
  btnComfort: el("btn-comfort"),
  btnDlGlb: el("btn-dl-glb"),
  btnDlObj: el("btn-dl-obj"),
  btnDlSvg: el("btn-dl-svg"),
  btnDlDxf: el("btn-dl-dxf"),
  btnDlJson: el("btn-dl-json"),
  svgPreview: el("svg-preview"),
  diagOutput: el("diag-output"),
  mSteps: el("m-steps"),
  mTime: el("m-time"),
  mStepMs: el("m-stepms"),
  mGap: el("m-gap"),
  mMesh: el("m-mesh"),
  mContacts: el("m-contacts"),
  mBody: el("m-body"),
  canvas: el("gl-canvas"),
};

function showError(msg) {
  ui.error.textContent = String(msg);
  ui.error.hidden = false;
  ui.status.textContent = "Error";
}

function clearError() {
  ui.error.hidden = true;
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

// --- Zero-dependency WebGL2 Renderer ---

class Viewport3D {
  constructor(canvas) {
    this.canvas = canvas;
    this.gl = canvas.getContext("webgl2", { antialias: true, preserveDrawingBuffer: true });
    this.camera = {
      yaw: 0.35,
      pitch: 0.16,
      distance: 2.35,
      target: [0, 0.95, 0],
    };
    this.cloth = null;
    this.avatar = null;
    this.wireframe = false;
    this.showAvatar = true;

    if (!this.gl) {
      showError("WebGL2 is unavailable in this browser; 2D pattern preview and exports still work.");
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
      uniform vec3 u_eye;
      out vec4 out_color;
      void main() {
        vec3 n = normalize(v_norm);
        if (!gl_FrontFacing) n = -n;
        vec3 base = mix(u_override_color, v_color, u_use_vertex_color);
        if (!gl_FrontFacing) base *= 0.86;
        vec3 l1 = normalize(vec3(0.55, 0.85, 0.72));
        vec3 l2 = normalize(vec3(-0.6, 0.3, -0.5));
        float key = max(dot(n, l1), 0.0);
        float fill = max(dot(n, l2), 0.0) * 0.35;
        float hemi = 0.24 + 0.16 * (n.y * 0.5 + 0.5);
        vec3 v = normalize(u_eye - v_pos);
        vec3 h = normalize(l1 + v);
        float spec = pow(max(dot(n, h), 0.0), 28.0) * 0.12;
        vec3 lit = base * (hemi + key * 0.72 + fill) + vec3(spec);
        out_color = vec4(lit, 1.0);
      }
    `;
    this.meshProgram = this._link(meshVs, meshFs);
    this.uMvp = this.gl.getUniformLocation(this.meshProgram, "u_mvp");
    this.uOverrideColor = this.gl.getUniformLocation(this.meshProgram, "u_override_color");
    this.uUseVertexColor = this.gl.getUniformLocation(this.meshProgram, "u_use_vertex_color");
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
    const extent = 1.6;
    const step = 0.2;
    for (let i = -8; i <= 8; i++) {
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

    // Wireframe edge indices for cloth overlay.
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

  setScene(session) {
    if (!this.gl) return;
    this.cloth = this._uploadMesh(
      this.cloth,
      session.clothPositions(),
      session.clothNormals(),
      session.clothIndices(),
      session.clothColors()
    );
    this.avatar = this._uploadMesh(
      this.avatar,
      session.avatarPositions(),
      session.avatarNormals(),
      session.avatarIndices(),
      null
    );
    this.render();
  }

  updateCloth(session) {
    if (!this.gl || !this.cloth) return;
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.cloth.posBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, session.clothPositions());
    gl.bindBuffer(gl.ARRAY_BUFFER, this.cloth.normBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, session.clothNormals());
    this.render();
  }

  frameAll(session) {
    const pos = session.clothPositions();
    if (!pos.length) return;
    let minY = Infinity, maxY = -Infinity;
    for (let i = 1; i < pos.length; i += 3) {
      minY = Math.min(minY, pos[i]);
      maxY = Math.max(maxY, pos[i]);
    }
    const midY = (minY + maxY) * 0.5;
    const span = Math.max(maxY - minY, 0.8);
    this.camera.target = [0, midY, 0];
    this.camera.distance = Math.max(1.5, span * 2.1);
    this.camera.yaw = 0.32;
    this.camera.pitch = 0.14;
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
        this.camera.pitch = Math.max(-1.35, Math.min(1.35, this.camera.pitch + dy * 0.008));
      }
      this.render();
    });
    const end = () => { dragging = false; };
    this.canvas.addEventListener("pointerup", end);
    this.canvas.addEventListener("pointercancel", end);
    this.canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.camera.distance = Math.max(0.5, Math.min(6.0, this.camera.distance * (1 + e.deltaY * 0.001)));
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
    gl.clearColor(0.08, 0.11, 0.15, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    const { yaw, pitch, distance, target } = this.camera;
    const eye = [
      target[0] + distance * Math.cos(pitch) * Math.sin(yaw),
      target[1] + distance * Math.sin(pitch),
      target[2] + distance * Math.cos(pitch) * Math.cos(yaw),
    ];
    const proj = mat4Perspective((42 * Math.PI) / 180, w / h, 0.05, 50.0);
    const view = mat4LookAt(eye, target, [0, 1, 0]);
    const mvp = mat4Multiply(proj, view);

    // Draw floor grid
    gl.useProgram(this.lineProgram);
    gl.uniformMatrix4fv(this.uLineMvp, false, mvp);
    gl.uniform4f(this.uLineColor, 0.22, 0.29, 0.38, 1.0);
    gl.bindVertexArray(this.grid.vao);
    gl.drawArrays(gl.LINES, 0, this.grid.count);

    // Draw avatar + cloth
    gl.useProgram(this.meshProgram);
    gl.uniformMatrix4fv(this.uMvp, false, mvp);
    gl.uniform3fv(this.uEye, eye);

    if (this.showAvatar && this.avatar) {
      gl.uniform3f(this.uOverrideColor, 0.72, 0.67, 0.63);
      gl.uniform1f(this.uUseVertexColor, 0.0);
      gl.bindVertexArray(this.avatar.vao);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.avatar.idxBuf);
      gl.drawElements(gl.TRIANGLES, this.avatar.count, gl.UNSIGNED_INT, 0);
    }

    if (this.cloth) {
      gl.uniform3f(this.uOverrideColor, 0.88, 0.9, 0.94);
      gl.uniform1f(this.uUseVertexColor, 1.0);
      gl.bindVertexArray(this.cloth.vao);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.cloth.idxBuf);
      gl.drawElements(gl.TRIANGLES, this.cloth.count, gl.UNSIGNED_INT, 0);

      if (this.wireframe) {
        gl.useProgram(this.lineProgram);
        gl.uniformMatrix4fv(this.uLineMvp, false, mvp);
        gl.uniform4f(this.uLineColor, 0.05, 0.08, 0.12, 0.6);
        gl.bindVertexArray(this.cloth.vao);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.cloth.wireBuf);
        gl.drawElements(gl.LINES, this.cloth.wireCount, gl.UNSIGNED_INT, 0);
      }
    }
    gl.bindVertexArray(null);
  }
}

// --- Studio Controller ---

const viewport = new Viewport3D(ui.canvas);
let wasmMod = null;
let session = null;
let presets = [];
let playing = false;
let rafId = null;

function setControlsEnabled(enabled) {
  for (const b of [
    ui.presetSelect, ui.btnPlay, ui.btnStep1, ui.btnStep10, ui.btnReset,
    ui.btnFrame, ui.btnDraft, ui.btnCheck, ui.btnComfort,
    ui.btnDlGlb, ui.btnDlObj, ui.btnDlSvg, ui.btnDlDxf, ui.btnDlJson,
  ]) {
    b.disabled = !enabled;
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

function updateTelemetry(summary, stepReport) {
  if (summary) {
    ui.mSteps.textContent = String(summary.total_steps);
    ui.mTime.textContent = `${summary.sim_time_s.toFixed(3)} s`;
    ui.mGap.textContent = `${(summary.max_seam_gap_m * 1000).toFixed(2)} mm`;
    ui.mMesh.textContent = `${summary.vertices}v / ${summary.triangles}t`;
    if (summary.body_measurements) {
      const b = summary.body_measurements;
      ui.mBody.textContent = `H ${b.height_cm} · B ${b.bust_cm} · W ${b.waist_cm} · Hi ${b.hip_cm}`;
    } else {
      ui.mBody.textContent = "No avatar";
    }
  }
  if (stepReport) {
    ui.mSteps.textContent = String(stepReport.total_steps);
    ui.mTime.textContent = `${stepReport.sim_time_s.toFixed(3)} s`;
    ui.mStepMs.textContent = `${stepReport.step_ms.toFixed(1)} ms`;
    ui.mGap.textContent = `${(stepReport.max_seam_gap_m * 1000).toFixed(2)} mm`;
    ui.mContacts.textContent = `${stepReport.contacts} (${stepReport.contact_terms} terms)`;
  }
}

function stopPlaying() {
  playing = false;
  ui.btnPlay.textContent = "Play";
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
}

function mountSession(newSession) {
  stopPlaying();
  if (session) session.free();
  session = newSession;
  const summary = JSON.parse(session.summaryJson());
  ui.svgPreview.innerHTML = session.patternSvg();
  updateTelemetry(summary, null);
  ui.mStepMs.textContent = "—";
  ui.mContacts.textContent = "0";
  viewport.setScene(session);
  viewport.frameAll(session);
  ui.diagOutput.textContent = JSON.stringify(summary, null, 2);
  ui.status.textContent = `Ready · v${wasmMod.version()}`;
  window.__FASHIONCRAFT_STUDIO__ = {
    ready: true,
    version: wasmMod.version(),
    summary,
    step: (n = 1) => runSteps(n),
  };
}

function draftFromEditor() {
  clearError();
  try {
    ui.status.textContent = "Drafting…";
    const raw = ui.specEditor.value.trim();
    const bodyJson = currentBodyJson();
    const parsed = JSON.parse(raw);
    const next =
      parsed && Array.isArray(parsed.panels) && Array.isArray(parsed.fabrics)
        ? wasmMod.DrapeSession.fromTemplate(raw, bodyJson, null)
        : wasmMod.DrapeSession.fromSpec(raw, bodyJson, null);
    mountSession(next);
  } catch (err) {
    showError(err);
  }
}

function runSteps(count) {
  if (!session) return null;
  clearError();
  try {
    const report = JSON.parse(session.step(count));
    viewport.updateCloth(session);
    updateTelemetry(null, report);
    if (window.__FASHIONCRAFT_STUDIO__) {
      window.__FASHIONCRAFT_STUDIO__.lastStep = report;
    }
    return report;
  } catch (err) {
    stopPlaying();
    showError(err);
    return null;
  }
}

function tick() {
  if (!playing) return;
  runSteps(1);
  if (playing) {
    rafId = requestAnimationFrame(tick);
  }
}

// --- Event wiring ---

ui.rngGender.addEventListener("input", () => {
  ui.valGender.textContent = Number(ui.rngGender.value).toFixed(2);
});
ui.rngHeight.addEventListener("input", () => {
  ui.valHeight.textContent = ui.rngHeight.value;
});
ui.rngWeight.addEventListener("input", () => {
  ui.valWeight.textContent = Number(ui.rngWeight.value).toFixed(2);
});
ui.chkWireframe.addEventListener("change", () => {
  viewport.wireframe = ui.chkWireframe.checked;
  viewport.render();
});
ui.chkAvatarVis.addEventListener("change", () => {
  viewport.showAvatar = ui.chkAvatarVis.checked;
  viewport.render();
});

ui.presetSelect.addEventListener("change", () => {
  const item = presets.find((p) => p.id === ui.presetSelect.value);
  if (!item) return;
  ui.presetDesc.textContent = item.description;
  ui.specEditor.value = JSON.stringify(item.spec, null, 2);
  draftFromEditor();
});

ui.btnDraft.addEventListener("click", draftFromEditor);
ui.btnPlay.addEventListener("click", () => {
  if (playing) {
    stopPlaying();
  } else {
    playing = true;
    ui.btnPlay.textContent = "Pause";
    rafId = requestAnimationFrame(tick);
  }
});
ui.btnStep1.addEventListener("click", () => { stopPlaying(); runSteps(1); });
ui.btnStep10.addEventListener("click", () => { stopPlaying(); runSteps(10); });
ui.btnReset.addEventListener("click", () => {
  if (!session) return;
  stopPlaying();
  clearError();
  try {
    session.reset();
    viewport.updateCloth(session);
    updateTelemetry(JSON.parse(session.summaryJson()), null);
    ui.mStepMs.textContent = "—";
    ui.mContacts.textContent = "0";
  } catch (err) {
    showError(err);
  }
});
ui.btnFrame.addEventListener("click", () => { if (session) viewport.frameAll(session); });

ui.btnCheck.addEventListener("click", () => {
  if (!session) return;
  ui.diagOutput.textContent = session.checkGarmentJson();
});
ui.btnComfort.addEventListener("click", () => {
  if (!session) return;
  clearError();
  try {
    ui.diagOutput.textContent = session.comfortJson();
  } catch (err) {
    showError(err);
  }
});

ui.btnDlGlb.addEventListener("click", () => {
  if (!session) return;
  downloadBlob(session.exportGlb(ui.chkAvatarVis.checked), "fashioncraft-drape.glb", "model/gltf-binary");
});
ui.btnDlObj.addEventListener("click", () => {
  if (!session) return;
  downloadBlob(session.exportObj(), "fashioncraft-drape.obj", "text/plain");
});
ui.btnDlSvg.addEventListener("click", () => {
  if (!session) return;
  downloadBlob(session.patternSvg(), "fashioncraft-pattern.svg", "image/svg+xml");
});
ui.btnDlDxf.addEventListener("click", () => {
  if (!session) return;
  try {
    downloadBlob(session.exportDxf(), "fashioncraft-pattern.dxf", "application/dxf");
  } catch (err) {
    showError(err);
  }
});
ui.btnDlJson.addEventListener("click", () => {
  if (!session) return;
  downloadBlob(session.templateJson(), "fashioncraft-template.json", "application/json");
});

ui.fileImport.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file || !wasmMod) return;
  clearError();
  try {
    const text = await file.text();
    const templateJson = file.name.toLowerCase().endsWith(".dxf")
      ? wasmMod.importDxfToTemplateJson(text)
      : text;
    ui.specEditor.value = templateJson;
    draftFromEditor();
  } catch (err) {
    showError(err);
  } finally {
    ui.fileImport.value = "";
  }
});

async function bootstrap() {
  try {
    wasmMod = await import("./pkg/fashioncraft_wasm.js");
    await wasmMod.default();
    presets = JSON.parse(wasmMod.listPresetsJson());
    ui.presetSelect.innerHTML = "";
    for (const p of presets) {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = p.label;
      ui.presetSelect.appendChild(opt);
    }
    setControlsEnabled(true);
    if (presets.length) {
      ui.presetSelect.value = presets[0].id;
      ui.presetDesc.textContent = presets[0].description;
      ui.specEditor.value = JSON.stringify(presets[0].spec, null, 2);
      draftFromEditor();
    }
  } catch (err) {
    showError(
      `Failed to load ./pkg/fashioncraft_wasm.js.\n` +
      `Build the WebAssembly bundle first:\n` +
      `  ./scripts/build-wasm.sh\n\n` +
      `Details: ${err}`
    );
  }
}

bootstrap();
