// Bridge between FreeSewing.js (MIT) parametric sewing patterns and FashionCraft
// GarmentTemplate v2 JSON for 2D/3D CPU VBD+OGC cloth simulation in WebAssembly.

import { Aaron, Sven, Teagan } from "./vendor/freesewing.bundle.mjs";

const MM_TO_M = 0.001;

// Approximate physical fabric presets matching FashionCraft's SI material units.
export const FABRIC_LIBRARY = {
  jersey: {
    id: "jersey",
    name: "Cotton-blend jersey (approx.)",
    properties: {
      warp: 546.5,
      weft: 181.1,
      shear: 25.0,
      compression_ratio: 0.15,
      compression_transition: 0.005,
      bend_warp: 1.5e-5,
      bend_weft: 1.0e-5,
      density: 0.187,
      thickness: 0.0006,
    },
    roughness: 0.82,
  },
  french_terry: {
    id: "french_terry",
    name: "Heavy French terry knit (approx.)",
    properties: {
      warp: 820.0,
      weft: 360.0,
      shear: 45.0,
      compression_ratio: 0.18,
      compression_transition: 0.005,
      bend_warp: 4.5e-5,
      bend_weft: 3.2e-5,
      density: 0.31,
      thickness: 0.0011,
    },
    roughness: 0.88,
  },
  rib_knit: {
    id: "rib_knit",
    name: "Fine rib-knit cotton (approx.)",
    properties: {
      warp: 480.0,
      weft: 145.0,
      shear: 22.0,
      compression_ratio: 0.14,
      compression_transition: 0.005,
      bend_warp: 1.8e-5,
      bend_weft: 1.2e-5,
      density: 0.21,
      thickness: 0.0007,
    },
    roughness: 0.8,
  },
};

export const FREESEWING_DESIGNS = [
  {
    id: "teagan",
    label: "Teagan Fitted T-Shirt",
    author: "FreeSewing (MIT)",
    description:
      "Fitted short-sleeve knit T-shirt drafted from live body measurements with curved armscyes and set-in sleeves.",
    defaultFabric: "jersey",
    defaultColor: [30, 56, 98],
    options: [
      { key: "chestEase", label: "Chest ease", min: 0.02, max: 0.25, step: 0.01, default: 0.08, fmt: (v) => `${Math.round(v * 100)}%` },
      { key: "necklineDepth", label: "Neckline depth", min: 0.15, max: 0.4, step: 0.01, default: 0.25, fmt: (v) => `${Math.round(v * 100)}%` },
      { key: "sleeveLength", label: "Sleeve length", min: 0.15, max: 0.5, step: 0.02, default: 0.25, fmt: (v) => `${Math.round(v * 100)}%` },
      { key: "lengthBonus", label: "Length bonus", min: -0.1, max: 0.15, step: 0.01, default: 0.02, fmt: (v) => `${Math.round(v * 100)}%` },
    ],
  },
  {
    id: "aaron",
    label: "Aaron Ribbed Tank Top",
    author: "FreeSewing (MIT)",
    description:
      "Athletic A-shirt with deeply scooped armholes and neckline. Two symmetrical panels that sew and drape rapidly.",
    defaultFabric: "rib_knit",
    defaultColor: [188, 62, 46],
    options: [
      { key: "chestEase", label: "Chest ease", min: 0.0, max: 0.18, step: 0.01, default: 0.05, fmt: (v) => `${Math.round(v * 100)}%` },
      { key: "armholeDrop", label: "Armhole drop", min: 0.05, max: 0.35, step: 0.02, default: 0.15, fmt: (v) => `${Math.round(v * 100)}%` },
      { key: "necklineDrop", label: "Neckline drop", min: 0.1, max: 0.35, step: 0.02, default: 0.2, fmt: (v) => `${Math.round(v * 100)}%` },
      { key: "shoulderStrapWidth", label: "Strap width", min: 0.1, max: 0.4, step: 0.02, default: 0.18, fmt: (v) => `${Math.round(v * 100)}%` },
    ],
  },
  {
    id: "sven",
    label: "Sven Crewneck Sweatshirt",
    author: "FreeSewing (MIT)",
    description:
      "Classic long-sleeve crewneck sweatshirt in heavy French terry with generous torso ease and full set-in sleeves.",
    defaultFabric: "french_terry",
    defaultColor: [44, 68, 58],
    options: [
      { key: "chestEase", label: "Chest ease", min: 0.06, max: 0.25, step: 0.01, default: 0.12, fmt: (v) => `${Math.round(v * 100)}%` },
      { key: "sleeveEase", label: "Sleeve ease", min: 0.06, max: 0.25, step: 0.01, default: 0.12, fmt: (v) => `${Math.round(v * 100)}%` },
      { key: "lengthBonus", label: "Length bonus", min: -0.05, max: 0.15, step: 0.01, default: 0.0, fmt: (v) => `${Math.round(v * 100)}%` },
    ],
  },
];

// Derive complete FreeSewing millimetre measurements from MakeHuman body summary.
export function makeFreeSewingMeasurements(bodyCm) {
  const height = (bodyCm?.height_cm || 168) * 10;
  const chest = (bodyCm?.bust_cm || 90) * 10;
  const waist = (bodyCm?.waist_cm || 72) * 10;
  const hips = (bodyCm?.hip_cm || 96) * 10;
  const arm = (bodyCm?.arm_cm || 56) * 10;
  const scale = height / 1680;
  return {
    biceps: Math.max(240, Math.round(chest * 0.315)),
    chest: Math.round(chest),
    hips: Math.round(hips),
    waist: Math.round(waist),
    hpsToWaistBack: Math.round(405 * scale),
    hpsToWaistFront: Math.round(415 * scale),
    neck: Math.max(320, Math.round(chest * 0.395)),
    shoulderSlope: 13,
    shoulderToShoulder: Math.round(385 * scale),
    waistToHips: Math.round(205 * scale),
    waistToArmpit: Math.round(195 * scale),
    waistToFloor: Math.round(1010 * scale),
    shoulderToWrist: Math.round(arm),
    wrist: Math.round(158 * scale),
  };
}

// --- Cubic Bezier helpers ---

function lerp2(a, b, t) {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
}

function splitCubic(p0, cp1, cp2, p3, t = 0.5) {
  const p01 = lerp2(p0, cp1, t);
  const p12 = lerp2(cp1, cp2, t);
  const p23 = lerp2(cp2, p3, t);
  const p012 = lerp2(p01, p12, t);
  const p123 = lerp2(p12, p23, t);
  const mid = lerp2(p012, p123, t);
  return [
    { from: p0, cp1: p01, cp2: p012, to: mid },
    { from: mid, cp1: p123, cp2: p23, to: p3 },
  ];
}

function pt(o) {
  return [o.x, o.y];
}

function mirrorX(p) {
  return [-p[0], p[1]];
}

function dist(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}

function extractSegments(ops) {
  const segs = [];
  let cur = null;
  for (const op of ops) {
    if (op.type === "move") {
      cur = pt(op.to);
    } else if (op.type === "line" && cur) {
      const to = pt(op.to);
      if (dist(cur, to) > 0.25) {
        segs.push({ type: "line", from: cur, to });
      }
      cur = to;
    } else if (op.type === "curve" && cur) {
      const to = pt(op.to);
      if (dist(cur, to) > 0.25) {
        segs.push({ type: "curve", from: cur, cp1: pt(op.cp1), cp2: pt(op.cp2), to });
      }
      cur = to;
    }
  }
  return segs;
}

// Ensure polygon points are in clockwise order in +X right / +Y down screen-pattern space
// (positive signed area in standard screen coordinates where y increases downward).
function signedArea(pts) {
  let a = 0;
  for (let i = 0; i < pts.length; i++) {
    const [x0, y0] = pts[i];
    const [x1, y1] = pts[(i + 1) % pts.length];
    a += x0 * y1 - x1 * y0;
  }
  return a * 0.5;
}

// Build a normalized FashionCraft PolygonPattern + Pattern bounds from ordered closed segments
// in millimetres. Each segment has { name, from, to, cp1?, cp2? }.
function buildPolygonFromSegments(rawSegs, targetEdgeM = 0.028) {
  // Collect all coordinates (vertices + curve controls) to shift origin to [0, 0].
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const s of rawSegs) {
    for (const p of [s.from, s.to, s.cp1, s.cp2].filter(Boolean)) {
      if (p[0] < minX) minX = p[0];
      if (p[1] < minY) minY = p[1];
      if (p[0] > maxX) maxX = p[0];
      if (p[1] > maxY) maxY = p[1];
    }
  }
  const toM = (p) => [(p[0] - minX) * MM_TO_M, (p[1] - minY) * MM_TO_M];
  let segs = rawSegs.map((s) => ({
    name: s.name,
    from: toM(s.from),
    to: toM(s.to),
    cp1: s.cp1 ? toM(s.cp1) : null,
    cp2: s.cp2 ? toM(s.cp2) : null,
  }));

  // FashionCraft panels wind clockwise in (u, v) with +v down (signedArea > 0).
  const verts = segs.map((s) => s.from);
  if (signedArea(verts) < 0) {
    segs = segs
      .slice()
      .reverse()
      .map((s) => ({
        name: s.name,
        from: s.to,
        to: s.from,
        cp1: s.cp2,
        cp2: s.cp1,
      }));
  }

  const points = segs.map((s) => s.from);
  const edges = segs.map((s) => s.name);
  const curves = {};
  for (const s of segs) {
    if (s.cp1 && s.cp2) {
      curves[s.name] = [s.cp1, s.cp2];
    }
  }
  const width = (maxX - minX) * MM_TO_M;
  const height = (maxY - minY) * MM_TO_M;
  return {
    pattern: { width, height, nx: 1, ny: 1 },
    polygon: {
      points,
      edges,
      subdivisions: 2,
      meshing: {
        target_edge_m: targetEdgeM,
        anisotropy: 1.0,
        axis_degrees: 0.0,
        min_angle_degrees: 25.0,
        max_vertices: 12000,
      },
      curves,
    },
    originMm: [minX, minY],
    sizeMm: [maxX - minX, maxY - minY],
  };
}

// Unfold a half-bodice cut on fold along x = 0 (right half runs in x >= 0).
// Input `rightSegs` must run continuously from center-top (x=0, neck) -> shoulder -> armhole -> side -> hem -> center-bottom (x=0, hem).
function unfoldSymmetricBodice(rightSegs, targetEdgeM) {
  const full = [];
  for (const s of rightSegs) {
    full.push({
      name: `${s.name}-right`,
      from: s.from,
      to: s.to,
      cp1: s.cp1 || null,
      cp2: s.cp2 || null,
    });
  }
  // Mirror in reverse order so the loop continues from center-bottom -> left hem -> left side -> left armhole -> left shoulder -> left neck -> center-top.
  for (let i = rightSegs.length - 1; i >= 0; i--) {
    const s = rightSegs[i];
    full.push({
      name: `${s.name}-left`,
      from: mirrorX(s.to),
      to: mirrorX(s.from),
      cp1: s.cp2 ? mirrorX(s.cp2) : null,
      cp2: s.cp1 ? mirrorX(s.cp1) : null,
    });
  }
  return buildPolygonFromSegments(full, targetEdgeM);
}

function reverseSeg(s, name) {
  return {
    name,
    from: s.to,
    to: s.from,
    cp1: s.cp2 || null,
    cp2: s.cp1 || null,
  };
}

function buildBodiceRightHalf(segs, kind) {
  // Drop the fold segment (both endpoints near x = 0).
  const nonFold = segs.filter((s) => Math.abs(s.from[0]) > 0.5 || Math.abs(s.to[0]) > 0.5);

  if (kind === "aaron") {
    // aaron nonFold order: hem(0->241), side(241->227), armhole(227->133), shoulder(133->98), neck(98->0)
    // Reverse so we run neck -> shoulder -> armhole -> side -> hem.
    const [hem, side, armhole, shoulder, neck] = nonFold;
    return [
      reverseSeg(neck, "neck"),
      reverseSeg(shoulder, "shoulder"),
      reverseSeg(armhole, "armhole"),
      reverseSeg(side, "side"),
      reverseSeg(hem, "hem"),
    ];
  }

  if (kind === "teagan") {
    // teagan nonFold order: hem(0->277), side(277->246), armLo(246->209), armHi(209->195), shoulder(195->110), neck(110->0)
    // Split armHi into armMid + armTop so every sleeve-cap Bezier pairs 1-to-1 with an armhole Bezier.
    const [hem, side, armLo, armHi, shoulder, neck] = nonFold;
    const armHiRev = reverseSeg(armHi, "armHi"); // shoulder(195,28) -> pitch(209,201)
    const [armTop, armMid] = splitCubic(armHiRev.from, armHiRev.cp1, armHiRev.cp2, armHiRev.to, 0.35);
    return [
      reverseSeg(neck, "neck"),
      reverseSeg(shoulder, "shoulder"),
      { name: "arm-top", from: armTop.from, cp1: armTop.cp1, cp2: armTop.cp2, to: armTop.to },
      { name: "arm-mid", from: armMid.from, cp1: armMid.cp1, cp2: armMid.cp2, to: armMid.to },
      reverseSeg(armLo, "arm-lo"),
      reverseSeg(side, "side"),
      reverseSeg(hem, "hem"),
    ];
  }

  // sven nonFold order: hem, side, armLo, armMid, armTop, shoulder, neck
  const [hem, side, armLo, armMid, armTop, shoulder, neck] = nonFold;
  return [
    reverseSeg(neck, "neck"),
    reverseSeg(shoulder, "shoulder"),
    reverseSeg(armTop, "arm-top"),
    reverseSeg(armMid, "arm-mid"),
    reverseSeg(armLo, "arm-lo"),
    reverseSeg(side, "side"),
    reverseSeg(hem, "hem"),
  ];
}

function buildSleeveFromPart(segs, kind, mirrored, targetEdgeM) {
  // Normalize sleeve ops so order is:
  // underarmA -> cap-back-lo -> cap-back-mid -> cap-back-top -> cap-front-top -> cap-front-mid -> cap-front-lo -> underarmB -> cuff
  let cuff, underA, cap0, cap1, cap2, cap3, cap4, underB;
  if (kind === "teagan") {
    // [cuff(-166->166), underA(166,50->166,0), cap0(166->125), cap1(125->53), cap2(53->-55), cap3(-55->-131), cap4(-131->-166), underB(-166,0->-166,50)]
    [cuff, underA, cap0, cap1, cap2, cap3, cap4, underB] = segs;
  } else {
    // sven: [underA(96->182), cap0, cap1, cap2, cap3, cap4, underB(-182->-96), cuff(-96->96)]
    [underA, cap0, cap1, cap2, cap3, cap4, underB, cuff] = segs;
  }

  const [cap2a, cap2b] = splitCubic(cap2.from, cap2.cp1, cap2.cp2, cap2.to, 0.5);
  let ordered = [
    { name: "underarm-a", ...underA },
    { name: "cap-a-lo", ...cap0 },
    { name: "cap-a-mid", ...cap1 },
    { name: "cap-a-top", ...cap2a },
    { name: "cap-b-top", ...cap2b },
    { name: "cap-b-mid", ...cap3 },
    { name: "cap-b-lo", ...cap4 },
    { name: "underarm-b", ...underB },
    { name: "cuff", ...cuff },
  ];

  if (mirrored) {
    ordered = ordered
      .slice()
      .reverse()
      .map((s) => ({
        name: s.name,
        from: mirrorX(s.to),
        to: mirrorX(s.from),
        cp1: s.cp2 ? mirrorX(s.cp2) : null,
        cp2: s.cp1 ? mirrorX(s.cp1) : null,
      }));
  }

  return buildPolygonFromSegments(ordered, targetEdgeM);
}

function makeSeam(id, panelA, edgeA, panelB, edgeB, reverseB, stiffness = 120000, allowEase = false) {
  return {
    id,
    a: { panel: panelA, side: "top", edge: edgeA, range: [0, 1] },
    b: { panel: panelB, side: "top", edge: edgeB, range: [0, 1] },
    reverse_b: reverseB,
    notches: [],
    stiffness,
    allow_ease: allowEase,
  };
}

function renderArchitecturalPatternSvg(template, designMeta, colorRgb) {
  const [r, g, b] = colorRgb || [30, 56, 98];
  const panels = template.panels;
  const cols = panels.length <= 2 ? 1 : 2;
  const rows = Math.ceil(panels.length / cols);
  const cellW = 340;
  const cellH = 380;
  const pad = 28;
  const totalW = cols * cellW + pad * 2;
  const totalH = rows * cellH + pad * 2;

  const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  const piecesSvg = panels
    .map((panel, idx) => {
      const col = idx % cols;
      const row = Math.floor(idx / cols);
      const ox = pad + col * cellW;
      const oy = pad + row * cellH;
      const w = panel.pattern.width;
      const h = panel.pattern.height;
      const innerW = cellW - 56;
      const innerH = cellH - 86;
      const scale = Math.min(innerW / Math.max(w, 1e-4), innerH / Math.max(h, 1e-4));
      const drawW = w * scale;
      const drawH = h * scale;
      const tx = ox + (cellW - drawW) * 0.5;
      const ty = oy + 42 + (innerH - drawH) * 0.5;

      const pts = panel.polygon.points;
      const edges = panel.polygon.edges;
      const curves = panel.polygon.curves || {};

      const px = (p) => (tx + p[0] * scale).toFixed(2);
      const py = (p) => (ty + p[1] * scale).toFixed(2);

      let d = `M ${px(pts[0])} ${py(pts[0])}`;
      for (let i = 0; i < pts.length; i++) {
        const next = pts[(i + 1) % pts.length];
        const edgeName = edges[i];
        const c = curves[edgeName];
        if (c && c.length === 2) {
          d += ` C ${px(c[0])} ${py(c[0])}, ${px(c[1])} ${py(c[1])}, ${px(next)} ${py(next)}`;
        } else {
          d += ` L ${px(next)} ${py(next)}`;
        }
      }
      d += " Z";

      // Vertical grainline centered in the panel
      const gx = (tx + drawW * 0.5).toFixed(2);
      const gy1 = (ty + drawH * 0.22).toFixed(2);
      const gy2 = (ty + drawH * 0.78).toFixed(2);

      // Corner & key notch dots
      const dots = pts
        .map((p) => `<circle cx="${px(p)}" cy="${py(p)}" r="2.2" fill="#c93b2b" />`)
        .join("");

      const dimText = `${(w * 100).toFixed(1)} × ${(h * 100).toFixed(1)} cm`;
      const label = panel.name
        .split(" ")
        .map((w0) => w0.charAt(0).toUpperCase() + w0.slice(1))
        .join(" ");

      return `
        <g>
          <text x="${(ox + 16).toFixed(1)}" y="${(oy + 22).toFixed(1)}" font-size="13" font-weight="600" fill="#161614">${esc(label)}</text>
          <text x="${(ox + cellW - 16).toFixed(1)}" y="${(oy + 22).toFixed(1)}" font-size="12" text-anchor="end" fill="#5a5953">${esc(dimText)}</text>
          <path d="${d}" fill="rgba(${r},${g},${b},0.10)" stroke="#161614" stroke-width="1.65" stroke-linejoin="round" />
          <line x1="${gx}" y1="${gy1}" x2="${gx}" y2="${gy2}" stroke="#c93b2b" stroke-width="1" stroke-dasharray="4 3" />
          <path d="M ${gx} ${gy1} l -3.5 6 M ${gx} ${gy1} l 3.5 6 M ${gx} ${gy2} l -3.5 -6 M ${gx} ${gy2} l 3.5 -6" stroke="#c93b2b" stroke-width="1" fill="none" />
          ${dots}
        </g>
      `;
    })
    .join("\n");

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${totalW} ${totalH}" width="${totalW}" height="${totalH}" style="font-family:'Instrument Sans',-apple-system,sans-serif">
    <title>${esc(designMeta.label)} — FreeSewing.js Pattern</title>
    ${piecesSvg}
  </svg>`;
}

/**
 * Drafts a FreeSewing design in JS and returns:
 * - `template`: FashionCraft GarmentTemplate v2 object ready for `DrapeSession.fromTemplate`
 * - `freesewingSvg`: crisp styled 2D architectural technical pattern SVG
 * - `measurements`: the millimetre body measurements fed to FreeSewing
 * - `design`: metadata for UI display
 */
export function draftFreeSewingToFashionCraft({
  designId = "teagan",
  bodyCm = null,
  options = {},
  fabricId = null,
  colorRgb = null,
}) {
  const meta = FREESEWING_DESIGNS.find((d) => d.id === designId) || FREESEWING_DESIGNS[0];
  const Design = { teagan: Teagan, aaron: Aaron, sven: Sven }[meta.id];
  const measurements = makeFreeSewingMeasurements(bodyCm);

  const mergedOptions = {};
  for (const o of meta.options) {
    mergedOptions[o.key] = options[o.key] ?? o.default;
  }

  // Draft clean seamline geometry (sa: 0, complete: false) for exact 3D meshing and 2D rendering.
  const cleanPattern = new Design({
    measurements,
    options: mergedOptions,
    sa: 0,
    complete: false,
    paperless: false,
  });
  cleanPattern.draft();
  const parts = cleanPattern.parts[0];

  const chosenFabric = FABRIC_LIBRARY[fabricId || meta.defaultFabric] || FABRIC_LIBRARY.jersey;
  const chosenColor = colorRgb || meta.defaultColor;

  const heightM = (bodyCm?.height_cm || 168) * 0.01;
  const shoulderY = heightM * 0.838; // HPS landmark on MakeHuman mannequin (~1.408m at 168cm)

  const frontKey = `${meta.id}.front`;
  const backKey = `${meta.id}.back`;
  const targetEdgeM = meta.id === "aaron" ? 0.024 : 0.028;

  const frontBuilt = unfoldSymmetricBodice(
    buildBodiceRightHalf(extractSegments(parts[frontKey].paths.seam.ops), meta.id),
    targetEdgeM
  );
  const backBuilt = unfoldSymmetricBodice(
    buildBodiceRightHalf(extractSegments(parts[backKey].paths.seam.ops), meta.id),
    targetEdgeM
  );

  const panels = [
    {
      id: "bodice-front",
      name: `${meta.id} front`,
      pattern: frontBuilt.pattern,
      polygon: frontBuilt.polygon,
      fabric: chosenFabric.id,
      grain_degrees: 90,
      placement: {
        translation: [-frontBuilt.pattern.width * 0.5, shoulderY, 0.28],
        rotation_degrees: [0, 0, 0],
      },
      pins: [],
    },
    {
      id: "bodice-back",
      name: `${meta.id} back`,
      pattern: backBuilt.pattern,
      polygon: backBuilt.polygon,
      fabric: chosenFabric.id,
      grain_degrees: 90,
      placement: {
        translation: [-backBuilt.pattern.width * 0.5, shoulderY, -0.17],
        rotation_degrees: [0, 0, 0],
      },
      pins: [],
    },
  ];

  const seams = [
    makeSeam("shoulder-right", "bodice-front", "shoulder-right", "bodice-back", "shoulder-right", false, 200000),
    makeSeam("shoulder-left", "bodice-front", "shoulder-left", "bodice-back", "shoulder-left", false, 200000),
    makeSeam("side-right", "bodice-front", "side-right", "bodice-back", "side-right", false, 110000),
    makeSeam("side-left", "bodice-front", "side-left", "bodice-back", "side-left", false, 110000),
  ];

  const panelWraps = {};

  if (meta.id === "teagan" || meta.id === "sven") {
    const sleeveSegs = extractSegments(parts[`${meta.id}.sleeve`].paths.seam.ops);
    const rightSleeve = buildSleeveFromPart(sleeveSegs, meta.id, false, targetEdgeM);
    const leftSleeve = buildSleeveFromPart(sleeveSegs, meta.id, true, targetEdgeM);
    const scale = heightM / 1.68;
    const armOutX = 0.222 * scale;
    const sleeveRightY = 1.402 * scale;
    const sleeveLeftY = 1.378 * scale;
    const wrapRadius = (meta.id === "sven" ? 0.092 : 0.082) * scale;

    panels.push(
      {
        id: "sleeve-right",
        name: `${meta.id} sleeve right`,
        pattern: rightSleeve.pattern,
        polygon: rightSleeve.polygon,
        fabric: chosenFabric.id,
        grain_degrees: 90,
        placement: {
          translation: [armOutX, sleeveRightY, 0.20 * scale],
          rotation_degrees: [-94.2, 47.3, 90],
        },
        pins: [],
      },
      {
        id: "sleeve-left",
        name: `${meta.id} sleeve left`,
        pattern: leftSleeve.pattern,
        polygon: leftSleeve.polygon,
        fabric: chosenFabric.id,
        grain_degrees: 90,
        placement: {
          translation: [-armOutX, sleeveLeftY, -0.135 * scale],
          rotation_degrees: [-94.2, -47.3, -90],
        },
        pins: [],
      }
    );

    panelWraps["sleeve-right"] = {
      axis_x_m: rightSleeve.pattern.width * 0.5,
      radius_m: wrapRadius,
      max_angle_degrees: 120,
    };
    panelWraps["sleeve-left"] = {
      axis_x_m: leftSleeve.pattern.width * 0.5,
      radius_m: wrapRadius,
      max_angle_degrees: 120,
    };

    // Sew sleeve cap curves onto front & back armscyes (with ease enabled for authentic set-in cap).
    // Right sleeve placement puts u=0..half (cap-b, running underarm->top) facing front (+Z)
    // and u=half..w (cap-a, running top->underarm) facing back (-Z).
    // Left sleeve placement puts u=half..w (cap-b, running top->underarm) facing front (+Z)
    // and u=0..half (cap-a, running underarm->top) facing back (-Z).
    seams.push(
      makeSeam("sr-front-top", "bodice-front", "arm-top-right", "sleeve-right", "cap-b-top", true, 120000, true),
      makeSeam("sr-front-mid", "bodice-front", "arm-mid-right", "sleeve-right", "cap-b-mid", true, 120000, true),
      makeSeam("sr-front-lo", "bodice-front", "arm-lo-right", "sleeve-right", "cap-b-lo", true, 120000, true),
      makeSeam("sr-back-top", "bodice-back", "arm-top-right", "sleeve-right", "cap-a-top", false, 120000, true),
      makeSeam("sr-back-mid", "bodice-back", "arm-mid-right", "sleeve-right", "cap-a-mid", false, 120000, true),
      makeSeam("sr-back-lo", "bodice-back", "arm-lo-right", "sleeve-right", "cap-a-lo", false, 120000, true),
      makeSeam("sr-underarm", "sleeve-right", "underarm-a", "sleeve-right", "underarm-b", true, 120000, false),

      makeSeam("sl-front-top", "bodice-front", "arm-top-left", "sleeve-left", "cap-b-top", true, 120000, true),
      makeSeam("sl-front-mid", "bodice-front", "arm-mid-left", "sleeve-left", "cap-b-mid", true, 120000, true),
      makeSeam("sl-front-lo", "bodice-front", "arm-lo-left", "sleeve-left", "cap-b-lo", true, 120000, true),
      makeSeam("sl-back-top", "bodice-back", "arm-top-left", "sleeve-left", "cap-a-top", false, 120000, true),
      makeSeam("sl-back-mid", "bodice-back", "arm-mid-left", "sleeve-left", "cap-a-mid", false, 120000, true),
      makeSeam("sl-back-lo", "bodice-back", "arm-lo-left", "sleeve-left", "cap-a-lo", false, 120000, true),
      makeSeam("sl-underarm", "sleeve-left", "underarm-a", "sleeve-left", "underarm-b", true, 120000, false)
    );
  }

  const template = {
    format: "clothcraft-template",
    version: 2,
    name: `FreeSewing ${meta.label}`,
    fabrics: [
      {
        id: chosenFabric.id,
        name: chosenFabric.name,
        properties: chosenFabric.properties,
      },
    ],
    fabric_appearance: {
      [chosenFabric.id]: {
        color_srgb: chosenColor,
        roughness: chosenFabric.roughness,
      },
    },
    panels,
    seams,
    panel_wraps: panelWraps,
  };

  const freesewingSvg = renderArchitecturalPatternSvg(template, meta, chosenColor);

  return {
    template,
    freesewingSvg,
    measurements,
    design: meta,
  };
}
