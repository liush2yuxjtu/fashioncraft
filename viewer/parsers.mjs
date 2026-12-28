/**
 * FashionCraft Multi-Format Lite Viewer — Zero-Dependency Parsers (ESM)
 *
 * Works identically in Node.js (`node --test`) and browsers.
 * Supported formats:
 *   - ASCII DXF (AAMA / ASTM D6673): POLYLINE/VERTEX/SEQEND, LWPOLYLINE, LINE, BLOCK/INSERT
 *   - Wavefront OBJ: v, f (tris/quads/ngons, v/vt/vn, negative indices), g, o
 *   - JSON bundles: garment.json, seam_graph.json, fit_maps_telemetry.json, lite_viewer_bundle.json
 *   - Binary containers: .fcraft, .zprj / .zpac (CLO3D), .sproj (Style3D) via ZIP magic PK\x03\x04,
 *     and .glb via glTF binary header magic.
 */

const textDecoder = new TextDecoder("utf-8", { fatal: false });
const textEncoder = new TextEncoder();

function toUint8Array(bytesOrText) {
  if (bytesOrText instanceof Uint8Array) return bytesOrText;
  if (bytesOrText instanceof ArrayBuffer) return new Uint8Array(bytesOrText);
  if (ArrayBuffer.isView(bytesOrText)) {
    return new Uint8Array(bytesOrText.buffer, bytesOrText.byteOffset, bytesOrText.byteLength);
  }
  if (typeof bytesOrText === "string") return textEncoder.encode(bytesOrText);
  return new Uint8Array(0);
}

function toText(bytesOrText) {
  if (typeof bytesOrText === "string") return bytesOrText;
  return textDecoder.decode(toUint8Array(bytesOrText));
}

function readU16LE(bytes, offset) {
  if (offset + 2 > bytes.length) return 0;
  return bytes[offset] | (bytes[offset + 1] << 8);
}

function readU32LE(bytes, offset) {
  if (offset + 4 > bytes.length) return 0;
  return (
    (bytes[offset] |
      (bytes[offset + 1] << 8) |
      (bytes[offset + 2] << 16) |
      (bytes[offset + 3] << 24)) >>>
    0
  );
}

/**
 * Classify ASTM / AAMA DXF layer codes into semantic roles.
 *   1 -> cut
 *   8, 14 -> sew
 *   4 -> notch
 *   7 -> grain
 */
export function classifyDxfLayer(layerRaw) {
  const layer = String(layerRaw ?? "0").trim();
  const upper = layer.toUpperCase();
  if (layer === "1" || upper === "CUT" || upper === "BOUNDARY") return "cut";
  if (layer === "8" || layer === "14" || upper === "SEW" || upper === "INTERNAL") return "sew";
  if (layer === "4" || upper === "NOTCH") return "notch";
  if (layer === "7" || upper === "GRAIN" || upper === "GRAINLINE") return "grain";
  return "other";
}

function computePointsBounds(points) {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const pt of points) {
    if (!Number.isFinite(pt.x) || !Number.isFinite(pt.y)) continue;
    if (pt.x < minX) minX = pt.x;
    if (pt.y < minY) minY = pt.y;
    if (pt.x > maxX) maxX = pt.x;
    if (pt.y > maxY) maxY = pt.y;
  }
  if (!Number.isFinite(minX)) {
    return { minX: 0, minY: 0, maxX: 0, maxY: 0, width: 0, height: 0 };
  }
  return {
    minX,
    minY,
    maxX,
    maxY,
    width: maxX - minX,
    height: maxY - minY,
  };
}

function mergeBounds(list) {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const b of list) {
    if (!b || !Number.isFinite(b.minX)) continue;
    if (b.minX < minX) minX = b.minX;
    if (b.minY < minY) minY = b.minY;
    if (b.maxX > maxX) maxX = b.maxX;
    if (b.maxY > maxY) maxY = b.maxY;
  }
  if (!Number.isFinite(minX)) {
    return { minX: 0, minY: 0, maxX: 0, maxY: 0, width: 0, height: 0 };
  }
  return {
    minX,
    minY,
    maxX,
    maxY,
    width: maxX - minX,
    height: maxY - minY,
  };
}

function transformPoint(pt, tx, ty, sx, sy, rotDeg) {
  let x = pt.x * sx;
  let y = pt.y * sy;
  if (rotDeg) {
    const rad = (rotDeg * Math.PI) / 180;
    const c = Math.cos(rad);
    const s = Math.sin(rad);
    const rx = x * c - y * s;
    const ry = x * s + y * c;
    x = rx;
    y = ry;
  }
  return { x: x + tx, y: y + ty };
}

function pointsToSvgPath(points, closed, mapFn) {
  if (!points || points.length === 0) return "";
  let d = "";
  for (let i = 0; i < points.length; i++) {
    const p = mapFn ? mapFn(points[i]) : points[i];
    const cmd = i === 0 ? "M" : "L";
    d += `${cmd}${p.x.toFixed(2)},${p.y.toFixed(2)} `;
  }
  if (closed && points.length >= 3) d += "Z";
  return d.trim();
}

/**
 * Parse ASCII DXF into normalized 2D SVG-ready piece polylines and bounds.
 * Supports:
 *   - POLYLINE / VERTEX / SEQEND
 *   - LWPOLYLINE
 *   - LINE
 *   - BLOCK / ENDBLK and INSERT transforms
 *   - AAMA / ASTM layer mapping (1=cut, 8/14=sew, 4=notch, 7=grain)
 */
export function parseAsciiDxf(text) {
  const raw = toText(text);
  const lines = raw.replace(/\r\n/g, "\n").replace(/\r/g, "\n").split("\n");

  const pairs = [];
  for (let i = 0; i + 1 < lines.length; i += 2) {
    const code = Number.parseInt(lines[i].trim(), 10);
    if (Number.isNaN(code)) continue;
    pairs.push([code, lines[i + 1].trim()]);
  }

  let section = null;
  let inBlock = false;
  let currentBlock = null;
  const blocks = new Map();
  const rootEntities = [];
  const inserts = [];
  const layerSet = new Set();
  let detectedUnits = "mm";

  function targetList() {
    if (inBlock && currentBlock) return currentBlock.entities;
    return rootEntities;
  }

  let idx = 0;
  while (idx < pairs.length) {
    const [code, val] = pairs[idx];

    if (code === 0 && val === "SECTION") {
      idx++;
      if (idx < pairs.length && pairs[idx][0] === 2) {
        section = pairs[idx][1].toUpperCase();
        idx++;
      }
      continue;
    }

    if (code === 0 && val === "ENDSEC") {
      section = null;
      inBlock = false;
      currentBlock = null;
      idx++;
      continue;
    }

    if (section === "HEADER" && code === 9 && val === "$INSUNITS") {
      idx++;
      if (idx < pairs.length && pairs[idx][0] === 70) {
        const u = Number.parseInt(pairs[idx][1], 10);
        if (u === 1) detectedUnits = "in";
        else if (u === 4) detectedUnits = "mm";
        else if (u === 5) detectedUnits = "cm";
        else if (u === 6) detectedUnits = "m";
        idx++;
      }
      continue;
    }

    if (section === "BLOCKS" && code === 0 && val === "BLOCK") {
      inBlock = true;
      currentBlock = { name: "", baseX: 0, baseY: 0, entities: [] };
      idx++;
      while (idx < pairs.length && pairs[idx][0] !== 0) {
        const [bc, bv] = pairs[idx];
        if (bc === 2) currentBlock.name = bv;
        else if (bc === 10) currentBlock.baseX = Number.parseFloat(bv) || 0;
        else if (bc === 20) currentBlock.baseY = Number.parseFloat(bv) || 0;
        idx++;
      }
      if (!currentBlock.name) currentBlock.name = `block_${blocks.size + 1}`;
      continue;
    }

    if (section === "BLOCKS" && code === 0 && val === "ENDBLK") {
      if (currentBlock) {
        blocks.set(currentBlock.name, currentBlock);
      }
      inBlock = false;
      currentBlock = null;
      idx++;
      while (idx < pairs.length && pairs[idx][0] !== 0) idx++;
      continue;
    }

    if (code === 0 && val === "INSERT") {
      const ins = { name: "", x: 0, y: 0, sx: 1, sy: 1, rot: 0, layer: "0" };
      idx++;
      while (idx < pairs.length && pairs[idx][0] !== 0) {
        const [ic, iv] = pairs[idx];
        if (ic === 2) ins.name = iv;
        else if (ic === 8) ins.layer = iv;
        else if (ic === 10) ins.x = Number.parseFloat(iv) || 0;
        else if (ic === 20) ins.y = Number.parseFloat(iv) || 0;
        else if (ic === 41) ins.sx = Number.parseFloat(iv) || 1;
        else if (ic === 42) ins.sy = Number.parseFloat(iv) || 1;
        else if (ic === 50) ins.rot = Number.parseFloat(iv) || 0;
        idx++;
      }
      if (ins.name) inserts.push(ins);
      continue;
    }

    if (code === 0 && val === "POLYLINE") {
      let layer = "0";
      let flags = 0;
      const points = [];
      idx++;
      while (idx < pairs.length && pairs[idx][0] !== 0) {
        const [pc, pv] = pairs[idx];
        if (pc === 8) layer = pv;
        else if (pc === 70) flags = Number.parseInt(pv, 10) || 0;
        idx++;
      }
      while (idx < pairs.length) {
        if (pairs[idx][0] === 0 && pairs[idx][1] === "VERTEX") {
          let vx = 0;
          let vy = 0;
          let vLayer = layer;
          idx++;
          while (idx < pairs.length && pairs[idx][0] !== 0) {
            const [vc, vv] = pairs[idx];
            if (vc === 8 && vv) vLayer = vv;
            else if (vc === 10) vx = Number.parseFloat(vv) || 0;
            else if (vc === 20) vy = Number.parseFloat(vv) || 0;
            idx++;
          }
          if (layer === "0" && vLayer !== "0") layer = vLayer;
          points.push({ x: vx, y: vy });
        } else if (pairs[idx][0] === 0 && pairs[idx][1] === "SEQEND") {
          idx++;
          while (idx < pairs.length && pairs[idx][0] !== 0) idx++;
          break;
        } else {
          break;
        }
      }
      if (points.length >= 2) {
        layerSet.add(layer);
        const first = points[0];
        const last = points[points.length - 1];
        const autoClosed =
          points.length >= 3 && Math.hypot(first.x - last.x, first.y - last.y) < 1e-4;
        targetList().push({
          type: "POLYLINE",
          layer,
          role: classifyDxfLayer(layer),
          closed: (flags & 1) !== 0 || autoClosed,
          points,
        });
      }
      continue;
    }

    if (code === 0 && val === "LWPOLYLINE") {
      let layer = "0";
      let flags = 0;
      const points = [];
      let pendingX = null;
      idx++;
      while (idx < pairs.length && pairs[idx][0] !== 0) {
        const [lc, lv] = pairs[idx];
        if (lc === 8) layer = lv;
        else if (lc === 70) flags = Number.parseInt(lv, 10) || 0;
        else if (lc === 10) {
          if (pendingX !== null) points.push({ x: pendingX, y: 0 });
          pendingX = Number.parseFloat(lv) || 0;
        } else if (lc === 20) {
          const y = Number.parseFloat(lv) || 0;
          points.push({ x: pendingX ?? 0, y });
          pendingX = null;
        }
        idx++;
      }
      if (pendingX !== null) points.push({ x: pendingX, y: 0 });
      if (points.length >= 2) {
        layerSet.add(layer);
        const first = points[0];
        const last = points[points.length - 1];
        const autoClosed =
          points.length >= 3 && Math.hypot(first.x - last.x, first.y - last.y) < 1e-4;
        targetList().push({
          type: "LWPOLYLINE",
          layer,
          role: classifyDxfLayer(layer),
          closed: (flags & 1) !== 0 || autoClosed,
          points,
        });
      }
      continue;
    }

    if (code === 0 && val === "LINE") {
      let layer = "0";
      let x1 = 0;
      let y1 = 0;
      let x2 = 0;
      let y2 = 0;
      idx++;
      while (idx < pairs.length && pairs[idx][0] !== 0) {
        const [lc, lv] = pairs[idx];
        if (lc === 8) layer = lv;
        else if (lc === 10) x1 = Number.parseFloat(lv) || 0;
        else if (lc === 20) y1 = Number.parseFloat(lv) || 0;
        else if (lc === 11) x2 = Number.parseFloat(lv) || 0;
        else if (lc === 21) y2 = Number.parseFloat(lv) || 0;
        idx++;
      }
      layerSet.add(layer);
      targetList().push({
        type: "LINE",
        layer,
        role: classifyDxfLayer(layer),
        closed: false,
        points: [
          { x: x1, y: y1 },
          { x: x2, y: y2 },
        ],
      });
      continue;
    }

    idx++;
  }

  // Build pieces from INSERT references, unreferenced named BLOCKs, and loose ENTITIES.
  const rawPieces = [];
  const usedBlockNames = new Set();

  for (const ins of inserts) {
    const blk = blocks.get(ins.name);
    if (!blk || blk.entities.length === 0) continue;
    usedBlockNames.add(ins.name);
    const polylines = blk.entities.map((ent) => ({
      type: ent.type,
      layer: ent.layer,
      role: ent.role,
      closed: ent.closed,
      points: ent.points.map((pt) =>
        transformPoint(
          { x: pt.x - blk.baseX, y: pt.y - blk.baseY },
          ins.x,
          ins.y,
          ins.sx,
          ins.sy,
          ins.rot
        )
      ),
    }));
    rawPieces.push({
      id: `piece_${rawPieces.length + 1}`,
      name: blk.name,
      polylines,
    });
  }

  for (const [name, blk] of blocks.entries()) {
    if (usedBlockNames.has(name)) continue;
    if (name.startsWith("*") || blk.entities.length === 0) continue;
    rawPieces.push({
      id: `piece_${rawPieces.length + 1}`,
      name,
      polylines: blk.entities.map((ent) => ({
        type: ent.type,
        layer: ent.layer,
        role: ent.role,
        closed: ent.closed,
        points: ent.points.map((pt) => ({ x: pt.x - blk.baseX, y: pt.y - blk.baseY })),
      })),
    });
  }

  if (rootEntities.length > 0) {
    const cutEntities = rootEntities.filter((e) => e.role === "cut" && e.points.length >= 3);
    if (cutEntities.length > 1 && rawPieces.length === 0) {
      // Split loose ENTITIES by each cut contour and attach nearby sew/notch/grain lines.
      const cutBuckets = cutEntities.map((cut, i) => ({
        id: `piece_${i + 1}`,
        name: `裁片 ${i + 1}`,
        bounds: computePointsBounds(cut.points),
        polylines: [cut],
      }));
      const others = rootEntities.filter((e) => !(e.role === "cut" && e.points.length >= 3));
      for (const ent of others) {
        const eb = computePointsBounds(ent.points);
        const cx = (eb.minX + eb.maxX) / 2;
        const cy = (eb.minY + eb.maxY) / 2;
        let best = cutBuckets[0];
        let bestDist = Infinity;
        for (const bucket of cutBuckets) {
          const inside =
            cx >= bucket.bounds.minX - 5 &&
            cx <= bucket.bounds.maxX + 5 &&
            cy >= bucket.bounds.minY - 5 &&
            cy <= bucket.bounds.maxY + 5;
          if (inside) {
            best = bucket;
            break;
          }
          const bx = (bucket.bounds.minX + bucket.bounds.maxX) / 2;
          const by = (bucket.bounds.minY + bucket.bounds.maxY) / 2;
          const d = Math.hypot(cx - bx, cy - by);
          if (d < bestDist) {
            bestDist = d;
            best = bucket;
          }
        }
        best.polylines.push(ent);
      }
      for (const b of cutBuckets) {
        rawPieces.push({ id: b.id, name: b.name, polylines: b.polylines });
      }
    } else {
      rawPieces.push({
        id: `piece_${rawPieces.length + 1}`,
        name: rawPieces.length === 0 ? "裁片 1" : `裁片 ${rawPieces.length + 1}`,
        polylines: rootEntities,
      });
    }
  }

  // Compute raw bounds per piece and globally.
  let entityCount = 0;
  const piecesWithBounds = rawPieces.map((piece) => {
    const allPts = [];
    for (const pl of piece.polylines) {
      entityCount++;
      for (const pt of pl.points) allPts.push(pt);
    }
    const bounds = computePointsBounds(allPts);
    return {
      ...piece,
      bounds,
      center: {
        x: (bounds.minX + bounds.maxX) / 2,
        y: (bounds.minY + bounds.maxY) / 2,
      },
    };
  });

  const globalBounds = mergeBounds(piecesWithBounds.map((p) => p.bounds));

  // Normalize all piece polylines into an SVG-ready coordinate space (viewBox 0 0 640 420, Y flipped).
  const svgW = 640;
  const svgH = 420;
  const pad = 34;
  const spanX = Math.max(globalBounds.width, 1e-6);
  const spanY = Math.max(globalBounds.height, 1e-6);
  const scale = Math.min((svgW - pad * 2) / spanX, (svgH - pad * 2) / spanY);
  const offsetX = (svgW - spanX * scale) / 2;
  const offsetY = (svgH - spanY * scale) / 2;

  const mapToSvg = (pt) => ({
    x: offsetX + (pt.x - globalBounds.minX) * scale,
    y: svgH - (offsetY + (pt.y - globalBounds.minY) * scale),
  });

  const pieces = piecesWithBounds.map((piece) => {
    const svgPolylines = piece.polylines.map((pl) => ({
      layer: pl.layer,
      role: pl.role,
      closed: pl.closed,
      d: pointsToSvgPath(pl.points, pl.closed, mapToSvg),
    }));
    const cutPaths = svgPolylines.filter((p) => p.role === "cut").map((p) => p.d);
    const sewPaths = svgPolylines.filter((p) => p.role === "sew").map((p) => p.d);
    const notchPaths = svgPolylines.filter((p) => p.role === "notch").map((p) => p.d);
    const grainPaths = svgPolylines.filter((p) => p.role === "grain").map((p) => p.d);
    const svgCenter = mapToSvg(piece.center);

    return {
      id: piece.id,
      name: piece.name,
      bounds: piece.bounds,
      center: piece.center,
      svgCenter,
      polylines: piece.polylines,
      svgPolylines,
      cutPaths,
      sewPaths,
      notchPaths,
      grainPaths,
      svgPath: cutPaths[0] || svgPolylines[0]?.d || "",
    };
  });

  return {
    format: "dxf",
    units: detectedUnits,
    pieceCount: pieces.length,
    entityCount,
    layers: [...layerSet],
    bounds: globalBounds,
    svgViewBox: `0 0 ${svgW} ${svgH}`,
    pieces,
  };
}

/**
 * Parse Wavefront .obj text into vertices, triangulated faces, unit face normals,
 * bounding box, and center for 3D canvas rendering.
 */
export function parseObjMesh(text) {
  const raw = toText(text);
  const lines = raw.replace(/\r\n/g, "\n").replace(/\r/g, "\n").split("\n");

  const vertices = [];
  const faces = [];
  const faceNormals = [];
  const faceGroups = [];
  const groupSet = new Set();
  let currentGroup = "default";
  let objectName = "";

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line || line.startsWith("#")) continue;
    const parts = line.split(/\s+/);
    const cmd = parts[0];

    if (cmd === "v" && parts.length >= 4) {
      const x = Number.parseFloat(parts[1]);
      const y = Number.parseFloat(parts[2]);
      const z = Number.parseFloat(parts[3]);
      if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
        vertices.push([x, y, z]);
      }
    } else if (cmd === "o" && parts.length >= 2) {
      const name = parts.slice(1).join(" ");
      if (!objectName) objectName = name;
      currentGroup = name;
      groupSet.add(currentGroup);
    } else if (cmd === "g" && parts.length >= 2) {
      currentGroup = parts.slice(1).join(" ");
      groupSet.add(currentGroup);
    } else if (cmd === "f" && parts.length >= 4) {
      const poly = [];
      for (let j = 1; j < parts.length; j++) {
        const token = parts[j].split("/")[0];
        if (!token) continue;
        let idx = Number.parseInt(token, 10);
        if (Number.isNaN(idx) || idx === 0) continue;
        idx = idx < 0 ? vertices.length + idx : idx - 1;
        if (idx >= 0 && idx < vertices.length) {
          poly.push(idx);
        }
      }
      if (poly.length < 3) continue;
      groupSet.add(currentGroup);
      // Fan triangulation: quads -> 2 tris, n-gons -> (n - 2) tris.
      for (let k = 1; k + 1 < poly.length; k++) {
        const i0 = poly[0];
        const i1 = poly[k];
        const i2 = poly[k + 1];
        faces.push([i0, i1, i2]);
        faceGroups.push(currentGroup);

        const a = vertices[i0];
        const b = vertices[i1];
        const c = vertices[i2];
        const ux = b[0] - a[0];
        const uy = b[1] - a[1];
        const uz = b[2] - a[2];
        const vx = c[0] - a[0];
        const vy = c[1] - a[1];
        const vz = c[2] - a[2];
        let nx = uy * vz - uz * vy;
        let ny = uz * vx - ux * vz;
        let nz = ux * vy - uy * vx;
        const len = Math.hypot(nx, ny, nz);
        if (len > 1e-12) {
          nx /= len;
          ny /= len;
          nz /= len;
        } else {
          nx = 0;
          ny = 0;
          nz = 1;
        }
        faceNormals.push([nx, ny, nz]);
      }
    }
  }

  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  for (const v of vertices) {
    if (v[0] < minX) minX = v[0];
    if (v[1] < minY) minY = v[1];
    if (v[2] < minZ) minZ = v[2];
    if (v[0] > maxX) maxX = v[0];
    if (v[1] > maxY) maxY = v[1];
    if (v[2] > maxZ) maxZ = v[2];
  }

  if (!Number.isFinite(minX)) {
    minX = minY = minZ = maxX = maxY = maxZ = 0;
  }

  const dx = maxX - minX;
  const dy = maxY - minY;
  const dz = maxZ - minZ;
  const center = [(minX + maxX) / 2, (minY + maxY) / 2, (minZ + maxZ) / 2];

  return {
    format: "obj",
    name: objectName || "mesh",
    vertices,
    faces,
    faceNormals,
    faceGroups,
    groups: [...groupSet],
    vertexCount: vertices.length,
    triangleCount: faces.length,
    bounds: {
      min: [minX, minY, minZ],
      max: [maxX, maxY, maxZ],
      size: [dx, dy, dz],
      minX,
      minY,
      minZ,
      maxX,
      maxY,
      maxZ,
    },
    center,
  };
}

/**
 * Inspect ZIP container headers (PK\x03\x04) without external dependencies.
 * Reads entry names and extracts stored (uncompressed method 0) small text entries when present.
 */
function inspectZipContainer(bytes) {
  const magicValid =
    bytes.length >= 4 &&
    bytes[0] === 0x50 &&
    bytes[1] === 0x4b &&
    ((bytes[2] === 0x03 && bytes[3] === 0x04) ||
      (bytes[2] === 0x05 && bytes[3] === 0x06) ||
      (bytes[2] === 0x07 && bytes[3] === 0x08));

  const entries = [];
  const storedTexts = {};
  if (!magicValid) {
    return { magicValid: false, magic: null, entries, storedTexts };
  }

  // Try Central Directory first (via EOCD signature PK\x05\x06) for accurate entry listing.
  let eocdOffset = -1;
  const searchStart = Math.max(0, bytes.length - 65557);
  for (let i = bytes.length - 22; i >= searchStart; i--) {
    if (
      bytes[i] === 0x50 &&
      bytes[i + 1] === 0x4b &&
      bytes[i + 2] === 0x05 &&
      bytes[i + 3] === 0x06
    ) {
      eocdOffset = i;
      break;
    }
  }

  if (eocdOffset >= 0) {
    const cdSize = readU32LE(bytes, eocdOffset + 12);
    const cdOffset = readU32LE(bytes, eocdOffset + 16);
    let pos = cdOffset;
    const end = Math.min(bytes.length, cdOffset + cdSize);
    while (pos + 46 <= end && entries.length < 512) {
      if (
        bytes[pos] !== 0x50 ||
        bytes[pos + 1] !== 0x4b ||
        bytes[pos + 2] !== 0x01 ||
        bytes[pos + 3] !== 0x02
      ) {
        break;
      }
      const method = readU16LE(bytes, pos + 10);
      const compSize = readU32LE(bytes, pos + 20);
      const uncompSize = readU32LE(bytes, pos + 24);
      const nameLen = readU16LE(bytes, pos + 28);
      const extraLen = readU16LE(bytes, pos + 30);
      const commentLen = readU16LE(bytes, pos + 32);
      const localHeaderOffset = readU32LE(bytes, pos + 42);
      const name = textDecoder.decode(bytes.subarray(pos + 46, pos + 46 + nameLen));
      entries.push({ name, compressionMethod: method, compressedSize: compSize, uncompressedSize: uncompSize });

      // Extract small stored text/json entries (method === 0) safely.
      if (method === 0 && uncompSize <= 262144 && localHeaderOffset + 30 <= bytes.length) {
        const lNameLen = readU16LE(bytes, localHeaderOffset + 26);
        const lExtraLen = readU16LE(bytes, localHeaderOffset + 28);
        const dataStart = localHeaderOffset + 30 + lNameLen + lExtraLen;
        if (dataStart + uncompSize <= bytes.length) {
          if (name === "mimetype" || name.endsWith(".json") || name.endsWith(".dxf") || name.endsWith(".obj")) {
            storedTexts[name] = textDecoder.decode(bytes.subarray(dataStart, dataStart + uncompSize));
          }
        }
      }
      pos += 46 + nameLen + extraLen + commentLen;
    }
  } else if (bytes.length >= 30 && bytes[2] === 0x03 && bytes[3] === 0x04) {
    // Fallback: parse sequential local file headers (handles minimal/streamed ZIP fixtures).
    let pos = 0;
    while (pos + 30 <= bytes.length && entries.length < 256) {
      if (
        bytes[pos] !== 0x50 ||
        bytes[pos + 1] !== 0x4b ||
        bytes[pos + 2] !== 0x03 ||
        bytes[pos + 3] !== 0x04
      ) {
        break;
      }
      const method = readU16LE(bytes, pos + 8);
      const compSize = readU32LE(bytes, pos + 18);
      const uncompSize = readU32LE(bytes, pos + 22);
      const nameLen = readU16LE(bytes, pos + 26);
      const extraLen = readU16LE(bytes, pos + 28);
      if (pos + 30 + nameLen > bytes.length) break;
      const name = textDecoder.decode(bytes.subarray(pos + 30, pos + 30 + nameLen));
      entries.push({ name, compressionMethod: method, compressedSize: compSize, uncompressedSize: uncompSize });
      const dataStart = pos + 30 + nameLen + extraLen;
      if (method === 0 && compSize > 0 && compSize <= 262144 && dataStart + compSize <= bytes.length) {
        if (name === "mimetype" || name.endsWith(".json")) {
          storedTexts[name] = textDecoder.decode(bytes.subarray(dataStart, dataStart + compSize));
        }
      }
      if (compSize === 0 && dataStart >= bytes.length) break;
      pos = dataStart + compSize;
      if (pos <= dataStart - 1) break;
    }
  }

  return {
    magicValid: true,
    magic: "PK\\x03\\x04",
    entries,
    storedTexts,
  };
}

/**
 * Inspect binary glTF (.glb) header (`glTF` magic, version, total byteLength, optional JSON chunk).
 */
function inspectGlbBinary(bytes) {
  const magicValid =
    bytes.length >= 12 &&
    bytes[0] === 0x67 && // 'g'
    bytes[1] === 0x6c && // 'l'
    bytes[2] === 0x54 && // 'T'
    bytes[3] === 0x46; // 'F'

  if (!magicValid) {
    return { magicValid: false, magic: null, version: null, byteLength: bytes.length };
  }

  const version = readU32LE(bytes, 4);
  const declaredLength = readU32LE(bytes, 8);
  let meshCount = null;
  let nodeCount = null;
  let materialCount = null;
  let generator = null;

  if (bytes.length >= 20) {
    const chunkLen = readU32LE(bytes, 12);
    const chunkType = readU32LE(bytes, 16);
    // 0x4E4F534A === 'JSON'
    if (chunkType === 0x4e4f534a && 20 + chunkLen <= bytes.length) {
      try {
        const jsonStr = textDecoder.decode(bytes.subarray(20, 20 + chunkLen)).trim();
        const doc = JSON.parse(jsonStr);
        meshCount = Array.isArray(doc.meshes) ? doc.meshes.length : 0;
        nodeCount = Array.isArray(doc.nodes) ? doc.nodes.length : 0;
        materialCount = Array.isArray(doc.materials) ? doc.materials.length : 0;
        generator = doc.asset?.generator || null;
      } catch {
        // Malformed optional JSON chunk; still preserve valid GLB header metadata.
      }
    }
  }

  return {
    magicValid: true,
    magic: "glTF",
    version,
    declaredLength,
    byteLength: bytes.length,
    meshCount,
    nodeCount,
    materialCount,
    generator,
  };
}

function classifyJsonBundle(filename, doc) {
  const lower = filename.toLowerCase();
  const base = lower.split("/").pop().split("\\").pop();

  if (
    base.includes("fit_maps_telemetry") ||
    base.includes("fit_map") ||
    doc.contract === "lite-viewer.ax.red-zone-off.v1" ||
    doc.fit_maps ||
    doc.channels ||
    (typeof doc.red_zone_count === "number" && doc.stages) ||
    (doc.stress !== undefined && doc.strain !== undefined)
  ) {
    return {
      format: "fit_maps_telemetry",
      kind: "fit_telemetry",
      engine: doc.primary_engine || "fashioncraft",
      label: "合体热图",
      parsed: doc,
    };
  }

  if (
    base.includes("lite_viewer_bundle") ||
    doc.contract === "atelier.fashioncraft-lite-viewer.v1" ||
    (doc.seam_graph && (doc.drc_gate || doc.solver_handoff))
  ) {
    return {
      format: "lite_viewer_bundle",
      kind: "bundle",
      engine: doc.primary_engine || "fashioncraft",
      label: "样衣包",
      parsed: doc,
    };
  }

  if (
    base.includes("seam_graph") ||
    doc.contract === "garment_construction_graph" ||
    (Array.isArray(doc.pieces) && Array.isArray(doc.seam_edges))
  ) {
    return {
      format: "seam_graph",
      kind: "seam_graph",
      engine: "fashioncraft",
      label: "缝合图",
      parsed: doc,
    };
  }

  if (base === "garment.json" || Array.isArray(doc.panels) || Array.isArray(doc.seams)) {
    return {
      format: "garment_json",
      kind: "garment",
      engine: "fashioncraft",
      label: "样衣定义",
      parsed: doc,
    };
  }

  return {
    format: "json",
    kind: "json",
    engine: "fashioncraft",
    label: "数据文件",
    parsed: doc,
  };
}

/**
 * Detect and parse any supported multi-format garment artifact:
 *   .dxf, .obj, .json (garment.json / seam_graph.json / fit_maps_telemetry.json / lite_viewer_bundle.json),
 *   .fcraft, .zprj / .zpac (CLO3D), .sproj (Style3D), .glb
 */
export function detectAndParseBundle(filename, bytesOrText) {
  const safeName = String(filename || "untitled");
  const baseName = safeName.split("/").pop().split("\\").pop();
  const dotIdx = baseName.lastIndexOf(".");
  const ext = dotIdx >= 0 ? baseName.slice(dotIdx + 1).toLowerCase() : "";
  const bytes = toUint8Array(bytesOrText);

  if (ext === "dxf") {
    const parsed = parseAsciiDxf(toText(bytesOrText));
    return {
      filename: baseName,
      format: "dxf",
      kind: "pattern_2d",
      engine: "cad_dxf",
      label: "DXF 纸样",
      supported: true,
      magicValid: true,
      parsed,
      metadata: {
        units: parsed.units,
        pieceCount: parsed.pieceCount,
        entityCount: parsed.entityCount,
        layers: parsed.layers,
      },
    };
  }

  if (ext === "obj") {
    const parsed = parseObjMesh(toText(bytesOrText));
    return {
      filename: baseName,
      format: "obj",
      kind: "mesh_3d",
      engine: "wavefront_obj",
      label: "OBJ 网格",
      supported: true,
      magicValid: true,
      parsed,
      metadata: {
        name: parsed.name,
        vertexCount: parsed.vertexCount,
        triangleCount: parsed.triangleCount,
        groups: parsed.groups,
      },
    };
  }

  if (ext === "json") {
    const text = toText(bytesOrText);
    let doc;
    try {
      doc = JSON.parse(text);
    } catch (err) {
      return {
        filename: baseName,
        format: "json",
        kind: "invalid",
        engine: "unknown",
        label: "损坏文件",
        supported: false,
        magicValid: false,
        error: err.message,
        parsed: null,
        metadata: {},
      };
    }
    const classified = classifyJsonBundle(baseName, doc);
    return {
      filename: baseName,
      ...classified,
      supported: true,
      magicValid: true,
      metadata: {
        styleName: doc.style_name || doc.name || baseName.replace(/\.json$/i, ""),
        contract: doc.contract || null,
      },
    };
  }

  if (ext === "fcraft" || ext === "zprj" || ext === "zpac" || ext === "sproj") {
    const zip = inspectZipContainer(bytes);
    const engineMap = {
      fcraft: { format: "fcraft", engine: "fashioncraft", label: "FCRAFT 工程" },
      zprj: { format: "zprj", engine: "clo3d", label: "CLO 工程" },
      zpac: { format: "zprj", engine: "clo3d", label: "CLO 服装" },
      sproj: { format: "sproj", engine: "style3d", label: "Style3D 工程" },
    };
    const info = engineMap[ext];

    let embeddedGarment = null;
    if (ext === "fcraft") {
      const jsonKey = Object.keys(zip.storedTexts).find(
        (k) => k === "garment.json" || k === "manifest.json" || k.endsWith("/garment.json")
      );
      if (jsonKey) {
        try {
          embeddedGarment = JSON.parse(zip.storedTexts[jsonKey]);
        } catch {
          embeddedGarment = null;
        }
      }
    }

    const mimetype = zip.storedTexts.mimetype ? zip.storedTexts.mimetype.trim() : null;

    return {
      filename: baseName,
      format: info.format,
      kind: "archive_container",
      engine: info.engine,
      label: info.label,
      supported: zip.magicValid,
      magicValid: zip.magicValid,
      container: "zip",
      magic: zip.magic,
      parsed: embeddedGarment,
      metadata: {
        byteLength: bytes.length,
        entryCount: zip.entries.length,
        entries: zip.entries.map((e) => e.name),
        mimetype,
        hasInlineGeometry: Boolean(embeddedGarment),
        requiresBridgeUnpack: !embeddedGarment,
      },
    };
  }

  if (ext === "glb") {
    const glb = inspectGlbBinary(bytes);
    return {
      filename: baseName,
      format: "glb",
      kind: "mesh_3d_binary",
      engine: "gltf_binary",
      label: "GLB 模型",
      supported: glb.magicValid,
      magicValid: glb.magicValid,
      container: "glb",
      magic: glb.magic,
      parsed: null,
      metadata: {
        gltfVersion: glb.version,
        byteLength: glb.byteLength,
        declaredLength: glb.declaredLength,
        meshCount: glb.meshCount,
        nodeCount: glb.nodeCount,
        materialCount: glb.materialCount,
        generator: glb.generator,
      },
    };
  }

  // Fallback magic sniffing when filename has no recognized extension
  if (bytes.length >= 4 && bytes[0] === 0x67 && bytes[1] === 0x6c && bytes[2] === 0x54 && bytes[3] === 0x46) {
    return detectAndParseBundle(`${baseName}.glb`, bytes);
  }
  if (bytes.length >= 4 && bytes[0] === 0x50 && bytes[1] === 0x4b && bytes[2] === 0x03 && bytes[3] === 0x04) {
    return detectAndParseBundle(`${baseName}.fcraft`, bytes);
  }

  return {
    filename: baseName,
    format: ext || "unknown",
    kind: "unknown",
    engine: "unknown",
    label: "未识别格式",
    supported: false,
    magicValid: false,
    parsed: null,
    metadata: { byteLength: bytes.length },
  };
}
