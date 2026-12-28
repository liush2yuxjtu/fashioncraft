/**
 * FashionCraft Multi-Format Lite Viewer — Zero-Dependency Parsers (ESM)
 *
 * Works identically in Node.js (`node --test`) and offline browsers (`file://`).
 * Supported formats:
 *   - ASCII DXF (AAMA / ASTM D6673): POLYLINE/VERTEX/SEQEND, LWPOLYLINE, LINE, BLOCK/INSERT
 *   - Wavefront OBJ: v, f (tris/quads/ngons, v/vt/vn, negative indices), g, o
 *   - Binary glTF 2.0 (.glb): real POSITION + indices mesh decoding
 *   - Native FashionCraft (.fcraft): ZIP stored + RFC 1951 DEFLATE decompression of
 *     project.json (2D panels/seams) and cache/x.f64 + cache/triangles.u32 (3D mesh)
 *   - JSON bundles: fit_maps_telemetry.json (`atelier.fit-maps.v1`), garment.json,
 *     seam_graph.json, lite_viewer_bundle.json
 *   - Proprietary ZIP containers: .zprj / .zpac (CLO3D), .sproj (Style3D) header & entry audit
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
 * Pure-JS zero-dependency RFC 1951 raw DEFLATE decompressor.
 * Used to unpack native `.fcraft` ZIP entries (`project.json`, `cache/x.f64`, `cache/triangles.u32`).
 */
export function inflateRaw(src, maxOutputBytes = 32 * 1024 * 1024) {
  const bytes = toUint8Array(src);
  let bytePos = 0;
  let bitBuf = 0;
  let bitCount = 0;

  function needBits(n) {
    while (bitCount < n) {
      if (bytePos >= bytes.length) throw new Error("Unexpected EOF in DEFLATE stream");
      bitBuf |= bytes[bytePos++] << bitCount;
      bitCount += 8;
    }
  }

  function readBits(n) {
    if (n === 0) return 0;
    needBits(n);
    const val = bitBuf & ((1 << n) - 1);
    bitBuf >>>= n;
    bitCount -= n;
    return val;
  }

  function buildHuffman(lengths) {
    let maxBits = 0;
    for (let i = 0; i < lengths.length; i++) {
      if (lengths[i] > maxBits) maxBits = lengths[i];
    }
    if (maxBits === 0) return { maxBits: 0, table: new Int32Array(0) };
    const counts = new Int32Array(maxBits + 1);
    for (let i = 0; i < lengths.length; i++) {
      if (lengths[i] > 0) counts[lengths[i]]++;
    }
    const nextCode = new Int32Array(maxBits + 1);
    let code = 0;
    for (let bits = 1; bits <= maxBits; bits++) {
      code = (code + counts[bits - 1]) << 1;
      nextCode[bits] = code;
    }
    const tableSize = 1 << maxBits;
    const table = new Int32Array(tableSize);
    table.fill(-1);
    for (let sym = 0; sym < lengths.length; sym++) {
      const len = lengths[sym];
      if (len === 0) continue;
      let c = nextCode[len]++;
      let rev = 0;
      for (let b = 0; b < len; b++) {
        rev = (rev << 1) | (c & 1);
        c >>>= 1;
      }
      const entry = (sym << 5) | len;
      const step = 1 << len;
      for (let idx = rev; idx < tableSize; idx += step) {
        table[idx] = entry;
      }
    }
    return { maxBits, table };
  }

  function decodeSymbol(tree) {
    const mask = (1 << tree.maxBits) - 1;
    while (bitCount < tree.maxBits && bytePos < bytes.length) {
      bitBuf |= bytes[bytePos++] << bitCount;
      bitCount += 8;
    }
    const entry = tree.table[bitBuf & mask];
    if (entry < 0) throw new Error("Invalid Huffman code in DEFLATE stream");
    const len = entry & 31;
    if (len > bitCount) throw new Error("Truncated Huffman symbol in DEFLATE stream");
    bitBuf >>>= len;
    bitCount -= len;
    return entry >>> 5;
  }

  const FIXED_LIT_LENS = new Uint8Array(288);
  for (let i = 0; i <= 143; i++) FIXED_LIT_LENS[i] = 8;
  for (let i = 144; i <= 255; i++) FIXED_LIT_LENS[i] = 9;
  for (let i = 256; i <= 279; i++) FIXED_LIT_LENS[i] = 7;
  for (let i = 280; i <= 287; i++) FIXED_LIT_LENS[i] = 8;
  const FIXED_DIST_LENS = new Uint8Array(32);
  FIXED_DIST_LENS.fill(5);
  const fixedLitTree = buildHuffman(FIXED_LIT_LENS);
  const fixedDistTree = buildHuffman(FIXED_DIST_LENS);

  const LEN_BASE = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59,
    67, 83, 99, 115, 131, 163, 195, 227, 258,
  ];
  const LEN_EXTRA = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4,
    5, 5, 5, 5, 0,
  ];
  const DIST_BASE = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513,
    769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
  ];
  const DIST_EXTRA = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10,
    11, 11, 12, 12, 13, 13,
  ];
  const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

  let out = new Uint8Array(Math.max(4096, bytes.length * 3));
  let outLen = 0;

  function ensureCap(extra) {
    const needed = outLen + extra;
    if (needed > maxOutputBytes) throw new Error("DEFLATE output exceeds safety limit");
    if (needed <= out.length) return;
    let nextCap = out.length * 2;
    while (nextCap < needed) nextCap *= 2;
    const grown = new Uint8Array(Math.min(nextCap, maxOutputBytes));
    grown.set(out.subarray(0, outLen));
    out = grown;
  }

  let bfinal = 0;
  while (!bfinal) {
    bfinal = readBits(1);
    const btype = readBits(2);
    if (btype === 0) {
      bitBuf = 0;
      bitCount = 0;
      if (bytePos + 4 > bytes.length) throw new Error("Truncated stored DEFLATE block");
      const len = bytes[bytePos] | (bytes[bytePos + 1] << 8);
      const nlen = bytes[bytePos + 2] | (bytes[bytePos + 3] << 8);
      bytePos += 4;
      if ((len ^ 0xffff) !== nlen) throw new Error("Corrupt stored DEFLATE block length");
      if (bytePos + len > bytes.length) throw new Error("Stored DEFLATE block exceeds input");
      ensureCap(len);
      out.set(bytes.subarray(bytePos, bytePos + len), outLen);
      outLen += len;
      bytePos += len;
    } else if (btype === 1 || btype === 2) {
      let litTree = fixedLitTree;
      let distTree = fixedDistTree;
      if (btype === 2) {
        const hlit = readBits(5) + 257;
        const hdist = readBits(5) + 1;
        const hclen = readBits(4) + 4;
        const clLens = new Uint8Array(19);
        for (let i = 0; i < hclen; i++) clLens[CL_ORDER[i]] = readBits(3);
        const clTree = buildHuffman(clLens);
        const total = hlit + hdist;
        const codeLens = new Uint8Array(total);
        let idx = 0;
        while (idx < total) {
          const sym = decodeSymbol(clTree);
          if (sym < 16) {
            codeLens[idx++] = sym;
          } else if (sym === 16) {
            if (idx === 0) throw new Error("Invalid repeat in dynamic Huffman table");
            const rep = readBits(2) + 3;
            const prev = codeLens[idx - 1];
            for (let r = 0; r < rep && idx < total; r++) codeLens[idx++] = prev;
          } else if (sym === 17) {
            const rep = readBits(3) + 3;
            for (let r = 0; r < rep && idx < total; r++) codeLens[idx++] = 0;
          } else if (sym === 18) {
            const rep = readBits(7) + 11;
            for (let r = 0; r < rep && idx < total; r++) codeLens[idx++] = 0;
          } else {
            throw new Error("Unexpected code-length symbol in DEFLATE");
          }
        }
        litTree = buildHuffman(codeLens.subarray(0, hlit));
        distTree = buildHuffman(codeLens.subarray(hlit));
      }

      while (true) {
        const sym = decodeSymbol(litTree);
        if (sym < 256) {
          ensureCap(1);
          out[outLen++] = sym;
        } else if (sym === 256) {
          break;
        } else {
          const lenIdx = sym - 257;
          if (lenIdx < 0 || lenIdx >= LEN_BASE.length) {
            throw new Error("Invalid length symbol in DEFLATE");
          }
          const copyLen = LEN_BASE[lenIdx] + readBits(LEN_EXTRA[lenIdx]);
          const distSym = decodeSymbol(distTree);
          if (distSym < 0 || distSym >= DIST_BASE.length) {
            throw new Error("Invalid distance symbol in DEFLATE");
          }
          const dist = DIST_BASE[distSym] + readBits(DIST_EXTRA[distSym]);
          if (dist > outLen) throw new Error("DEFLATE distance exceeds output window");
          ensureCap(copyLen);
          for (let k = 0; k < copyLen; k++) {
            out[outLen] = out[outLen - dist];
            outLen++;
          }
        }
      }
    } else {
      throw new Error("Invalid DEFLATE block type 3");
    }
  }
  return out.subarray(0, outLen);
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

function finalizeMeshObject(format, name, vertices, faces, faceGroups, groups) {
  const faceNormals = [];
  for (let i = 0; i < faces.length; i++) {
    const [i0, i1, i2] = faces[i];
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
    format,
    name: name || "mesh",
    vertices,
    faces,
    faceNormals,
    faceGroups: faceGroups || faces.map(() => "default"),
    groups: groups || ["default"],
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
 * Parse ASCII DXF into normalized 2D SVG-ready piece polylines and bounds.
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
      for (let k = 1; k + 1 < poly.length; k++) {
        faces.push([poly[0], poly[k], poly[k + 1]]);
        faceGroups.push(currentGroup);
      }
    }
  }

  return finalizeMeshObject("obj", objectName || "mesh", vertices, faces, faceGroups, [...groupSet]);
}

/**
 * Inspect ZIP container headers (PK\x03\x04) and extract both Stored (method 0) and
 * Deflated (method 8) entries without external dependencies.
 */
function inspectZipContainer(bytes, extractNamesPredicate = null) {
  const magicValid =
    bytes.length >= 4 &&
    bytes[0] === 0x50 &&
    bytes[1] === 0x4b &&
    ((bytes[2] === 0x03 && bytes[3] === 0x04) ||
      (bytes[2] === 0x05 && bytes[3] === 0x06) ||
      (bytes[2] === 0x07 && bytes[3] === 0x08));

  const entries = [];
  const extractedBytes = {};
  const storedTexts = {};
  if (!magicValid) {
    return { magicValid: false, magic: null, entries, extractedBytes, storedTexts };
  }

  function shouldExtract(name, uncompSize) {
    if (uncompSize > 16 * 1024 * 1024) return false;
    if (extractNamesPredicate) return extractNamesPredicate(name);
    return (
      name === "mimetype" ||
      name.endsWith(".json") ||
      name.endsWith(".dxf") ||
      name.endsWith(".obj") ||
      name === "cache/x.f64" ||
      name === "cache/triangles.u32"
    );
  }

  function maybeExtract(name, method, compSize, uncompSize, dataStart) {
    if (!shouldExtract(name, uncompSize)) return;
    if (dataStart + compSize > bytes.length) return;
    const rawSlice = bytes.subarray(dataStart, dataStart + compSize);
    let payload = null;
    if (method === 0) {
      payload = rawSlice;
    } else if (method === 8) {
      try {
        payload = inflateRaw(rawSlice, Math.max(uncompSize + 64, 16 * 1024 * 1024));
      } catch {
        payload = null;
      }
    }
    if (!payload) return;
    extractedBytes[name] = payload;
    if (name === "mimetype" || name.endsWith(".json") || name.endsWith(".dxf") || name.endsWith(".obj")) {
      storedTexts[name] = textDecoder.decode(payload);
    }
  }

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

      if (localHeaderOffset + 30 <= bytes.length) {
        const lNameLen = readU16LE(bytes, localHeaderOffset + 26);
        const lExtraLen = readU16LE(bytes, localHeaderOffset + 28);
        const dataStart = localHeaderOffset + 30 + lNameLen + lExtraLen;
        maybeExtract(name, method, compSize, uncompSize, dataStart);
      }
      pos += 46 + nameLen + extraLen + commentLen;
    }
  } else if (bytes.length >= 30 && bytes[2] === 0x03 && bytes[3] === 0x04) {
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
      if (compSize > 0) {
        maybeExtract(name, method, compSize, uncompSize, dataStart);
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
    extractedBytes,
    storedTexts,
  };
}

/**
 * Decode FashionCraft native `.fcraft` 2D template panels + seams and optional cached 3D mesh.
 */
function buildFcraftParsedPayload(projectDoc, extractedBytes) {
  const template = projectDoc?.template || (Array.isArray(projectDoc?.panels) ? projectDoc : null);
  let pattern2d = null;
  let seamEdges = [];
  let styleName = template?.name || projectDoc?.name || null;

  if (template && Array.isArray(template.panels) && template.panels.length > 0) {
    const rawPieces = [];
    let cursorX = 0;
    for (let i = 0; i < template.panels.length; i++) {
      const panel = template.panels[i];
      const pid = String(panel.id || `panel_${i + 1}`);
      const pname = String(panel.name || pid);
      let pts = [];
      if (panel.polygon && Array.isArray(panel.polygon.points) && panel.polygon.points.length >= 3) {
        pts = panel.polygon.points.map((pt) => {
          if (Array.isArray(pt)) return { x: Number(pt[0]) || 0, y: Number(pt[1]) || 0 };
          return { x: Number(pt.x) || 0, y: Number(pt.y) || 0 };
        });
      } else {
        const w = Number(panel.pattern?.width) || 0.4;
        const h = Number(panel.pattern?.height) || 0.5;
        pts = [
          { x: 0, y: 0 },
          { x: w, y: 0 },
          { x: w, y: h },
          { x: 0, y: h },
        ];
      }
      const b = computePointsBounds(pts);
      const offsetPts = pts.map((p) => ({
        x: (p.x - b.minX + cursorX) * 1000,
        y: (p.y - b.minY) * 1000,
      }));
      cursorX += Math.max(b.width, 0.12) + 0.08;
      const pieceBounds = computePointsBounds(offsetPts);
      rawPieces.push({
        id: pid,
        name: pname,
        bounds: pieceBounds,
        center: {
          x: (pieceBounds.minX + pieceBounds.maxX) / 2,
          y: (pieceBounds.minY + pieceBounds.maxY) / 2,
        },
        polylines: [
          {
            type: "POLYLINE",
            layer: "1",
            role: "cut",
            closed: true,
            points: offsetPts,
          },
        ],
      });
    }

    const globalBounds = mergeBounds(rawPieces.map((p) => p.bounds));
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

    const pieces = rawPieces.map((piece) => {
      const svgPolylines = piece.polylines.map((pl) => ({
        layer: pl.layer,
        role: pl.role,
        closed: pl.closed,
        d: pointsToSvgPath(pl.points, pl.closed, mapToSvg),
      }));
      return {
        id: piece.id,
        name: piece.name,
        bounds: piece.bounds,
        center: piece.center,
        svgCenter: mapToSvg(piece.center),
        polylines: piece.polylines,
        svgPolylines,
        cutPaths: [svgPolylines[0].d],
        sewPaths: [],
        notchPaths: [],
        grainPaths: [],
        svgPath: svgPolylines[0].d,
      };
    });

    pattern2d = {
      format: "fcraft",
      units: "mm",
      pieceCount: pieces.length,
      entityCount: pieces.length,
      layers: ["1"],
      bounds: globalBounds,
      svgViewBox: `0 0 ${svgW} ${svgH}`,
      pieces,
    };

    if (Array.isArray(template.seams)) {
      seamEdges = template.seams.map((s, idx) => ({
        id: String(s.id || `seam_${idx + 1}`),
        edge_a: s.a?.panel ? `${s.a.panel}.${s.a.edge || s.a.side || "edge"}` : "edge_a",
        edge_b: s.b?.panel ? `${s.b.panel}.${s.b.edge || s.b.side || "edge"}` : "edge_b",
        ease_mm: Number(s.ease_mm || 0),
      }));
    }
  }

  let mesh3d = null;
  const xBytes = extractedBytes["cache/x.f64"];
  const triBytes = extractedBytes["cache/triangles.u32"];
  if (xBytes && triBytes && xBytes.byteLength >= 24 && triBytes.byteLength >= 12) {
    const xv = new DataView(xBytes.buffer, xBytes.byteOffset, xBytes.byteLength);
    const tv = new DataView(triBytes.buffer, triBytes.byteOffset, triBytes.byteLength);
    const vertCount = Math.floor(xBytes.byteLength / 24);
    const triCount = Math.floor(triBytes.byteLength / 12);
    const vertices = [];
    for (let i = 0; i < vertCount; i++) {
      const x = xv.getFloat64(i * 24, true);
      const y = xv.getFloat64(i * 24 + 8, true);
      const z = xv.getFloat64(i * 24 + 16, true);
      if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
        vertices.push([x, y, z]);
      }
    }
    const faces = [];
    for (let i = 0; i < triCount; i++) {
      const a = tv.getUint32(i * 12, true);
      const b = tv.getUint32(i * 12 + 4, true);
      const c = tv.getUint32(i * 12 + 8, true);
      if (a < vertices.length && b < vertices.length && c < vertices.length) {
        faces.push([a, b, c]);
      }
    }
    if (vertices.length >= 3 && faces.length >= 1) {
      mesh3d = finalizeMeshObject("fcraft", styleName || "fcraft_mesh", vertices, faces);
    }
  }

  if (!pattern2d && !mesh3d && !template) return null;
  return {
    name: styleName || "FCRAFT 样衣",
    template,
    pattern2d,
    seamEdges,
    mesh3d,
    panels: template?.panels || [],
    seams: template?.seams || [],
  };
}

/**
 * Parse binary glTF 2.0 (.glb) header, JSON chunk, and BIN geometry chunk into a renderable mesh.
 */
export function parseGlbMesh(bytesOrBuf) {
  const bytes = toUint8Array(bytesOrBuf);
  const magicValid =
    bytes.length >= 12 &&
    bytes[0] === 0x67 &&
    bytes[1] === 0x6c &&
    bytes[2] === 0x54 &&
    bytes[3] === 0x46;

  if (!magicValid) {
    return { magicValid: false, magic: null, version: null, byteLength: bytes.length, mesh: null };
  }

  const version = readU32LE(bytes, 4);
  const declaredLength = readU32LE(bytes, 8);
  let doc = null;
  let binChunk = null;

  let offset = 12;
  while (offset + 8 <= bytes.length) {
    const chunkLen = readU32LE(bytes, offset);
    const chunkType = readU32LE(bytes, offset + 4);
    const dataStart = offset + 8;
    const dataEnd = dataStart + chunkLen;
    if (dataEnd > bytes.length) break;
    if (chunkType === 0x4e4f534a && !doc) {
      try {
        doc = JSON.parse(textDecoder.decode(bytes.subarray(dataStart, dataEnd)).trim());
      } catch {
        doc = null;
      }
    } else if (chunkType === 0x004e4942 && !binChunk) {
      binChunk = bytes.subarray(dataStart, dataEnd);
    }
    offset = dataEnd;
  }

  const meshCount = Array.isArray(doc?.meshes) ? doc.meshes.length : 0;
  const nodeCount = Array.isArray(doc?.nodes) ? doc.nodes.length : 0;
  const materialCount = Array.isArray(doc?.materials) ? doc.materials.length : 0;
  const generator = doc?.asset?.generator || null;

  let mesh = null;
  if (doc && binChunk && Array.isArray(doc.meshes) && Array.isArray(doc.accessors) && Array.isArray(doc.bufferViews)) {
    const view = new DataView(binChunk.buffer, binChunk.byteOffset, binChunk.byteLength);
    const vertices = [];
    const faces = [];
    const faceGroups = [];
    const groupSet = new Set();

    function readPositions(accIdx) {
      const acc = doc.accessors[accIdx];
      if (!acc || acc.componentType !== 5126 || acc.type !== "VEC3" || acc.bufferView == null) return [];
      const bv = doc.bufferViews[acc.bufferView];
      if (!bv) return [];
      const base = (bv.byteOffset || 0) + (acc.byteOffset || 0);
      const stride = bv.byteStride || 12;
      const out = [];
      for (let i = 0; i < acc.count; i++) {
        const off = base + i * stride;
        if (off + 12 > binChunk.byteLength) break;
        const x = view.getFloat32(off, true);
        const y = view.getFloat32(off + 4, true);
        const z = view.getFloat32(off + 8, true);
        if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
          out.push([x, y, z]);
        } else {
          out.push([0, 0, 0]);
        }
      }
      return out;
    }

    function readIndices(accIdx) {
      const acc = doc.accessors[accIdx];
      if (!acc || acc.bufferView == null) return null;
      const bv = doc.bufferViews[acc.bufferView];
      if (!bv) return null;
      const base = (bv.byteOffset || 0) + (acc.byteOffset || 0);
      const ct = acc.componentType;
      const elemSize = ct === 5121 ? 1 : ct === 5123 ? 2 : ct === 5125 ? 4 : 0;
      if (!elemSize) return null;
      const stride = bv.byteStride || elemSize;
      const out = [];
      for (let i = 0; i < acc.count; i++) {
        const off = base + i * stride;
        if (off + elemSize > binChunk.byteLength) break;
        if (ct === 5121) out.push(view.getUint8(off));
        else if (ct === 5123) out.push(view.getUint16(off, true));
        else out.push(view.getUint32(off, true));
      }
      return out;
    }

    for (let mi = 0; mi < doc.meshes.length; mi++) {
      const m = doc.meshes[mi];
      const groupName = m.name || `mesh_${mi + 1}`;
      if (!Array.isArray(m.primitives)) continue;
      for (const prim of m.primitives) {
        if (prim.mode !== undefined && prim.mode !== 4) continue;
        const posIdx = prim.attributes?.POSITION;
        if (posIdx == null) continue;
        const pos = readPositions(posIdx);
        if (pos.length < 3) continue;
        const baseVertex = vertices.length;
        for (const p of pos) vertices.push(p);
        groupSet.add(groupName);
        if (prim.indices != null) {
          const indices = readIndices(prim.indices);
          if (indices && indices.length >= 3) {
            for (let k = 0; k + 2 < indices.length; k += 3) {
              const a = baseVertex + indices[k];
              const b = baseVertex + indices[k + 1];
              const c = baseVertex + indices[k + 2];
              if (a < vertices.length && b < vertices.length && c < vertices.length) {
                faces.push([a, b, c]);
                faceGroups.push(groupName);
              }
            }
          }
        } else {
          for (let k = 0; k + 2 < pos.length; k += 3) {
            faces.push([baseVertex + k, baseVertex + k + 1, baseVertex + k + 2]);
            faceGroups.push(groupName);
          }
        }
      }
    }

    if (vertices.length >= 3 && faces.length >= 1) {
      const firstMeshName = doc.meshes[0]?.name || "glb_mesh";
      mesh = finalizeMeshObject("glb", firstMeshName, vertices, faces, faceGroups, [...groupSet]);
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
    mesh,
  };
}

function classifyJsonBundle(filename, doc) {
  const lower = filename.toLowerCase();
  const base = lower.split("/").pop().split("\\").pop();

  if (
    doc.contract === "atelier.fit-maps.v1" ||
    doc.contract === "lite-viewer.ax.red-zone-off.v1" ||
    (doc.totals && Array.isArray(doc.images) && doc.contact_sheet) ||
    base.includes("fit_maps_telemetry") ||
    base.includes("fit_map") ||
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
 *   .dxf, .obj, .json (fit_maps_telemetry.json / garment.json / seam_graph.json / lite_viewer_bundle.json),
 *   .fcraft, .glb, .zprj / .zpac (CLO3D), .sproj (Style3D)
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

/**
 * Detect CLO3D 2026+ proprietary native binary header:
 *   " ZPRJ       CLO " (20 5a 50 52 4a 20 20 20 20 20 20 20 43 4c 4f 20)
 *   " ZPAC       CLO " (20 5a 50 41 43 20 20 20 20 20 20 20 43 4c 4f 20)
 */
function inspectCloNativeHeader(bytes) {
  if (bytes.length < 16) return { valid: false, kind: null, magic: null };
  const head = textDecoder.decode(bytes.subarray(0, 16));
  if (head.startsWith(" ZPRJ") && head.includes("CLO")) {
    return { valid: true, kind: "zprj", magic: head.trim() };
  }
  if (head.startsWith(" ZPAC") && head.includes("CLO")) {
    return { valid: true, kind: "zpac", magic: head.trim() };
  }
  return { valid: false, kind: null, magic: null };
}

  if (ext === "fcraft" || ext === "zprj" || ext === "zpac" || ext === "sproj") {
    const zip = inspectZipContainer(bytes);
    const cloNative = (ext === "zprj" || ext === "zpac") ? inspectCloNativeHeader(bytes) : { valid: false, kind: null, magic: null };
    const engineMap = {
      fcraft: { format: "fcraft", engine: "fashioncraft", label: "FCRAFT 工程" },
      zprj: { format: "zprj", engine: "clo3d", label: "CLO 工程" },
      zpac: { format: "zprj", engine: "clo3d", label: "CLO 服装" },
      sproj: { format: "sproj", engine: "style3d", label: "Style3D 工程" },
    };
    const info = engineMap[ext];

    let parsedPayload = null;
    if (ext === "fcraft") {
      const jsonKey = ["project.json", "garment.json", "manifest.json"].find((k) =>
        Object.prototype.hasOwnProperty.call(zip.storedTexts, k)
      ) || Object.keys(zip.storedTexts).find((k) => k.endsWith("/garment.json") || k.endsWith("/project.json"));
      if (jsonKey) {
        try {
          const doc = JSON.parse(zip.storedTexts[jsonKey]);
          parsedPayload = buildFcraftParsedPayload(doc, zip.extractedBytes);
        } catch {
          parsedPayload = null;
        }
      }
    }

    const mimetype = zip.storedTexts.mimetype ? zip.storedTexts.mimetype.trim() : null;
    const hasInlineGeometry = Boolean(parsedPayload && (parsedPayload.pattern2d || parsedPayload.mesh3d || parsedPayload.panels?.length));
    const magicValid = zip.magicValid || cloNative.valid;
    const container = zip.magicValid ? "zip" : (cloNative.valid ? "clo_binary" : "unknown");
    const magic = zip.magicValid ? zip.magic : cloNative.magic;

    return {
      filename: baseName,
      format: info.format,
      kind: "archive_container",
      engine: info.engine,
      label: cloNative.valid ? `${info.label} (CLO 原生二进制)` : info.label,
      supported: magicValid,
      magicValid,
      container,
      magic,
      parsed: parsedPayload,
      metadata: {
        byteLength: bytes.length,
        entryCount: zip.entries.length,
        entries: zip.entries.map((e) => e.name),
        mimetype,
        hasInlineGeometry,
        has3dMesh: Boolean(parsedPayload?.mesh3d),
        pieceCount: parsedPayload?.pattern2d?.pieceCount || 0,
        requiresBridgeUnpack: !hasInlineGeometry,
      },
    };
  }

  if (ext === "glb") {
    const glb = parseGlbMesh(bytes);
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
      parsed: glb.mesh,
      metadata: {
        gltfVersion: glb.version,
        byteLength: glb.byteLength,
        declaredLength: glb.declaredLength,
        meshCount: glb.meshCount,
        nodeCount: glb.nodeCount,
        materialCount: glb.materialCount,
        generator: glb.generator,
        hasInlineGeometry: Boolean(glb.mesh),
        vertexCount: glb.mesh?.vertexCount || 0,
        triangleCount: glb.mesh?.triangleCount || 0,
      },
    };
  }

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
