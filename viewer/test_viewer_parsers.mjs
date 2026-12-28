import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  classifyDxfLayer,
  parseAsciiDxf,
  parseObjMesh,
  detectAndParseBundle,
} from "./parsers.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");

/** Build a valid minimal uncompressed (method 0) ZIP archive buffer for testing. */
function makeStoredZip(files) {
  const enc = new TextEncoder();
  const localParts = [];
  const cdParts = [];
  let offset = 0;

  for (const { name, content } of files) {
    const nameBytes = enc.encode(name);
    const dataBytes = typeof content === "string" ? enc.encode(content) : content;

    const lfh = new Uint8Array(30 + nameBytes.length);
    const lv = new DataView(lfh.buffer);
    lv.setUint32(0, 0x04034b50, true); // PK\x03\x04
    lv.setUint16(4, 20, true);
    lv.setUint16(8, 0, true); // stored
    lv.setUint32(18, dataBytes.length, true);
    lv.setUint32(22, dataBytes.length, true);
    lv.setUint16(26, nameBytes.length, true);
    lfh.set(nameBytes, 30);

    const cdh = new Uint8Array(46 + nameBytes.length);
    const cv = new DataView(cdh.buffer);
    cv.setUint32(0, 0x02014b50, true); // PK\x01\x02
    cv.setUint16(4, 20, true);
    cv.setUint16(6, 20, true);
    cv.setUint16(10, 0, true); // stored
    cv.setUint32(20, dataBytes.length, true);
    cv.setUint32(24, dataBytes.length, true);
    cv.setUint16(28, nameBytes.length, true);
    cv.setUint32(42, offset, true);
    cdh.set(nameBytes, 46);

    localParts.push(lfh, dataBytes);
    cdParts.push(cdh);
    offset += lfh.length + dataBytes.length;
  }

  const cdStart = offset;
  let cdSize = 0;
  for (const c of cdParts) cdSize += c.length;

  const eocd = new Uint8Array(22);
  const ev = new DataView(eocd.buffer);
  ev.setUint32(0, 0x06054b50, true); // PK\x05\x06
  ev.setUint16(8, files.length, true);
  ev.setUint16(10, files.length, true);
  ev.setUint32(12, cdSize, true);
  ev.setUint32(16, cdStart, true);

  const total = offset + cdSize + eocd.length;
  const out = new Uint8Array(total);
  let pos = 0;
  for (const p of [...localParts, ...cdParts, eocd]) {
    out.set(p, pos);
    pos += p.length;
  }
  return out;
}

/** Build a valid minimal GLB 2.0 binary buffer with a JSON chunk. */
function makeGlbBinary(gltfJson) {
  const enc = new TextEncoder();
  let jsonBytes = enc.encode(JSON.stringify(gltfJson));
  const pad = (4 - (jsonBytes.length % 4)) % 4;
  if (pad > 0) {
    const padded = new Uint8Array(jsonBytes.length + pad);
    padded.set(jsonBytes, 0);
    padded.fill(0x20, jsonBytes.length); // space padding per glTF 2.0 spec
    jsonBytes = padded;
  }
  const totalLen = 12 + 8 + jsonBytes.length;
  const buf = new Uint8Array(totalLen);
  const view = new DataView(buf.buffer);
  // 'glTF' magic
  buf[0] = 0x67;
  buf[1] = 0x6c;
  buf[2] = 0x54;
  buf[3] = 0x46;
  view.setUint32(4, 2, true); // version 2
  view.setUint32(8, totalLen, true);
  view.setUint32(12, jsonBytes.length, true);
  view.setUint32(16, 0x4e4f534a, true); // 'JSON'
  buf.set(jsonBytes, 20);
  return buf;
}

const SAMPLE_DXF = [
  "0", "SECTION",
  "2", "HEADER",
  "9", "$INSUNITS",
  "70", "4",
  "0", "ENDSEC",
  "0", "SECTION",
  "2", "BLOCKS",
  "0", "BLOCK",
  "2", "FRONT_BODICE",
  "10", "0",
  "20", "0",
  // Layer 1 (cut) via POLYLINE / VERTEX / SEQEND
  "0", "POLYLINE",
  "8", "1",
  "70", "1",
  "0", "VERTEX", "8", "1", "10", "0", "20", "0",
  "0", "VERTEX", "8", "1", "10", "240", "20", "0",
  "0", "VERTEX", "8", "1", "10", "240", "20", "620",
  "0", "VERTEX", "8", "1", "10", "0", "20", "620",
  "0", "SEQEND",
  // Layer 14 (sew) via LWPOLYLINE
  "0", "LWPOLYLINE",
  "8", "14",
  "70", "1",
  "10", "10", "20", "10",
  "10", "230", "20", "10",
  "10", "230", "20", "610",
  "10", "10", "20", "610",
  // Layer 7 (grain) via LINE
  "0", "LINE",
  "8", "7",
  "10", "120", "20", "80",
  "11", "120", "21", "540",
  // Layer 4 (notch) via LINE
  "0", "LINE",
  "8", "4",
  "10", "232", "20", "300",
  "11", "240", "21", "300",
  "0", "ENDBLK",
  "0", "BLOCK",
  "2", "BACK_BODICE",
  "10", "0",
  "20", "0",
  // Layer 1 (cut) via LWPOLYLINE
  "0", "LWPOLYLINE",
  "8", "1",
  "70", "1",
  "10", "0", "20", "0",
  "10", "250", "20", "0",
  "10", "250", "20", "640",
  "10", "0", "20", "640",
  // Layer 8 (sew) via LINE
  "0", "LINE",
  "8", "8",
  "10", "12", "20", "12",
  "11", "238", "21", "12",
  "0", "ENDBLK",
  "0", "ENDSEC",
  "0", "SECTION",
  "2", "ENTITIES",
  "0", "INSERT",
  "2", "FRONT_BODICE",
  "10", "0",
  "20", "0",
  "0", "INSERT",
  "2", "BACK_BODICE",
  "10", "300",
  "20", "0",
  "0", "ENDSEC",
  "0", "EOF",
].join("\n");

const SAMPLE_OBJ = `
# Simple garment quad + triangle fixture
o tshirt_patch
g front_panel
v 0.0 0.0 0.0
v 2.0 0.0 0.0
v 2.0 3.0 0.0
v 0.0 3.0 0.0
v 1.0 4.0 1.0
f 1/1/1 2/2/1 3/3/1 4/4/1
g collar_panel
f -2 -3 -1
`;

test("parseAsciiDxf parses multiple BLOCK pieces, layers 1/14/8/4/7, and exact bounding boxes", () => {
  assert.equal(classifyDxfLayer("1"), "cut");
  assert.equal(classifyDxfLayer("8"), "sew");
  assert.equal(classifyDxfLayer("14"), "sew");
  assert.equal(classifyDxfLayer("4"), "notch");
  assert.equal(classifyDxfLayer("7"), "grain");

  const parsed = parseAsciiDxf(SAMPLE_DXF);
  assert.equal(parsed.format, "dxf");
  assert.equal(parsed.units, "mm");
  assert.equal(parsed.pieceCount, 2);
  assert.equal(parsed.pieces.length, 2);

  const front = parsed.pieces[0];
  const back = parsed.pieces[1];
  assert.equal(front.name, "FRONT_BODICE");
  assert.equal(back.name, "BACK_BODICE");

  // Front bounding box: [0..240] x [0..620]
  assert.deepEqual(front.bounds, {
    minX: 0,
    minY: 0,
    maxX: 240,
    maxY: 620,
    width: 240,
    height: 620,
  });

  // Back was INSERTed at x=300: [300..550] x [0..640]
  assert.deepEqual(back.bounds, {
    minX: 300,
    minY: 0,
    maxX: 550,
    maxY: 640,
    width: 250,
    height: 640,
  });

  // Global bounding box: [0..550] x [0..640]
  assert.deepEqual(parsed.bounds, {
    minX: 0,
    minY: 0,
    maxX: 550,
    maxY: 640,
    width: 550,
    height: 640,
  });

  // Layer roles inside FRONT_BODICE
  const roles = front.polylines.map((p) => p.role);
  assert.deepEqual(roles, ["cut", "sew", "grain", "notch"]);
  assert.equal(front.polylines[0].layer, "1");
  assert.equal(front.polylines[0].closed, true);
  assert.equal(front.polylines[1].layer, "14");
  assert.equal(front.polylines[1].closed, true);
  assert.ok(front.svgPath.startsWith("M"));
  assert.ok(front.svgPath.endsWith("Z"));
});

test("parseObjMesh parses vertices, triangulates quads, computes unit normals and bounds", () => {
  const mesh = parseObjMesh(SAMPLE_OBJ);
  assert.equal(mesh.format, "obj");
  assert.equal(mesh.name, "tshirt_patch");
  assert.equal(mesh.vertexCount, 5);
  // 1 quad -> 2 tris + 1 tri = 3 tris
  assert.equal(mesh.triangleCount, 3);
  assert.equal(mesh.faces.length, 3);
  assert.deepEqual(mesh.faces[0], [0, 1, 2]);
  assert.deepEqual(mesh.faces[1], [0, 2, 3]);
  // Negative indices on 5 vertices: -2 => 3, -3 => 2, -1 => 4
  assert.deepEqual(mesh.faces[2], [3, 2, 4]);

  assert.deepEqual(mesh.groups, ["tshirt_patch", "front_panel", "collar_panel"]);
  assert.deepEqual(mesh.bounds.min, [0, 0, 0]);
  assert.deepEqual(mesh.bounds.max, [2, 4, 1]);
  assert.deepEqual(mesh.bounds.size, [2, 4, 1]);
  assert.deepEqual(mesh.center, [1, 2, 0.5]);

  // First two triangles lie on XY plane -> normal [0, 0, 1]
  assert.deepEqual(mesh.faceNormals[0], [0, 0, 1]);
  assert.deepEqual(mesh.faceNormals[1], [0, 0, 1]);
  // Third triangle normal must be unit length
  const n2 = mesh.faceNormals[2];
  const n2Len = Math.hypot(n2[0], n2[1], n2[2]);
  assert.ok(Math.abs(n2Len - 1) < 1e-6);

  // Verify real repository mannequin OBJ parses cleanly if present
  const mannequinPath = path.join(repoRoot, "assets", "makehuman", "mannequin.obj");
  if (fs.existsSync(mannequinPath)) {
    const realObj = parseObjMesh(fs.readFileSync(mannequinPath, "utf8"));
    assert.ok(realObj.vertexCount > 1000);
    assert.ok(realObj.triangleCount > 1000);
    assert.ok(realObj.bounds.size[1] > 1.5 && realObj.bounds.size[1] < 2.0);
  }
});

test("detectAndParseBundle detects .fcraft, .dxf, .obj, .glb, .zprj, .sproj, and JSON telemetry", () => {
  // 1. .dxf
  const dxfRes = detectAndParseBundle("tshirt_astm.dxf", SAMPLE_DXF);
  assert.equal(dxfRes.format, "dxf");
  assert.equal(dxfRes.supported, true);
  assert.equal(dxfRes.parsed.pieceCount, 2);

  // 2. .obj
  const objRes = detectAndParseBundle("draped_tee.obj", SAMPLE_OBJ);
  assert.equal(objRes.format, "obj");
  assert.equal(objRes.supported, true);
  assert.equal(objRes.parsed.triangleCount, 3);

  // 3. .fcraft (ZIP magic + stored mimetype & garment.json)
  const fcraftZip = makeStoredZip([
    { name: "mimetype", content: "application/vnd.fashioncraft+zip" },
    { name: "garment.json", content: JSON.stringify({ name: "Test Tee", panels: [{ id: "front" }] }) },
  ]);
  const fcraftRes = detectAndParseBundle("atelier_sample.fcraft", fcraftZip);
  assert.equal(fcraftRes.format, "fcraft");
  assert.equal(fcraftRes.engine, "fashioncraft");
  assert.equal(fcraftRes.magicValid, true);
  assert.equal(fcraftRes.container, "zip");
  assert.equal(fcraftRes.metadata.mimetype, "application/vnd.fashioncraft+zip");
  assert.equal(fcraftRes.metadata.hasInlineGeometry, true);
  assert.equal(fcraftRes.parsed.name, "Test Tee");

  // 4. .zprj (CLO3D ZIP magic)
  const zprjZip = makeStoredZip([{ name: "project.zprj.meta", content: "clo" }]);
  const zprjRes = detectAndParseBundle("look01.zprj", zprjZip);
  assert.equal(zprjRes.format, "zprj");
  assert.equal(zprjRes.engine, "clo3d");
  assert.equal(zprjRes.magicValid, true);
  assert.equal(zprjRes.metadata.entryCount, 1);

  // 5. .sproj (Style3D ZIP magic)
  const sprojHeader = new Uint8Array([0x50, 0x4b, 0x03, 0x04, 0x14, 0x00, 0x00, 0x00]);
  const sprojRes = detectAndParseBundle("studio_coat.sproj", sprojHeader);
  assert.equal(sprojRes.format, "sproj");
  assert.equal(sprojRes.engine, "style3d");
  assert.equal(sprojRes.magicValid, true);

  // Invalid binary header must be flagged honestly
  const badZprj = detectAndParseBundle("corrupt.zprj", new Uint8Array([0x00, 0x01, 0x02, 0x03]));
  assert.equal(badZprj.format, "zprj");
  assert.equal(badZprj.magicValid, false);
  assert.equal(badZprj.supported, false);

  // 6. .glb (glTF magic + JSON chunk)
  const glbBuf = makeGlbBinary({
    asset: { version: "2.0", generator: "FashionCraft" },
    meshes: [{ name: "TShirt" }],
    nodes: [{ name: "Root", mesh: 0 }],
    materials: [{ name: "Cotton" }],
  });
  const glbRes = detectAndParseBundle("draped_tee.glb", glbBuf);
  assert.equal(glbRes.format, "glb");
  assert.equal(glbRes.magicValid, true);
  assert.equal(glbRes.magic, "glTF");
  assert.equal(glbRes.metadata.gltfVersion, 2);
  assert.equal(glbRes.metadata.meshCount, 1);
  assert.equal(glbRes.metadata.nodeCount, 1);

  // 7. fit_maps_telemetry.json
  const telemetryJson = JSON.stringify({
    contract: "lite-viewer.ax.red-zone-off.v1",
    verdict: "PASS",
    red_zone_count: 0,
    channels: { fit: 0.35, stress: 0.22, strain: 0.14, pressure: 0.19, collision: 0.0 },
    stages: { stage_3_fit_maps: "PASS" },
  });
  const telRes = detectAndParseBundle("fit_maps_telemetry.json", telemetryJson);
  assert.equal(telRes.format, "fit_maps_telemetry");
  assert.equal(telRes.kind, "fit_telemetry");
  assert.equal(telRes.supported, true);
  assert.equal(telRes.parsed.red_zone_count, 0);

  // 8. seam_graph.json & garment.json
  const sgRes = detectAndParseBundle(
    "seam_graph.json",
    JSON.stringify({ contract: "garment_construction_graph", pieces: [], seam_edges: [] })
  );
  assert.equal(sgRes.format, "seam_graph");
  const gRes = detectAndParseBundle(
    "garment.json",
    JSON.stringify({ name: "Base Shirt", panels: [], seams: [] })
  );
  assert.equal(gRes.format, "garment_json");
});

test("fashioncraft-lite-viewer.html inline JS has valid syntax and follows offline/DESIGN constraints", () => {
  const htmlPath = path.join(__dirname, "fashioncraft-lite-viewer.html");
  const html = fs.readFileSync(htmlPath, "utf8");

  // Extract and syntax-check every inline <script> block
  const scriptMatches = [...html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)];
  assert.ok(scriptMatches.length >= 1, "expected at least one inline <script> block");
  for (const match of scriptMatches) {
    const code = match[1];
    assert.doesNotThrow(() => new Function(code), "inline JS must compile without syntax errors");
  }

  // Must NOT use 100vh on html/body/main
  assert.equal(/100vh/i.test(html), false, "must not use 100vh anywhere in viewer CSS");

  // Must have zero external CDN dependencies
  assert.equal(/https?:\/\//i.test(html), false, "must work 100% offline with zero external URLs");

  // Must include all 6 Fit Map modes
  for (const label of ["布料", "合体", "应力", "应变", "压力", "穿模"]) {
    assert.ok(html.includes(label), `missing Fit Map mode label: ${label}`);
  }

  // Must include all 10 Postures
  for (const posture of ["自然站", "T姿", "抬臂", "前伸", "抱臂", "弯腰", "坐姿", "左步", "右步", "转身"]) {
    assert.ok(html.includes(posture), `missing Posture label: ${posture}`);
  }
});
