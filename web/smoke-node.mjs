import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { resolve } from "node:path";
import { draftFreeSewingToFashionCraft } from "./freesewing-bridge.js";

const require = createRequire(import.meta.url);
const pkgDir = resolve(process.argv[2] || "web/pkg-node");
const fc = require(resolve(pkgDir, "fashioncraft_wasm.js"));

const ver = fc.version();
assert.ok(typeof ver === "string" && ver.length > 0, "version() should be non-empty");

const presets = JSON.parse(fc.listPresetsJson());
assert.ok(Array.isArray(presets) && presets.length >= 5, "listPresetsJson() should return presets");

const schema = JSON.parse(fc.specSchemaJson());
assert.ok(schema && typeof schema === "object", "specSchemaJson() should return an object");

const teeSpec = JSON.stringify(presets[0].spec);
const session = fc.DrapeSession.fromSpec(teeSpec, null, JSON.stringify({ iterations: 12 }));

const initial = JSON.parse(session.summaryJson());
assert.ok(initial.panels >= 2, `expected >=2 panels, got ${initial.panels}`);
assert.ok(initial.vertices > 100, `expected >100 vertices, got ${initial.vertices}`);
assert.ok(initial.avatar_vertices > 1000, `expected >1000 avatar vertices, got ${initial.avatar_vertices}`);

const stepReport = JSON.parse(session.step(8));
assert.equal(stepReport.total_steps, 8);
assert.ok(stepReport.sim_time_s > 0, "simulation time should advance");
assert.ok(stepReport.step_ms >= 0, "step_ms should be non-negative");
assert.ok(
  stepReport.max_seam_gap_m < initial.max_seam_gap_m,
  `expected seam gap to shrink (${stepReport.max_seam_gap_m} < ${initial.max_seam_gap_m})`
);

const pos = session.clothPositions();
const norm = session.clothNormals();
const col = session.clothColors();
const idx = session.clothIndices();
assert.equal(pos.length, initial.vertices * 3);
assert.equal(norm.length, pos.length);
assert.equal(col.length, pos.length);
assert.ok(idx.length > 0 && idx.length % 3 === 0);

const svg = session.patternSvg();
assert.ok(svg.startsWith("<svg"), "patternSvg() should return SVG markup");

const obj = session.exportObj();
assert.ok(obj.includes("v ") && obj.includes("f "), "exportObj() should contain vertices and faces");

const glb = session.exportGlb(true);
assert.ok(glb instanceof Uint8Array && glb.length > 64, "exportGlb() should return binary GLB bytes");
assert.equal(new TextDecoder().decode(glb.slice(0, 4)), "glTF", "GLB header magic must be glTF");

const dxf = session.exportDxf();
assert.ok(dxf.includes("SECTION") && dxf.includes("EOF"), "exportDxf() should return ASCII DXF");

const importedTemplate = fc.importDxfToTemplateJson(dxf);
const validated = JSON.parse(fc.validateTemplateJson(importedTemplate));
assert.equal(validated.ok, true, "re-imported DXF template must validate");

const checkReport = JSON.parse(session.checkGarmentJson());
assert.ok(checkReport && typeof checkReport === "object", "checkGarmentJson() should return object");

session.free();

// Also verify FreeSewing Teagan -> FashionCraft GarmentTemplate v2 -> 3D VBD+OGC drape.
const fsDraft = draftFreeSewingToFashionCraft({
  designId: "teagan",
  bodyCm: { height_cm: 168, bust_cm: 88, waist_cm: 70, hip_cm: 94, arm_cm: 56 },
});
const fsSession = fc.DrapeSession.fromTemplate(
  JSON.stringify(fsDraft.template),
  JSON.stringify({ mode: "mannequin", gender: 0, height_cm: 168, weight: 0.5 }),
  JSON.stringify({ iterations: 12 })
);
const fsStep = JSON.parse(fsSession.step(12));
assert.ok(
  fsStep.max_seam_gap_m < 0.01,
  `expected FreeSewing Teagan seam gap < 10 mm after 12 steps, got ${(fsStep.max_seam_gap_m * 1000).toFixed(2)} mm`
);
const fsCheck = JSON.parse(fsSession.checkGarmentJson());
assert.equal(fsCheck.inside_body?.length ?? 0, 0, "FreeSewing Teagan should have 0 inside-body intersections");
fsSession.free();

console.log(
  JSON.stringify(
    {
      ok: true,
      version: ver,
      preset: presets[0].id,
      vertices: initial.vertices,
      triangles: initial.triangles,
      initial_seam_gap_mm: Number((initial.max_seam_gap_m * 1000).toFixed(2)),
      after_8_steps_seam_gap_mm: Number((stepReport.max_seam_gap_m * 1000).toFixed(2)),
      step_8_ms: Number(stepReport.step_ms.toFixed(1)),
      glb_bytes: glb.length,
    },
    null,
    2
  )
);
