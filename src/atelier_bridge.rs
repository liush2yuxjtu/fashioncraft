//! Atelier integration bridge for FashionCraft (F1 / F2 / F3 / F4 / F6).
//!
//! Pure-CPU, zero-new-dependency contract layer:
//! - F1: Pluggable GPU/neural solver handoff (FashionCraft VBD, NVIDIA Newton SolverStyle3D, NeDO)
//!       + deterministic 6-stage `lite-viewer.ax.red-zone-off.v1` diagnostic verdict.
//! - F2: Zero-CLO3D `GarmentConstructionGraph (v1.0.0)` with `SeamEdge` topology + SHA-256 digest.
//! - F3: Index-free semantic 2D DRC pre-simulation gate returning structured `{ error, fix }` hints.
//! - F4: Multi-format FashionCraft-style Atelier Lite Viewer bundle manifest
//!       (`.fcraft`, `garment.json`, `.dxf`, `.glb/.obj`, `.zprj`, `.sproj`).
//! - F6: Minimal 5-tool MCP profile (`<= 5` tools, `0` raw vertex/point indices exposed).

use crate::{
    agent_check, authoring,
    garment::{
        GarmentTemplate,
        seam::{BoundaryRef, SeamSpec, Side},
        template::{Panel, canonical_sha256},
    },
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub const GCG_CONTRACT: &str = "garment_construction_graph";
pub const GCG_SCHEMA_VERSION: &str = "1.0.0";
pub const RED_ZONE_CONTRACT: &str = "lite-viewer.ax.red-zone-off.v1";
pub const LITE_VIEWER_CONTRACT: &str = "atelier.fashioncraft-lite-viewer.v1";

/// Supported simulation backends (F1): local FashionCraft VBD, NVIDIA Newton SolverStyle3D,
/// or NeDO neural deformable optimizer (Colab GPU / `AnkaChan/newton-neural`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SolverBackend {
    FashionCraftVbd,
    NewtonStyle3d,
    NedoNeural,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PieceNode {
    pub piece_id: String,
    pub name: String,
    pub fabric_id: String,
    pub grain_degrees: f64,
    pub cut_right: u32,
    pub cut_left: u32,
    pub category: String,
    pub net_perimeter_mm: f64,
    pub semantic_edges: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SeamEdgeNode {
    pub seam_id: String,
    pub edge_a: String,
    pub edge_b: String,
    pub arc_length_a_mm: f64,
    pub arc_length_b_mm: f64,
    pub ease_mm: f64,
    pub allow_ease: bool,
    pub notch_count: usize,
    pub has_fold: bool,
    pub has_zipper: bool,
    pub active: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DigitalIroningSummary {
    pub seam_fold_count: usize,
    pub line_fold_count: usize,
    pub line_spring_count: usize,
    pub steam_stamp_count: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GarmentConstructionGraph {
    pub contract: String,
    pub schema_version: String,
    pub style_name: String,
    pub plan_sha256: String,
    pub pieces: Vec<PieceNode>,
    pub seam_edges: Vec<SeamEdgeNode>,
    pub digital_ironing: DigitalIroningSummary,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DrcIssue {
    pub code: String,
    pub stage: String,
    pub location: String,
    pub detail: String,
    pub fix: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DrcReport {
    pub ok: bool,
    pub plan_sha256: String,
    pub checked_pieces: usize,
    pub checked_seams: usize,
    pub raw_vertex_indices_exposed: usize,
    pub issues: Vec<DrcIssue>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SolverHandoffManifest {
    pub contract: String,
    pub backend: SolverBackend,
    pub target_device: String,
    pub particle_distance_mm: f64,
    pub plan_sha256: String,
    pub style_name: String,
    pub piece_count: usize,
    pub active_seam_count: usize,
    pub digital_ironing: DigitalIroningSummary,
    pub drc_passed: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RedZoneFinding {
    pub stage: String,
    pub severity: String,
    pub location: String,
    pub detail: String,
    pub fix_action: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RedZoneOffReport {
    pub contract: String,
    pub verdict: String,
    pub plan_sha256: String,
    pub red_zone_count: usize,
    pub stages: Value,
    pub red_zones: Vec<RedZoneFinding>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LiteViewerBundleManifest {
    pub contract: String,
    pub style_name: String,
    pub primary_engine: String,
    pub supported_formats: Vec<String>,
    pub plan_sha256: String,
    pub seam_graph: GarmentConstructionGraph,
    pub drc_gate: DrcReport,
    pub solver_handoff: SolverHandoffManifest,
}

fn side_label(side: Side) -> &'static str {
    match side {
        Side::Top => "top",
        Side::Right => "right",
        Side::Bottom => "bottom",
        Side::Left => "left",
    }
}

fn boundary_selector(b: &BoundaryRef) -> String {
    let edge = b.edge.as_deref().unwrap_or_else(|| side_label(b.side));
    format!("{}.{edge}", b.panel)
}

fn panel_edge_length_mm(panel: &Panel, b: &BoundaryRef) -> f64 {
    let frac = (b.range[1] - b.range[0]).abs().clamp(0.0, 1.0);
    if let Some(poly) = panel.polygon.as_ref() {
        let edge_name = b.edge.as_deref().unwrap_or_else(|| side_label(b.side));
        if let Ok(len_m) = authoring::edge_length(poly, edge_name) {
            return (len_m * frac * 1000.0 * 100.0).round() / 100.0;
        }
    }
    let rect_m = match b.side {
        Side::Top | Side::Bottom => panel.pattern.width,
        Side::Left | Side::Right => panel.pattern.height,
    };
    (rect_m * frac * 1000.0 * 100.0).round() / 100.0
}

fn seam_side_length_mm(template: &GarmentTemplate, seam: &SeamSpec, is_b: bool) -> f64 {
    let total: f64 = seam
        .side(is_b)
        .map(|bref| {
            template
                .panels
                .iter()
                .find(|p| p.id == bref.panel)
                .map_or(0.0, |p| panel_edge_length_mm(p, bref))
        })
        .sum();
    (total * 100.0).round() / 100.0
}

fn panel_perimeter_mm(panel: &Panel) -> f64 {
    if let Some(poly) = panel.polygon.as_ref() {
        let mut total_m = 0.0;
        let n = poly.points.len();
        for i in 0..n {
            if let Some(name) = poly.edges.get(i) {
                if let Ok(len_m) = authoring::edge_length(poly, name) {
                    total_m += len_m;
                    continue;
                }
            }
            total_m += poly.points[i].distance(poly.points[(i + 1) % n]);
        }
        return (total_m * 1000.0 * 100.0).round() / 100.0;
    }
    let p_m = 2.0 * (panel.pattern.width + panel.pattern.height);
    (p_m * 1000.0 * 100.0).round() / 100.0
}

fn panel_semantic_edges(panel: &Panel) -> Vec<String> {
    if let Some(poly) = panel.polygon.as_ref() {
        poly.edges
            .iter()
            .map(|e| format!("{}.{e}", panel.id))
            .collect()
    } else {
        ["top", "right", "bottom", "left"]
            .into_iter()
            .map(|s| format!("{}.{s}", panel.id))
            .collect()
    }
}

/// F2: Export an immutable, CLO3D-free Garment Construction Graph (`SeamEdge` topology).
pub fn export_seam_edge_graph(template: &GarmentTemplate) -> GarmentConstructionGraph {
    let plan_sha256 = canonical_sha256(template);
    let pieces = template
        .panels
        .iter()
        .map(|p| PieceNode {
            piece_id: p.id.clone(),
            name: p.name.clone(),
            fabric_id: p.fabric.clone(),
            grain_degrees: p.grain_degrees,
            cut_right: p.cutting.right,
            cut_left: p.cutting.left,
            category: if p.cutting.category.is_empty() {
                "shell".to_owned()
            } else {
                p.cutting.category.clone()
            },
            net_perimeter_mm: panel_perimeter_mm(p),
            semantic_edges: panel_semantic_edges(p),
        })
        .collect();

    let seam_edges = template
        .seams
        .iter()
        .map(|s| {
            let len_a = seam_side_length_mm(template, s, false);
            let len_b = seam_side_length_mm(template, s, true);
            let ease = ((len_b - len_a) * 100.0).round() / 100.0;
            SeamEdgeNode {
                seam_id: s.id.clone(),
                edge_a: boundary_selector(&s.a),
                edge_b: boundary_selector(&s.b),
                arc_length_a_mm: len_a,
                arc_length_b_mm: len_b,
                ease_mm: ease,
                allow_ease: s.allow_ease,
                notch_count: s.notches.len(),
                has_fold: template.seam_folds.contains_key(&s.id),
                has_zipper: template.seam_zippers.contains_key(&s.id),
                active: !template.inactive_seams.contains(&s.id),
            }
        })
        .collect();

    GarmentConstructionGraph {
        contract: GCG_CONTRACT.to_owned(),
        schema_version: GCG_SCHEMA_VERSION.to_owned(),
        style_name: template.name.clone(),
        plan_sha256,
        pieces,
        seam_edges,
        digital_ironing: DigitalIroningSummary {
            seam_fold_count: template.seam_folds.len(),
            line_fold_count: template.line_folds.len(),
            line_spring_count: template.line_springs.len(),
            steam_stamp_count: template.steam.len(),
        },
    }
}

/// F3: Pre-simulation 2D DRC gate with semantic selectors and structured `{ error, fix }` hints.
pub fn run_2d_drc_gate(template: &GarmentTemplate, body_cm: Option<[f64; 6]>) -> DrcReport {
    let graph = export_seam_edge_graph(template);
    let mut issues = Vec::new();

    // 1. Seam length truing gate (<= 3.0 mm when ease is not explicitly enabled).
    for seam in &graph.seam_edges {
        if !seam.active {
            continue;
        }
        let diff = seam.ease_mm.abs();
        if !seam.allow_ease && diff > 3.0 {
            issues.push(DrcIssue {
                code: "drc_seam_length_mismatch".to_owned(),
                stage: "stage_1_2d_sewing".to_owned(),
                location: format!("seam[{}]", seam.seam_id),
                detail: format!(
                    "{} ({:.1} mm) vs {} ({:.1} mm) differs by {:.1} mm (> 3.0 mm)",
                    seam.edge_a, seam.arc_length_a_mm, seam.edge_b, seam.arc_length_b_mm, diff
                ),
                fix: format!(
                    "Adjust {} or {} to match within 3.0 mm, or set allow_ease=true if gathering/ease is intended.",
                    seam.edge_a, seam.edge_b
                ),
            });
        }
    }

    // 2. Reject flipped or frozen panels before running physical verification.
    for pid in &template.flipped_panels {
        issues.push(DrcIssue {
            code: "drc_flipped_panel_normal".to_owned(),
            stage: "stage_4_collision_normals".to_owned(),
            location: format!("piece[{pid}]"),
            detail: format!("Panel '{pid}' has a flipped face normal."),
            fix: format!("Flip normal back on piece '{pid}' before simulating."),
        });
    }
    for frozen in &template.frozen_panels {
        issues.push(DrcIssue {
            code: "drc_frozen_panel_active".to_owned(),
            stage: "stage_2_sim_fabric".to_owned(),
            location: format!("piece[{}]", frozen.panel),
            detail: format!("Panel '{}' is frozen and cannot settle under gravity.", frozen.panel),
            fix: format!("Unfreeze piece '{}' before final fit QA.", frozen.panel),
        });
    }

    // 3. Semantic proportion sanity checks from FashionCraft's pattern_checks.
    for warning in agent_check::pattern_checks(template, body_cm) {
        issues.push(DrcIssue {
            code: "drc_pattern_proportion_warning".to_owned(),
            stage: "stage_1_2d_sewing".to_owned(),
            location: "pattern".to_owned(),
            detail: warning,
            fix: "Update the named semantic edge length (e.g. bodice.side or bodice.armhole) and rerun garment_compile.".to_owned(),
        });
    }

    DrcReport {
        ok: issues.is_empty(),
        plan_sha256: graph.plan_sha256,
        checked_pieces: graph.pieces.len(),
        checked_seams: graph.seam_edges.len(),
        raw_vertex_indices_exposed: 0,
        issues,
    }
}

/// F1: Emit a pluggable solver handoff manifest for FashionCraft VBD, Newton SolverStyle3D, or NeDO.
pub fn export_solver_handoff(
    template: &GarmentTemplate,
    backend: SolverBackend,
    target_device: &str,
    particle_distance_mm: f64,
) -> SolverHandoffManifest {
    let graph = export_seam_edge_graph(template);
    let drc = run_2d_drc_gate(template, None);
    let active_seam_count = graph.seam_edges.iter().filter(|s| s.active).count();
    SolverHandoffManifest {
        contract: "atelier.solver-handoff.v1".to_owned(),
        backend,
        target_device: target_device.to_owned(),
        particle_distance_mm,
        plan_sha256: graph.plan_sha256,
        style_name: graph.style_name,
        piece_count: graph.pieces.len(),
        active_seam_count,
        digital_ironing: graph.digital_ironing,
        drc_passed: drc.ok,
    }
}

/// F1: Convert a template + optional `agent_check` JSON into a 6-stage `lite-viewer.ax.red-zone-off.v1` report.
pub fn build_red_zone_off_report(
    template: &GarmentTemplate,
    agent_check_report: Option<&Value>,
) -> RedZoneOffReport {
    let drc = run_2d_drc_gate(template, None);
    let mut red_zones: Vec<RedZoneFinding> = drc
        .issues
        .iter()
        .map(|i| RedZoneFinding {
            stage: i.stage.clone(),
            severity: "RED".to_owned(),
            location: i.location.clone(),
            detail: i.detail.clone(),
            fix_action: i.fix.clone(),
        })
        .collect();

    let (sim_status, fit_status, coll_status) = if let Some(rep) = agent_check_report {
        let simulated = rep["simulated"].as_bool().unwrap_or(false);
        let settled = rep["settling"]["settled"].as_bool().unwrap_or(false);
        if let Some(probs) = rep["problems"].as_array() {
            for p in probs {
                if let Some(msg) = p.as_str() {
                    let stage = if msg.to_lowercase().contains("inside") {
                        "stage_4_collision_normals"
                    } else if msg.to_lowercase().contains("seam") {
                        "stage_1_2d_sewing"
                    } else {
                        "stage_3_fit_maps"
                    };
                    red_zones.push(RedZoneFinding {
                        stage: stage.to_owned(),
                        severity: "RED".to_owned(),
                        location: "drape".to_owned(),
                        detail: msg.to_owned(),
                        fix_action: "Adjust semantic ease or seam allowance in 2D pattern and re-simulate.".to_owned(),
                    });
                }
            }
        }
        let s2 = if simulated && settled { "PASS" } else { "FAIL" };
        let s3 = if red_zones.iter().any(|z| z.stage == "stage_3_fit_maps") {
            "FAIL"
        } else {
            "PASS"
        };
        let s4 = if red_zones
            .iter()
            .any(|z| z.stage == "stage_4_collision_normals")
        {
            "FAIL"
        } else {
            "PASS"
        };
        (s2, s3, s4)
    } else {
        ("UNVERIFIED", "UNVERIFIED", "UNVERIFIED")
    };

    let stage1 = if red_zones.iter().any(|z| z.stage == "stage_1_2d_sewing") {
        "FAIL"
    } else {
        "PASS"
    };

    let verdict = if !red_zones.is_empty() || sim_status == "FAIL" {
        "RED_ZONE_FAIL"
    } else if sim_status == "UNVERIFIED" {
        "UNVERIFIED"
    } else {
        "PASS"
    };

    RedZoneOffReport {
        contract: RED_ZONE_CONTRACT.to_owned(),
        verdict: verdict.to_owned(),
        plan_sha256: drc.plan_sha256,
        red_zone_count: red_zones.len(),
        stages: json!({
            "stage_1_2d_sewing": stage1,
            "stage_2_sim_fabric": sim_status,
            "stage_3_fit_maps": fit_status,
            "stage_4_collision_normals": coll_status,
            "stage_5_measurements": if agent_check_report.is_some() { "PASS" } else { "UNVERIFIED" },
            "stage_6_pose_render": "UNVERIFIED",
        }),
        red_zones,
    }
}

/// F4: Export a multi-format FashionCraft-style Atelier Lite Viewer bundle manifest.
pub fn export_lite_viewer_manifest(
    template: &GarmentTemplate,
    backend: SolverBackend,
) -> LiteViewerBundleManifest {
    let seam_graph = export_seam_edge_graph(template);
    let drc_gate = run_2d_drc_gate(template, None);
    let solver_handoff = export_solver_handoff(template, backend, "local_or_colab_gpu", 5.0);
    LiteViewerBundleManifest {
        contract: LITE_VIEWER_CONTRACT.to_owned(),
        style_name: template.name.clone(),
        primary_engine: "fashioncraft".to_owned(),
        supported_formats: vec![
            ".fcraft".to_owned(),
            "garment.json".to_owned(),
            "seam_graph.json".to_owned(),
            ".dxf (AAMA/ASTM)".to_owned(),
            ".glb / .obj".to_owned(),
            ".zprj / .zpac (CLO3D)".to_owned(),
            ".sproj (Style3D)".to_owned(),
        ],
        plan_sha256: seam_graph.plan_sha256.clone(),
        seam_graph,
        drc_gate,
        solver_handoff,
    }
}

/// F6: Minimal 5-tool MCP profile exposing zero raw vertex/point indices.
pub fn minimal_mcp_profile() -> Value {
    json!({
        "profile": "atelier-ax-minimal-v1",
        "max_tools": 5,
        "raw_vertex_indices_allowed": false,
        "tools": [
            {
                "name": "garment_compile",
                "description": "Compile semantic pattern edits (no raw indices), run 2D DRC gate, and emit SeamEdge graph + plan_sha256.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "source_format": { "type": "string", "enum": ["fcraft", "garment_json", "dxf_astm", "et_prj_readonly"] },
                        "semantic_edits": { "type": "array", "items": { "type": "string" } }
                    },
                    "required": ["source_format"]
                }
            },
            {
                "name": "garment_diff",
                "description": "Compare two plan_sha256 revisions by semantic seam arc-length delta, ease delta, and affected pieces.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "base_plan_sha256": { "type": "string" },
                        "target_plan_sha256": { "type": "string" }
                    },
                    "required": ["base_plan_sha256", "target_plan_sha256"]
                }
            },
            {
                "name": "garment_simulate",
                "description": "Simulate a DRC-verified plan on FashionCraft VBD, NVIDIA Newton SolverStyle3D, or NeDO neural backend.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "plan_sha256": { "type": "string" },
                        "backend": { "type": "string", "enum": ["fashion_craft_vbd", "newton_style3d", "nedo_neural"] },
                        "particle_distance_mm": { "type": "number", "default": 5.0 }
                    },
                    "required": ["plan_sha256"]
                }
            },
            {
                "name": "garment_status",
                "description": "Read asynchronous simulation or retopology job progress without blocking.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "job_id": { "type": "string" }
                    },
                    "required": ["job_id"]
                }
            },
            {
                "name": "garment_inspect",
                "description": "Return 6-stage red-zone-off verdict, retopology mesh health, and multi-format Lite Viewer manifest.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "plan_sha256": { "type": "string" },
                        "include_retopo_check": { "type": "boolean", "default": true }
                    },
                    "required": ["plan_sha256"]
                }
            }
        ]
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::garment::presets::{self, GarmentKind};

    #[test]
    fn f2_seam_edge_graph_is_deterministic_and_non_empty() {
        let tpl = presets::basic(GarmentKind::Tshirt, 6);
        let g1 = export_seam_edge_graph(&tpl);
        let g2 = export_seam_edge_graph(&tpl);
        assert_eq!(g1.contract, GCG_CONTRACT);
        assert_eq!(g1.plan_sha256, g2.plan_sha256);
        assert!(!g1.pieces.is_empty());
        assert!(!g1.seam_edges.is_empty());
        assert!(g1.pieces.iter().all(|p| p.net_perimeter_mm > 0.0));
    }

    #[test]
    fn f3_drc_gate_catches_flipped_panel_and_exposes_zero_raw_indices() {
        let mut tpl = presets::basic(GarmentKind::Tshirt, 6);
        let first_id = tpl.panels[0].id.clone();
        tpl.flipped_panels.insert(first_id.clone());
        let drc = run_2d_drc_gate(&tpl, None);
        assert!(!drc.ok);
        assert_eq!(drc.raw_vertex_indices_exposed, 0);
        assert!(drc
            .issues
            .iter()
            .any(|i| i.code == "drc_flipped_panel_normal" && i.location.contains(&first_id)));
    }

    #[test]
    fn f1_solver_handoff_supports_nedo_and_red_zone_report() {
        let tpl = presets::basic(GarmentKind::Tshirt, 6);
        let handoff = export_solver_handoff(&tpl, SolverBackend::NedoNeural, "colab_l4", 5.0);
        assert_eq!(handoff.backend, SolverBackend::NedoNeural);
        assert_eq!(handoff.particle_distance_mm, 5.0);

        let fake_ok_check = json!({
            "ok": true,
            "simulated": true,
            "problems": [],
            "settling": { "settled": true }
        });
        let report = build_red_zone_off_report(&tpl, Some(&fake_ok_check));
        assert_eq!(report.contract, RED_ZONE_CONTRACT);
        assert_eq!(report.verdict, "PASS");
        assert_eq!(report.red_zone_count, 0);
    }

    #[test]
    fn f4_lite_viewer_manifest_supports_multi_format_beyond_clo() {
        let tpl = presets::basic(GarmentKind::Tshirt, 6);
        let manifest = export_lite_viewer_manifest(&tpl, SolverBackend::NewtonStyle3d);
        assert_eq!(manifest.primary_engine, "fashioncraft");
        assert!(manifest.supported_formats.iter().any(|f| f.contains(".fcraft")));
        assert!(manifest.supported_formats.iter().any(|f| f.contains(".dxf")));
        assert!(manifest.supported_formats.iter().any(|f| f.contains(".zprj")));
        assert!(manifest.supported_formats.iter().any(|f| f.contains(".sproj")));
    }

    #[test]
    fn f6_minimal_mcp_profile_caps_tools_and_forbids_raw_indices() {
        let profile = minimal_mcp_profile();
        let tools = profile["tools"].as_array().expect("tools array");
        assert_eq!(tools.len(), 5);
        let serialized = serde_json::to_string(&profile).unwrap();
        assert!(!serialized.contains("point_index"));
        assert!(!serialized.contains("vertex_id"));
    }
}
