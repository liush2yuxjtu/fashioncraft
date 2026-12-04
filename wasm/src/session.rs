//! Pure-Rust session and interchange API shared by the `wasm-bindgen` exports and native tests.

use fashioncraft::{
    agent_check, agent_ops,
    avatar::{MeshCollider, SurfaceMesh},
    avatar_maker::{MacroBody, MacroTargets, MadeBody},
    body_comfort,
    garment::{
        CompiledGarment, GarmentTemplate, appearance,
        dxf_aama::{self, Dialect, ReadOptions, Units, WriteOptions, template as dxf_template},
        export,
        meshing::MeshingSettings,
        presets,
    },
    garment_spec::{self, Body, GarmentSpec},
    gltf_export::{self, GltfScene},
    model::State,
    vbd::{EDITOR_FRICTION, VbdMetrics, VbdSettings, VbdSolver},
};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::sync::Arc;

/// Optional parametric avatar configuration accepted by WASM entry points.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct BodyOptions {
    /// `"mannequin"` (default) builds a MakeHuman body; `"none"` drapes without an avatar.
    pub mode: Option<String>,
    /// 0.0 (female) .. 1.0 (male). Defaults to 0.0 so standard dress/top presets fit out of the box.
    pub gender: Option<f64>,
    /// Age in years (1 .. 90). Defaults to 25.
    pub age_years: Option<f64>,
    /// Target height in centimetres (overrides `height` when given).
    pub height_cm: Option<f64>,
    /// Normalized height slider (0 .. 1).
    pub height: Option<f64>,
    /// Normalized weight slider (0 .. 1).
    pub weight: Option<f64>,
    /// Normalized muscle slider (0 .. 1).
    pub muscle: Option<f64>,
    /// Normalized proportions slider (0 .. 1).
    pub proportions: Option<f64>,
    /// Bust size slider (0 .. 1).
    pub cupsize: Option<f64>,
}

/// Optional VBD+OGC simulation configuration accepted by [`Session`].
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct SimOptions {
    /// Timestep in seconds (default `1/120`).
    pub dt: Option<f64>,
    /// VBD iterations per step (default `16`).
    pub iterations: Option<usize>,
    /// Coulomb friction coefficient (default `0.3`).
    pub friction: Option<f64>,
    /// Contact clearance radius offset in metres (default `0.0`).
    pub contact_clearance: Option<f64>,
}

/// Summary returned after advancing a [`Session`] by one or more steps.
#[derive(Clone, Debug, Serialize)]
pub struct StepReport {
    pub steps_executed: u32,
    pub total_steps: u64,
    pub sim_time_s: f64,
    pub step_ms: f64,
    pub residual_rms_n: Option<f64>,
    pub max_seam_gap_m: f64,
    pub contacts: usize,
    pub contact_terms: usize,
    pub vertices: usize,
    pub triangles: usize,
}

/// Curated ready-to-drape garment presets exposed to web and JS callers.
#[derive(Clone, Debug, Serialize)]
pub struct PresetEntry {
    pub id: &'static str,
    pub label: &'static str,
    pub description: &'static str,
    pub spec: Value,
}

pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_owned()
}

pub fn spec_schema_json() -> String {
    serde_json::to_string_pretty(&garment_spec::schema_properties()).unwrap_or_else(|_| "{}".into())
}

pub fn list_presets_json() -> String {
    let items = vec![
        PresetEntry {
            id: "top-tee",
            label: "T-shirt (Jersey)",
            description: "Short-sleeve shift jersey tee",
            spec: json!({
                "kind": "top",
                "silhouette": "shift",
                "straps": "short_sleeves",
                "fabric": "jersey",
                "color_rgb": [226, 232, 240]
            }),
        },
        PresetEntry {
            id: "slip-v-midi",
            label: "Slip Midi Dress (Satin)",
            description: "V-neck spaghetti-strap satin midi dress",
            spec: json!({
                "length": "midi",
                "neckline": "v",
                "straps": "spaghetti",
                "bodice": "plain",
                "fabric": "satin",
                "color_rgb": [222, 196, 170]
            }),
        },
        PresetEntry {
            id: "red-gown",
            label: "Cowl Ruched Gown (Satin)",
            description: "Floor-length satin cowl gown with ruched bodice and front slit",
            spec: json!({
                "length": "floor",
                "neckline": "cowl",
                "straps": "spaghetti",
                "bodice": "ruched",
                "ruching": 1.5,
                "slit": {"position": "front_left", "height_cm": 70},
                "closure": "back_zip",
                "fabric": "satin",
                "color_rgb": [168, 18, 30]
            }),
        },
        PresetEntry {
            id: "skirt-a-line-midi",
            label: "A-Line Midi Skirt (Denim)",
            description: "Midi A-line denim skirt",
            spec: json!({
                "kind": "skirt",
                "length": "midi",
                "fabric": "denim",
                "color_rgb": [56, 86, 128]
            }),
        },
        PresetEntry {
            id: "polo-shirt",
            label: "Polo Shirt (Jersey)",
            description: "Short-sleeve knit polo with collar and placket",
            spec: json!({
                "kind": "polo",
                "straps": "short_sleeves",
                "fabric": "jersey",
                "color_rgb": [36, 74, 118]
            }),
        },
        PresetEntry {
            id: "trousers-cargo",
            label: "Cargo Trousers (Cotton)",
            description: "Woven cotton cargo trousers",
            spec: json!({
                "kind": "cargo",
                "fabric": "cotton",
                "color_rgb": [92, 96, 64]
            }),
        },
        PresetEntry {
            id: "bomber-cropped",
            label: "Cropped Bomber (Leather)",
            description: "Cropped leather bomber jacket",
            spec: json!({
                "kind": "bomber",
                "fabric": "leather",
                "color_rgb": [36, 38, 44]
            }),
        },
    ];
    serde_json::to_string_pretty(&items).unwrap_or_else(|_| "[]".into())
}

fn parse_body_options(body_json: Option<&str>) -> Result<BodyOptions, String> {
    match body_json {
        None => Ok(BodyOptions::default()),
        Some(raw) if raw.trim().is_empty() => Ok(BodyOptions::default()),
        Some(raw) => {
            serde_json::from_str(raw).map_err(|e| format!("Invalid body options JSON: {e}"))
        }
    }
}

fn parse_sim_options(sim_json: Option<&str>) -> Result<SimOptions, String> {
    match sim_json {
        None => Ok(SimOptions::default()),
        Some(raw) if raw.trim().is_empty() => Ok(SimOptions::default()),
        Some(raw) => {
            serde_json::from_str(raw).map_err(|e| format!("Invalid simulation options JSON: {e}"))
        }
    }
}

fn build_avatar(options: &BodyOptions) -> Result<Option<(MadeBody, Body)>, String> {
    if options
        .mode
        .as_deref()
        .is_some_and(|m| m.eq_ignore_ascii_case("none"))
    {
        return Ok(None);
    }
    let targets = MacroTargets::bundled()?;
    let gender = options.gender.unwrap_or(0.0).clamp(0.0, 1.0);
    let age_years = options.age_years.unwrap_or(25.0).clamp(1.0, 90.0);
    let mut settings = MacroBody::typical(gender, age_years);
    if let Some(h) = options.height {
        settings.height = h.clamp(0.0, 1.0);
    }
    if let Some(w) = options.weight {
        settings.weight = w.clamp(0.0, 1.0);
    }
    if let Some(m) = options.muscle {
        settings.muscle = m.clamp(0.0, 1.0);
    }
    if let Some(p) = options.proportions {
        settings.proportions = p.clamp(0.0, 1.0);
    }
    if let Some(c) = options.cupsize {
        settings.cupsize = c.clamp(0.0, 1.0);
    }
    if let Some(cm) = options.height_cm {
        settings.height = targets.height_for(&settings, cm)?;
    }
    let made = targets.make(&settings)?;
    let body = Body::measure(&made.surface, &made.joints)?;
    Ok(Some((made, body)))
}

fn parse_template(template_json: &str) -> Result<GarmentTemplate, String> {
    serde_json::from_str(template_json).map_err(|e| format!("Invalid template JSON: {e}"))
}

pub fn validate_template_json(template_json: &str) -> Result<String, String> {
    let template = parse_template(template_json)?;
    let compiled = template.compile()?;
    let summary = json!({
        "ok": true,
        "name": template.name,
        "version": template.version,
        "panels": template.panels.len(),
        "seams": template.seams.len(),
        "fabrics": template.fabrics.len(),
        "vertices": compiled.mesh.masses.len(),
        "triangles": compiled.mesh.triangles.len(),
        "warnings": compiled.warnings,
    });
    serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())
}

pub fn compile_spec_to_template_json(
    spec_json: &str,
    body_json: Option<&str>,
) -> Result<String, String> {
    let spec: GarmentSpec =
        serde_json::from_str(spec_json).map_err(|e| format!("Invalid garment spec JSON: {e}"))?;
    let body_opts = parse_body_options(body_json)?;
    let (made, body) = match build_avatar(&body_opts)? {
        Some(pair) => pair,
        None => {
            // Pattern drafting still requires target body dimensions; fall back to the default mannequin.
            let targets = MacroTargets::bundled()?;
            let made = targets.make(&MacroBody::typical(0.0, 25.0))?;
            let body = Body::measure(&made.surface, &made.joints)?;
            (made, body)
        }
    };
    let compiled = garment_spec::compile(&spec, &body, Some(&made.surface.vertices))?;
    serde_json::to_string_pretty(&compiled.template).map_err(|e| e.to_string())
}

pub fn template_to_svg(template_json: &str) -> Result<String, String> {
    let template = parse_template(template_json)?;
    template.compile()?;
    Ok(export::pattern_svg(&template))
}

pub fn template_to_print_svg(template_json: &str) -> Result<String, String> {
    let template = parse_template(template_json)?;
    template.compile()?;
    export::print_pattern_svg(&template)
}

pub fn template_to_dxf(template_json: &str) -> Result<String, String> {
    let template = parse_template(template_json)?;
    template.compile()?;
    export_template_dxf(&template)
}

pub fn import_dxf_to_template_json(dxf_text: &str) -> Result<String, String> {
    let pattern_file = dxf_aama::read(dxf_text, ReadOptions::default())?;
    if pattern_file.pieces.is_empty() {
        return Err("No pattern pieces found in DXF".into());
    }
    let base = presets::empty();
    let fabric_id = base
        .fabrics
        .first()
        .map(|f| f.id.clone())
        .ok_or_else(|| "Default template has no fabric".to_owned())?;
    let selected: Vec<usize> = (0..pattern_file.pieces.len()).collect();
    let edit = dxf_template::prepare(
        &base,
        &pattern_file,
        &selected,
        &fabric_id,
        MeshingSettings::default(),
        DVec3::new(0.0, 1.2, 0.2),
    )?;
    serde_json::to_string_pretty(&edit.template).map_err(|e| e.to_string())
}

fn export_template_dxf(template: &GarmentTemplate) -> Result<String, String> {
    let pieces = dxf_template::pieces(template, &dxf_template::PieceOptions::default())?;
    let options = WriteOptions {
        dialect: Dialect::Aama,
        units: Units::Millimetres,
        style: dxf_template::file_stem(&template.name),
        sample_size: "M".into(),
        author: dxf_template::author(),
        created: Some(dxf_template::now_utc()),
        grade_rule_table: String::new(),
    };
    let bytes = dxf_aama::write(&pieces, &options)?;
    String::from_utf8(bytes).map_err(|e| format!("DXF output was not valid UTF-8: {e}"))
}

fn compute_vertex_normals(positions: &[DVec3], triangles: &[[usize; 3]]) -> Vec<f32> {
    let mut accum = vec![DVec3::ZERO; positions.len()];
    for &[a, b, c] in triangles {
        let n = (positions[b] - positions[a]).cross(positions[c] - positions[a]);
        accum[a] += n;
        accum[b] += n;
        accum[c] += n;
    }
    let mut out = Vec::with_capacity(positions.len() * 3);
    for n in accum {
        let u = n.normalize_or_zero();
        let u = if u.length_squared() > 0.0 {
            u
        } else {
            DVec3::Y
        };
        out.push(u.x as f32);
        out.push(u.y as f32);
        out.push(u.z as f32);
    }
    out
}

/// Interactive in-memory garment compilation and CPU VBD+OGC draping session.
pub struct Session {
    template: GarmentTemplate,
    garment: Arc<CompiledGarment>,
    state: State,
    solver: VbdSolver,
    settings: VbdSettings,
    avatar: Option<SurfaceMesh>,
    collider: Option<Arc<MeshCollider>>,
    body: Option<Body>,
    spec_summary: Option<String>,
    spec_notes: Vec<String>,
    front_triangles: Vec<[usize; 3]>,
    cloth_colors: Vec<f32>,
    cloth_uvs: Vec<f32>,
    avatar_normals: Vec<f32>,
    total_steps: u64,
    last_metrics: Option<VbdMetrics>,
}

impl Session {
    pub fn from_spec(
        spec_json: &str,
        body_json: Option<&str>,
        sim_json: Option<&str>,
    ) -> Result<Self, String> {
        let spec: GarmentSpec = serde_json::from_str(spec_json)
            .map_err(|e| format!("Invalid garment spec JSON: {e}"))?;
        let body_opts = parse_body_options(body_json)?;
        let avatar_pair = build_avatar(&body_opts)?;
        let (draft_surface_vertices, draft_body) = match &avatar_pair {
            Some((made, body)) => (Some(made.surface.vertices.clone()), body.clone()),
            None => {
                let targets = MacroTargets::bundled()?;
                let made = targets.make(&MacroBody::typical(0.0, 25.0))?;
                let body = Body::measure(&made.surface, &made.joints)?;
                (Some(made.surface.vertices), body)
            }
        };
        let built = garment_spec::compile(&spec, &draft_body, draft_surface_vertices.as_deref())?;
        Self::build(
            built.template,
            avatar_pair,
            sim_json,
            Some(built.summary),
            built.notes,
        )
    }

    pub fn from_template(
        template_json: &str,
        body_json: Option<&str>,
        sim_json: Option<&str>,
    ) -> Result<Self, String> {
        let template = parse_template(template_json)?;
        let body_opts = parse_body_options(body_json)?;
        let avatar_pair = build_avatar(&body_opts)?;
        Self::build(template, avatar_pair, sim_json, None, Vec::new())
    }

    fn build(
        template: GarmentTemplate,
        avatar_pair: Option<(MadeBody, Body)>,
        sim_json: Option<&str>,
        spec_summary: Option<String>,
        spec_notes: Vec<String>,
    ) -> Result<Self, String> {
        let sim_opts = parse_sim_options(sim_json)?;
        let settings = VbdSettings {
            dt: sim_opts.dt.unwrap_or(1.0 / 120.0),
            iterations: sim_opts.iterations.unwrap_or(16),
            friction: sim_opts.friction.unwrap_or(EDITOR_FRICTION),
            ..Default::default()
        };
        settings.validate()?;

        let garment = Arc::new(template.compile()?);
        let state = garment.initial_state.clone();
        let (avatar, body, collider) = match avatar_pair {
            Some((made, body)) => {
                let surface = Arc::new(made.surface.clone());
                let clearance = sim_opts.contact_clearance.unwrap_or(0.0);
                let collider = Arc::new(MeshCollider::with_clearance(surface, 1.0e5, clearance)?);
                (Some(made.surface), Some(body), Some(collider))
            }
            None => (None, None, None),
        };
        let solver = VbdSolver::new(garment.clone(), avatar.as_ref(), &state)?;

        let front_triangles = gltf_export::front_triangles(&template, &garment);
        let appearances = appearance::bind(&template, &garment);
        let mut cloth_colors = Vec::with_capacity(garment.mesh.masses.len() * 3);
        for &slot in &garment.vertex_material {
            let rgb = appearances
                .get(slot)
                .and_then(|a| a.as_ref())
                .map_or([224u8, 228, 235], |a| a.color_srgb);
            cloth_colors.push(f32::from(rgb[0]) / 255.0);
            cloth_colors.push(f32::from(rgb[1]) / 255.0);
            cloth_colors.push(f32::from(rgb[2]) / 255.0);
        }
        let uvs = gltf_export::texture_coordinates(&template, &garment);
        let mut cloth_uvs = Vec::with_capacity(uvs.len() * 2);
        for uv in uvs {
            cloth_uvs.push(uv.x as f32);
            cloth_uvs.push(uv.y as f32);
        }
        let avatar_normals = avatar
            .as_ref()
            .map(|a| compute_vertex_normals(&a.vertices, &a.triangles))
            .unwrap_or_default();

        Ok(Self {
            template,
            garment,
            state,
            solver,
            settings,
            avatar,
            collider,
            body,
            spec_summary,
            spec_notes,
            front_triangles,
            cloth_colors,
            cloth_uvs,
            avatar_normals,
            total_steps: 0,
            last_metrics: None,
        })
    }

    pub fn step(&mut self, count: u32) -> Result<String, String> {
        let count = count.max(1);
        let mut step_ms = 0.0;
        let mut last = None;
        for _ in 0..count {
            let metrics = self.solver.step(&mut self.state, &self.settings, None)?;
            step_ms += metrics.step_ms;
            self.total_steps += 1;
            last = Some(metrics);
        }
        self.last_metrics = last.clone();
        let m = last.expect("count >= 1");
        let max_seam_gap_m = self
            .garment
            .seams
            .iter()
            .map(|s| s.max_gap(&self.state.x))
            .fold(0.0_f64, f64::max);
        let report = StepReport {
            steps_executed: count,
            total_steps: self.total_steps,
            sim_time_s: self.state.time,
            step_ms,
            residual_rms_n: m.residual_rms_n,
            max_seam_gap_m,
            contacts: m.contacts,
            contact_terms: m.contact_terms,
            vertices: self.state.x.len(),
            triangles: self.front_triangles.len(),
        };
        serde_json::to_string(&report).map_err(|e| e.to_string())
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.state = self.garment.initial_state.clone();
        self.solver = VbdSolver::new(self.garment.clone(), self.avatar.as_ref(), &self.state)?;
        self.total_steps = 0;
        self.last_metrics = None;
        Ok(())
    }

    pub fn cloth_positions_f32(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.state.x.len() * 3);
        for p in &self.state.x {
            out.push(p.x as f32);
            out.push(p.y as f32);
            out.push(p.z as f32);
        }
        out
    }

    pub fn cloth_normals_f32(&self) -> Vec<f32> {
        compute_vertex_normals(&self.state.x, &self.front_triangles)
    }

    pub fn cloth_colors_f32(&self) -> Vec<f32> {
        self.cloth_colors.clone()
    }

    pub fn cloth_uvs_f32(&self) -> Vec<f32> {
        self.cloth_uvs.clone()
    }

    pub fn cloth_indices_u32(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.front_triangles.len() * 3);
        for &[a, b, c] in &self.front_triangles {
            out.push(a as u32);
            out.push(b as u32);
            out.push(c as u32);
        }
        out
    }

    pub fn avatar_positions_f32(&self) -> Vec<f32> {
        let Some(avatar) = &self.avatar else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(avatar.vertices.len() * 3);
        for p in &avatar.vertices {
            out.push(p.x as f32);
            out.push(p.y as f32);
            out.push(p.z as f32);
        }
        out
    }

    pub fn avatar_normals_f32(&self) -> Vec<f32> {
        self.avatar_normals.clone()
    }

    pub fn avatar_indices_u32(&self) -> Vec<u32> {
        let Some(avatar) = &self.avatar else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(avatar.triangles.len() * 3);
        for &[a, b, c] in &avatar.triangles {
            out.push(a as u32);
            out.push(b as u32);
            out.push(c as u32);
        }
        out
    }

    pub fn template_json(&self) -> Result<String, String> {
        serde_json::to_string_pretty(&self.template).map_err(|e| e.to_string())
    }

    pub fn pattern_svg(&self) -> String {
        export::pattern_svg(&self.template)
    }

    pub fn print_pattern_svg(&self) -> Result<String, String> {
        export::print_pattern_svg(&self.template)
    }

    pub fn export_dxf(&self) -> Result<String, String> {
        export_template_dxf(&self.template)
    }

    pub fn export_obj(&self) -> String {
        export::obj(&self.garment, &self.state)
    }

    pub fn export_glb(&self, include_avatar: bool) -> Result<Vec<u8>, String> {
        let scene = GltfScene {
            template: &self.template,
            garment: &self.garment,
            state: &self.state,
            images: &[],
            avatar: if include_avatar {
                self.avatar.as_ref()
            } else {
                None
            },
            take: None,
        };
        gltf_export::glb(&scene)
    }

    pub fn summary_json(&self) -> String {
        let max_seam_gap_m = self
            .garment
            .seams
            .iter()
            .map(|s| s.max_gap(&self.state.x))
            .fold(0.0_f64, f64::max);
        let body_measurements = self.body.as_ref().map(|b| {
            json!({
                "height_cm": (b.height * 1000.0).round() / 10.0,
                "bust_cm": (b.bust * 1000.0).round() / 10.0,
                "waist_cm": (b.waist * 1000.0).round() / 10.0,
                "hip_cm": (b.hip * 1000.0).round() / 10.0,
                "arm_cm": (b.arm * 1000.0).round() / 10.0,
            })
        });
        let summary = json!({
            "name": self.template.name,
            "summary": self.spec_summary,
            "notes": self.spec_notes,
            "panels": self.template.panels.len(),
            "seams": self.template.seams.len(),
            "fabrics": self.template.fabrics.iter().map(|f| &f.name).collect::<Vec<_>>(),
            "vertices": self.state.x.len(),
            "triangles": self.front_triangles.len(),
            "avatar_vertices": self.avatar.as_ref().map_or(0, |a| a.vertices.len()),
            "avatar_triangles": self.avatar.as_ref().map_or(0, |a| a.triangles.len()),
            "body_measurements": body_measurements,
            "total_steps": self.total_steps,
            "sim_time_s": self.state.time,
            "max_seam_gap_m": max_seam_gap_m,
            "warnings": self.garment.warnings,
        });
        serde_json::to_string_pretty(&summary).unwrap_or_else(|_| "{}".into())
    }

    pub fn check_garment_json(&self) -> String {
        let body_cm = self.body.as_ref().map(|b| {
            [
                b.height * 100.0,
                b.bust * 100.0,
                b.waist * 100.0,
                b.hip * 100.0,
                b.arm * 100.0,
                0.0,
            ]
        });
        let report = agent_check::check(&agent_check::Input {
            template: &self.template,
            live: agent_ops::Live {
                garment: &self.garment,
                x: &self.state.x,
                simulated: self.total_steps > 0,
            },
            v: &self.state.v,
            body: self.collider.as_deref(),
            pressure: None,
            body_cm,
        });
        serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".into())
    }

    pub fn comfort_json(&self) -> Result<String, String> {
        let avatar = self
            .avatar
            .as_ref()
            .ok_or_else(|| "Comfort evaluation requires an avatar".to_owned())?;
        let trims = body_comfort::trim_sites(&self.template, &self.garment, &self.state.x);
        let report = body_comfort::evaluate_static(
            &self.garment,
            &self.state.x,
            avatar,
            &self.settings.contact,
            &trims,
            true,
        )?;
        let max_pressure_pa = report.instant_pa.iter().copied().fold(0.0_f64, f64::max);
        let hotspots: Vec<Value> = report
            .hotspots
            .iter()
            .take(8)
            .map(|h| {
                json!({
                    "zone": format!("{:?}", h.zone),
                    "peak_pa": h.peak_pa,
                    "p95_pa": h.p95_pa,
                    "limit_pa": h.limit_pa,
                    "ratio": h.ratio,
                    "area_m2": h.area_m2,
                    "force_n": h.force_n,
                    "over_limit": h.over_limit,
                })
            })
            .collect();
        let summary = json!({
            "total_normal_force_n": report.total_normal_force_n,
            "contact_area_m2": report.contact_area_m2,
            "over_limit_area_m2": report.over_limit_area_m2,
            "max_pressure_pa": max_pressure_pa,
            "contacts": report.contacts,
            "compute_ms": report.compute_ms,
            "hotspots": hotspots,
        });
        serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_and_schema_are_valid_json() {
        let presets: Value = serde_json::from_str(&list_presets_json()).unwrap();
        assert!(presets.as_array().is_some_and(|a| a.len() >= 5));
        let schema: Value = serde_json::from_str(&spec_schema_json()).unwrap();
        assert!(schema.is_object());
    }

    #[test]
    fn spec_compile_drape_and_export_roundtrip() {
        let spec =
            r#"{"kind":"top","silhouette":"shift","straps":"short_sleeves","fabric":"jersey"}"#;
        let mut session = Session::from_spec(spec, None, None).unwrap();
        let initial_summary: Value = serde_json::from_str(&session.summary_json()).unwrap();
        assert!(initial_summary["panels"].as_u64().unwrap() >= 2);
        assert!(initial_summary["vertices"].as_u64().unwrap() > 100);
        assert!(initial_summary["avatar_vertices"].as_u64().unwrap() > 1000);

        let initial_gap = initial_summary["max_seam_gap_m"].as_f64().unwrap();
        let step_json = session.step(10).unwrap();
        let step: Value = serde_json::from_str(&step_json).unwrap();
        assert_eq!(step["total_steps"].as_u64().unwrap(), 10);
        assert!(step["sim_time_s"].as_f64().unwrap() > 0.0);
        assert!(step["max_seam_gap_m"].as_f64().unwrap() < initial_gap);

        assert_eq!(
            session.cloth_positions_f32().len(),
            session.cloth_normals_f32().len()
        );
        assert_eq!(
            session.cloth_positions_f32().len(),
            session.cloth_colors_f32().len()
        );
        assert!(!session.cloth_indices_u32().is_empty());

        let svg = session.pattern_svg();
        assert!(svg.starts_with("<svg"));
        let obj = session.export_obj();
        assert!(obj.contains("v "));
        let glb = session.export_glb(true).unwrap();
        assert_eq!(&glb[..4], b"glTF");
        let dxf = session.export_dxf().unwrap();
        assert!(dxf.contains("SECTION"));

        let imported = import_dxf_to_template_json(&dxf).unwrap();
        let validated: Value =
            serde_json::from_str(&validate_template_json(&imported).unwrap()).unwrap();
        assert_eq!(validated["ok"], Value::Bool(true));

        let check: Value = serde_json::from_str(&session.check_garment_json()).unwrap();
        assert!(check.is_object());
    }
}
