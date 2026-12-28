//! Orthographic fit evidence for one garment frame. Maps and telemetry use the same positions.
//! Supply a compiled template and a matching state from any backend. All rendering runs on CPU.
//!
//! Clearance and penetration sample the avatar's oriented surface at cloth vertices. Native
//! pressure is the normal OGC avatar-contact force divided by the current tributary cloth area.
//! Stress is the first Piola membrane resultant norm in N/m. Tensile strain is the positive part
//! of the largest principal engineering strain, in percent. P95 is the nearest-rank percentile of
//! face samples. Color legends clip their ranges only in the images. Unavailable values are null.

pub use crate::atelier_bridge::SolverBackend;
use crate::{
    avatar::{MeshCollider, SurfaceMesh},
    body_comfort, energy,
    garment::{CompiledGarment, GarmentTemplate, template::canonical_sha256},
    math::Jet,
    model::State,
    ogc::{OgcSettings, initial_face_is_degenerate},
};
use glam::{DVec2, DVec3};
use image::{ImageEncoder, Rgb, RgbImage, codecs::png::PngEncoder, imageops};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::Path};

pub const TELEMETRY_FILE: &str = "fit_maps_telemetry.json";
pub const CONTRACT: &str = "atelier.fit-maps.v1";
const CONTACT_SHEET_FILE: &str = "fit_maps_contact_sheet.png";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FitMapsFrame {
    InitialPlacement,
    VbdPreview {
        steps_requested: usize,
        steps_accepted: usize,
        dt_s: f64,
        iterations: usize,
        stop_reason: Option<String>,
    },
    SuppliedState,
}

pub enum FitMapsPressure<'a> {
    Unavailable,
    FashionCraftOgc(&'a OgcSettings),
    /// Solver-supplied body-contact pressure per cloth vertex in Pa, in compiled mesh order.
    VertexPa(&'a [f64]),
}

pub struct FitMapsInput<'a> {
    pub template: &'a GarmentTemplate,
    /// Compiled from `template`. The solver state and supplied pressure use this mesh order.
    pub garment: &'a CompiledGarment,
    pub state: &'a State,
    pub avatar: Option<&'a MeshCollider>,
    /// Handoff destination. `frame` records where the sampled positions actually came from.
    pub backend: SolverBackend,
    pub frame: FitMapsFrame,
    pub pressure: FitMapsPressure<'a>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct FitMapsTelemetry {
    pub contract: String,
    pub style_name: String,
    pub plan_sha256: String,
    pub backend: SolverBackend,
    pub frame: FitMapsFrame,
    pub time_s: f64,
    pub zone_basis: String,
    pub pressure_source: String,
    pub pressure_note: Option<String>,
    pub totals: FitMetrics,
    pub pieces: Vec<PieceTelemetry>,
    pub zones: Vec<ZoneTelemetry>,
    pub display_scales: Vec<DisplayScale>,
    pub images: Vec<MapImage>,
    pub contact_sheet: PngArtifact,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct FitMetrics {
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub max_stress_n_per_m: Option<f64>,
    pub max_strain_pct: Option<f64>,
    pub p95_strain_pct: Option<f64>,
    pub peak_pressure_kpa: Option<f64>,
    pub penetration_mm: Option<f64>,
    /// Maximum gap at compiled seam probes, including available probes on torn spans.
    pub open_seam_gap_mm: Option<f64>,
    /// Number of faces on panels with an authored normal flip. Geometric folds do not count.
    pub flipped_normal_count: usize,
    /// RMS speed (m/s) of free, simulated vertices in the sampled frame.
    pub settled_rms_speed: Option<f64>,
    pub visual_artifacts: Vec<VisualArtifact>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisualArtifact {
    AvatarPenetration,
    AuthoredFlippedNormals,
    DegenerateFaces,
    TornSeam,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct PieceTelemetry {
    pub piece_id: String,
    pub name: String,
    #[serde(flatten)]
    pub metrics: FitMetrics,
    pub zones: Vec<ZoneTelemetry>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ZoneTelemetry {
    pub zone: String,
    #[serde(flatten)]
    pub metrics: FitMetrics,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct DisplayScale {
    pub channel: String,
    pub units: String,
    pub min: f64,
    pub max: f64,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct MapImage {
    pub channel: String,
    pub view: String,
    #[serde(flatten)]
    pub png: PngArtifact,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct PngArtifact {
    pub file: String,
    pub sha256: String,
}

#[derive(Clone, Copy)]
struct VertexEvidence {
    zone: &'static str,
    clearance_mm: Option<f64>,
    pressure_kpa: Option<f64>,
    seam_gap_mm: Option<f64>,
    speed_sq: Option<f64>,
    torn_seam: bool,
}

#[derive(Clone, Copy)]
struct FaceEvidence {
    normal: DVec3,
    strain_pct: Option<f64>,
    stress_n_per_m: Option<f64>,
    flipped: bool,
}

#[derive(Default)]
struct Measurements {
    vertex_count: usize,
    triangle_count: usize,
    strain: Vec<f64>,
    stress: Option<f64>,
    pressure: Option<f64>,
    penetration: Option<f64>,
    seam_gap: Option<f64>,
    flipped_normal_count: usize,
    speed_sq_sum: f64,
    speed_count: usize,
    degenerate: bool,
    torn_seam: bool,
}

fn max_sample(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    a.into_iter().chain(b).reduce(f64::max)
}

impl Measurements {
    fn add_vertex(&mut self, vertex: VertexEvidence) {
        self.vertex_count += 1;
        self.pressure = max_sample(self.pressure, vertex.pressure_kpa);
        self.penetration = max_sample(self.penetration, vertex.clearance_mm.map(penetration));
        self.seam_gap = max_sample(self.seam_gap, vertex.seam_gap_mm);
        self.torn_seam |= vertex.torn_seam;
        if let Some(speed_sq) = vertex.speed_sq {
            self.speed_sq_sum += speed_sq;
            self.speed_count += 1;
        }
    }

    fn add_face(&mut self, face: FaceEvidence) {
        self.triangle_count += 1;
        self.strain.extend(face.strain_pct);
        self.stress = max_sample(self.stress, face.stress_n_per_m);
        self.flipped_normal_count += usize::from(face.flipped);
        self.degenerate |= face.normal == DVec3::ZERO;
    }

    fn finish(mut self) -> FitMetrics {
        let visual_artifacts = [
            (
                self.penetration.unwrap_or(0.) > 0.,
                VisualArtifact::AvatarPenetration,
            ),
            (
                self.flipped_normal_count > 0,
                VisualArtifact::AuthoredFlippedNormals,
            ),
            (self.degenerate, VisualArtifact::DegenerateFaces),
            (self.torn_seam, VisualArtifact::TornSeam),
        ]
        .into_iter()
        .filter_map(|(observed, kind)| observed.then_some(kind))
        .collect();
        let max_strain_pct = self.strain.iter().copied().reduce(f64::max);
        let p95_strain_pct = if self.strain.is_empty() {
            None
        } else {
            // ceil(0.95 * count) - 1, expressed in integer arithmetic.
            let rank = self.strain.len() - self.strain.len() / 20 - 1;
            Some(*self.strain.select_nth_unstable_by(rank, f64::total_cmp).1)
        };
        FitMetrics {
            vertex_count: self.vertex_count,
            triangle_count: self.triangle_count,
            max_stress_n_per_m: self.stress,
            max_strain_pct,
            p95_strain_pct,
            peak_pressure_kpa: self.pressure,
            penetration_mm: self.penetration,
            open_seam_gap_mm: self.seam_gap,
            flipped_normal_count: self.flipped_normal_count,
            settled_rms_speed: (self.speed_count > 0)
                .then(|| (self.speed_sq_sum / self.speed_count as f64).sqrt()),
            visual_artifacts,
        }
    }
}

fn penetration(clearance_mm: f64) -> f64 {
    (-clearance_mm).max(0.)
}

fn zone_rows(zones: BTreeMap<&str, Measurements>) -> Vec<ZoneTelemetry> {
    zones
        .into_iter()
        .map(|(zone, m)| ZoneTelemetry {
            zone: zone.into(),
            metrics: m.finish(),
        })
        .collect()
}

struct GeometryEvidence {
    vertices: Vec<VertexEvidence>,
    faces: Vec<FaceEvidence>,
    totals: FitMetrics,
    pieces: Vec<PieceTelemetry>,
    zones: Vec<ZoneTelemetry>,
}

fn measure(
    input: &FitMapsInput<'_>,
    pressure: &[Option<f64>],
    min: DVec3,
    max: DVec3,
) -> GeometryEvidence {
    let FitMapsInput {
        garment,
        state,
        template,
        avatar,
        ..
    } = input;
    let avatar_zones = avatar.map(|avatar| {
        body_comfort::classify_zones(
            &avatar.surface,
            &body_comfort::vertex_normals(&avatar.surface),
        )
    });
    let mut seam_gaps = vec![None; state.x.len()];
    let mut torn_vertices = vec![false; state.x.len()];
    for seam in &garment.seams {
        for (probes, torn) in [(&seam.probes, false), (&seam.torn, true)] {
            for probe in probes {
                let gap_mm = 1000. * probe.gap(&state.x).length();
                for &(vertex, _) in &probe.terms {
                    seam_gaps[vertex] = max_sample(seam_gaps[vertex], Some(gap_mm));
                    torn_vertices[vertex] |= torn;
                }
            }
        }
    }
    let has_velocities = match input.frame {
        FitMapsFrame::InitialPlacement => false,
        FitMapsFrame::VbdPreview { steps_accepted, .. } => steps_accepted > 0,
        FitMapsFrame::SuppliedState => true,
    };
    let vertices: Vec<_> = state
        .x
        .iter()
        .enumerate()
        .map(|(i, &position)| {
            let (zone, clearance_mm) = if let (Some(avatar), Some(zones)) = (avatar, &avatar_zones)
            {
                let (point, triangle, _) = avatar.nearest_point(position);
                let nearest = avatar.surface.triangles[triangle]
                    .into_iter()
                    .min_by(|a, b| {
                        avatar.surface.vertices[*a]
                            .distance_squared(point)
                            .total_cmp(&avatar.surface.vertices[*b].distance_squared(point))
                    })
                    .expect("an avatar face has three corners");
                (
                    zones[nearest].id(),
                    Some(1000. * avatar.signed_distance(position)),
                )
            } else {
                let relative_y = (position.y - min.y) / (max.y - min.y).max(1e-9);
                let zone = if relative_y >= 2. / 3. {
                    "garment_upper"
                } else if relative_y >= 1. / 3. {
                    "garment_middle"
                } else {
                    "garment_lower"
                };
                (zone, None)
            };
            VertexEvidence {
                zone,
                clearance_mm,
                pressure_kpa: pressure[i].map(|pa| pa / body_comfort::PA_PER_KPA),
                seam_gap_mm: seam_gaps[i],
                speed_sq: (has_velocities && garment.mesh.pins[i].is_none() && !garment.inert[i])
                    .then(|| state.v[i].length_squared()),
                torn_seam: torn_vertices[i],
            }
        })
        .collect();
    let mut totals = Measurements::default();
    let mut zones = BTreeMap::<_, Measurements>::new();
    let mut faces = Vec::with_capacity(garment.mesh.triangles.len());
    let mut pieces = Vec::with_capacity(garment.panels.len());
    for (panel, authored) in garment.panels.iter().zip(&template.panels) {
        let mut piece = Measurements::default();
        let mut piece_zones = BTreeMap::<_, Measurements>::new();
        for vertex in vertices[panel.vertices.clone()].iter().copied() {
            totals.add_vertex(vertex);
            piece.add_vertex(vertex);
            zones.entry(vertex.zone).or_default().add_vertex(vertex);
            piece_zones
                .entry(vertex.zone)
                .or_default()
                .add_vertex(vertex);
        }
        let flipped = template.flipped_panels.contains(&panel.id);
        for triangle in &garment.mesh.triangles[panel.triangles.clone()] {
            let [a, b, c] = triangle.vertices.map(|i| state.x[i]);
            let mut face = FaceEvidence {
                normal: DVec3::ZERO,
                strain_pct: None,
                stress_n_per_m: None,
                flipped,
            };
            if !initial_face_is_degenerate(a, b, c) {
                let normal = (b - a).cross(c - a).normalize_or_zero();
                face.normal = if flipped { -normal } else { normal };
                let material = &garment.materials[triangle.material];
                let fiber = energy::fiber_frame(&state.x, triangle, material);
                let [warp, weft] = fiber.stretch;
                let [a, b] = [warp * warp, weft * weft];
                let shear = warp * weft * fiber.shear_cosine;
                let largest = (0.5 * (a + b + (a - b).hypot(2. * shear))).sqrt();
                let strain = 100. * (largest - 1.).max(0.);
                let axial = |stretch_sq, stiffness| {
                    let e = Jet::<1>::variable(0.5 * (stretch_sq - 1.), 0);
                    energy::axial(e, stiffness, material).g[0]
                };
                let w = fiber.warp * warp;
                let v = fiber.weft * weft;
                let pw = axial(a, material.warp) * w + material.shear * shear * v;
                let pv = axial(b, material.weft) * v + material.shear * shear * w;
                let stress = pw.length().hypot(pv.length());
                face.strain_pct = strain.is_finite().then_some(strain);
                face.stress_n_per_m = stress.is_finite().then_some(stress);
            }
            // A triangle belongs to the majority zone of its corners. A tie uses the first.
            let [a, b, c] = triangle.vertices.map(|i| vertices[i].zone);
            let zone = if b == c { b } else { a };
            totals.add_face(face);
            piece.add_face(face);
            zones.entry(zone).or_default().add_face(face);
            piece_zones.entry(zone).or_default().add_face(face);
            faces.push(face);
        }
        pieces.push(PieceTelemetry {
            piece_id: panel.id.clone(),
            name: authored.name.clone(),
            metrics: piece.finish(),
            zones: zone_rows(piece_zones),
        });
    }
    GeometryEvidence {
        vertices,
        faces,
        totals: totals.finish(),
        pieces,
        zones: zone_rows(zones),
    }
}

fn ogc_pressure(input: &FitMapsInput<'_>, settings: &OgcSettings) -> Result<Vec<f64>, String> {
    let avatar = &input
        .avatar
        .ok_or("Body-contact pressure needs an avatar")?
        .surface;
    let garment = input.garment;
    let cloth = &input.state.x;
    let n = cloth.len();
    let mut world = body_comfort::contact_world(garment, cloth, avatar)?;
    world.set_cloth_radius(body_comfort::cloth_radii(garment, settings.radius))?;
    let x = world.positions(cloth);
    let contacts = world.detect(&x, world.max_radius(settings.radius), settings)?;
    let mut force = vec![DVec3::ZERO; n];
    for (i, contact) in contacts.contacts.iter().enumerate() {
        let vertices = &contact.vertices[..contact.count];
        if !vertices.iter().any(|&v| v < n) || !vertices.iter().any(|&v| v >= n) {
            continue;
        }
        let radius = contacts.radius(i, settings.radius);
        let energy = contact.value(&x, radius, settings.stiffness);
        if !energy.is_finite() {
            return Err("A cloth-avatar contact has non-finite energy at this frame".into());
        }
        if energy <= 0. {
            continue;
        }
        for &v in vertices.iter().filter(|&&v| v < n) {
            force[v] -= contact.block(&x, v, radius, settings.stiffness).1;
        }
    }
    let cloth = SurfaceMesh {
        vertices: cloth.clone(),
        triangles: garment.mesh.triangles.iter().map(|t| t.vertices).collect(),
    };
    let pressure = body_comfort::raw_pressure(
        &force,
        &body_comfort::vertex_normals(&cloth),
        &body_comfort::vertex_areas(&cloth),
    );
    if pressure.iter().any(|p| !p.is_finite()) {
        return Err("The body-contact pressure is non-finite at this frame".into());
    }
    Ok(pressure)
}

fn garment_matches_template(
    template: &GarmentTemplate,
    garment: &CompiledGarment,
) -> Result<(), String> {
    let view = crate::garment::grading::apply::view(template)?;
    let effective = view.as_ref().unwrap_or(template);
    let expected = effective.compile()?;
    let mismatch = || Err("Fit-map compiled garment does not match the supplied template revision".into());

    if garment.mesh.uv.len() != expected.mesh.uv.len()
        || garment.mesh.triangles.len() != expected.mesh.triangles.len()
        || garment.panels.len() != expected.panels.len()
        || garment.seams.len() != expected.seams.len()
        || garment.materials.len() != expected.materials.len()
    {
        return mismatch();
    }

    for (actual_p, exp_p) in garment.panels.iter().zip(&expected.panels) {
        if actual_p.id != exp_p.id
            || actual_p.vertices != exp_p.vertices
            || actual_p.triangles != exp_p.triangles
            || actual_p.material != exp_p.material
        {
            return mismatch();
        }
    }

    for (&actual_uv, &exp_uv) in garment.mesh.uv.iter().zip(&expected.mesh.uv) {
        if actual_uv.distance_squared(exp_uv) > 1e-18 {
            return mismatch();
        }
    }

    for (actual_tri, exp_tri) in garment
        .mesh
        .triangles
        .iter()
        .zip(&expected.mesh.triangles)
    {
        if actual_tri.vertices != exp_tri.vertices
            || actual_tri.material != exp_tri.material
            || (actual_tri.area - exp_tri.area).abs() > 1e-10
        {
            return mismatch();
        }
    }

    if garment.inert != expected.inert
        || garment.vertex_material != expected.vertex_material
        || garment.layers != expected.layers
        || canonical_sha256(&garment.materials) != canonical_sha256(&expected.materials)
    {
        return mismatch();
    }

    Ok(())
}

fn commit_staged_files(out_dir: &Path, staged: &[(String, Vec<u8>)]) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    // Pre-check that no target path is a directory or non-file before touching out_dir.
    for (name, _) in staged {
        let target = out_dir.join(name);
        if let Ok(meta) = fs::symlink_metadata(&target) {
            if meta.is_dir() {
                return Err(format!(
                    "{}: target path is a directory",
                    target.display()
                ));
            }
        }
    }
    let stage_dir = tempfile::tempdir_in(out_dir)
        .map_err(|e| format!("{}: failed to create staging directory: {e}", out_dir.display()))?;
    let new_dir = stage_dir.path().join("new");
    let backup_dir = stage_dir.path().join("backup");
    fs::create_dir(&new_dir).map_err(|e| format!("{}: {e}", new_dir.display()))?;
    fs::create_dir(&backup_dir).map_err(|e| format!("{}: {e}", backup_dir.display()))?;

    for (name, bytes) in staged {
        let path = new_dir.join(name);
        fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    }

    let mut swapped: Vec<(String, bool)> = Vec::with_capacity(staged.len());
    for (name, _) in staged {
        let target = out_dir.join(name);
        let backup = backup_dir.join(name);
        let src = new_dir.join(name);
        let had_existing = fs::symlink_metadata(&target).is_ok();
        if had_existing {
            if let Err(e) = fs::rename(&target, &backup) {
                rollback_swapped(out_dir, &backup_dir, &swapped);
                return Err(format!("{}: {e}", target.display()));
            }
        }
        if let Err(e) = fs::rename(&src, &target) {
            if had_existing {
                let _ = fs::rename(&backup, &target);
            }
            rollback_swapped(out_dir, &backup_dir, &swapped);
            return Err(format!("{}: {e}", target.display()));
        }
        swapped.push((name.clone(), had_existing));
    }
    Ok(())
}

fn rollback_swapped(out_dir: &Path, backup_dir: &Path, swapped: &[(String, bool)]) {
    for (name, had_existing) in swapped.iter().rev() {
        let target = out_dir.join(name);
        let _ = fs::remove_file(&target);
        if *had_existing {
            let _ = fs::rename(backup_dir.join(name), &target);
        }
    }
}

/// Write six maps for each of four views, a labeled front contact sheet and a JSON manifest.
/// PNG digests bind the telemetry to the exact images. All files commit transactionally so a
/// failed rerun never leaves mismatched images and telemetry.
pub fn write_fit_maps(out_dir: &Path, input: FitMapsInput<'_>) -> Result<FitMapsTelemetry, String> {
    let n = input.garment.mesh.uv.len();
    let mesh = &input.garment.mesh;
    if mesh.triangles.is_empty() || input.state.x.len() != n || input.state.v.len() != n {
        return Err("Fit maps need a non-empty garment and a matching state".into());
    }
    if !input.state.time.is_finite()
        || input
            .state
            .x
            .iter()
            .chain(&input.state.v)
            .any(|p| !p.length_squared().is_finite())
    {
        return Err("Fit-map positions, velocities and time must be finite".into());
    }
    if !input
        .garment
        .panels
        .iter()
        .map(|p| &p.id)
        .eq(input.template.panels.iter().map(|p| &p.id))
    {
        return Err("Fit-map template pieces do not match the compiled garment".into());
    }
    garment_matches_template(input.template, input.garment)?;
    let (min, max) = input.state.x.iter().fold(
        (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY)),
        |(min, max), &p| (min.min(p), max.max(p)),
    );
    let (pressure_pa, pressure_source, pressure_note) = match input.pressure {
        FitMapsPressure::Unavailable => (
            None,
            "unavailable",
            Some("No body-contact pressure supplied for this frame".into()),
        ),
        FitMapsPressure::VertexPa(samples) => {
            if samples.len() != n || samples.iter().any(|p| !p.is_finite() || *p < 0.) {
                return Err(
                    "Supply one finite, non-negative pressure in Pa per cloth vertex".into(),
                );
            }
            (Some(samples.to_vec()), "solver_vertex_samples", None)
        }
        FitMapsPressure::FashionCraftOgc(settings) => {
            settings.validate()?;
            match ogc_pressure(&input, settings) {
                Ok(samples) => (Some(samples), "fashion_craft_ogc", None),
                Err(reason) => (None, "unavailable", Some(reason)),
            }
        }
    };
    let pressure: Vec<_> = (0..n)
        .map(|i| {
            pressure_pa
                .as_ref()
                .and_then(|samples| (!input.garment.inert[i]).then_some(samples[i]))
        })
        .collect();
    let measured = measure(&input, &pressure, min, max);
    let extent = max - min;
    let frame = RenderFrame {
        centre: (min + max) * 0.5,
        pixels_per_metre: (f64::from(WIDTH - 40) / extent.x.max(extent.z).max(1e-9))
            .min(f64::from(HEIGHT - HEADER - FOOTER - 24) / extent.y.max(1e-9)),
    };
    let mut staged_files: Vec<(String, Vec<u8>)> = Vec::with_capacity(VIEWS.len() * CHANNELS.len() + 2);
    let mut images = Vec::with_capacity(VIEWS.len() * CHANNELS.len());
    let mut sheet = None;
    for (view, direction) in VIEWS {
        let mut maps = render_view(
            &input.state.x,
            &mesh.triangles,
            &measured.vertices,
            &measured.faces,
            frame,
            direction,
        );
        for (channel, map) in CHANNELS.into_iter().zip(&mut maps) {
            let available = match channel {
                Channel::Fit | Channel::Collision => input.avatar.is_some(),
                Channel::Pressure => measured.totals.peak_pressure_kpa.is_some(),
                _ => true,
            };
            label_map(map, view, channel, available);
            let (png, bytes) = encode_png(format!("{}_{view}.png", channel.id()), map)?;
            staged_files.push((png.file.clone(), bytes));
            images.push(MapImage {
                channel: channel.id().into(),
                view: view.into(),
                png,
            });
        }
        if view == "front" {
            let (png, bytes) = encode_png(CONTACT_SHEET_FILE.into(), &contact_sheet(&maps))?;
            staged_files.push((png.file.clone(), bytes));
            sheet = Some(png);
        }
    }
    let telemetry = FitMapsTelemetry {
        contract: CONTRACT.into(),
        style_name: input.template.name.clone(),
        plan_sha256: canonical_sha256(input.template),
        backend: input.backend,
        frame: input.frame,
        time_s: input.state.time,
        zone_basis: if input.avatar.is_some() {
            "nearest_avatar_anatomy"
        } else {
            "garment_height_thirds"
        }
        .into(),
        pressure_source: pressure_source.into(),
        pressure_note,
        totals: measured.totals,
        pieces: measured.pieces,
        zones: measured.zones,
        display_scales: CHANNELS
            .into_iter()
            .filter_map(Channel::display_scale)
            .collect(),
        images,
        contact_sheet: sheet.expect("VIEWS includes front"),
    };
    let json = serde_json::to_vec_pretty(&telemetry).map_err(|e| e.to_string())?;
    staged_files.push((TELEMETRY_FILE.into(), json));
    commit_staged_files(out_dir, &staged_files)?;
    Ok(telemetry)
}

fn encode_png(file: String, image: &RgbImage) -> Result<(PngArtifact, Vec<u8>), String> {
    let mut bytes = Vec::new();
    PngEncoder::new(&mut bytes)
        .write_image(
            image.as_raw(),
            image.width(),
            image.height(),
            image::ExtendedColorType::Rgb8,
        )
        .map_err(|e| format!("{file}: {e}"))?;
    let sha256 = format!("{:x}", Sha256::digest(&bytes));
    Ok((PngArtifact { file, sha256 }, bytes))
}

const WIDTH: u32 = 480;
const HEIGHT: u32 = 512;
const HEADER: u32 = 52;
const FOOTER: u32 = 54;
const GUTTER: u32 = 12;
const BACKGROUND: Rgb<u8> = Rgb([246, 247, 249]);
const INK: Rgb<u8> = Rgb([29, 39, 55]);
const MUTED: Rgb<u8> = Rgb([75, 89, 108]);
const NO_DATA: Rgb<u8> = Rgb([147, 158, 174]);
// Y up, front +Z, the avatar's left +X, matching the native views.
const VIEWS: [(&str, DVec3); 4] = [
    ("front", DVec3::Z),
    ("back", DVec3::NEG_Z),
    ("left", DVec3::X),
    ("right", DVec3::NEG_X),
];

#[derive(Clone, Copy)]
enum Channel {
    Fit,
    Stress,
    Strain,
    Pressure,
    Collision,
    Normals,
}

const CHANNELS: [Channel; 6] = [
    Channel::Fit,
    Channel::Stress,
    Channel::Strain,
    Channel::Pressure,
    Channel::Collision,
    Channel::Normals,
];

#[derive(Clone, Copy)]
struct Scale {
    units: &'static str,
    stops: [(f64, [u8; 3]); 3],
}

impl Scale {
    fn color(self, value: f64) -> Rgb<u8> {
        let [low, mid, high] = self.stops;
        let ((start, a), (end, b)) = if value < mid.0 {
            (low, mid)
        } else {
            (mid, high)
        };
        let t = ((value - start) / (end - start)).clamp(0., 1.);
        Rgb(std::array::from_fn(|i| {
            (f64::from(a[i]) * (1. - t) + f64::from(b[i]) * t).round() as u8
        }))
    }
}

impl Channel {
    fn id(self) -> &'static str {
        match self {
            Self::Fit => "fit",
            Self::Stress => "stress",
            Self::Strain => "strain",
            Self::Pressure => "pressure",
            Self::Collision => "collision",
            Self::Normals => "normals",
        }
    }

    fn scale(self) -> Option<Scale> {
        let (units, stops) = match self {
            Self::Fit => (
                "mm",
                [
                    (-10., [192, 47, 96]),
                    (0., [46, 124, 145]),
                    (50., [207, 221, 216]),
                ],
            ),
            Self::Stress => (
                "N/m",
                [
                    (0., [39, 54, 84]),
                    (40., [164, 109, 194]),
                    (250., [248, 175, 77]),
                ],
            ),
            Self::Strain => (
                "%",
                [
                    (0., [26, 68, 126]),
                    (6., [75, 187, 169]),
                    (20., [231, 79, 55]),
                ],
            ),
            Self::Pressure => (
                "kPa",
                [
                    (0., [61, 60, 103]),
                    (1., [156, 102, 192]),
                    (6., [244, 167, 112]),
                ],
            ),
            Self::Collision => (
                "mm",
                [
                    (0., [127, 145, 164]),
                    (2., [242, 158, 77]),
                    (10., [198, 38, 67]),
                ],
            ),
            Self::Normals => return None,
        };
        Some(Scale { units, stops })
    }

    fn display_scale(self) -> Option<DisplayScale> {
        let scale = self.scale()?;
        Some(DisplayScale {
            channel: self.id().into(),
            units: scale.units.into(),
            min: scale.stops[0].0,
            max: scale.stops[2].0,
        })
    }
}

#[derive(Clone, Copy)]
struct RenderFrame {
    centre: DVec3,
    pixels_per_metre: f64,
}

fn render_view(
    positions: &[DVec3],
    triangles: &[crate::model::Triangle],
    vertices: &[VertexEvidence],
    faces: &[FaceEvidence],
    frame: RenderFrame,
    direction: DVec3,
) -> [RgbImage; 6] {
    let right = DVec3::Y.cross(direction);
    let projected: Vec<_> = positions
        .iter()
        .map(|&p| {
            let delta = p - frame.centre;
            DVec3::new(
                f64::from(WIDTH) / 2. + delta.dot(right) * frame.pixels_per_metre,
                f64::from(HEIGHT + HEADER - FOOTER) / 2. - delta.y * frame.pixels_per_metre,
                delta.dot(direction),
            )
        })
        .collect();
    let light = (direction + 0.35 * DVec3::Y + 0.25 * right).normalize();
    let mut maps = std::array::from_fn(|_| RgbImage::from_pixel(WIDTH, HEIGHT, BACKGROUND));
    let mut depth = vec![f64::NEG_INFINITY; (WIDTH * HEIGHT) as usize];
    let [fit, stress, strain, pressure, collision, normals] = &mut maps;
    let [
        fit_scale,
        stress_scale,
        strain_scale,
        pressure_scale,
        collision_scale,
    ] = [
        Channel::Fit,
        Channel::Stress,
        Channel::Strain,
        Channel::Pressure,
        Channel::Collision,
    ]
    .map(|channel| channel.scale().expect("scalar map has a color scale"));
    for (triangle, face) in triangles.iter().zip(faces) {
        let normal_rgb = Rgb(face
            .normal
            .to_array()
            .map(|v| ((v + 1.) * 127.5).round() as u8));
        let shade = 0.65 + 0.35 * light.dot(face.normal).abs();
        let color = |scale: Scale, value: Option<f64>| {
            let base = value.map_or(NO_DATA, |value| scale.color(value));
            Rgb(base.0.map(|c| (f64::from(c) * shade).round() as u8))
        };
        let stress_rgb = color(stress_scale, face.stress_n_per_m);
        let strain_rgb = color(strain_scale, face.strain_pct);
        let samples = triangle.vertices.map(|i| vertices[i]);
        let clearance = samples.map(|v| v.clearance_mm);
        let pressure_kpa = samples.map(|v| v.pressure_kpa);
        raster_triangle(
            triangle.vertices.map(|i| projected[i]),
            |x, y, z, weights| {
                let index = (y * WIDTH + x) as usize;
                if z <= depth[index] {
                    return;
                }
                depth[index] = z;
                let interpolate = |values: [Option<f64>; 3]| {
                    let [Some(a), Some(b), Some(c)] = values else {
                        return None;
                    };
                    Some(a * weights[0] + b * weights[1] + c * weights[2])
                };
                let gap = interpolate(clearance);
                fit.put_pixel(x, y, color(fit_scale, gap));
                stress.put_pixel(x, y, stress_rgb);
                strain.put_pixel(x, y, strain_rgb);
                pressure.put_pixel(x, y, color(pressure_scale, interpolate(pressure_kpa)));
                collision.put_pixel(x, y, color(collision_scale, gap.map(penetration)));
                normals.put_pixel(x, y, normal_rgb);
            },
        );
    }
    maps
}

fn raster_triangle(p: [DVec3; 3], mut pixel: impl FnMut(u32, u32, f64, [f64; 3])) {
    let [a, b, c] = p.map(|p| p.truncate());
    let (ab, ac) = (b - a, c - a);
    let area = ab.perp_dot(ac);
    if area.abs() < 1e-10 {
        // Edge-on panels still have a one-pixel silhouette in orthographic views.
        let (start, end, _) = [
            (0, 1, ab.length_squared()),
            (0, 2, ac.length_squared()),
            (1, 2, (c - b).length_squared()),
        ]
        .into_iter()
        .max_by(|a, b| a.2.total_cmp(&b.2))
        .expect("three edges");
        let steps = (p[end] - p[start])
            .truncate()
            .abs()
            .max_element()
            .ceil()
            .max(1.) as u32;
        for step in 0..=steps {
            let t = f64::from(step) / f64::from(steps);
            let q = p[start].lerp(p[end], t);
            let mut weights = [0.; 3];
            weights[start] = 1. - t;
            weights[end] = t;
            pixel(q.x.floor() as u32, q.y.floor() as u32, q.z, weights);
        }
        return;
    }
    let min = a.min(b).min(c).floor();
    let max = a.max(b).max(c).ceil();
    for y in (min.y as u32).max(HEADER)..(max.y as u32).min(HEIGHT - FOOTER) {
        for x in min.x as u32..(max.x as u32).min(WIDTH) {
            let from_a = DVec2::new(f64::from(x) + 0.5, f64::from(y) + 0.5) - a;
            let v = from_a.perp_dot(ac) / area;
            let w = ab.perp_dot(from_a) / area;
            let u = 1. - v - w;
            if u >= -1e-9 && v >= -1e-9 && w >= -1e-9 {
                pixel(x, y, u * p[0].z + v * p[1].z + w * p[2].z, [u, v, w]);
            }
        }
    }
}

fn contact_sheet(maps: &[RgbImage; 6]) -> RgbImage {
    let mut sheet = RgbImage::from_pixel(
        3 * WIDTH + 4 * GUTTER,
        2 * HEIGHT + 3 * GUTTER,
        Rgb([224, 229, 236]),
    );
    for (i, map) in maps.iter().enumerate() {
        let x = GUTTER + (i as u32 % 3) * (WIDTH + GUTTER);
        let y = GUTTER + (i as u32 / 3) * (HEIGHT + GUTTER);
        imageops::replace(&mut sheet, map, i64::from(x), i64::from(y));
    }
    sheet
}

fn label_map(map: &mut RgbImage, view: &str, channel: Channel, available: bool) {
    draw_text(map, channel.id(), 24, 19, 3, INK);
    draw_text(map, view, WIDTH - 24 - view.len() as u32 * 12, 23, 2, MUTED);
    let baseline = HEIGHT - 26;
    if !available {
        let label = if matches!(channel, Channel::Fit) {
            "GARMENT SURFACE"
        } else {
            "NO DATA"
        };
        draw_text(map, label, 24, baseline, 2, MUTED);
        return;
    }
    let Some(scale) = channel.scale() else {
        draw_text(map, "RGB = XYZ", 24, baseline, 2, MUTED);
        return;
    };
    let x0 = 24;
    let bar_width = WIDTH - 2 * x0;
    let [min, mid, max] = scale.stops.map(|(value, _)| value);
    for x in 0..bar_width {
        let t = f64::from(x) / f64::from(bar_width - 1);
        let color = scale.color(min + t * (max - min));
        for y in (baseline - 14)..(baseline - 7) {
            map.put_pixel(x0 + x, y, color);
        }
    }
    let maximum = format!("{max} {}", scale.units);
    draw_text(map, &min.to_string(), x0, baseline, 2, MUTED);
    draw_text(
        map,
        &maximum,
        WIDTH - x0 - maximum.len() as u32 * 12,
        baseline,
        2,
        MUTED,
    );
    if min < 0. {
        let x = x0 + ((mid - min) / (max - min) * f64::from(bar_width - 1)).round() as u32;
        draw_text(map, "0", x - 5, baseline, 2, MUTED);
    }
}

fn draw_text(map: &mut RgbImage, text: &str, x: u32, y: u32, size: u32, color: Rgb<u8>) {
    for (index, c) in text.chars().enumerate() {
        for (row, bits) in glyph(c.to_ascii_uppercase()).into_iter().enumerate() {
            for column in 0..5 {
                if bits & (1 << (4 - column)) == 0 {
                    continue;
                }
                let x = x + (index as u32 * 6 + column) * size;
                let y = y + row as u32 * size;
                for dy in 0..size {
                    for dx in 0..size {
                        map.put_pixel(x + dx, y + dy, color);
                    }
                }
            }
        }
    }
}

// Five-by-seven pixel glyphs for PNG labels. The renderer needs no system fonts.
fn glyph(c: char) -> [u8; 7] {
    match c {
        'A' => [14, 17, 17, 31, 17, 17, 17],
        'B' => [30, 17, 17, 30, 17, 17, 30],
        'C' => [14, 17, 16, 16, 16, 17, 14],
        'D' => [30, 17, 17, 17, 17, 17, 30],
        'E' => [31, 16, 16, 30, 16, 16, 31],
        'F' => [31, 16, 16, 30, 16, 16, 16],
        'G' => [14, 17, 16, 23, 17, 17, 15],
        'H' => [17, 17, 17, 31, 17, 17, 17],
        'I' => [31, 4, 4, 4, 4, 4, 31],
        'K' => [17, 18, 20, 24, 20, 18, 17],
        'L' => [16, 16, 16, 16, 16, 16, 31],
        'M' => [17, 27, 21, 21, 17, 17, 17],
        'N' => [17, 25, 21, 19, 17, 17, 17],
        'O' => [14, 17, 17, 17, 17, 17, 14],
        'P' => [30, 17, 17, 30, 16, 16, 16],
        'R' => [30, 17, 17, 30, 20, 18, 17],
        'S' => [15, 16, 16, 14, 1, 1, 30],
        'T' => [31, 4, 4, 4, 4, 4, 4],
        'U' => [17, 17, 17, 17, 17, 17, 14],
        'X' => [17, 17, 10, 4, 10, 17, 17],
        'Y' => [17, 17, 10, 4, 4, 4, 4],
        'Z' => [31, 1, 2, 4, 8, 16, 31],
        '0' => [14, 17, 19, 21, 25, 17, 14],
        '1' => [4, 12, 4, 4, 4, 4, 14],
        '2' => [14, 17, 1, 2, 4, 8, 31],
        '3' => [30, 1, 1, 14, 1, 1, 30],
        '4' => [2, 6, 10, 18, 31, 2, 2],
        '5' => [31, 16, 16, 30, 1, 1, 30],
        '6' => [14, 16, 16, 30, 17, 17, 14],
        '7' => [31, 1, 2, 4, 8, 8, 8],
        '8' => [14, 17, 17, 14, 17, 17, 14],
        '9' => [14, 17, 17, 15, 1, 1, 14],
        '-' => [0, 0, 0, 31, 0, 0, 0],
        '/' => [1, 1, 2, 4, 8, 16, 16],
        '%' => [17, 2, 4, 8, 17, 0, 0],
        '=' => [0, 0, 31, 0, 31, 0, 0],
        _ => [0; 7],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document;
    use image::GenericImageView;
    use std::{collections::BTreeSet, sync::Arc};

    fn avatar_plane(z: f64) -> MeshCollider {
        MeshCollider::new(
            Arc::new(SurfaceMesh {
                vertices: vec![
                    DVec3::new(-2., -2., z),
                    DVec3::new(2., -2., z),
                    DVec3::new(0., 3., z),
                ],
                triangles: vec![[0, 1, 2]],
            }),
            500_000.,
        )
        .unwrap()
    }

    fn read_png(dir: &Path, artifact: &PngArtifact) -> RgbImage {
        let bytes = fs::read(dir.join(&artifact.file)).unwrap();
        assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n", "{}", artifact.file);
        assert_eq!(artifact.sha256, format!("{:x}", Sha256::digest(&bytes)));
        image::load_from_memory_with_format(&bytes, image::ImageFormat::Png)
            .unwrap()
            .into_rgb8()
    }

    fn near(actual: Option<f64>, expected: f64) {
        assert!(
            (actual.unwrap() - expected).abs() < 1e-8,
            "{actual:?} != {expected}"
        );
    }

    #[test]
    fn writes_decodable_maps_and_renders_all_six_contact_sheet_tiles() {
        let template = GarmentTemplate::two_panel_demo();
        let garment = template.compile().unwrap();
        let mut state = garment.initial_state.clone();
        for p in &mut state.x[garment.panels[1].vertices.clone()] {
            *p *= 1.13;
        }
        let pressure: Vec<_> = (0..state.x.len()).map(|i| 900. + 75. * i as f64).collect();
        let out = document::tempdir().unwrap();
        let avatar = avatar_plane(0.005);
        let telemetry = write_fit_maps(
            out.path(),
            FitMapsInput {
                template: &template,
                garment: &garment,
                state: &state,
                avatar: Some(&avatar),
                backend: SolverBackend::FashionCraftVbd,
                frame: FitMapsFrame::SuppliedState,
                pressure: FitMapsPressure::VertexPa(&pressure),
            },
        )
        .unwrap();
        assert_eq!(telemetry.images.len(), 24);
        assert_eq!(fs::read_dir(out.path()).unwrap().count(), 26);
        let sheet = read_png(out.path(), &telemetry.contact_sheet);
        assert_eq!(
            sheet.dimensions(),
            (3 * WIDTH + 4 * GUTTER, 2 * HEIGHT + 3 * GUTTER)
        );
        let mut signatures = BTreeSet::new();
        for (i, artifact) in telemetry.images.iter().enumerate() {
            assert_eq!(
                artifact.png.file,
                format!("{}_{}.png", artifact.channel, artifact.view)
            );
            let decoded = read_png(out.path(), &artifact.png);
            assert_eq!(decoded.dimensions(), (WIDTH, HEIGHT));
            let mesh_only =
                imageops::crop_imm(&decoded, 0, HEADER, WIDTH, HEIGHT - HEADER - FOOTER);
            let colors: BTreeSet<_> = mesh_only
                .pixels()
                .filter(|&(_, _, p)| p != BACKGROUND)
                .map(|(_, _, p)| p.0)
                .collect();
            assert!(
                !colors.is_empty(),
                "{} has no garment pixels",
                artifact.png.file
            );
            if artifact.view == "front" {
                assert!(colors.len() >= 2, "{} is flat", artifact.png.file);
                assert!(signatures.insert(Sha256::digest(mesh_only.to_image().as_raw())));
                let x = GUTTER + i as u32 % 3 * (WIDTH + GUTTER);
                let y = GUTTER + i as u32 / 3 * (HEIGHT + GUTTER);
                assert_eq!(
                    imageops::crop_imm(&sheet, x, y, WIDTH, HEIGHT).to_image(),
                    decoded
                );
                assert!(
                    imageops::crop_imm(&decoded, 0, 0, WIDTH, HEADER)
                        .pixels()
                        .any(|(_, _, p)| p == INK)
                );
            }
        }
        assert_eq!(signatures.len(), 6);
    }

    #[test]
    fn writes_numeric_json_for_pieces_and_zones() {
        let mut template = GarmentTemplate::two_panel_demo();
        template.flipped_panels.insert("right".into());
        let garment = template.compile().unwrap();
        let mut state = garment.initial_state.clone();
        for p in &mut state.x {
            *p *= 1.125;
        }
        state.time = 0.25;
        state.v.fill(DVec3::new(0.3, 0.4, 0.));
        let left = &garment.panels[0];
        let right = &garment.panels[1];
        let mut pressure = vec![2500.; state.x.len()];
        pressure[right.vertices.clone()].fill(4400.);
        let out = document::tempdir().unwrap();
        let avatar = avatar_plane(0.005);
        write_fit_maps(
            out.path(),
            FitMapsInput {
                template: &template,
                garment: &garment,
                state: &state,
                avatar: Some(&avatar),
                backend: SolverBackend::NedoNeural,
                frame: FitMapsFrame::SuppliedState,
                pressure: FitMapsPressure::VertexPa(&pressure),
            },
        )
        .unwrap();
        let bytes = fs::read(out.path().join(TELEMETRY_FILE)).unwrap();
        let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let report: FitMapsTelemetry = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(value["backend"], "nedo_neural");
        assert_eq!(value["frame"]["kind"], "supplied_state");
        assert_eq!(report.plan_sha256, canonical_sha256(&template));
        assert_eq!(report.pieces.len(), 2);
        assert_eq!(report.zone_basis, "nearest_avatar_anatomy");
        assert_eq!(report.zones.len(), 1);
        assert_eq!(report.pieces[0].zones[0].zone, "other");
        assert!(value.get("verdict").is_none());
        assert!(value.get("pass").is_none());
        assert!(value.get("ok").is_none());
        for row in [&value["pieces"][0], &value["zones"][0]] {
            for field in [
                "max_strain_pct",
                "p95_strain_pct",
                "peak_pressure_kpa",
                "penetration_mm",
                "open_seam_gap_mm",
                "flipped_normal_count",
                "settled_rms_speed",
                "max_stress_n_per_m",
            ] {
                assert!(row[field].is_number(), "missing numeric {field}");
            }
            assert!(row["visual_artifacts"].is_array());
        }
        let left_metrics = &report.pieces[0].metrics;
        assert_eq!(left_metrics.triangle_count, left.triangles.len());
        near(left_metrics.max_strain_pct, 12.5);
        near(left_metrics.p95_strain_pct, 12.5);
        near(left_metrics.peak_pressure_kpa, 2.5);
        near(report.zones[0].metrics.peak_pressure_kpa, 4.4);
        near(left_metrics.penetration_mm, 5.);
        near(
            report.totals.open_seam_gap_mm,
            1000. * garment.max_seam_gap(&state.x),
        );
        near(report.totals.settled_rms_speed, 0.5);
        assert_eq!(
            report.pieces[1].metrics.flipped_normal_count,
            right.triangles.len()
        );
        assert!(
            left_metrics
                .visual_artifacts
                .contains(&VisualArtifact::AvatarPenetration)
        );
        assert!(
            report
                .totals
                .visual_artifacts
                .contains(&VisualArtifact::AuthoredFlippedNormals)
        );
        let triangle = &garment.mesh.triangles[left.triangles.start];
        let element =
            energy::membrane_element(&state.x, triangle, &garment.materials[triangle.material]);
        let g1 = DVec3::from_slice(&element.gradient[3..6]);
        let g2 = DVec3::from_slice(&element.gradient[6..9]);
        let rest = triangle.inv_dm.inverse().transpose();
        let pw = g1 * rest.x_axis.x + g2 * rest.x_axis.y;
        let pv = g1 * rest.y_axis.x + g2 * rest.y_axis.y;
        near(
            left_metrics.max_stress_n_per_m,
            pw.length().hypot(pv.length()) / triangle.area,
        );
    }

    #[test]
    fn distinguishes_missing_measurements_from_zero() {
        let mut template = GarmentTemplate::two_panel_demo();
        template.panels.truncate(1);
        template.seams.clear();
        let garment = template.compile().unwrap();
        let out = document::tempdir().unwrap();
        let telemetry = write_fit_maps(
            out.path(),
            FitMapsInput {
                template: &template,
                garment: &garment,
                state: &garment.initial_state,
                avatar: None,
                backend: SolverBackend::NewtonStyle3d,
                frame: FitMapsFrame::InitialPlacement,
                pressure: FitMapsPressure::Unavailable,
            },
        )
        .unwrap();
        assert_eq!(telemetry.zone_basis, "garment_height_thirds");
        assert_eq!(telemetry.zones.len(), 3);
        near(telemetry.totals.max_strain_pct, 0.);
        assert_eq!(telemetry.totals.flipped_normal_count, 0);
        let report: serde_json::Value =
            serde_json::from_slice(&fs::read(out.path().join(TELEMETRY_FILE)).unwrap()).unwrap();
        for field in [
            "peak_pressure_kpa",
            "penetration_mm",
            "open_seam_gap_mm",
            "settled_rms_speed",
        ] {
            assert!(
                report["totals"].as_object().unwrap()[field].is_null(),
                "{field}"
            );
        }
        let edge = read_png(
            out.path(),
            &telemetry
                .images
                .iter()
                .find(|m| m.png.file == "fit_left.png")
                .unwrap()
                .png,
        );
        assert!(
            imageops::crop_imm(&edge, 0, HEADER, WIDTH, HEIGHT - HEADER - FOOTER)
                .pixels()
                .any(|(_, _, p)| p != BACKGROUND)
        );
    }

    #[test]
    fn native_ogc_pressure_changes_with_avatar_contact() {
        let mut template = GarmentTemplate::two_panel_demo();
        template.panels.truncate(1);
        template.seams.clear();
        let garment = template.compile().unwrap();
        let mut state = garment.initial_state.clone();
        let avatar = avatar_plane(0.);
        let settings = OgcSettings::default();
        let sample = |state: &State| {
            ogc_pressure(
                &FitMapsInput {
                    template: &template,
                    garment: &garment,
                    state,
                    avatar: Some(&avatar),
                    backend: SolverBackend::FashionCraftVbd,
                    frame: FitMapsFrame::SuppliedState,
                    pressure: FitMapsPressure::FashionCraftOgc(&settings),
                },
                &settings,
            )
            .unwrap()
        };
        for p in &mut state.x {
            p.z = 0.002;
        }
        let pressing = sample(&state);
        assert!(pressing.iter().all(|&pa| pa > 0. && pa.is_finite()));
        for p in &mut state.x {
            p.z = 0.02;
        }
        assert!(sample(&state).iter().all(|&pa| pa == 0.));
    }

    #[test]
    fn malformed_state_and_pressure_do_not_create_files() {
        let template = GarmentTemplate::two_panel_demo();
        let garment = template.compile().unwrap();
        let mut invalid = garment.initial_state.clone();
        invalid.x.pop();
        let out = document::tempdir().unwrap();
        for (state, pressure) in [
            (&invalid, FitMapsPressure::Unavailable),
            (&garment.initial_state, FitMapsPressure::VertexPa(&[1000.])),
        ] {
            let result = write_fit_maps(
                out.path(),
                FitMapsInput {
                    template: &template,
                    garment: &garment,
                    state,
                    avatar: None,
                    backend: SolverBackend::FashionCraftVbd,
                    frame: FitMapsFrame::SuppliedState,
                    pressure,
                },
            );
            assert!(result.is_err());
            assert_eq!(fs::read_dir(out.path()).unwrap().count(), 0);
        }
    }

    #[test]
    fn percentile_uses_nearest_rank_even_with_an_outlier() {
        let m = Measurements {
            strain: (1..=20).map(f64::from).collect(),
            ..Default::default()
        }
        .finish();
        near(m.p95_strain_pct, 19.);
        near(m.max_strain_pct, 20.);
    }

    #[test]
    fn rejects_stale_compiled_garment_after_template_dimension_edit() {
        let template = GarmentTemplate::two_panel_demo();
        let garment = template.compile().unwrap();
        let mut mutated = template.clone();
        mutated.panels[0].pattern.width += 0.02;
        let out = document::tempdir().unwrap();
        let err = write_fit_maps(
            out.path(),
            FitMapsInput {
                template: &mutated,
                garment: &garment,
                state: &garment.initial_state,
                avatar: None,
                backend: SolverBackend::FashionCraftVbd,
                frame: FitMapsFrame::InitialPlacement,
                pressure: FitMapsPressure::Unavailable,
            },
        )
        .unwrap_err();
        assert!(err.contains("does not match"), "{err}");
        assert_eq!(fs::read_dir(out.path()).unwrap().count(), 0);
    }

    #[test]
    fn rejects_stale_compiled_garment_after_material_compression_ratio_edit() {
        let template = GarmentTemplate::two_panel_demo();
        let garment = template.compile().unwrap();
        let mut mutated = template.clone();
        mutated.fabrics[0].properties.compression_ratio = 0.55;
        let out = document::tempdir().unwrap();
        let err = write_fit_maps(
            out.path(),
            FitMapsInput {
                template: &mutated,
                garment: &garment,
                state: &garment.initial_state,
                avatar: None,
                backend: SolverBackend::FashionCraftVbd,
                frame: FitMapsFrame::InitialPlacement,
                pressure: FitMapsPressure::Unavailable,
            },
        )
        .unwrap_err();
        assert!(err.contains("does not match"), "{err}");
        assert_eq!(fs::read_dir(out.path()).unwrap().count(), 0);
    }

    #[test]
    fn failed_rerun_preserves_previous_images_and_manifest_intact() {
        let template = GarmentTemplate::two_panel_demo();
        let garment = template.compile().unwrap();
        let out = document::tempdir().unwrap();
        let initial = write_fit_maps(
            out.path(),
            FitMapsInput {
                template: &template,
                garment: &garment,
                state: &garment.initial_state,
                avatar: None,
                backend: SolverBackend::FashionCraftVbd,
                frame: FitMapsFrame::InitialPlacement,
                pressure: FitMapsPressure::Unavailable,
            },
        )
        .unwrap();
        let strain_before = fs::read(out.path().join("strain_front.png")).unwrap();
        // Obstruction: replace pressure_back.png with a directory so rerun must fail atomically.
        fs::remove_file(out.path().join("pressure_back.png")).unwrap();
        fs::create_dir(out.path().join("pressure_back.png")).unwrap();
        let mut deformed = garment.initial_state.clone();
        for p in &mut deformed.x {
            *p *= 1.15;
        }
        let err = write_fit_maps(
            out.path(),
            FitMapsInput {
                template: &template,
                garment: &garment,
                state: &deformed,
                avatar: None,
                backend: SolverBackend::FashionCraftVbd,
                frame: FitMapsFrame::SuppliedState,
                pressure: FitMapsPressure::Unavailable,
            },
        )
        .unwrap_err();
        assert!(err.contains("directory"), "{err}");
        let strain_after = fs::read(out.path().join("strain_front.png")).unwrap();
        assert_eq!(strain_before, strain_after);
        let expected_sha = initial
            .images
            .iter()
            .find(|img| img.png.file == "strain_front.png")
            .unwrap()
            .png
            .sha256
            .clone();
        assert_eq!(format!("{:x}", Sha256::digest(&strain_after)), expected_sha);
    }
}
