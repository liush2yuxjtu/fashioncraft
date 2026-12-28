//! Headless Atelier garments, seam checks, 3D fit maps, avatars, tech packs, and 5-tool MCP.
use clap::{Parser, Subcommand, ValueEnum};
use fashioncraft::{
    atelier_avatars::{self, ASIAN_FEMALE_PRESETS},
    atelier_bridge::{
        apply_particle_distance_mm, build_red_zone_off_report, export_lite_viewer_manifest,
        export_seam_edge_graph, export_solver_handoff, load_template_from_path,
        recommended_vbd_settings, run_2d_drc_gate,
    },
    atelier_fit_maps::{self, FitMapsFrame, FitMapsInput, FitMapsPressure, SolverBackend},
    atelier_mcp::AtelierMcp,
    atelier_plugins::CompanyPluginConfig,
    atelier_techpack::OpenTechPackExport,
    avatar::{MeshCollider, SurfaceMesh},
    garment::{CompiledGarment, GarmentTemplate, presets},
    model::State,
    vbd::{VbdSettings, VbdSolver},
};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    fs, io,
    path::{Path, PathBuf},
    process::ExitCode,
    sync::Arc,
};

const DEFAULT_SUBDIVISIONS: u32 = 1;
const DEFAULT_PREVIEW_STEPS: usize = 30;
const MANNEQUIN: &str = include_str!("../../assets/makehuman/mannequin.obj");

#[derive(Parser)]
#[command(
    name = "atelier-cli",
    about = "Headless garment construction, 3D fit maps, Asian avatars, tech pack export, and 5-tool MCP"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Print the garment's seam graph as JSON.
    SeamGraph {
        #[arg(long)]
        input: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = Preset::Tshirt)]
        preset: Preset,
    },
    /// Print the garment's 2D design-rule check as JSON.
    Drc {
        #[arg(long)]
        input: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = Preset::Tshirt)]
        preset: Preset,
    },
    /// Write 25 PNG fit maps and numeric telemetry. Supports custom templates, particle distance (e.g. 5 mm),
    /// Asian GB/T 1335 avatars, 10 Anny postures, and external GPU supplied states.
    FitMaps {
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long)]
        input: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = Preset::Tshirt)]
        preset: Preset,
        #[arg(long, value_enum, default_value_t = Backend::FashionCraftVbd)]
        backend: Backend,
        /// Target mesh edge length in mm (3.0..=500.0). Automatically raises per-panel budget for <= 15 mm.
        #[arg(long)]
        particle_distance_mm: Option<f64>,
        /// Maximum CPU VBD steps to run (default 30).
        #[arg(long, default_value_t = DEFAULT_PREVIEW_STEPS)]
        steps: usize,
        /// Optional early-stop RMS speed threshold in m/s (e.g. 0.02) once cloth settles.
        #[arg(long)]
        settle_rms: Option<f64>,
        /// Built-in avatar preset: mannequin, gbt_1335_160_84a, gbt_1335_165_88a, gbt_1335_170_92a, or none.
        #[arg(long, default_value = "mannequin")]
        avatar: String,
        /// Optional external OBJ avatar file (overrides --avatar).
        #[arg(long)]
        avatar_obj: Option<PathBuf>,
        /// Optional diagnostic posture ID (e.g. arms_raised_high, seated_90deg) for built-in Asian presets.
        #[arg(long)]
        pose: Option<String>,
        /// Rayon CPU thread count (default 2 for thermal safety; pass e.g. 8 on Boat VM).
        #[arg(long, default_value_t = 2)]
        threads: usize,
        /// Optional JSON file containing external GPU-solved vertex positions (`positions_m`) and optional `pressure_pa`.
        #[arg(long)]
        supplied_state: Option<PathBuf>,
    },
    /// Print the garment's solver handoff metadata as JSON.
    SolverHandoff {
        #[arg(long, value_enum)]
        backend: Backend,
        #[arg(long)]
        input: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = Preset::Tshirt)]
        preset: Preset,
        #[arg(long, default_value_t = 5.0)]
        particle_distance_mm: f64,
    },
    /// List or inspect GB/T 1335 Asian female dress-form presets and 10 Anny postures.
    Avatars {
        /// Optional preset ID (e.g. gbt_1335_165_88a) to reshape and measure in 3D.
        #[arg(long)]
        preset: Option<String>,
        /// Optional posture ID to apply before measuring.
        #[arg(long)]
        pose: Option<String>,
    },
    /// Export an OpenTechPack / Kobo-compatible JSON tech pack with POM table and colorways.
    Techpack {
        #[arg(long)]
        input: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = Preset::Tshirt)]
        preset: Preset,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Print the 6-stage lite-viewer.ax.red-zone-off.v1 report as JSON.
    RedZoneOff {
        #[arg(long)]
        input: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = Preset::Tshirt)]
        preset: Preset,
        #[arg(long)]
        telemetry: Option<PathBuf>,
    },
    /// Print the multi-format FashionCraft Lite Viewer bundle manifest as JSON.
    ViewerManifest {
        #[arg(long)]
        input: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = Preset::Tshirt)]
        preset: Preset,
        #[arg(long, value_enum, default_value_t = Backend::FashionCraftVbd)]
        backend: Backend,
    },
    /// Serve the 5-tool index-free Atelier MCP dispatcher over JSON-RPC 2.0 stdio.
    Mcp {
        /// Optional path to a company-only fabric/naming plugin JSON (disabled by default).
        #[arg(long)]
        company_plugin: Option<PathBuf>,
        /// Optional directory for persistent compiled plans across MCP sessions.
        #[arg(long)]
        state_dir: Option<PathBuf>,
    },
    /// Export compiled (and optionally CPU-sewn) garment mesh, seam pairs, and avatar for GPU solvers (NeDO / Newton).
    ExportMesh {
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long)]
        input: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = Preset::Tshirt)]
        preset: Preset,
        #[arg(long)]
        particle_distance_mm: Option<f64>,
        /// CPU VBD sewing-closure steps before GPU handoff (default 35).
        #[arg(long, default_value_t = 35)]
        sew_steps: usize,
        #[arg(long, default_value = "mannequin")]
        avatar: String,
        #[arg(long)]
        avatar_obj: Option<PathBuf>,
        #[arg(long)]
        pose: Option<String>,
        #[arg(long, default_value_t = 2)]
        threads: usize,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum Preset {
    Tshirt,
    Skirt,
    Dress,
    Shirt,
}

impl Preset {
    fn template(self) -> Result<GarmentTemplate, String> {
        match self {
            Self::Tshirt => presets::tshirt(&Default::default(), DEFAULT_SUBDIVISIONS),
            Self::Skirt => presets::skirt(&Default::default(), DEFAULT_SUBDIVISIONS),
            Self::Dress => presets::dress(&Default::default(), DEFAULT_SUBDIVISIONS),
            Self::Shirt => presets::shirt(&Default::default(), DEFAULT_SUBDIVISIONS),
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
#[value(rename_all = "snake_case")]
enum Backend {
    FashionCraftVbd,
    #[value(name = "newton_style3d")]
    NewtonStyle3d,
    NedoNeural,
}

impl Backend {
    fn solver(self) -> SolverBackend {
        match self {
            Self::FashionCraftVbd => SolverBackend::FashionCraftVbd,
            Self::NewtonStyle3d => SolverBackend::NewtonStyle3d,
            Self::NedoNeural => SolverBackend::NedoNeural,
        }
    }

    fn target_device(self) -> &'static str {
        match self {
            Self::FashionCraftVbd => "cpu",
            Self::NewtonStyle3d => "cuda",
            Self::NedoNeural => "colab_gpu",
        }
    }
}

#[derive(Deserialize)]
struct SuppliedStateFile {
    positions_m: Vec<[f64; 3]>,
    #[serde(default)]
    velocities_m_per_s: Option<Vec<[f64; 3]>>,
    #[serde(default)]
    time_s: Option<f64>,
    #[serde(default)]
    pressure_pa: Option<Vec<f64>>,
}

fn load_or_preset(input: Option<&Path>, preset: Preset) -> Result<GarmentTemplate, String> {
    match input {
        Some(path) => load_template_from_path(path, None),
        None => preset.template(),
    }
}

fn resolve_avatar(
    avatar_name: &str,
    avatar_obj: Option<&Path>,
    pose_id: Option<&str>,
) -> Result<Option<MeshCollider>, String> {
    let surface = if let Some(path) = avatar_obj {
        Some(SurfaceMesh::load_obj(path)?)
    } else if avatar_name == "none" {
        None
    } else if avatar_name == "mannequin" {
        Some(SurfaceMesh::parse_obj(MANNEQUIN)?)
    } else {
        let preset = atelier_avatars::avatar_preset(avatar_name)
            .ok_or_else(|| format!("Unknown avatar preset '{avatar_name}'"))?;
        let posture = match pose_id {
            Some(pid) => Some(
                atelier_avatars::posture_by_id(pid)
                    .ok_or_else(|| format!("Unknown posture '{pid}'"))?
                    .id,
            ),
            None => None,
        };
        let (surf, _) = preset.build_posed_surface(posture)?;
        Some(surf)
    };
    surface
        .map(|s| MeshCollider::new(Arc::new(s), 500_000.0))
        .transpose()
}

fn print_json(value: &impl Serialize) -> Result<(), String> {
    use io::Write;
    let mut stdout = io::stdout().lock();
    serde_json::to_writer_pretty(&mut stdout, value).map_err(|e| e.to_string())?;
    writeln!(stdout).map_err(|e| e.to_string())
}

fn rms_free_speed(garment: &CompiledGarment, state: &State) -> f64 {
    let mut sum_sq = 0.0;
    let mut count = 0usize;
    for (i, v) in state.v.iter().enumerate() {
        if garment.mesh.pins[i].is_none() && !garment.inert[i] {
            sum_sq += v.length_squared();
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum_sq / count as f64).sqrt()
    }
}

fn vbd_preview(
    garment: Arc<CompiledGarment>,
    avatar: Option<&SurfaceMesh>,
    state: &mut State,
    settings: &VbdSettings,
    steps: usize,
    settle_rms: Option<f64>,
) -> FitMapsFrame {
    let mut steps_accepted = 0;
    let mut run = || -> Result<(), String> {
        let mut solver = VbdSolver::new(garment.clone(), avatar, state)?;
        for step_idx in 0..steps {
            solver.step(state, settings, None)?;
            steps_accepted += 1;
            if let Some(threshold) = settle_rms
                && step_idx + 1 >= 10
                && rms_free_speed(&garment, state) <= threshold
            {
                break;
            }
        }
        Ok(())
    };
    let stop_reason = run().err();
    FitMapsFrame::VbdPreview {
        steps_requested: steps,
        steps_accepted,
        dt_s: settings.dt,
        iterations: settings.iterations,
        stop_reason,
    }
}

#[allow(clippy::too_many_arguments)]
fn fit_maps(
    out_dir: &Path,
    mut template: GarmentTemplate,
    backend: SolverBackend,
    particle_distance_mm: Option<f64>,
    steps: usize,
    settle_rms: Option<f64>,
    avatar_name: &str,
    avatar_obj: Option<&Path>,
    pose_id: Option<&str>,
    threads: usize,
    supplied_state_path: Option<&Path>,
) -> Result<(), String> {
    let num_threads = threads.max(1);
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build_global();
    if let Some(pd_mm) = particle_distance_mm {
        apply_particle_distance_mm(&mut template, pd_mm)?;
    }
    let garment = Arc::new(template.compile()?);
    let avatar = resolve_avatar(avatar_name, avatar_obj, pose_id)?;
    let mut state = garment.initial_state.clone();
    let effective_pd = particle_distance_mm.unwrap_or(50.0);
    let settings = recommended_vbd_settings(effective_pd);

    let mut external_pressure_vec: Option<Vec<f64>> = None;
    let frame = if let Some(path) = supplied_state_path {
        let raw = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let sup: SuppliedStateFile =
            serde_json::from_str(&raw).map_err(|e| format!("{}: {e}", path.display()))?;
        if sup.positions_m.len() != state.x.len() {
            return Err(format!(
                "Supplied state has {} vertices, expected {}",
                sup.positions_m.len(),
                state.x.len()
            ));
        }
        state.x = sup
            .positions_m
            .into_iter()
            .map(DVec3::from_array)
            .collect();
        if let Some(vels) = sup.velocities_m_per_s {
            if vels.len() != state.v.len() {
                return Err("Supplied velocity length mismatch".into());
            }
            state.v = vels.into_iter().map(DVec3::from_array).collect();
        } else {
            state.v.fill(DVec3::ZERO);
        }
        if let Some(t) = sup.time_s {
            state.time = t;
        }
        external_pressure_vec = sup.pressure_pa;
        FitMapsFrame::SuppliedState
    } else if backend == SolverBackend::FashionCraftVbd {
        vbd_preview(
            garment.clone(),
            avatar.as_ref().map(|a| a.surface.as_ref()),
            &mut state,
            &settings,
            steps,
            settle_rms,
        )
    } else {
        FitMapsFrame::InitialPlacement
    };

    let pressure = if let Some(ref pa) = external_pressure_vec {
        FitMapsPressure::VertexPa(pa)
    } else if (backend == SolverBackend::FashionCraftVbd || supplied_state_path.is_some())
        && avatar.is_some()
    {
        FitMapsPressure::FashionCraftOgc(&settings.contact)
    } else {
        FitMapsPressure::Unavailable
    };

    let telemetry = atelier_fit_maps::write_fit_maps(
        out_dir,
        FitMapsInput {
            template: &template,
            garment: &garment,
            state: &state,
            avatar: avatar.as_ref(),
            backend,
            frame,
            pressure,
        },
    )?;
    print_json(&json!({
        "backend": telemetry.backend,
        "particle_distance_mm": effective_pd,
        "vertex_count": garment.mesh.uv.len(),
        "triangle_count": garment.mesh.triangles.len(),
        "avatar": avatar_obj.map(|p| p.display().to_string()).unwrap_or_else(|| avatar_name.to_owned()),
        "pose": pose_id,
        "frame": telemetry.frame,
        "time_s": telemetry.time_s,
        "settled_rms_speed": telemetry.totals.settled_rms_speed,
        "image_count": telemetry.images.len() + 1,
        "telemetry": out_dir.join(atelier_fit_maps::TELEMETRY_FILE),
        "contact_sheet": out_dir.join(&telemetry.contact_sheet.file),
    }))
}

fn run(command: Command) -> Result<(), String> {
    match command {
        Command::SeamGraph { input, preset } => {
            let tpl = load_or_preset(input.as_deref(), preset)?;
            print_json(&export_seam_edge_graph(&tpl))
        }
        Command::Drc { input, preset } => {
            let tpl = load_or_preset(input.as_deref(), preset)?;
            print_json(&run_2d_drc_gate(&tpl, None))
        }
        Command::FitMaps {
            out_dir,
            input,
            preset,
            backend,
            particle_distance_mm,
            steps,
            settle_rms,
            avatar,
            avatar_obj,
            pose,
            threads,
            supplied_state,
        } => {
            let tpl = load_or_preset(input.as_deref(), preset)?;
            fit_maps(
                &out_dir,
                tpl,
                backend.solver(),
                particle_distance_mm,
                steps,
                settle_rms,
                &avatar,
                avatar_obj.as_deref(),
                pose.as_deref(),
                threads,
                supplied_state.as_deref(),
            )
        }
        Command::SolverHandoff {
            backend,
            input,
            preset,
            particle_distance_mm,
        } => {
            let tpl = load_or_preset(input.as_deref(), preset)?;
            print_json(&export_solver_handoff(
                &tpl,
                backend.solver(),
                backend.target_device(),
                particle_distance_mm,
            ))
        }
        Command::Avatars { preset, pose } => {
            if let Some(id) = preset {
                let p = atelier_avatars::avatar_preset(&id)
                    .ok_or_else(|| format!("Unknown Asian avatar preset '{id}'"))?;
                let posture = match pose.as_deref() {
                    Some(pid) => Some(
                        atelier_avatars::posture_by_id(pid)
                            .ok_or_else(|| format!("Unknown posture '{pid}'"))?
                            .id,
                    ),
                    None => None,
                };
                let (surface, joints) = p.build_posed_surface(posture)?;
                let measured = p.measured_body_summary(&surface, &joints)?;
                print_json(&json!({
                    "preset": p,
                    "pose": pose,
                    "measured": measured,
                }))
            } else {
                print_json(&json!({
                    "presets": ASIAN_FEMALE_PRESETS,
                    "postures": atelier_avatars::ten_posture_suite()
                        .iter()
                        .map(|p| json!({
                            "id": p.id.as_str(),
                            "diagnostic_focus": p.diagnostic_focus,
                            "bone_count": p.pose.0.len(),
                        }))
                        .collect::<Vec<_>>(),
                }))
            }
        }
        Command::Techpack { input, preset, out } => {
            let tpl = load_or_preset(input.as_deref(), preset)?;
            let tp = OpenTechPackExport::from_template(&tpl)?;
            if let Some(path) = out {
                let bytes = serde_json::to_vec_pretty(&tp).map_err(|e| e.to_string())?;
                fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
                print_json(&json!({
                    "out": path,
                    "sha256": tp.provenance.sha256,
                    "pieces": tp.pieces.len(),
                    "pom_count": tp.pom_measurements.len(),
                    "colorways": tp.colorways.len(),
                }))
            } else {
                print_json(&tp)
            }
        }
        Command::RedZoneOff {
            input,
            preset,
            telemetry,
        } => {
            let tpl = load_or_preset(input.as_deref(), preset)?;
            let check_val = match telemetry {
                Some(path) => {
                    let raw = fs::read_to_string(&path)
                        .map_err(|e| format!("{}: {e}", path.display()))?;
                    let v: serde_json::Value = serde_json::from_str(&raw)
                        .map_err(|e| format!("{}: {e}", path.display()))?;
                    Some(if v.get("totals").is_some() {
                        json!({
                            "simulated": true,
                            "settling": {
                                "settled": v["totals"]["settled_rms_speed"]
                                    .as_f64()
                                    .is_some_and(|s| s < 0.05)
                            },
                            "problems": v["totals"]["visual_artifacts"]
                                .as_array()
                                .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect::<Vec<_>>())
                                .unwrap_or_default(),
                        })
                    } else {
                        v
                    })
                }
                None => None,
            };
            print_json(&build_red_zone_off_report(&tpl, check_val.as_ref()))
        }
        Command::ViewerManifest {
            input,
            preset,
            backend,
        } => {
            let tpl = load_or_preset(input.as_deref(), preset)?;
            print_json(&export_lite_viewer_manifest(&tpl, backend.solver()))
        }
        Command::Mcp {
            company_plugin,
            state_dir,
        } => {
            let plugin = match company_plugin {
                Some(path) => CompanyPluginConfig::load_from_path(&path)?,
                None => CompanyPluginConfig::load_from_env(
                    fashioncraft::atelier_plugins::COMPANY_PLUGIN_ENV,
                )?,
            };
            let resolved_state = state_dir.or_else(|| {
                std::env::var_os(fashioncraft::atelier_mcp::MCP_STATE_DIR_ENV)
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
            });
            let mut mcp = AtelierMcp::with_state_dir(plugin, resolved_state)?;
            let stdin = io::stdin();
            let stdout = io::stdout();
            mcp.serve(stdin.lock(), stdout.lock())
                .map_err(|e| e.to_string())
        }
        Command::ExportMesh {
            out_dir,
            input,
            preset,
            particle_distance_mm,
            sew_steps,
            avatar,
            avatar_obj,
            pose,
            threads,
        } => {
            let tpl = load_or_preset(input.as_deref(), preset)?;
            export_mesh(
                &out_dir,
                tpl,
                particle_distance_mm,
                sew_steps,
                &avatar,
                avatar_obj.as_deref(),
                pose.as_deref(),
                threads,
            )
        }
    }
}

fn write_obj(path: &Path, verts: &[DVec3], tris: &[[usize; 3]]) -> Result<(), String> {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(verts.len() * 32 + tris.len() * 24);
    for v in verts {
        let _ = writeln!(out, "v {:.6} {:.6} {:.6}", v.x, v.y, v.z);
    }
    for &[a, b, c] in tris {
        let _ = writeln!(out, "f {} {} {}", a + 1, b + 1, c + 1);
    }
    fs::write(path, out).map_err(|e| format!("{}: {e}", path.display()))
}

#[allow(clippy::too_many_arguments)]
fn export_mesh(
    out_dir: &Path,
    mut template: GarmentTemplate,
    particle_distance_mm: Option<f64>,
    sew_steps: usize,
    avatar_name: &str,
    avatar_obj: Option<&Path>,
    pose_id: Option<&str>,
    threads: usize,
) -> Result<(), String> {
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build_global();
    if let Some(pd_mm) = particle_distance_mm {
        apply_particle_distance_mm(&mut template, pd_mm)?;
    }
    let garment = Arc::new(template.compile()?);
    let avatar = resolve_avatar(avatar_name, avatar_obj, pose_id)?;
    let mut state = garment.initial_state.clone();
    let effective_pd = particle_distance_mm.unwrap_or(50.0);
    let settings = recommended_vbd_settings(effective_pd);

    let sew_frame = if sew_steps > 0 {
        vbd_preview(
            garment.clone(),
            avatar.as_ref().map(|a| a.surface.as_ref()),
            &mut state,
            &settings,
            sew_steps,
            Some(0.03),
        )
    } else {
        FitMapsFrame::InitialPlacement
    };

    fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let garment_tris: Vec<[usize; 3]> = garment.mesh.triangles.iter().map(|t| t.vertices).collect();
    let garment_obj = out_dir.join("garment_sewn.obj");
    write_obj(&garment_obj, &state.x, &garment_tris)?;

    let mut avatar_verts: Vec<[f64; 3]> = Vec::new();
    let mut avatar_tris: Vec<[usize; 3]> = Vec::new();
    let avatar_obj_out = out_dir.join("avatar.obj");
    if let Some(ref av) = avatar {
        write_obj(&avatar_obj_out, &av.surface.vertices, &av.surface.triangles)?;
        avatar_verts = av.surface.vertices.iter().map(|v| v.to_array()).collect();
        avatar_tris = av.surface.triangles.clone();
    }

    let seam_pairs: Vec<[usize; 2]> = garment
        .seams
        .iter()
        .flat_map(|s| s.contact_exclusions())
        .collect();
    let positions: Vec<[f64; 3]> = state.x.iter().map(|v| v.to_array()).collect();
    let export_json = out_dir.join("fashioncraft_export.json");
    let payload = json!({
        "schema": "atelier.mesh-export.v1",
        "style_name": template.name,
        "particle_distance_mm": effective_pd,
        "avatar": avatar_obj.map(|p| p.display().to_string()).unwrap_or_else(|| avatar_name.to_owned()),
        "pose": pose_id,
        "sew_frame": sew_frame,
        "time_s": state.time,
        "vertex_count": positions.len(),
        "triangle_count": garment_tris.len(),
        "seam_pair_count": seam_pairs.len(),
        "garment_positions_m": positions,
        "garment_triangles": garment_tris,
        "seam_vertex_pairs": seam_pairs,
        "avatar_vertices_m": avatar_verts,
        "avatar_triangles": avatar_tris,
    });
    fs::write(
        &export_json,
        serde_json::to_vec(&payload).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("{}: {e}", export_json.display()))?;

    print_json(&json!({
        "export_json": export_json,
        "garment_obj": garment_obj,
        "avatar_obj": avatar.as_ref().map(|_| avatar_obj_out),
        "particle_distance_mm": effective_pd,
        "vertex_count": state.x.len(),
        "triangle_count": garment.mesh.triangles.len(),
        "seam_pair_count": seam_pairs.len(),
        "sew_frame": sew_frame,
        "time_s": state.time,
    }))
}

fn main() -> ExitCode {
    match run(Cli::parse().command) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("atelier-cli: {error}");
            ExitCode::FAILURE
        }
    }
}
