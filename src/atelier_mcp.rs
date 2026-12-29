//! Local MCP dispatcher for five semantic garment operations. A host owns the transport and
//! the file paths it gives the session. Plans and job results live in that session only.

use crate::{
    agent::{self, Content},
    agent_headless::{self, raster},
    atelier_avatars::{self, PostureId},
    atelier_bridge::{
        self, DrcReport, GarmentConstructionGraph, SolverBackend, SolverHandoffManifest,
    },
    atelier_fit_maps::{self, FitMapsFrame, FitMapsInput, FitMapsPressure},
    atelier_plugins::{COMPANY_PLUGIN_ENV, CompanyPluginConfig, StretchPreflight},
    atelier_techpack::OpenTechPackExport,
    avatar::{MeshCollider, SurfaceMesh},
    garment::{CompiledGarment, GarmentTemplate, template::canonical_sha256},
    model::State,
    vbd::VbdSolver,
};
use glam::{DVec2, DVec3};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{self, BufRead, Write},
    path::{Path, PathBuf},
    sync::{Arc, mpsc},
    thread,
};

pub const MCP_STATE_DIR_ENV: &str = "ATELIER_MCP_STATE_DIR";
const BUNDLED_MANNEQUIN_OBJ: &str = include_str!("../assets/makehuman/mannequin.obj");

const DEFAULT_STEPS: u32 = 30;
const MAX_STEPS: u32 = 600;
const DEFAULT_QUAD_MM: f64 = 20.0;
const TOOL_NAMES: [&str; 5] = [
    "garment_compile",
    "garment_diff",
    "garment_simulate",
    "garment_status",
    "garment_inspect",
];

#[derive(Default)]
pub struct AtelierMcp {
    plugin: CompanyPluginConfig,
    state_dir: Option<PathBuf>,
    plans: BTreeMap<String, Plan>,
    jobs: Vec<Job>,
}

struct Plan {
    template: GarmentTemplate,
    graph: GarmentConstructionGraph,
    drc: DrcReport,
    stretch: Option<StretchPreflight>,
    mesh: Result<Arc<CompiledGarment>, String>,
}

struct Job {
    plan_sha256: String,
    backend: SolverBackend,
    state: JobState,
}

enum JobState {
    Running(mpsc::Receiver<Result<SimulationRun, String>>),
    Complete(SimulationRun),
    Failed(String),
    HandoffReady(SolverHandoffManifest),
}

struct SimulationRun {
    template: GarmentTemplate,
    mesh: Arc<CompiledGarment>,
    state: State,
    avatar: Option<SurfaceMesh>,
    posture_used: Option<String>,
    telemetry: Value,
}

impl Job {
    fn refresh(&mut self) {
        let JobState::Running(receiver) = &self.state else {
            return;
        };
        self.state = match receiver.try_recv() {
            Ok(Ok(run)) => JobState::Complete(run),
            Ok(Err(error)) => JobState::Failed(error),
            Err(mpsc::TryRecvError::Empty) => return,
            Err(mpsc::TryRecvError::Disconnected) => {
                JobState::Failed("Simulation worker exited".into())
            }
        };
    }

    fn report(&self, index: usize) -> Value {
        let mut report = json!({
            "job_id": job_id(index),
            "plan_sha256": self.plan_sha256,
            "backend": self.backend,
        });
        match &self.state {
            JobState::Running(_) => report["state"] = json!("running"),
            JobState::Complete(run) => {
                report["state"] = json!("completed");
                report["telemetry"] = run.telemetry.clone();
            }
            JobState::Failed(error) => {
                report["state"] = json!("failed");
                report["error"] = json!(error);
            }
            JobState::HandoffReady(manifest) => {
                report["state"] = json!("handoff_ready");
                report["handoff"] = json!(manifest);
            }
        }
        report
    }
}

struct ToolReply {
    data: Value,
    images: Vec<Content>,
    is_error: bool,
}

impl ToolReply {
    fn new(data: Value) -> Self {
        Self {
            data,
            images: Vec::new(),
            is_error: false,
        }
    }

    fn error(message: String) -> Self {
        Self {
            is_error: true,
            ..Self::new(json!({ "error": message }))
        }
    }

    fn finish(self) -> Value {
        let mut content = vec![Content::Text {
            text: self.data.to_string(),
        }];
        content.extend(self.images);
        json!({"content": content, "structuredContent": self.data, "isError": self.is_error})
    }
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum SourceFormat {
    #[default]
    GarmentJson,
    Fcraft,
    DxfAstm,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CompileArgs {
    source_path: PathBuf,
    #[serde(default)]
    source_format: SourceFormat,
    particle_distance_mm: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DiffArgs {
    base_plan_sha256: String,
    target_plan_sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SimulateArgs {
    plan_sha256: String,
    backend: Option<SolverBackend>,
    steps: Option<u32>,
    avatar_path: Option<PathBuf>,
    avatar_preset: Option<String>,
    posture_id: Option<String>,
    particle_distance_mm: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StatusArgs {
    job_id: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct InspectArgs {
    plan_sha256: String,
    job_id: Option<String>,
    include_retopo_check: Option<bool>,
    retopology_quad_size_mm: Option<f64>,
    include_techpack: Option<bool>,
}

impl AtelierMcp {
    pub fn new(plugin: CompanyPluginConfig) -> Self {
        Self {
            plugin,
            ..Self::default()
        }
    }

    pub fn with_state_dir(plugin: CompanyPluginConfig, state_dir: Option<PathBuf>) -> Result<Self, String> {
        let mut mcp = Self {
            plugin,
            state_dir: state_dir.clone(),
            ..Self::default()
        };
        if let Some(dir) = state_dir {
            mcp.load_persisted_plans(&dir)?;
        }
        Ok(mcp)
    }

    pub fn from_env() -> Result<Self, String> {
        let plugin = CompanyPluginConfig::load_from_env(COMPANY_PLUGIN_ENV)?;
        let state_dir = std::env::var_os(MCP_STATE_DIR_ENV)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        Self::with_state_dir(plugin, state_dir)
    }

    fn load_persisted_plans(&mut self, dir: &Path) -> Result<(), String> {
        let plans_dir = dir.join("plans");
        if !plans_dir.exists() {
            return Ok(());
        }
        let entries = fs::read_dir(&plans_dir).map_err(|e| format!("{}: {e}", plans_dir.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| e.to_string())?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            if let Ok(bytes) = fs::read(&path)
                && let Ok(template) = serde_json::from_slice::<GarmentTemplate>(&bytes)
            {
                let _ = self.register_template(template, false);
            }
        }
        Ok(())
    }

    fn persist_template(&self, digest: &str, template: &GarmentTemplate) {
        let Some(dir) = &self.state_dir else {
            return;
        };
        let plans_dir = dir.join("plans");
        if fs::create_dir_all(&plans_dir).is_ok()
            && let Ok(bytes) = serde_json::to_vec_pretty(template)
        {
            let _ = crate::document::atomic_write(&plans_dir.join(format!("{digest}.json")), &bytes);
        }
    }

    fn register_template(&mut self, template: GarmentTemplate, persist: bool) -> Result<(String, bool), String> {
        let template = crate::garment::grading::apply::view(&template)?.unwrap_or(template);
        let digest = canonical_sha256(&template);
        if !self.plans.contains_key(&digest) {
            for panel in &template.panels {
                if let Some(polygon) = &panel.polygon {
                    polygon
                        .validate_outer_structure()
                        .map_err(|e| format!("Piece {}: {e}", panel.id))?;
                }
            }
            let graph = atelier_bridge::export_seam_edge_graph(&template);
            let drc = atelier_bridge::run_2d_drc_gate(&template, None);
            let stretch = self
                .plugin
                .preflight_stretch(template.panels.iter().map(|panel| panel.fabric.as_str()));
            let mesh = if drc.ok && stretch.as_ref().is_none_or(StretchPreflight::passed) {
                template.compile().map(Arc::new)
            } else {
                Err("The 2D or fabric preflight gate blocked mesh compilation".into())
            };
            if persist {
                self.persist_template(&digest, &template);
            }
            self.plans.insert(
                digest.clone(),
                Plan {
                    template,
                    graph,
                    drc,
                    stretch,
                    mesh,
                },
            );
        }
        let ready = self.plans[&digest].mesh.is_ok();
        Ok((digest, ready))
    }

    /// Serve one JSON-RPC message per line over a caller-provided local transport.
    pub fn serve(&mut self, input: impl BufRead, mut output: impl Write) -> io::Result<()> {
        for line in input.lines() {
            let line = line?;
            if !line.trim().is_empty()
                && let Some(reply) = self.handle_line(&line)
            {
                writeln!(output, "{reply}")?;
                output.flush()?;
            }
        }
        Ok(())
    }

    pub fn handle_line(&mut self, line: &str) -> Option<Value> {
        match serde_json::from_str(line) {
            Ok(message) => self.dispatch(&message),
            Err(_) => Some(rpc_error(&Value::Null, -32700, "Parse error")),
        }
    }

    /// MCP 2025-06-18 uses single messages. Notifications do not get a response.
    pub fn dispatch(&mut self, message: &Value) -> Option<Value> {
        let id = message.get("id");
        let method = message.get("method").and_then(Value::as_str);
        if message["jsonrpc"] != "2.0"
            || method.is_none()
            || id.is_some_and(|id| !(id.is_string() || id.is_i64() || id.is_u64()))
        {
            return Some(rpc_error(&Value::Null, -32600, "Invalid request"));
        }
        let id = id?;
        let params = message.get("params").unwrap_or(&Value::Null);
        if message.get("params").is_some() && !params.is_object() {
            return Some(rpc_error(id, -32602, "Expected an MCP params object"));
        }
        let result = match method.unwrap() {
            "initialize" => {
                let version = match params.get("protocolVersion").and_then(Value::as_str) {
                    Some("2024-11-05") => "2024-11-05",
                    Some("2025-03-26") => "2025-03-26",
                    _ => agent::MCP_VERSION,
                };
                json!({
                    "protocolVersion": version,
                    "capabilities": {"tools": {"listChanged": false}},
                    "serverInfo": {"name": "fashioncraft-atelier", "version": env!("CARGO_PKG_VERSION")},
                })
            }
            "ping" => json!({}),
            "tools/list" => json!({ "tools": tool_catalog() }),
            "tools/call" => {
                let Some(name) = params["name"]
                    .as_str()
                    .filter(|name| TOOL_NAMES.contains(name))
                else {
                    return Some(rpc_error(id, -32602, "Unknown or missing tool name"));
                };
                let arguments = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                self.call(name, arguments)
                    .unwrap_or_else(ToolReply::error)
                    .finish()
            }
            _ => return Some(rpc_error(id, -32601, "Method not found")),
        };
        Some(json!({ "jsonrpc": "2.0", "id": id, "result": result }))
    }

    fn call(&mut self, name: &str, arguments: Value) -> Result<ToolReply, String> {
        match name {
            "garment_compile" => self.compile(decode(arguments)?),
            "garment_diff" => self.diff(decode(arguments)?).map(ToolReply::new),
            "garment_simulate" => self.simulate(decode(arguments)?).map(ToolReply::new),
            "garment_status" => self.status(decode(arguments)?).map(ToolReply::new),
            "garment_inspect" => self.inspect(decode(arguments)?),
            _ => Err("Unknown tool".into()),
        }
    }

    fn compile(&mut self, args: CompileArgs) -> Result<ToolReply, String> {
        let fmt = match args.source_format {
            SourceFormat::GarmentJson => "garment_json",
            SourceFormat::Fcraft => "fcraft",
            SourceFormat::DxfAstm => "dxf_astm",
        };
        let mut template = atelier_bridge::load_template_from_path(&args.source_path, Some(fmt))?;
        if let Some(pd_mm) = args.particle_distance_mm {
            atelier_bridge::apply_particle_distance_mm(&mut template, pd_mm)?;
        }
        let (digest, ready) = self.register_template(template, true)?;
        let plan = &self.plans[&digest];
        let mut data = json!({
            "plan_sha256": digest,
            "drc": plan.drc,
            "seam_graph": plan.graph,
            "ready_to_simulate": ready,
            "persisted": self.state_dir.is_some(),
        });
        if let Some(stretch) = &plan.stretch {
            data["fabric_preflight"] = json!(stretch);
        }
        if let Err(reason) = &plan.mesh {
            data["mesh_unavailable_reason"] = json!(reason);
        }
        Ok(ToolReply {
            is_error: !ready,
            ..ToolReply::new(data)
        })
    }

    fn diff(&self, args: DiffArgs) -> Result<Value, String> {
        let base = self.plan(&args.base_plan_sha256)?;
        let target = self.plan(&args.target_plan_sha256)?;
        Ok(plan_diff(base, target))
    }

    fn simulate(&mut self, args: SimulateArgs) -> Result<Value, String> {
        let plan = self.plan(&args.plan_sha256)?;
        let base_mesh = plan
            .mesh
            .as_ref()
            .map_err(|reason| format!("{reason}. Read garment_compile diagnostics."))?;
        if base_mesh.mesh.triangles.is_empty() {
            return Err("The plan has no cloth to simulate".into());
        }

        let backend = args.backend.unwrap_or(SolverBackend::FashionCraftVbd);
        let state = if backend == SolverBackend::FashionCraftVbd {
            let steps = args.steps.unwrap_or(DEFAULT_STEPS);
            if !(1..=MAX_STEPS).contains(&steps) {
                return Err(format!("steps must be between 1 and {MAX_STEPS}"));
            }
            let mut sim_template = plan.template.clone();
            let (sim_mesh, pd_for_settings) = if let Some(pd_mm) = args.particle_distance_mm {
                atelier_bridge::apply_particle_distance_mm(&mut sim_template, pd_mm)?;
                (Arc::new(sim_template.compile()?), pd_mm)
            } else {
                (Arc::clone(base_mesh), 25.0)
            };
            let posture = match args.posture_id.as_deref() {
                Some(pid) => Some(
                    atelier_avatars::posture_by_id(pid)
                        .ok_or_else(|| format!("Unknown posture_id '{pid}'"))?
                        .id,
                ),
                None => None,
            };
            let avatar_preset = args.avatar_preset.clone();
            for job in &mut self.jobs {
                job.refresh();
                if matches!(job.state, JobState::Running(_)) {
                    return Err(
                        "A CPU simulation is running. Read garment_status before retrying.".into(),
                    );
                }
            }
            let (sender, receiver) = mpsc::channel();
            thread::Builder::new()
                .name("atelier-mcp-vbd".into())
                .spawn(move || {
                    let result = simulate_cpu(
                        sim_template,
                        sim_mesh,
                        args.avatar_path.as_deref(),
                        avatar_preset.as_deref(),
                        posture,
                        pd_for_settings,
                        steps,
                    );
                    let _ = sender.send(result);
                })
                .map_err(|e| e.to_string())?;
            JobState::Running(receiver)
        } else {
            if args.steps.is_some()
                || args.avatar_path.is_some()
                || args.avatar_preset.is_some()
                || args.posture_id.is_some()
            {
                return Err("Steps, avatar, and posture apply to CPU VBD jobs".into());
            }
            let particle_distance_mm = args.particle_distance_mm.unwrap_or(5.0);
            if !particle_distance_mm.is_finite() || particle_distance_mm <= 0.0 {
                return Err("particle_distance_mm must be positive".into());
            }
            JobState::HandoffReady(atelier_bridge::export_solver_handoff(
                &plan.template,
                backend,
                "external",
                particle_distance_mm,
            ))
        };
        let job = Job {
            plan_sha256: args.plan_sha256,
            backend,
            state,
        };
        let result = job.report(self.jobs.len());
        self.jobs.push(job);
        Ok(result)
    }

    fn status(&mut self, args: StatusArgs) -> Result<Value, String> {
        let index = job_index(&args.job_id, self.jobs.len())?;
        let job = &mut self.jobs[index];
        job.refresh();
        Ok(job.report(index))
    }

    fn inspect(&mut self, args: InspectArgs) -> Result<ToolReply, String> {
        let plan = self
            .plans
            .get(&args.plan_sha256)
            .ok_or("Unknown plan_sha256. Run garment_compile first.")?;
        let index = if let Some(id) = args.job_id {
            let index = job_index(&id, self.jobs.len())?;
            if self.jobs[index].plan_sha256 != args.plan_sha256 {
                return Err("This job belongs to a different plan".into());
            }
            Some(index)
        } else {
            self.jobs
                .iter()
                .rposition(|job| job.plan_sha256 == args.plan_sha256)
        };
        let job = index.map(|index| {
            let job = &mut self.jobs[index];
            job.refresh();
            job
        });
        let run = job.as_deref().and_then(|job| match &job.state {
            JobState::Complete(run) => Some(run),
            _ => None,
        });
        let mesh = run
            .map(|r| r.mesh.as_ref())
            .or(plan.mesh.as_deref().ok());
        let mut images = Vec::new();
        let legacy_maps = fit_maps(mesh.zip(run), &mut images);
        let six_channel = run.and_then(|r| run_six_channel_fit_maps(r, &mut images).ok());
        let mut data = json!({
            "plan_sha256": args.plan_sha256,
            "telemetry": {
                "piece_count": plan.graph.pieces.len(),
                "active_seam_count": plan.graph.seam_edges.iter().filter(|s| s.active).count(),
                "mesh_vertex_count": mesh.map(|mesh| mesh.mesh.uv.len()),
                "mesh_triangle_count": mesh.map(|mesh| mesh.mesh.triangles.len()),
                "simulation": run.map(|run| &run.telemetry),
            },
            "fit_maps": legacy_maps,
        });
        if let Some((tel_json, channel_indices)) = six_channel {
            data["atelier_fit_maps"] = json!({
                "contract": atelier_fit_maps::CONTRACT,
                "channels": channel_indices,
                "totals": tel_json["totals"],
                "pieces": tel_json["pieces"],
                "zones": tel_json["zones"],
                "zone_basis": tel_json["zone_basis"],
                "pressure_source": tel_json["pressure_source"],
            });
            let check_val = json!({
                "simulated": true,
                "settling": {
                    "settled": tel_json["totals"]["settled_rms_speed"]
                        .as_f64()
                        .is_some_and(|v| v < 0.05)
                },
                "problems": tel_json["totals"]["visual_artifacts"]
                    .as_array()
                    .map(|arr| arr.iter().filter_map(|v| v.as_str().map(String::from)).collect::<Vec<_>>())
                    .unwrap_or_default(),
                "pose_render": { "verified": run.and_then(|r| r.posture_used.as_ref()).is_some() },
            });
            data["red_zone_off"] = json!(atelier_bridge::build_red_zone_off_report(
                &plan.template,
                Some(&check_val),
            ));
        } else {
            data["red_zone_off"] = json!(atelier_bridge::build_red_zone_off_report(
                &plan.template,
                None,
            ));
        }
        if let Some((job, index)) = job.as_deref().zip(index) {
            data["job"] = job.report(index);
        }
        if args.include_retopo_check.unwrap_or(true) {
            let report = match mesh {
                Some(mesh) => {
                    let (positions, basis) = match run {
                        Some(run) => (&run.state.x, "simulation"),
                        None => (&mesh.initial_state.x, "initial_arrangement"),
                    };
                    let size_mm = args.retopology_quad_size_mm.unwrap_or(DEFAULT_QUAD_MM);
                    retopology_summary(&plan.template, mesh, positions, size_mm, basis)
                }
                None => Err(plan
                    .mesh
                    .as_ref()
                    .err()
                    .cloned()
                    .unwrap_or_else(|| "Mesh unavailable".into())),
            };
            data["retopology"] = report.unwrap_or_else(
                |reason| json!({ "availability": "unavailable", "reason": reason }),
            );
        }
        if args.include_techpack.unwrap_or(false) {
            data["techpack"] = match OpenTechPackExport::from_template(&plan.template) {
                Ok(tp) => json!(tp),
                Err(reason) => json!({ "availability": "unavailable", "reason": reason }),
            };
        }
        Ok(ToolReply {
            data,
            images,
            is_error: false,
        })
    }

    fn plan(&self, digest: &str) -> Result<&Plan, String> {
        self.plans
            .get(digest)
            .ok_or_else(|| "Unknown plan_sha256. Run garment_compile first.".into())
    }
}

fn rpc_error(id: &Value, code: i32, message: &str) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } })
}

fn decode<T: DeserializeOwned>(args: Value) -> Result<T, String> {
    serde_json::from_value(args).map_err(|e| format!("Invalid tool arguments: {e}"))
}

fn job_id(index: usize) -> String {
    format!("sim-{}", index + 1)
}

fn job_index(id: &str, count: usize) -> Result<usize, String> {
    id.strip_prefix("sim-")
        .and_then(|ordinal| ordinal.parse::<usize>().ok())
        .and_then(|ordinal| ordinal.checked_sub(1))
        .filter(|&index| index < count)
        .ok_or_else(|| "Unknown job_id. Run garment_simulate first.".into())
}

pub fn tool_catalog() -> [Value; 5] {
    let tool = |name: &str, description: &str, required: &[&str], properties: Value| {
        json!({
            "name": name,
            "description": description,
            "inputSchema": {
                "type": "object", "properties": properties, "required": required,
                "additionalProperties": false,
            }
        })
    };
    let digest = json!({"type": "string", "pattern": "^[0-9a-f]{64}$"});
    let job = json!({"type": "string", "pattern": "^sim-[1-9][0-9]*$"});
    [
        tool(
            TOOL_NAMES[0],
            "Load a semantic template revision (.json, .fcraft, or .dxf) and run the 2D preflight gates.",
            &["source_path"],
            json!({
                "source_path": {"type": "string"},
                "source_format": {"type": "string", "enum": ["garment_json", "fcraft", "dxf_astm"], "default": "garment_json"},
                "particle_distance_mm": {"type": "number", "minimum": 3.0, "maximum": 500.0, "description": "Optional target mesh edge length in mm (e.g. 5.0)"},
            }),
        ),
        tool(
            TOOL_NAMES[1],
            "Compare stable piece and seam IDs with signed length and ease changes in mm.",
            &["base_plan_sha256", "target_plan_sha256"],
            json!({"base_plan_sha256": digest, "target_plan_sha256": digest}),
        ),
        tool(
            TOOL_NAMES[2],
            "Start a CPU VBD simulation (with optional Asian avatar preset, posture, and particle distance) or prepare an external solver handoff.",
            &["plan_sha256"],
            json!({
                "plan_sha256": digest,
                "backend": {"type": "string", "enum": ["fashion_craft_vbd", "newton_style3d", "nedo_neural"], "default": "fashion_craft_vbd"},
                "steps": {"type": "integer", "minimum": 1, "maximum": MAX_STEPS, "description": "CPU VBD steps", "default": DEFAULT_STEPS},
                "avatar_path": {"type": "string", "description": "Optional local OBJ avatar for CPU VBD, in metres"},
                "avatar_preset": {"type": "string", "enum": ["mannequin", "gbt_1335_160_84a", "gbt_1335_165_88a", "gbt_1335_170_92a", "none"], "description": "Optional built-in avatar preset (defaults to mannequin when avatar_path is omitted)"},
                "posture_id": {"type": "string", "enum": ["a_pose_neutral", "t_pose_calibration", "arms_raised_high", "arms_forward_reach", "arms_crossed_hug", "torso_bend_forward", "seated_90deg", "walk_left_stride", "walk_right_stride", "torso_twist_editorial"], "description": "Optional diagnostic posture applied to built-in Asian presets"},
                "particle_distance_mm": {"type": "number", "minimum": 3.0, "maximum": 500.0, "description": "Target mesh edge length in mm for CPU VBD remeshing or external handoff"},
            }),
        ),
        tool(
            TOOL_NAMES[3],
            "Read a simulation job's current state without waiting.",
            &["job_id"],
            json!({"job_id": job}),
        ),
        tool(
            TOOL_NAMES[4],
            "Read 6-channel Fit Map artifacts, 9-zone numeric telemetry, red-zone-off status, optional retopology, and optional OpenTechPack export.",
            &["plan_sha256"],
            json!({
                "plan_sha256": digest,
                "job_id": job,
                "include_retopo_check": {"type": "boolean", "default": true},
                "retopology_quad_size_mm": {"type": "number", "minimum": 2, "maximum": 500, "default": DEFAULT_QUAD_MM},
                "include_techpack": {"type": "boolean", "default": false},
            }),
        ),
    ]
}

fn piece_states(plan: &Plan) -> BTreeMap<&str, (String, f64)> {
    let fabrics: BTreeMap<_, _> = plan
        .template
        .fabrics
        .iter()
        .map(|fabric| (fabric.id.as_str(), canonical_sha256(fabric)))
        .collect();
    plan.graph
        .pieces
        .iter()
        .zip(&plan.template.panels)
        .map(|(piece, panel)| {
            let fingerprint = canonical_sha256(&(panel, fabrics.get(piece.fabric_id.as_str())));
            (
                piece.piece_id.as_str(),
                (fingerprint, piece.net_perimeter_mm),
            )
        })
        .collect()
}

fn seam_states(plan: &Plan) -> BTreeMap<&str, (String, &crate::atelier_bridge::SeamEdgeNode)> {
    plan.graph
        .seam_edges
        .iter()
        .zip(&plan.template.seams)
        .map(|(edge, seam)| {
            let id = seam.id.as_str();
            let fingerprint = canonical_sha256(&(
                seam,
                edge,
                plan.template.seam_folds.get(id),
                plan.template.seam_zippers.get(id),
                plan.template.seam_strengths.get(id),
                plan.template.seam_tears.get(id),
            ));
            (id, (fingerprint, edge))
        })
        .collect()
}

fn plan_diff(base: &Plan, target: &Plan) -> Value {
    let base_pieces = piece_states(base);
    let target_pieces = piece_states(target);
    let mut affected = BTreeSet::new();
    let mut pieces = Vec::new();
    for id in base_pieces
        .keys()
        .chain(target_pieces.keys())
        .copied()
        .collect::<BTreeSet<_>>()
    {
        let (change, delta) = match (base_pieces.get(id), target_pieces.get(id)) {
            (Some(a), Some(b)) if a != b => ("changed", Some(b.1 - a.1)),
            (None, Some(_)) => ("added", None),
            (Some(_), None) => ("removed", None),
            _ => continue,
        };
        affected.insert(id);
        pieces.push(json!({"piece_id": id, "change": change, "net_perimeter_delta_mm": delta}));
    }

    let base_seams = seam_states(base);
    let target_seams = seam_states(target);
    let mut seams = Vec::new();
    let seam_ids = base_seams
        .keys()
        .chain(target_seams.keys())
        .copied()
        .collect::<BTreeSet<_>>();
    let mut changed_seams = BTreeSet::new();
    for id in seam_ids {
        let (change, delta) = match (base_seams.get(id), target_seams.get(id)) {
            (Some((before, a)), Some((after, b))) if before != after => (
                "changed",
                json!({
                    "arc_length_a_mm": b.arc_length_a_mm - a.arc_length_a_mm,
                    "arc_length_b_mm": b.arc_length_b_mm - a.arc_length_b_mm,
                    "ease_mm": b.ease_mm - a.ease_mm,
                }),
            ),
            (None, Some(_)) => ("added", Value::Null),
            (Some(_), None) => ("removed", Value::Null),
            _ => continue,
        };
        changed_seams.insert(id);
        seams.push(json!({"seam_id": id, "change": change, "delta_mm": delta}));
    }
    for seam in base.template.seams.iter().chain(&target.template.seams) {
        if changed_seams.contains(seam.id.as_str()) {
            affected.extend(seam.references().map(|boundary| boundary.panel.as_str()));
        }
    }
    json!({
        "base_plan_sha256": base.graph.plan_sha256,
        "target_plan_sha256": target.graph.plan_sha256,
        "changed": base.graph.plan_sha256 != target.graph.plan_sha256,
        "piece_changes": pieces,
        "seam_changes": seams,
        "affected_pieces": affected,
    })
}

fn resolve_mcp_avatar(
    avatar_path: Option<&Path>,
    avatar_preset: Option<&str>,
    posture: Option<PostureId>,
) -> Result<(Option<SurfaceMesh>, Option<String>), String> {
    if let Some(path) = avatar_path {
        return Ok((Some(SurfaceMesh::load_obj(path)?), posture.map(|p| p.as_str().into())));
    }
    let preset_id = avatar_preset.unwrap_or("mannequin");
    if preset_id == "none" {
        return Ok((None, None));
    }
    if preset_id == "mannequin" {
        return Ok((
            Some(SurfaceMesh::parse_obj(BUNDLED_MANNEQUIN_OBJ)?),
            posture.map(|p| p.as_str().into()),
        ));
    }
    let preset = atelier_avatars::avatar_preset(preset_id)
        .ok_or_else(|| format!("Unknown avatar_preset '{preset_id}'"))?;
    let (surface, _) = preset.build_posed_surface(posture)?;
    Ok((Some(surface), posture.map(|p| p.as_str().into())))
}

fn simulate_cpu(
    template: GarmentTemplate,
    mesh: Arc<CompiledGarment>,
    avatar_path: Option<&Path>,
    avatar_preset: Option<&str>,
    posture: Option<PostureId>,
    particle_distance_mm: f64,
    steps: u32,
) -> Result<SimulationRun, String> {
    let settings = atelier_bridge::recommended_vbd_settings(particle_distance_mm);
    let workers = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .map_err(|e| e.to_string())?;
    let asian_preset = if avatar_path.is_none() {
        avatar_preset.and_then(atelier_avatars::avatar_preset)
    } else {
        None
    };

    let (avatar, posture_used, state, completed_steps, metrics_summary) =
        if let Some(preset) = asian_preset {
            let target = posture.unwrap_or(PostureId::APoseNeutral);
            let config = atelier_avatars::PostureSimConfig {
                settle_steps: (steps as usize).max(30),
                ..atelier_avatars::PostureSimConfig::default()
            };
            let sim = workers
                .install(|| {
                    atelier_avatars::simulate_posture_on_preset(
                        preset,
                        mesh.clone(),
                        target,
                        &settings,
                        &config,
                    )
                })
                .map_err(|e| agent_headless::name_faces_in(&mesh, &mesh.initial_state.x, &e))?;
            if let Some(reason) = sim.stop_reason {
                return Err(agent_headless::name_faces_in(&mesh, &sim.state.x, &reason));
            }
            let summary = json!({
                "stage1_steps": sim.stage1_steps,
                "transition_steps": sim.transition_steps,
                "relax_steps": sim.relax_steps,
                "mean_displacement_from_a_pose_m": sim.mean_displacement_from_a_pose_m,
                "max_displacement_from_a_pose_m": sim.max_displacement_from_a_pose_m,
            });
            (
                Some(sim.surface),
                Some(target.as_str().to_owned()),
                sim.state,
                sim.total_steps as u32,
                Some(summary),
            )
        } else {
            let (avatar, posture_used) = resolve_mcp_avatar(avatar_path, avatar_preset, posture)?;
            let mut state = mesh.initial_state.clone();
            let metrics = workers
                .install(|| {
                    let mut solver = VbdSolver::new(mesh.clone(), avatar.as_ref(), &state)?;
                    let mut metrics = solver.step(&mut state, &settings, None)?;
                    for _ in 1..steps {
                        metrics = solver.step(&mut state, &settings, None)?;
                    }
                    Ok::<_, String>(metrics)
                })
                .map_err(|e| agent_headless::name_faces_in(&mesh, &state.x, &e))?;
            let summary = json!({
                "max_seam_gap_mm": metrics.max_seam_gap_m * 1000.0,
                "extension_p95_pct": metrics.extension_p95_percent,
                "extension_max_pct": metrics.extension_max_percent,
                "contacts": metrics.contacts,
            });
            (avatar, posture_used, state, steps, Some(summary))
        };
    let mut telemetry = json!({
        "completed_steps": completed_steps,
        "simulated_seconds": state.time,
        "max_speed_m_per_s": state.v.iter().map(|v| v.length()).fold(0.0, f64::max),
        "avatar_used": avatar.is_some(),
        "posture_used": posture_used,
        "particle_distance_mm": particle_distance_mm,
    });
    if let (Some(dst), Some(src)) = (
        telemetry.as_object_mut(),
        metrics_summary.and_then(|v| v.as_object().cloned()),
    ) {
        dst.extend(src);
    }
    Ok(SimulationRun {
        template,
        mesh,
        state,
        avatar,
        posture_used,
        telemetry,
    })
}

fn run_six_channel_fit_maps(
    run: &SimulationRun,
    images: &mut Vec<Content>,
) -> Result<(Value, Value), String> {
    let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
    let collider = run
        .avatar
        .as_ref()
        .map(|s| MeshCollider::new(Arc::new(s.clone()), 500_000.0))
        .transpose()?;
    let settings = agent_headless::editor_settings();
    let pressure = if collider.is_some() {
        FitMapsPressure::FashionCraftOgc(&settings.contact)
    } else {
        FitMapsPressure::Unavailable
    };
    let tel = atelier_fit_maps::write_fit_maps(
        dir.path(),
        FitMapsInput {
            template: &run.template,
            garment: &run.mesh,
            state: &run.state,
            avatar: collider.as_ref(),
            backend: SolverBackend::FashionCraftVbd,
            frame: FitMapsFrame::SuppliedState,
            pressure,
        },
    )?;
    let mut channels = serde_json::Map::new();
    for ch in ["fit", "stress", "strain", "pressure", "collision", "normals"] {
        if let Some(entry) = tel.images.iter().find(|i| i.channel == ch && i.view == "front") {
            let bytes = fs::read(dir.path().join(&entry.png.file)).map_err(|e| e.to_string())?;
            let content_index = images.len() + 1;
            images.push(Content::Image {
                data: agent::base64(&bytes),
                mime_type: "image/png".to_owned(),
            });
            channels.insert(
                ch.to_owned(),
                json!({
                    "file": entry.png.file,
                    "sha256": entry.png.sha256,
                    "content_index": content_index,
                }),
            );
        }
    }
    let sheet_bytes = fs::read(dir.path().join(&tel.contact_sheet.file)).map_err(|e| e.to_string())?;
    let sheet_index = images.len() + 1;
    images.push(Content::Image {
        data: agent::base64(&sheet_bytes),
        mime_type: "image/png".to_owned(),
    });
    channels.insert(
        "contact_sheet".to_owned(),
        json!({
            "file": tel.contact_sheet.file,
            "sha256": tel.contact_sheet.sha256,
            "content_index": sheet_index,
        }),
    );
    Ok((serde_json::to_value(&tel).map_err(|e| e.to_string())?, Value::Object(channels)))
}

fn fit_maps(frame: Option<(&CompiledGarment, &SimulationRun)>, images: &mut Vec<Content>) -> Value {
    let unavailable = |reason: &str| json!({"availability": "unavailable", "reason": reason});
    let Some((mesh, run)) = frame else {
        let slot = unavailable("No completed local simulation frame for this inspection");
        return json!({"strain": slot, "stress": slot, "pressure": slot});
    };
    let state = &run.state;
    let mut strain = Vec::with_capacity(mesh.mesh.triangles.len());
    let mut tension = Vec::with_capacity(mesh.mesh.triangles.len());
    for triangle in &mesh.mesh.triangles {
        let material = &mesh.materials[triangle.material];
        let [warp, weft] = crate::energy::stretches(&state.x, triangle, material);
        let vertices = triangle.vertices.map(|i| state.x[i]);
        let warp_extension = warp - 1.0;
        let weft_extension = weft - 1.0;
        strain.push((
            vertices,
            100.0 * warp_extension.abs().max(weft_extension.abs()),
        ));
        tension.push((
            vertices,
            (material.warp * warp_extension)
                .max(material.weft * weft_extension)
                .max(0.0),
        ));
    }
    let strain = render_fit_map("Absolute axial strain", "%", &strain, images);
    let stress = render_fit_map("Estimated axial tension", "N/m", &tension, images);
    let pressure = match &run.avatar {
        Some(avatar) => {
            let settings = agent_headless::editor_settings();
            match crate::body_comfort::static_pressure(mesh, &state.x, avatar, &settings.contact) {
                Ok((pressure, _)) => {
                    let values: Vec<_> = avatar
                        .triangles
                        .iter()
                        .map(|triangle| {
                            let vertices = triangle.map(|i| avatar.vertices[i]);
                            let average_pa =
                                triangle.iter().map(|&i| pressure[i]).sum::<f64>() / 3.0;
                            (vertices, average_pa / 1000.0)
                        })
                        .collect();
                    render_fit_map("Avatar contact pressure", "kPa", &values, images)
                }
                Err(error) => unavailable(&error),
            }
        }
        None => unavailable("No avatar was used for this simulation"),
    };
    json!({"strain": strain, "stress": stress, "pressure": pressure})
}

fn render_fit_map(
    name: &str,
    unit: &str,
    values: &[([DVec3; 3], f64)],
    images: &mut Vec<Content>,
) -> Value {
    let low = [43_u8, 97, 185];
    let high = [210_u8, 46, 31];
    let max = values.iter().map(|(_, value)| *value).fold(0.0, f64::max);
    let triangles: Vec<_> = values
        .iter()
        .map(|&(p, value)| {
            let t = if max > 0.0 { value / max } else { 0.0 };
            let rgb = std::array::from_fn(|i| {
                let start = f64::from(low[i]);
                (start + (f64::from(high[i]) - start) * t).round() as u8
            });
            raster::Tri { p, rgb }
        })
        .collect();
    let frame = raster::Frame {
        yaw_degrees: 35.0,
        pitch_degrees: 10.0,
        width: 320,
        height: 400,
    };
    let png = match raster::png(&triangles, &frame) {
        Ok(png) => png,
        Err(error) => return json!({"availability": "unavailable", "reason": error}),
    };
    // Index zero in the MCP result is the text fallback for the structured payload.
    let content_index = images.len() + 1;
    images.push(Content::Image {
        data: agent::base64(&png),
        mime_type: "image/png".into(),
    });
    json!({
        "availability": "available",
        "name": name,
        "media_type": "image/png",
        "content_index": content_index,
        "view": {"yaw_degrees": frame.yaw_degrees, "pitch_degrees": frame.pitch_degrees},
        "legend": {"unit": unit, "min": 0.0, "max": max, "low_rgb": low, "high_rgb": high},
    })
}

fn retopology_summary(
    template: &GarmentTemplate,
    mesh: &CompiledGarment,
    x: &[DVec3],
    size_mm: f64,
    basis: &str,
) -> Result<Value, String> {
    if !(2.0..=500.0).contains(&size_mm) {
        return Err("Retopologize with quads of 2 to 500 mm".into());
    }
    let size_m = size_mm / 1000.0;
    // The remesher scans source triangles for each grain-grid sample.
    let grid_work: f64 = mesh
        .panels
        .iter()
        .map(|panel| {
            let (lo, hi) = mesh.mesh.uv[panel.vertices.clone()].iter().fold(
                (DVec2::splat(f64::INFINITY), DVec2::splat(f64::NEG_INFINITY)),
                |(lo, hi), &p| (lo.min(p), hi.max(p)),
            );
            let span = hi - lo;
            let (sin, cos) = mesh.materials[panel.material]
                .grain_degrees
                .to_radians()
                .sin_cos();
            let extents = DVec2::new(
                span.x * cos.abs() + span.y * sin.abs(),
                span.x * sin.abs() + span.y * cos.abs(),
            );
            let grid = (extents / size_m).ceil() + DVec2::splat(3.0);
            grid.x * grid.y * panel.triangles.len() as f64
        })
        .sum();
    if grid_work > 100_000_000.0 {
        return Err(
            "Retopology grid is too dense for inspection. Request a larger quad size.".into(),
        );
    }
    let faces = crate::gltf_export::front_triangles(template, mesh);
    let retopo =
        crate::retopology::retopologize(mesh, &faces, size_m, &vec![true; mesh.panels.len()])?;
    let positions = retopo.sample(x);
    let mut triangle_count = 0;
    let mut quad_count = 0;
    let mut degenerate_faces = 0;
    let mut boundary_edges = 0;
    let mut non_manifold_edges = 0;
    let mut pieces = Vec::new();
    for (panel, piece) in mesh.panels.iter().zip(&retopo.pieces) {
        let mut edge_uses = BTreeMap::<[usize; 2], usize>::new();
        let mut piece_triangles = 0;
        let mut piece_quads = 0;
        let mut piece_degenerate = 0;
        for face in &piece.faces {
            piece_triangles += usize::from(face.len() == 3);
            piece_quads += usize::from(face.len() == 4);
            let degenerate = face[1..].windows(2).any(|pair| {
                crate::ogc::initial_face_is_degenerate(
                    positions[face[0]],
                    positions[pair[0]],
                    positions[pair[1]],
                )
            });
            piece_degenerate += usize::from(degenerate);
            for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
                *edge_uses.entry([a.min(b), a.max(b)]).or_default() += 1;
            }
        }
        let piece_boundary = edge_uses.values().filter(|&&uses| uses == 1).count();
        let piece_non_manifold = edge_uses.values().filter(|&&uses| uses > 2).count();
        triangle_count += piece_triangles;
        quad_count += piece_quads;
        degenerate_faces += piece_degenerate;
        boundary_edges += piece_boundary;
        non_manifold_edges += piece_non_manifold;
        pieces.push(json!({
            "piece_id": panel.id,
            "vertex_count": piece.vertices.len(),
            "triangle_count": piece_triangles,
            "quad_count": piece_quads,
            "degenerate_face_count": piece_degenerate,
            "boundary_edge_count": piece_boundary,
            "non_manifold_edge_count": piece_non_manifold,
        }));
    }
    Ok(json!({
        "availability": "available",
        "geometry_basis": basis,
        "quad_size_mm": size_mm,
        "source_triangle_count": faces.len(),
        "vertex_count": retopo.points.len(),
        "triangle_count": triangle_count,
        "quad_count": quad_count,
        "degenerate_face_count": degenerate_faces,
        "boundary_edge_count": boundary_edges,
        "non_manifold_edge_count": non_manifold_edges,
        "pieces": pieces,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs,
        io::Cursor,
        time::{Duration, Instant},
    };

    fn template() -> GarmentTemplate {
        serde_json::from_str(include_str!("../examples/templates/two-panel.json")).unwrap()
    }

    fn workdir() -> tempfile::TempDir {
        tempfile::tempdir_in(env!("CARGO_MANIFEST_DIR")).unwrap()
    }

    fn separated_avatar(dir: &Path) -> PathBuf {
        // A separated synthetic triangle yields a zero-pressure control.
        let path = dir.join("avatar.obj");
        fs::write(&path, "v 10 0 0\nv 10 1 0\nv 10 0 1\nf 1 2 3\n").unwrap();
        path
    }

    fn write_template(dir: &Path, name: &str, template: &GarmentTemplate) -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, serde_json::to_vec(template).unwrap()).unwrap();
        path
    }

    fn call(server: &mut AtelierMcp, name: &str, args: Value) -> Value {
        let reply = server
            .dispatch(&json!({
                "jsonrpc": "2.0", "id": "test", "method": "tools/call",
                "params": {"name": name, "arguments": args},
            }))
            .unwrap();
        assert_eq!(reply["id"], "test");
        assert!(reply.get("error").is_none(), "{reply}");
        reply["result"].clone()
    }

    fn compile(server: &mut AtelierMcp, path: &Path) -> Value {
        call(server, "garment_compile", json!({"source_path": path}))
    }

    #[test]
    fn initialize_and_list_expose_exactly_five_index_free_schemas() {
        let mut server = AtelierMcp::default();
        let messages = [
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":agent::MCP_VERSION}}),
            json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
            json!({"jsonrpc":"2.0","id":2,"method":"tools/list"}),
        ].map(|message| message.to_string()).join("\n");
        let mut output = Vec::new();
        server.serve(Cursor::new(messages), &mut output).unwrap();
        let responses: Vec<Value> = std::str::from_utf8(&output)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(responses.len(), 2);
        assert_eq!(responses[0]["id"], 1);
        assert_eq!(
            responses[0]["result"]["protocolVersion"],
            agent::MCP_VERSION
        );
        assert_eq!(
            responses[0]["result"]["capabilities"],
            json!({"tools":{"listChanged": false}})
        );
        assert_eq!(responses[1]["id"], 2);
        let tools = responses[1]["result"]["tools"].as_array().unwrap();
        assert_eq!(
            tools
                .iter()
                .map(|t| t["name"].as_str().unwrap())
                .collect::<Vec<_>>(),
            TOOL_NAMES
        );
        for tool in tools {
            let schema = &tool["inputSchema"];
            assert_eq!(schema["type"], "object");
            assert_eq!(schema["additionalProperties"], false);
            assert!(!schema.to_string().contains("point_index"));
            assert!(!schema.to_string().contains("vertex_id"));
        }
    }

    #[test]
    fn json_rpc_reports_errors_and_rejects_unknown_fields() {
        let mut server = AtelierMcp::default();
        assert_eq!(server.handle_line("{").unwrap()["error"]["code"], -32700);
        assert_eq!(server.handle_line("[]").unwrap()["error"]["code"], -32600);
        assert_eq!(
            server
                .handle_line(r#"{"jsonrpc":"1.0","id":7,"method":"ping"}"#)
                .unwrap()["error"]["code"],
            -32600
        );
        assert_eq!(
            server
                .handle_line(
                    r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"other"}}"#
                )
                .unwrap()["error"]["code"],
            -32602
        );
        assert_eq!(
            server
                .handle_line(r#"{"jsonrpc":"2.0","id":7,"method":"other"}"#)
                .unwrap()["error"]["code"],
            -32601
        );
        for field in ["point_index", "vertex_id"] {
            let result = call(
                &mut server,
                "garment_compile",
                json!({"source_path":"unused.json", (field):0}),
            );
            assert_eq!(result["isError"], true);
            assert!(
                result["structuredContent"]["error"]
                    .as_str()
                    .unwrap()
                    .contains("unknown field")
            );
        }
    }

    #[test]
    fn compile_reuses_drc_and_diff_reports_measured_semantic_changes() {
        let dir = workdir();
        let mut server = AtelierMcp::default();
        let mut pattern = template();
        let first = compile(
            &mut server,
            &write_template(dir.path(), "base.json", &pattern),
        );
        assert_eq!(first["isError"], false);
        let base = &first["structuredContent"];
        assert_eq!(base["ready_to_simulate"], true);
        assert_eq!(base["drc"]["plan_sha256"], base["plan_sha256"]);
        assert_eq!(base["drc"]["raw_vertex_indices_exposed"], 0);
        assert!(base.get("fabric_preflight").is_none());

        pattern.panels[1].pattern.height += 0.015;
        let second = compile(
            &mut server,
            &write_template(dir.path(), "target.json", &pattern),
        );
        assert_eq!(second["isError"], true);
        let target = &second["structuredContent"];
        assert_eq!(target["ready_to_simulate"], false);
        assert_eq!(
            target["drc"]["issues"][0]["code"],
            "drc_seam_length_mismatch"
        );
        let result = call(
            &mut server,
            "garment_diff",
            json!({
                "base_plan_sha256": base["plan_sha256"],
                "target_plan_sha256": target["plan_sha256"],
            }),
        );
        let diff = &result["structuredContent"];
        assert_eq!(result["isError"], false);
        assert_eq!(diff["piece_changes"][0]["piece_id"], "right");
        assert_eq!(diff["seam_changes"][0]["seam_id"], "centre-seam");
        assert_eq!(diff["seam_changes"][0]["delta_mm"]["arc_length_b_mm"], 15.0);
        assert_eq!(diff["seam_changes"][0]["delta_mm"]["ease_mm"], 15.0);
        assert_eq!(diff["affected_pieces"], json!(["left", "right"]));
        let blocked = call(
            &mut server,
            "garment_simulate",
            json!({"plan_sha256": target["plan_sha256"]}),
        );
        assert_eq!(blocked["isError"], true);

        let mut close = template();
        close.panels[1].pattern.height += 0.001;
        let result = compile(
            &mut server,
            &write_template(dir.path(), "near.json", &close),
        );
        let data = &result["structuredContent"];
        assert_eq!(data["drc"]["ok"], true);
        assert_eq!(data["ready_to_simulate"], false);
        assert!(
            data["mesh_unavailable_reason"]
                .as_str()
                .unwrap()
                .contains("unequal lengths")
        );
        let inspect = call(
            &mut server,
            "garment_inspect",
            json!({"plan_sha256": data["plan_sha256"]}),
        );
        assert_eq!(
            inspect["structuredContent"]["retopology"]["availability"],
            "unavailable"
        );
    }

    #[test]
    fn compile_loads_native_archive_template() {
        let dir = workdir();
        let mut project = crate::fitting::FittingProject::empty(separated_avatar(dir.path()));
        project.template = template();
        let path = dir.path().join("pattern.fcraft");
        crate::fcraft::save(&project, &path).unwrap();
        let result = call(
            &mut AtelierMcp::default(),
            "garment_compile",
            json!({
                "source_path": path,
                "source_format": "fcraft",
            }),
        );
        assert_eq!(result["isError"], false, "{result}");
        assert_eq!(
            result["structuredContent"]["plan_sha256"],
            canonical_sha256(&project.template)
        );
    }

    #[test]
    fn company_preflight_blocks_unverified_used_fabrics_without_exposing_archive() {
        let dir = workdir();
        let mut pattern = template();
        let tag_fabric = |pattern: &mut GarmentTemplate, sku: &str| {
            pattern.fabrics[0].id = sku.to_owned();
            for panel in &mut pattern.panels {
                panel.fabric = sku.to_owned();
            }
        };
        tag_fabric(&mut pattern, "SYN-MISSING");
        let mut disabled = AtelierMcp::default();
        let path = write_template(dir.path(), "missing.json", &pattern);
        assert_eq!(compile(&mut disabled, &path)["isError"], false);

        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sample_company_plugin.json");
        let mut enabled = AtelierMcp::new(CompanyPluginConfig::load_from_path(fixture).unwrap());
        let response = compile(&mut enabled, &path);
        let rejected = &response["structuredContent"];
        assert_eq!(response["isError"], true);
        assert_eq!(rejected["drc"]["ok"], true);
        assert_eq!(rejected["ready_to_simulate"], false);
        assert_eq!(
            rejected["fabric_preflight"]["issues"][0]["problems"],
            json!(["unverified", "missing_warp", "missing_weft"])
        );
        let blocked = call(
            &mut enabled,
            "garment_simulate",
            json!({"plan_sha256": rejected["plan_sha256"]}),
        );
        assert_eq!(blocked["isError"], true);
        assert!(!response.to_string().contains("Synthetic archived swatch"));

        tag_fabric(&mut pattern, "SYN-KNIT");
        let path = write_template(dir.path(), "verified.json", &pattern);
        let result = compile(&mut enabled, &path);
        assert_eq!(result["isError"], false);
        assert_eq!(
            result["structuredContent"]["fabric_preflight"]["issues"],
            json!([])
        );
    }

    #[test]
    fn simulate_status_and_inspect_report_cpu_evidence() {
        let dir = workdir();
        let mut server = AtelierMcp::default();
        let path = write_template(dir.path(), "base.json", &template());
        let compiled = compile(&mut server, &path);
        assert_eq!(compiled["isError"], false);
        let digest = &compiled["structuredContent"]["plan_sha256"];

        let initial = call(
            &mut server,
            "garment_inspect",
            json!({
                "plan_sha256": digest, "retopology_quad_size_mm": 100.0,
            }),
        );
        let evidence = &initial["structuredContent"];
        assert_eq!(
            evidence["fit_maps"]["strain"]["availability"],
            "unavailable"
        );
        assert_eq!(
            evidence["retopology"]["geometry_basis"],
            "initial_arrangement"
        );
        assert_eq!(evidence["retopology"]["pieces"][0]["piece_id"], "left");
        assert_eq!(evidence["retopology"]["non_manifold_edge_count"], 0);
        assert!(evidence["retopology"]["quad_count"].as_u64().unwrap() > 0);

        let avatar = separated_avatar(dir.path());
        let submitted = call(
            &mut server,
            "garment_simulate",
            json!({
                "plan_sha256": digest, "backend": "fashion_craft_vbd", "steps": 2, "avatar_path": avatar,
            }),
        );
        let submitted = &submitted["structuredContent"];
        assert_eq!(submitted["state"], "running");
        let job = &submitted["job_id"];
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            let status = call(&mut server, "garment_status", json!({"job_id": job}));
            let status = &status["structuredContent"];
            if status["state"] == "completed" {
                assert_eq!(status["telemetry"]["completed_steps"], 2);
                assert!(status["telemetry"]["simulated_seconds"].as_f64().unwrap() > 0.0);
                assert!(status["telemetry"]["max_seam_gap_mm"].as_f64().unwrap() > 0.0);
                break;
            }
            assert_eq!(status["state"], "running", "{status}");
            assert!(Instant::now() < deadline, "CPU smoke simulation timed out");
            thread::sleep(Duration::from_millis(5));
        }

        let inspect = call(
            &mut server,
            "garment_inspect",
            json!({
                "plan_sha256": digest, "job_id": job, "retopology_quad_size_mm": 100.0,
            }),
        );
        let evidence = &inspect["structuredContent"];
        assert_eq!(evidence["job"]["state"], "completed");
        assert_eq!(evidence["telemetry"]["simulation"]["completed_steps"], 2);
        assert_eq!(evidence["retopology"]["geometry_basis"], "simulation");
        assert_eq!(evidence["retopology"]["degenerate_face_count"], 0);
        for (name, unit) in [("strain", "%"), ("stress", "N/m"), ("pressure", "kPa")] {
            let map = &evidence["fit_maps"][name];
            assert_eq!(map["legend"]["unit"], unit);
            let index = map["content_index"].as_u64().unwrap() as usize;
            assert_eq!(inspect["content"][index]["mimeType"], "image/png");
            let bytes =
                agent::unbase64(inspect["content"][index]["data"].as_str().unwrap()).unwrap();
            let image = image::load_from_memory(&bytes).unwrap();
            assert_eq!([image.width(), image.height()], [320, 400]);
        }
        assert_eq!(evidence["fit_maps"]["pressure"]["legend"]["max"], 0.0);
        assert!(evidence.get("verdict").is_none());
    }

    #[test]
    fn external_handoff_status_never_claims_a_drape() {
        let dir = workdir();
        let mut server = AtelierMcp::default();
        let path = write_template(dir.path(), "base.json", &template());
        let compiled = compile(&mut server, &path);
        let digest = &compiled["structuredContent"]["plan_sha256"];
        let submitted = call(
            &mut server,
            "garment_simulate",
            json!({
                "plan_sha256": digest, "backend": "nedo_neural", "particle_distance_mm": 7.0,
            }),
        );
        let id = &submitted["structuredContent"]["job_id"];
        let status = call(&mut server, "garment_status", json!({"job_id":id}));
        assert_eq!(status["structuredContent"]["state"], "handoff_ready");
        assert_eq!(
            status["structuredContent"]["handoff"]["particle_distance_mm"],
            7.0
        );
        let inspect = call(
            &mut server,
            "garment_inspect",
            json!({
                "plan_sha256": digest, "job_id": id, "include_retopo_check": false,
            }),
        );
        let evidence = &inspect["structuredContent"];
        assert_eq!(
            evidence["fit_maps"]["pressure"]["availability"],
            "unavailable"
        );
        assert!(evidence.get("retopology").is_none());
        assert!(evidence["telemetry"]["simulation"].is_null());
    }

    #[test]
    fn mcp_supports_6ch_inspect_techpack_persistence_and_cpu_particle_distance() {
        let dir = workdir();
        let state_dir = dir.path().join("mcp_state");
        let path = write_template(dir.path(), "base.json", &template());
        let mut server =
            AtelierMcp::with_state_dir(CompanyPluginConfig::default(), Some(state_dir.clone()))
                .unwrap();
        let compiled = call(
            &mut server,
            "garment_compile",
            json!({ "source_path": path, "particle_distance_mm": 50.0 }),
        );
        assert_eq!(compiled["isError"], false, "{compiled}");
        let digest = compiled["structuredContent"]["plan_sha256"]
            .as_str()
            .unwrap()
            .to_string();
        assert_eq!(compiled["structuredContent"]["persisted"], true);

        // Restart MCP against the same state_dir -> plan survives!
        let mut restarted =
            AtelierMcp::with_state_dir(CompanyPluginConfig::default(), Some(state_dir)).unwrap();
        let avatar = separated_avatar(dir.path());
        let submitted = call(
            &mut restarted,
            "garment_simulate",
            json!({
                "plan_sha256": digest,
                "backend": "fashion_craft_vbd",
                "steps": 2,
                "avatar_path": avatar,
                "particle_distance_mm": 50.0,
            }),
        );
        assert_eq!(submitted["isError"], false, "{submitted}");
        let job = submitted["structuredContent"]["job_id"]
            .as_str()
            .unwrap()
            .to_string();
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            let status = call(&mut restarted, "garment_status", json!({"job_id": job}));
            let st = &status["structuredContent"];
            if st["state"] == "completed" {
                assert_eq!(st["telemetry"]["avatar_used"], true);
                break;
            }
            assert_eq!(st["state"], "running", "{st}");
            assert!(Instant::now() < deadline, "MCP persistence sim timed out");
            thread::sleep(Duration::from_millis(10));
        }

        let inspect = call(
            &mut restarted,
            "garment_inspect",
            json!({
                "plan_sha256": digest,
                "job_id": job,
                "include_techpack": true,
            }),
        );
        let ev = &inspect["structuredContent"];
        for ch in ["fit", "stress", "strain", "pressure", "collision", "normals", "contact_sheet"] {
            assert!(
                ev["atelier_fit_maps"]["channels"].get(ch).is_some(),
                "missing 6ch MCP map {ch}"
            );
        }
        assert!(ev.get("red_zone_off").is_some());
        assert!(ev["techpack"]["pomMeasurements"].is_array());
        assert!(ev["techpack"]["colorways"].is_array());
    }
}
