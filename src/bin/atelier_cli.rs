//! Headless Atelier garments, seam checks and fit evidence.
use clap::{Parser, Subcommand, ValueEnum};
use fashioncraft::{
    atelier_bridge::{export_seam_edge_graph, export_solver_handoff, run_2d_drc_gate},
    atelier_fit_maps::{self, FitMapsFrame, FitMapsInput, FitMapsPressure, SolverBackend},
    atelier_mcp::AtelierMcp,
    atelier_plugins::CompanyPluginConfig,
    avatar::{MeshCollider, SurfaceMesh},
    garment::{CompiledGarment, GarmentTemplate, presets},
    model::State,
    vbd::{VbdSettings, VbdSolver},
};
use serde::Serialize;
use std::{
    io,
    path::{Path, PathBuf},
    process::ExitCode,
    sync::Arc,
};

const SUBDIVISIONS: u32 = 1;
const PREVIEW_STEPS: usize = 30;
const MANNEQUIN: &str = include_str!("../../assets/makehuman/mannequin.obj");

#[derive(Parser)]
#[command(
    name = "atelier-cli",
    about = "Export garment construction and headless 3D fit evidence"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Print the preset's seam graph as JSON.
    SeamGraph {
        #[arg(long, value_enum, default_value_t = Preset::Tshirt)]
        preset: Preset,
    },
    /// Print the preset's 2D design-rule check as JSON.
    Drc {
        #[arg(long, value_enum, default_value_t = Preset::Tshirt)]
        preset: Preset,
    },
    /// Write PNGs and numeric telemetry. VBD samples a short CPU preview.
    /// Newton and NeDO selections map the initial placement for handoff.
    FitMaps {
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long, value_enum, default_value_t = Preset::Tshirt)]
        preset: Preset,
        #[arg(long, value_enum, default_value_t = Backend::FashionCraftVbd)]
        backend: Backend,
    },
    /// Print the preset's solver handoff metadata as JSON.
    SolverHandoff {
        #[arg(long, value_enum)]
        backend: Backend,
        #[arg(long, value_enum, default_value_t = Preset::Tshirt)]
        preset: Preset,
    },
    /// Serve the 5-tool index-free Atelier MCP dispatcher over JSON-RPC 2.0 stdio.
    Mcp {
        /// Optional path to a company-only fabric/naming plugin JSON (disabled by default).
        #[arg(long)]
        company_plugin: Option<PathBuf>,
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
            Self::Tshirt => presets::tshirt(&Default::default(), SUBDIVISIONS),
            Self::Skirt => presets::skirt(&Default::default(), SUBDIVISIONS),
            Self::Dress => presets::dress(&Default::default(), SUBDIVISIONS),
            Self::Shirt => presets::shirt(&Default::default(), SUBDIVISIONS),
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

fn print_json(value: &impl Serialize) -> Result<(), String> {
    use io::Write;
    let mut stdout = io::stdout().lock();
    serde_json::to_writer_pretty(&mut stdout, value).map_err(|e| e.to_string())?;
    writeln!(stdout).map_err(|e| e.to_string())
}

fn vbd_preview(
    garment: Arc<CompiledGarment>,
    avatar: &SurfaceMesh,
    state: &mut State,
    settings: &VbdSettings,
) -> FitMapsFrame {
    let mut steps_accepted = 0;
    let run = || -> Result<(), String> {
        let mut solver = VbdSolver::new(garment, Some(avatar), state)?;
        for _ in 0..PREVIEW_STEPS {
            solver.step(state, settings, None)?;
            steps_accepted += 1;
        }
        Ok(())
    };
    let stop_reason = run().err();
    FitMapsFrame::VbdPreview {
        steps_requested: PREVIEW_STEPS,
        steps_accepted,
        dt_s: settings.dt,
        iterations: settings.iterations,
        stop_reason,
    }
}

fn fit_maps(
    out_dir: &Path,
    template: &GarmentTemplate,
    backend: SolverBackend,
) -> Result<(), String> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build_global()
        .map_err(|e| e.to_string())?;
    let garment = Arc::new(template.compile()?);
    let avatar = MeshCollider::new(Arc::new(SurfaceMesh::parse_obj(MANNEQUIN)?), 500_000.)?;
    let mut state = garment.initial_state.clone();
    let settings = VbdSettings {
        dt: 1. / 60.,
        ..VbdSettings::default()
    };
    let (frame, pressure) = if backend == SolverBackend::FashionCraftVbd {
        let frame = vbd_preview(garment.clone(), &avatar.surface, &mut state, &settings);
        (frame, FitMapsPressure::FashionCraftOgc(&settings.contact))
    } else {
        (FitMapsFrame::InitialPlacement, FitMapsPressure::Unavailable)
    };
    let telemetry = atelier_fit_maps::write_fit_maps(
        out_dir,
        FitMapsInput {
            template,
            garment: &garment,
            state: &state,
            avatar: Some(&avatar),
            backend,
            frame,
            pressure,
        },
    )?;
    print_json(&serde_json::json!({
        "backend": telemetry.backend,
        "frame": telemetry.frame,
        "time_s": telemetry.time_s,
        "image_count": telemetry.images.len() + 1,
        "telemetry": out_dir.join(atelier_fit_maps::TELEMETRY_FILE),
        "contact_sheet": out_dir.join(&telemetry.contact_sheet.file),
    }))
}

fn run(command: Command) -> Result<(), String> {
    match command {
        Command::SeamGraph { preset } => print_json(&export_seam_edge_graph(&preset.template()?)),
        Command::Drc { preset } => print_json(&run_2d_drc_gate(&preset.template()?, None)),
        Command::FitMaps {
            out_dir,
            preset,
            backend,
        } => fit_maps(&out_dir, &preset.template()?, backend.solver()),
        Command::SolverHandoff { backend, preset } => print_json(&export_solver_handoff(
            &preset.template()?,
            backend.solver(),
            backend.target_device(),
            100. / f64::from(2_u32.pow(SUBDIVISIONS)),
        )),
        Command::Mcp { company_plugin } => {
            let mut mcp = match company_plugin {
                Some(path) => AtelierMcp::new(CompanyPluginConfig::load_from_path(&path)?),
                None => AtelierMcp::from_env()?,
            };
            let stdin = io::stdin();
            let stdout = io::stdout();
            mcp.serve(stdin.lock(), stdout.lock())
                .map_err(|e| e.to_string())
        }
    }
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
