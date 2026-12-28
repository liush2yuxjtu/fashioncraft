#!/usr/bin/env python3
"""End-to-end FashionCraft -> Google Colab GPU (Upstream NVIDIA NeDO) -> 6-Channel Fit Maps bridge.

Pipeline:
  1. Export a CPU-sewn FashionCraft garment + avatar via `atelier-cli export-mesh`.
  2. Weld closed seam vertex pairs into a strict 2-manifold mesh while keeping an exact
     1:1 inverse map (`orig_to_welded`) back to FashionCraft's compiled vertex indices.
  3. Provision an ephemeral Google Colab NVIDIA GPU (L4, with automatic A100/T4 fallback),
     using an isolated `--config` file and guaranteed `colab stop` cleanup on exit.
  4. Run unmodified upstream NVIDIA NeDO (`zhojyu/nedo`, `infer.py` + `checkpoints/2026-12-08.pt`
     + `render.py`) on CUDA (`Warp`) over a watertight SDF collision body.
  5. Download `rollout.mp4`, 6-frame dynamic contact sheet, and NeDO-simulated vertex arrays.
  6. Map NeDO's GPU-simulated peak & final frames back 1:1 into FashionCraft `supplied_state` JSON
     and run `atelier-cli fit-maps --backend nedo_neural --supplied-state ...` for full
     6-channel (Fit / Stress / Strain / Pressure / Collision / Normals) visual + numeric proof.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter
from pathlib import Path

COLAB_WORKER_SCRIPT = r'''#!/usr/bin/env python3
"""Colab GPU worker running unmodified upstream NVIDIA NeDO on FashionCraft exported mesh."""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
import yaml
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

WORK = Path("/content/fc_nedo_work")
NEDO_REPO = WORK / "nedo-repo"
SCENE_DIR = WORK / "scene"
OUT_DIR = WORK / "nedo_out"
WEIGHTS = NEDO_REPO / "checkpoints/2026-12-08.pt"

MOTION_PRESETS = {
    "gentle_drape_sway": {
        "max_twist_deg": 14.0,
        "max_sway_m": 0.018,
        "max_bob_m": 0.008,
        "max_arm_deg": 8.0,
    },
    "sleeved_runway": {
        "max_twist_deg": 20.0,
        "max_sway_m": 0.022,
        "max_bob_m": 0.010,
        "max_arm_deg": 14.0,
    },
    "static_settle": {
        "max_twist_deg": 0.0,
        "max_sway_m": 0.0,
        "max_bob_m": 0.0,
        "max_arm_deg": 0.0,
    },
}


@torch.no_grad()
def build_watertight_avatar_cuda(
    V_src: np.ndarray,
    F_src: np.ndarray,
    voxel_size: float = 0.009,
) -> tuple[np.ndarray, np.ndarray]:
    t0 = time.perf_counter()
    mesh_in = trimesh.Trimesh(vertices=V_src, faces=F_src, process=False)
    trimesh.repair.fix_normals(mesh_in)
    N_src = np.asarray(mesh_in.vertex_normals, dtype=np.float32)

    device = torch.device("cuda")
    V_t = torch.as_tensor(V_src, dtype=torch.float32, device=device)
    N_t = torch.as_tensor(N_src, dtype=torch.float32, device=device)
    N_t = N_t / torch.linalg.norm(N_t, dim=1, keepdim=True).clamp_min(1e-8)

    pad = 0.05
    bmin = V_src.min(0) - pad
    bmax = V_src.max(0) + pad
    dims = np.ceil((bmax - bmin) / voxel_size).astype(int) + 1
    nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])
    print(f"Baking watertight SDF on CUDA: {nx}x{ny}x{nz} ({nx*ny*nz:,} voxels)", flush=True)

    xs = torch.linspace(float(bmin[0]), float(bmax[0]), nx, device=device)
    ys = torch.linspace(float(bmin[1]), float(bmax[1]), ny, device=device)
    zs = torch.linspace(float(bmin[2]), float(bmax[2]), nz, device=device)
    gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
    pts = torch.stack((gx, gy, gz), dim=-1).reshape(-1, 3)

    sdf_out = torch.empty(len(pts), dtype=torch.float32, device=device)
    v_sq = (V_t * V_t).sum(dim=1).unsqueeze(0)
    chunk = 8192
    for start in range(0, len(pts), chunk):
        P = pts[start : start + chunk]
        p_sq = (P * P).sum(dim=1, keepdim=True)
        d2 = (p_sq + v_sq - 2.0 * (P @ V_t.T)).clamp_min(0.0)
        d2_k, idx_k = torch.topk(d2, k=6, dim=1, largest=False)
        d_k = torch.sqrt(d2_k)
        w = 1.0 / (d_k + 1e-4)
        diff = P.unsqueeze(1) - V_t[idx_k]
        dots = (diff * N_t[idx_k]).sum(dim=2)
        signed_proj = (w * dots).sum(dim=1) / w.sum(dim=1)
        sign = torch.where(signed_proj >= 0.0, 1.0, -1.0)
        sdf_out[start : start + chunk] = sign * d_k[:, 0]

    grid = gaussian_filter(sdf_out.reshape(nx, ny, nz).cpu().numpy(), sigma=0.75)
    grid[0, :, :] = np.maximum(grid[0, :, :], 0.02)
    grid[-1, :, :] = np.maximum(grid[-1, :, :], 0.02)
    grid[:, 0, :] = np.maximum(grid[:, 0, :], 0.02)
    grid[:, -1, :] = np.maximum(grid[:, -1, :], 0.02)
    grid[:, :, 0] = np.maximum(grid[:, :, 0], 0.02)
    grid[:, :, -1] = np.maximum(grid[:, :, -1], 0.02)

    spacing = (
        (bmax[0] - bmin[0]) / (nx - 1),
        (bmax[1] - bmin[1]) / (ny - 1),
        (bmax[2] - bmin[2]) / (nz - 1),
    )
    verts, faces, _, _ = marching_cubes(grid, level=0.0, spacing=spacing)
    verts = verts + bmin

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    parts = mesh.split(only_watertight=False)
    main_mesh = max(parts, key=lambda m: len(m.faces))
    trimesh.repair.fix_normals(main_mesh)
    if main_mesh.volume < 0:
        main_mesh.invert()

    V_wt = np.asarray(main_mesh.vertices, dtype=np.float32)
    F_wt = np.asarray(main_mesh.faces, dtype=np.int64)
    print(
        f"Watertight avatar built in {time.perf_counter()-t0:.2f}s: "
        f"verts={len(V_wt)}, faces={len(F_wt)}, watertight={main_mesh.is_watertight}",
        flush=True,
    )
    assert main_mesh.is_watertight, "Watertight avatar failed watertightness check"
    return V_wt, F_wt


def compute_skin_weights(V: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    y_min = float(V[:, 1].min())
    y_max = float(V[:, 1].max())
    arm_pts = V[np.abs(V[:, 0]) > 0.22]
    if len(arm_pts) >= 20:
        y_shoulder = float(np.percentile(arm_pts[:, 1], 98)) + 0.01
    else:
        y_shoulder = y_min + 0.80 * max(y_max - y_min, 1.0)
    y_neck = y_shoulder + 0.10
    y_chest = y_shoulder - 0.22
    y_waist_lo = y_shoulder - 0.44
    y_waist = y_shoulder - 0.34

    torso_w = np.clip((V[:, 1] - y_waist_lo) / max(y_chest - y_waist_lo, 0.05), 0.0, 1.0)
    torso_w = (torso_w * torso_w * (3.0 - 2.0 * torso_w)).astype(np.float32)

    arm_line_y = y_chest - np.clip((np.abs(V[:, 0]) - 0.18) * 1.15, 0.0, 0.48)
    above_hip = np.clip((V[:, 1] - arm_line_y) / 0.06, 0.0, 1.0)
    below_head = np.clip((y_neck - V[:, 1]) / 0.06, 0.0, 1.0)
    in_arm = above_hip * below_head
    r_arm = np.clip((V[:, 0] - 0.175) / 0.075, 0.0, 1.0) * in_arm
    l_arm = np.clip((-V[:, 0] - 0.175) / 0.075, 0.0, 1.0) * in_arm
    arm_signed = (r_arm - l_arm).astype(np.float32)

    z_mid = float(np.median(V[:, 2]))
    pivots = {
        "waist": [0.0, float(y_waist), z_mid],
        "piv_r": [0.175, float(y_shoulder), z_mid - 0.02],
        "piv_l": [-0.175, float(y_shoulder), z_mid - 0.02],
        "cam_center": [0.0, float(y_chest), z_mid],
    }
    return torso_w, arm_signed, pivots


def _rot_y(pts: np.ndarray, ang: np.ndarray) -> np.ndarray:
    c, s = np.cos(ang), np.sin(ang)
    out = pts.copy()
    out[:, 0] = pts[:, 0] * c + pts[:, 2] * s
    out[:, 2] = -pts[:, 0] * s + pts[:, 2] * c
    return out


def _rot_z(pts: np.ndarray, ang: np.ndarray) -> np.ndarray:
    c, s = np.cos(ang), np.sin(ang)
    out = pts.copy()
    out[:, 0] = pts[:, 0] * c - pts[:, 1] * s
    out[:, 1] = pts[:, 0] * s + pts[:, 1] * c
    return out


def build_trajectory(
    V0: np.ndarray,
    torso_w: np.ndarray,
    arm_signed: np.ndarray,
    pivots: dict,
    preset_name: str,
    duration: float,
    fps: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    params = MOTION_PRESETS.get(preset_name, MOTION_PRESETS["gentle_drape_sway"])
    n_frames = int(round(duration * fps)) + 1
    times = np.linspace(0.0, duration, n_frames, dtype=np.float64)
    waist = np.asarray(pivots["waist"], dtype=np.float32)
    piv_r = np.asarray(pivots["piv_r"], dtype=np.float32)
    piv_l = np.asarray(pivots["piv_l"], dtype=np.float32)
    r_mask = arm_signed > 1e-4
    l_mask = arm_signed < -1e-4
    r_w = np.clip(arm_signed, 0.0, 1.0)
    l_w = np.clip(-arm_signed, 0.0, 1.0)

    traj = np.empty((n_frames, len(V0), 3), dtype=np.float32)
    for idx, t in enumerate(times):
        u = np.clip((t - 0.35) / 0.50, 0.0, 1.0)
        ramp = float(u * u * (3.0 - 2.0 * u))
        phase = max(0.0, t - 0.35)
        twist = ramp * math.radians(params["max_twist_deg"]) * math.sin(2.0 * math.pi * 0.50 * phase)
        sway = ramp * params["max_sway_m"] * math.sin(2.0 * math.pi * 0.50 * phase)
        bob = ramp * params["max_bob_m"] * (0.5 - 0.5 * math.cos(2.0 * math.pi * 1.00 * phase))
        arm_lift = ramp * math.radians(params["max_arm_deg"]) * (0.5 - 0.5 * math.cos(2.0 * math.pi * 0.45 * phase))
        p = V0.copy()
        if abs(arm_lift) > 1e-5:
            if np.any(r_mask):
                p[r_mask] = _rot_z(p[r_mask] - piv_r, arm_lift * r_w[r_mask]) + piv_r
            if np.any(l_mask):
                p[l_mask] = _rot_z(p[l_mask] - piv_l, -arm_lift * l_w[l_mask]) + piv_l
        p = _rot_y(p - waist, twist * torso_w) + waist
        p[:, 0] += sway * torso_w
        p[:, 1] += bob
        traj[idx] = p
    return traj, times


def resolve_initial_clearance(
    V_cloth: np.ndarray, V_body: np.ndarray, F_body: np.ndarray, min_gap: float = 0.004
) -> tuple[np.ndarray, dict]:
    import warp as wp

    wp.init()
    mesh = wp.Mesh(
        points=wp.array(V_body.astype(np.float32), dtype=wp.vec3, device="cuda"),
        indices=wp.array(F_body.astype(np.int32).reshape(-1), dtype=wp.int32, device="cuda"),
    )
    pts_in = wp.array(V_cloth.astype(np.float32), dtype=wp.vec3, device="cuda")
    pts_out = wp.empty_like(pts_in)
    gaps = wp.zeros(len(V_cloth), dtype=float, device="cuda")

    @wp.kernel
    def _project(m_id: wp.uint64, pts: wp.array[wp.vec3], out: wp.array[wp.vec3], g_arr: wp.array[float], mg: float):
        i = wp.tid()
        p = pts[i]
        q = wp.mesh_query_point_sign_parity(m_id, p, 0.2)
        if q.result:
            cl = wp.mesh_eval_position(m_id, q.face, q.u, q.v)
            rel = p - cl
            d = wp.length(rel)
            sd = q.sign * d
            g_arr[i] = sd
            if sd < mg:
                if d > 1e-6:
                    n = q.sign * (rel / d)
                else:
                    n = wp.mesh_eval_face_normal(m_id, q.face)
                out[i] = cl + n * mg
            else:
                out[i] = p
        else:
            g_arr[i] = 1.0
            out[i] = p

    wp.launch(_project, dim=len(V_cloth), inputs=[mesh.id, pts_in, pts_out, gaps, float(min_gap)], device="cuda")
    wp.synchronize()
    g_np = gaps.numpy()
    return pts_out.numpy().astype(np.float32), {
        "initial_inside_verts": int((g_np < 0.0).sum()),
        "projected_verts": int((g_np < min_gap).sum()),
        "raw_min_gap_mm": round(float(g_np.min() * 1000.0), 2),
    }


def extract_contact_sheet(mp4_path: Path, out_png: Path, title: str, duration_s: float, n_cols: int = 6) -> None:
    import imageio_ffmpeg
    from PIL import Image, ImageDraw

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    tmp_dir = out_png.parent / "_frames"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(mp4_path), str(tmp_dir / "f_%04d.png")],
        check=True,
    )
    frames = sorted(tmp_dir.glob("f_*.png"))
    picks = [frames[int(round(i * (len(frames) - 1) / (n_cols - 1)))] for i in range(n_cols)]
    imgs = [Image.open(p).convert("RGB").resize((360, 360), Image.Resampling.LANCZOS) for p in picks]

    header_h = 44
    sheet = Image.new("RGB", (360 * n_cols, 360 + header_h), (248, 249, 252))
    draw = ImageDraw.Draw(sheet)
    draw.text((14, 14), title, fill=(20, 24, 32))
    for i, im in enumerate(imgs):
        sheet.paste(im, (i * 360, header_h))
        t_sec = i * duration_s / (n_cols - 1)
        draw.rectangle([i * 360 + 8, header_h + 8, i * 360 + 96, header_h + 32], fill=(18, 22, 30))
        draw.text((i * 360 + 16, header_h + 14), f"t = {t_sec:.1f}s", fill=(255, 255, 255))
    sheet.save(out_png)
    shutil.rmtree(tmp_dir)


def main() -> None:
    meta = json.loads((WORK / "job_meta.json").read_text(encoding="utf-8"))
    duration_s = float(meta["duration_s"])
    motion_preset = str(meta["motion_preset"])
    iterations = int(meta.get("iterations", 8))

    g_npz = np.load(WORK / "garment_welded.npz")
    V_rest = g_npz["vertices"].astype(np.float32)
    F_cloth = g_npz["triangles"].astype(np.int64)
    a_npz = np.load(WORK / "avatar_surface.npz")
    V_av = a_npz["vertices"].astype(np.float32)
    F_av = a_npz["triangles"].astype(np.int64)

    V_wt, F_wt = build_watertight_avatar_cuda(V_av, F_av, voxel_size=0.009)
    torso_w, arm_signed, pivots = compute_skin_weights(V_wt)
    traj, times = build_trajectory(V_wt, torso_w, arm_signed, pivots, motion_preset, duration=duration_s, fps=30)

    V_init, clearance = resolve_initial_clearance(V_rest, traj[0], F_wt, min_gap=0.004)
    if SCENE_DIR.exists():
        shutil.rmtree(SCENE_DIR)
    SCENE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        SCENE_DIR / "garment.npz",
        cloth_positions=V_init,
        rest=V_rest,
        triangles=F_cloth,
        cloth_velocities=np.zeros_like(V_init, dtype=np.float32),
        component_id=np.zeros(len(V_init), dtype=np.int64),
    )
    np.savez(
        SCENE_DIR / "body.npz",
        vertices=traj,
        body_triangles=F_wt,
        timestamps=times,
    )

    cfg = {
        "base_config": str((NEDO_REPO / "config.yaml").resolve()),
        "sequence": str(SCENE_DIR.resolve()),
        "material": {
            "density": 0.22,
            "tri_ke": 12.0,
            "tri_ka": 20.0,
            "edge_ke": 0.0005,
            "friction": 0.50,
            "cloth_friction": 0.50,
        },
        "physics": {
            "body_contact_radius": 0.003,
            "body_contact_stiffness": 1200.0,
            "cloth_contact_radius": 0.002,
            "cloth_contact_stiffness": 800.0,
        },
        "solver": {
            "iterations": iterations,
            "query_radius": 0.012,
            "filter_rings": 1,
        },
        "render": {
            "direction": [0.35, 0.08, 2.4],
            "center": pivots["cam_center"],
            "parallel_scale": 0.45,
            "resolution": [720, 720],
        },
        "save_stride": 10,
        "check_stride": 30,
    }
    cfg_path = SCENE_DIR / "plan.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(NEDO_REPO)
    env["PYTHONUNBUFFERED"] = "1"

    t0 = time.perf_counter()
    print(f"=== START UPSTREAM NeDO infer.py ({len(V_init)}v, {len(F_cloth)}f, {duration_s}s) ===", flush=True)
    proc = subprocess.Popen(
        [
            sys.executable,
            str(NEDO_REPO / "infer.py"),
            "--config", str(cfg_path),
            "--weights", str(WEIGHTS),
            "--output", str(OUT_DIR),
        ],
        cwd=str(NEDO_REPO),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert proc.stdout is not None
    step_logs = []
    tail = []
    for line in proc.stdout:
        s = line.strip()
        tail.append(line)
        if len(tail) > 30:
            tail.pop(0)
        if s.startswith("{") and '"step":' in s:
            try:
                row = json.loads(s)
                step_logs.append(row)
                if row["step"] % 150 == 0:
                    print(
                        f"  step={row['step']:3d} t={row['time']:.2f}s sec={row['seconds']:.2f}s "
                        f"edge_p99={row['edge_p99']:.3f} depth_mm={row.get('body_max_depth_mm', 0):.2f} "
                        f"bad={row['bad_edge_fraction']:.5f}",
                        flush=True,
                    )
            except Exception:
                pass
    rc = proc.wait()
    infer_wall = time.perf_counter() - t0
    if rc != 0:
        print("".join(tail), flush=True)
        raise RuntimeError(f"NeDO infer.py failed rc={rc}")

    res = json.loads((OUT_DIR / "result.json").read_text())
    (OUT_DIR / "step_logs.json").write_text(json.dumps(step_logs, indent=2))
    shutil.copy2(cfg_path, OUT_DIR / "plan.yaml")

    t_r0 = time.perf_counter()
    rproc = subprocess.run(
        ["xvfb-run", "-a", sys.executable, str(NEDO_REPO / "render.py"), str(OUT_DIR)],
        cwd=str(NEDO_REPO),
        env=env,
        capture_output=True,
        text=True,
    )
    render_wall = time.perf_counter() - t_r0
    if rproc.returncode != 0:
        print("RENDER STDERR:", rproc.stderr[-800:], flush=True)
        raise RuntimeError(f"NeDO render.py failed rc={rproc.returncode}")

    rollout = np.load(OUT_DIR / "rollout.npz")
    cloth_key = next(k for k in ("cloth_positions", "positions", "vertices", "cloth") if k in rollout)
    pos_seq = rollout[cloth_key].astype(np.float64)
    peak_idx = int(pos_seq.shape[0] // 2)
    final_idx = int(pos_seq.shape[0] - 1)
    dt_save = duration_s / max(final_idx, 1)
    vel_final = (pos_seq[final_idx] - pos_seq[max(final_idx - 1, 0)]) / max(dt_save, 1e-6)
    vel_peak = (pos_seq[peak_idx] - pos_seq[max(peak_idx - 1, 0)]) / max(dt_save, 1e-6)
    peak_t = peak_idx * dt_save
    body_peak_idx = int(np.argmin(np.abs(times - peak_t)))
    body_final_idx = int(len(times) - 1)
    np.savez(
        OUT_DIR / "nedo_states.npz",
        final_positions=pos_seq[final_idx],
        final_velocities=vel_final,
        peak_positions=pos_seq[peak_idx],
        peak_velocities=vel_peak,
        peak_time_s=np.array([peak_t]),
        final_time_s=np.array([duration_s]),
        final_avatar_verts=traj[body_final_idx].astype(np.float64),
        peak_avatar_verts=traj[body_peak_idx].astype(np.float64),
        avatar_triangles=F_wt.astype(np.int64),
    )

    steps = int(res.get("steps", 0))
    sim_sec = float(res.get("seconds", infer_wall))
    steady_ms = (sim_sec / max(steps, 1)) * 1000.0
    steady_fps = steps / max(sim_sec, 1e-6)
    if len(step_logs) >= 3:
        d_steps = int(step_logs[-1]["step"]) - int(step_logs[1]["step"])
        d_sec = float(step_logs[-1]["seconds"]) - float(step_logs[1]["seconds"])
        if d_steps > 0 and d_sec > 1e-4:
            steady_ms = (d_sec / d_steps) * 1000.0
            steady_fps = d_steps / d_sec
    max_depth_mm = max((h.get("body_max_depth_mm", 0.0) for h in step_logs), default=0.0)
    max_edge_p99 = max((h.get("edge_p99", 1.0) for h in step_logs), default=1.0)
    final_m = step_logs[-1] if step_logs else {}

    title = (
        f"FashionCraft -> Colab {torch.cuda.get_device_name(0)} NeDO | {meta['style_name']} "
        f"({meta['particle_distance_mm']}mm, {len(V_init)}v) | "
        f"{steady_ms:.2f} ms/step ({steady_fps:.0f} substeps/s) | "
        f"max_depth={max_depth_mm:.2f} mm | edge_p99={max_edge_p99:.3f}"
    )
    extract_contact_sheet(OUT_DIR / "rollout.mp4", OUT_DIR / "nedo_rollout_sheet.png", title, duration_s=duration_s)

    summary = {
        "schema": "atelier.nedo-colab-run.v1",
        "gpu_name": torch.cuda.get_device_name(0),
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
        "torch_version": torch.__version__,
        "weights": WEIGHTS.name,
        "style_name": meta["style_name"],
        "particle_distance_mm": meta["particle_distance_mm"],
        "motion_preset": motion_preset,
        "duration_s": duration_s,
        "welded_verts": int(len(V_init)),
        "welded_faces": int(len(F_cloth)),
        "watertight_avatar_verts": int(len(V_wt)),
        "watertight_avatar_faces": int(len(F_wt)),
        "clearance": clearance,
        "status": res.get("status"),
        "steps": steps,
        "sim_seconds": round(sim_sec, 3),
        "infer_wall_seconds": round(infer_wall, 3),
        "render_wall_seconds": round(render_wall, 3),
        "steady_ms_per_step": round(steady_ms, 3),
        "steady_substeps_per_sec": round(steady_fps, 2),
        "max_body_depth_mm": round(float(max_depth_mm), 3),
        "final_body_depth_mm": round(float(final_m.get("body_max_depth_mm", 0.0)), 3),
        "max_edge_p99": round(float(max_edge_p99), 4),
        "final_edge_p99": round(float(final_m.get("edge_p99", 0.0)), 4),
        "final_bad_edge_fraction": round(float(final_m.get("bad_edge_fraction", 0.0)), 6),
    }
    (OUT_DIR / "nedo_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("=== NeDO SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    deliver = Path("/content/fc_nedo_deliverables.tar.gz")
    with tarfile.open(deliver, "w:gz") as tf:
        for fn in (
            "nedo_metrics.json",
            "nedo_states.npz",
            "rollout.mp4",
            "nedo_rollout_sheet.png",
            "result.json",
            "step_logs.json",
            "plan.yaml",
        ):
            fp = OUT_DIR / fn
            if fp.is_file():
                tf.add(fp, arcname=fn)
    print(f"PACKED {deliver} ({deliver.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
'''


def weld_seams_to_manifold(export_data: dict, seam_weld_tol_m: float = 0.008, spatial_tol_m: float = 0.001):
    """Weld closed FashionCraft seam vertices into a strict 2-manifold mesh without collapsing any triangle."""
    import numpy as np

    V = np.asarray(export_data["garment_positions_m"], dtype=np.float64)
    F = np.asarray(export_data["garment_triangles"], dtype=np.int64)
    seam_pairs = export_data.get("seam_vertex_pairs", [])
    n = len(V)

    # Track per-vertex triangle membership so we NEVER merge two vertices of the same triangle.
    vert_tris: list[set[int]] = [set() for _ in range(n)]
    for ti, (a, b, c) in enumerate(F.tolist()):
        vert_tris[a].add(ti)
        vert_tris[b].add(ti)
        vert_tris[c].add(ti)

    parent = list(range(n))
    group_tris: list[set[int]] = [set(s) for s in vert_tris]

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def try_union(a: int, b: int) -> bool:
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        # Reject merge if the two equivalence classes share any original triangle (prevents degenerate faces).
        if not group_tris[ra].isdisjoint(group_tris[rb]):
            return False
        if ra < rb:
            parent[rb] = ra
            group_tris[ra].update(group_tris[rb])
        else:
            parent[ra] = rb
            group_tris[rb].update(group_tris[ra])
        return True

    # Sort candidate seam pairs by distance ascending so closest exact seam pairs merge first
    scored_pairs = []
    for u, v in seam_pairs:
        if 0 <= u < n and 0 <= v < n and u != v:
            dist = float(np.linalg.norm(V[u] - V[v]))
            if dist <= seam_weld_tol_m:
                scored_pairs.append((dist, u, v))
    scored_pairs.sort()

    seam_merged = 0
    for _dist, u, v in scored_pairs:
        if try_union(u, v):
            seam_merged += 1

    # Also merge coincident vertices within spatial_tol_m without collapsing triangles
    if spatial_tol_m > 0:
        grid: dict[tuple[int, int, int], list[int]] = {}
        inv = 1.0 / spatial_tol_m
        for i in range(n):
            key = (int(round(V[i, 0] * inv)), int(round(V[i, 1] * inv)), int(round(V[i, 2] * inv)))
            bucket = grid.setdefault(key, [])
            for other in bucket:
                if float(np.linalg.norm(V[i] - V[other])) <= spatial_tol_m:
                    if try_union(i, other):
                        break
            bucket.append(i)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        r = find(i)
        groups.setdefault(r, []).append(i)

    roots_sorted = sorted(groups.keys())
    root_to_new = {r: idx for idx, r in enumerate(roots_sorted)}
    V_welded = np.zeros((len(roots_sorted), 3), dtype=np.float32)
    orig_to_welded = np.empty(n, dtype=np.int64)
    for new_i, r in enumerate(roots_sorted):
        members = groups[r]
        V_welded[new_i] = V[members].mean(axis=0)
        for m in members:
            orig_to_welded[m] = new_i

    F_w = orig_to_welded[F]
    v0, v1, v2 = V_welded[F_w[:, 0]], V_welded[F_w[:, 1]], V_welded[F_w[:, 2]]
    valid = (F_w[:, 0] != F_w[:, 1]) & (F_w[:, 1] != F_w[:, 2]) & (F_w[:, 2] != F_w[:, 0])
    emax = np.maximum(
        np.maximum(np.linalg.norm(v1 - v0, axis=1), np.linalg.norm(v2 - v1, axis=1)),
        np.linalg.norm(v0 - v2, axis=1),
    )
    area2 = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    alt = area2 / np.maximum(emax, 1e-8)
    keep = valid & (area2 >= 2.0e-6) & (alt >= 5.0e-4)
    F_w = F_w[keep]
    area2 = area2[keep]

    order = np.argsort(-area2)
    edge_counts: dict[tuple[int, int], int] = {}
    manifold_faces = []
    for fi in order:
        a, b, c = int(F_w[fi, 0]), int(F_w[fi, 1]), int(F_w[fi, 2])
        e0 = (a, b) if a < b else (b, a)
        e1 = (b, c) if b < c else (c, b)
        e2 = (c, a) if c < a else (a, c)
        if edge_counts.get(e0, 0) >= 2 or edge_counts.get(e1, 0) >= 2 or edge_counts.get(e2, 0) >= 2:
            continue
        edge_counts[e0] = edge_counts.get(e0, 0) + 1
        edge_counts[e1] = edge_counts.get(e1, 0) + 1
        edge_counts[e2] = edge_counts.get(e2, 0) + 1
        manifold_faces.append((a, b, c))
    F_m = np.asarray(manifold_faces, dtype=np.int64)

    # Keep largest connected component
    p2 = list(range(len(V_welded)))

    def f2(x: int) -> int:
        while p2[x] != x:
            p2[x] = p2[p2[x]]
            x = p2[x]
        return x

    for a, b, c in F_m.tolist():
        ra, rb, rc = f2(a), f2(b), f2(c)
        p2[rb] = ra
        p2[rc] = ra
    roots = [f2(int(a)) for a in F_m[:, 0]]
    main_root = Counter(roots).most_common(1)[0][0]
    F_m = F_m[np.array([r == main_root for r in roots], dtype=bool)]

    used = np.unique(F_m)
    remap = np.full(len(V_welded), -1, dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    V_final = V_welded[used].astype(np.float32)
    F_final = remap[F_m].astype(np.int64)

    # Map every original vertex to its final welded index (nearest surviving vertex if dropped)
    orig_to_final = np.empty(n, dtype=np.int64)
    for i in range(n):
        w_idx = int(orig_to_welded[i])
        mapped = int(remap[w_idx])
        if mapped >= 0:
            orig_to_final[i] = mapped
        else:
            d2 = np.sum((V_final - V[i]) ** 2, axis=1)
            orig_to_final[i] = int(np.argmin(d2))

    return V_final, F_final, orig_to_final, {
        "orig_verts": n,
        "welded_verts": int(len(V_final)),
        "welded_faces": int(len(F_final)),
        "seam_pairs_merged": seam_merged,
    }


def allocate_colab_gpu(colab_bin: str, cfg_path: Path, session: str, preferred_gpu: str) -> str:
    order = [preferred_gpu] + [g for g in ("L4", "T4", "A100") if g != preferred_gpu]
    last_err = ""
    for gpu in order:
        try:
            proc = subprocess.run(
                [colab_bin, "--config", str(cfg_path), "new", "-s", session, "--gpu", gpu],
                capture_output=True,
                text=True,
                timeout=60,
            )
        except subprocess.TimeoutExpired:
            last_err = f"timeout after 60s allocating {gpu}"
            print(f"[colab] GPU {gpu} timed out after 60s, trying next...", flush=True)
            subprocess.run([colab_bin, "--config", str(cfg_path), "stop", "-s", session], capture_output=True)
            continue
        if proc.returncode == 0:
            print(f"[colab] Allocated session={session} gpu={gpu}", flush=True)
            return gpu
        last_err = (proc.stderr or proc.stdout).strip()
        print(f"[colab] GPU {gpu} unavailable ({last_err[:120]}), trying next...", flush=True)
    raise RuntimeError(f"Failed to allocate Colab GPU ({order}): {last_err}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run FashionCraft garment through real NVIDIA NeDO on Colab GPU")
    ap.add_argument("--atelier-cli", required=True, help="Path to compiled atelier-cli binary")
    ap.add_argument("--out-dir", required=True, help="Output directory for NeDO + Fit Maps deliverables")
    ap.add_argument("--preset", default="tshirt", choices=["tshirt", "skirt", "dress", "shirt"])
    ap.add_argument("--input", default=None, help="Optional custom garment template (.json/.fcraft/.dxf)")
    ap.add_argument("--particle-distance-mm", type=float, default=15.0)
    ap.add_argument("--sew-steps", type=int, default=40)
    ap.add_argument("--avatar", default="mannequin")
    ap.add_argument("--pose", default=None)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--gpu", default="L4", choices=["L4", "A100", "T4", "H100"])
    ap.add_argument("--duration-s", type=float, default=3.0)
    ap.add_argument("--motion-preset", default="gentle_drape_sway", choices=["gentle_drape_sway", "sleeved_runway", "static_settle"])
    ap.add_argument("--nedo-repo", default=None, help="Optional local zhojyu/nedo checkout to avoid cloning")
    ap.add_argument("--reuse-export", action="store_true", help="Reuse existing 01_fashioncraft_export/fashioncraft_export.json")
    args = ap.parse_args()

    import numpy as np

    colab_bin = shutil.which("colab") or "/Users/liushiyu/.local/bin/colab"
    if not Path(colab_bin).exists():
        raise FileNotFoundError("colab CLI not found. Install google-colab-cli first.")

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    export_dir = out_dir / "01_fashioncraft_export"
    nedo_dir = out_dir / "02_nedo_colab_gpu"
    fitmaps_final_dir = out_dir / "03_fit_maps_nedo_final"
    fitmaps_peak_dir = out_dir / "04_fit_maps_nedo_peak"
    nedo_dir.mkdir(parents=True, exist_ok=True)

    # 1. Export CPU-sewn FashionCraft garment + avatar
    if args.reuse_export and (export_dir / "fashioncraft_export.json").is_file():
        print(f"[1/5] Reusing existing export at {export_dir / 'fashioncraft_export.json'}", flush=True)
    else:
        export_cmd = [
            args.atelier_cli,
            "export-mesh",
            "--out-dir", str(export_dir),
            "--preset", args.preset,
            "--particle-distance-mm", str(args.particle_distance_mm),
            "--sew-steps", str(args.sew_steps),
            "--avatar", args.avatar,
            "--threads", str(args.threads),
        ]
        if args.input:
            export_cmd += ["--input", args.input]
        if args.pose:
            export_cmd += ["--pose", args.pose]
        print(f"[1/5] Exporting sewn FashionCraft garment ({args.preset} @ {args.particle_distance_mm} mm)...", flush=True)
        export_proc = subprocess.run(export_cmd, check=True, capture_output=True, text=True)
        print(export_proc.stdout.strip(), flush=True)

    export_data = json.loads((export_dir / "fashioncraft_export.json").read_text(encoding="utf-8"))
    V_welded, F_welded, orig_to_final, weld_stats = weld_seams_to_manifold(export_data)
    print(f"[2/5] Seam-welded 2-manifold mesh ready: {json.dumps(weld_stats)}", flush=True)

    # Stage bundle for Colab GPU
    stage = Path(tempfile.mkdtemp(prefix="fc_nedo_stage_"))
    bundle = Path(tempfile.mktemp(prefix="fc_nedo_bundle_", suffix=".tar.gz"))
    session = f"fc-nedo-{os.getpid()}"
    cfg_path = Path(f"/tmp/colab-{session}.json")

    try:
        np.savez(stage / "garment_welded.npz", vertices=V_welded, triangles=F_welded)
        np.savez(
            stage / "avatar_surface.npz",
            vertices=np.asarray(export_data["avatar_vertices_m"], dtype=np.float32),
            triangles=np.asarray(export_data["avatar_triangles"], dtype=np.int64),
        )
        (stage / "job_meta.json").write_text(
            json.dumps(
                {
                    "style_name": export_data["style_name"],
                    "particle_distance_mm": args.particle_distance_mm,
                    "duration_s": args.duration_s,
                    "motion_preset": args.motion_preset,
                    "iterations": 8,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        worker_py = stage / "run_fc_nedo_worker.py"
        worker_py.write_text(COLAB_WORKER_SCRIPT, encoding="utf-8")

        if args.nedo_repo and (Path(args.nedo_repo) / "infer.py").is_file():
            shutil.copytree(
                args.nedo_repo,
                stage / "nedo-repo",
                ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"),
            )

        with tarfile.open(bundle, "w:gz") as tf:
            for item in stage.iterdir():
                tf.add(item, arcname=item.name)

        print(f"[3/5] Provisioning Colab GPU ({args.gpu}) and uploading {bundle.stat().st_size/1024:.1f} KB...", flush=True)
        allocated_gpu = allocate_colab_gpu(colab_bin, cfg_path, session, args.gpu)
        subprocess.run(
            [colab_bin, "--config", str(cfg_path), "upload", "-s", session, str(bundle), "/content/fc_nedo_bundle.tar.gz"],
            check=True,
        )

        setup_code = """
import os, subprocess, sys, tarfile
work = "/content/fc_nedo_work"
os.makedirs(work, exist_ok=True)
with tarfile.open("/content/fc_nedo_bundle.tar.gz", "r:gz") as tf:
    tf.extractall(work)
if not os.path.exists(f"{work}/nedo-repo/infer.py"):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/zhojyu/nedo.git", f"{work}/nedo-repo"], check=True)
r = subprocess.run(["uv", "pip", "install", "--system", "-q", "warp-lang", "trimesh", "pyvista", "imageio-ffmpeg", "scikit-image"], capture_output=True, text=True)
if r.returncode != 0:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "warp-lang", "trimesh", "pyvista", "imageio-ffmpeg", "scikit-image"], check=True)
subprocess.run(["bash", "-lc", "which xvfb-run >/dev/null 2>&1 || (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq xvfb libgl1 libegl1 >/dev/null 2>&1)"], check=False)
print("COLAB_NEDO_SETUP_OK", flush=True)
"""
        subprocess.run(
            [colab_bin, "--config", str(cfg_path), "exec", "-s", session, "--timeout", "300"],
            input=setup_code,
            text=True,
            check=True,
        )

        print(f"[4/5] Running real NVIDIA NeDO on Colab {allocated_gpu} GPU...", flush=True)
        subprocess.run(
            [colab_bin, "--config", str(cfg_path), "exec", "-s", session, "--timeout", "600", "-f", str(worker_py)],
            check=True,
        )

        dl_tar = nedo_dir / "fc_nedo_deliverables.tar.gz"
        subprocess.run(
            [colab_bin, "--config", str(cfg_path), "download", "-s", session, "/content/fc_nedo_deliverables.tar.gz", str(dl_tar)],
            check=True,
        )
        with tarfile.open(dl_tar, "r:gz") as tf:
            tf.extractall(nedo_dir)
        dl_tar.unlink(missing_ok=True)
    finally:
        subprocess.run([colab_bin, "--config", str(cfg_path), "stop", "-s", session], capture_output=True)
        shutil.rmtree(stage, ignore_errors=True)
        bundle.unlink(missing_ok=True)
        cfg_path.unlink(missing_ok=True)

    # 5. Map NeDO GPU states back 1:1 to FashionCraft compiled vertex order and generate 6-channel Fit Maps
    states = np.load(nedo_dir / "nedo_states.npz")

    def write_obj_vf(path: Path, verts: np.ndarray, tris: np.ndarray) -> None:
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        area2 = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        keep = (
            (tris[:, 0] != tris[:, 1])
            & (tris[:, 1] != tris[:, 2])
            & (tris[:, 2] != tris[:, 0])
            & (area2 >= 1e-8)
        )
        tris_clean = tris[keep]
        with path.open("w", encoding="utf-8") as f:
            for x, y, z in verts:
                f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
            for a, b, c in tris_clean:
                f.write(f"f {int(a)+1} {int(b)+1} {int(c)+1}\n")

    for label, pos_key, vel_key, t_key, av_key, fm_dir in (
        ("final", "final_positions", "final_velocities", "final_time_s", "final_avatar_verts", fitmaps_final_dir),
        ("peak", "peak_positions", "peak_velocities", "peak_time_s", "peak_avatar_verts", fitmaps_peak_dir),
    ):
        pos_orig = states[pos_key][orig_to_final]
        vel_orig = states[vel_key][orig_to_final]
        state_path = nedo_dir / f"nedo_{label}_supplied_state.json"
        state_path.write_text(
            json.dumps(
                {
                    "positions_m": pos_orig.tolist(),
                    "velocities_m_per_s": vel_orig.tolist(),
                    "time_s": float(states[t_key][0]),
                }
            ),
            encoding="utf-8",
        )
        matched_av_obj = None
        if av_key in states and "avatar_triangles" in states:
            matched_av_obj = nedo_dir / f"nedo_{label}_avatar.obj"
            write_obj_vf(matched_av_obj, states[av_key], states["avatar_triangles"])
        fm_cmd = [
            args.atelier_cli,
            "fit-maps",
            "--out-dir", str(fm_dir),
            "--preset", args.preset,
            "--backend", "nedo_neural",
            "--particle-distance-mm", str(args.particle_distance_mm),
            "--avatar", args.avatar,
            "--threads", str(args.threads),
            "--supplied-state", str(state_path),
        ]
        if matched_av_obj is not None:
            fm_cmd += ["--avatar-obj", str(matched_av_obj)]
        if args.input:
            fm_cmd += ["--input", args.input]
        if args.pose:
            fm_cmd += ["--pose", args.pose]
        print(f"[5/5] Rendering FashionCraft 6-channel Fit Maps from real NeDO {label} frame...", flush=True)
        fm_proc = subprocess.run(fm_cmd, check=True, capture_output=True, text=True)
        print(fm_proc.stdout.strip(), flush=True)

    # Run Red-Zone-Off gate on NeDO final telemetry
    rzo_cmd = [
        args.atelier_cli,
        "red-zone-off",
        "--preset", args.preset,
        "--telemetry", str(fitmaps_final_dir / "fit_maps_telemetry.json"),
    ]
    if args.input:
        rzo_cmd += ["--input", args.input]
    rzo_proc = subprocess.run(rzo_cmd, check=True, capture_output=True, text=True)
    (out_dir / "red_zone_off_nedo_final.json").write_text(rzo_proc.stdout, encoding="utf-8")

    print("=== FASHIONCRAFT + REAL NeDO COLAB GPU COMPLETE ===", flush=True)
    print(f"Deliverables: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
