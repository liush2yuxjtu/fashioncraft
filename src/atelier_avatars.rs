//! Dress forms and repeatable fitting poses for the bundled Anny rig.
//!
//! [GB/T 1335.2-2008] supplies the women's size designations and the A body type's
//! 14–18 cm bust-to-waist difference. The supplementary dimensions and reference
//! landmarks are authored fit-form targets. The choice of measurements follows
//! [ISO 8559-1:2017] and the measurement registry in [clad-body].
//!
//! [GB/T 1335.2-2008]: https://openstd.samr.gov.cn/bzgk/std/newGbInfo?hcno=220299CC07916ACAB86D71CB568BE36E
//! [ISO 8559-1:2017]: https://www.iso.org/standard/61686.html
//! [clad-body]: https://github.com/datar-psa/clad-body/tree/a2140a74555a6382e1712ec1a5d8dc939b59e655

use crate::{
    avatar::{MeshCollider, SurfaceMesh},
    avatar_animation::{AvatarAnimation, BODY_STEP_M, MIN_ITERATIONS, Marker, PoseKey},
    avatar_maker::{MacroBody, MacroTargets},
    avatar_measurements::{AvatarFrame, AvatarMeasurements, Landmark, LengthUnit, MeshRoles},
    avatar_rig::{Pose, Rig},
    avatar_shape::{self, BodyMeasurements},
    garment::{
        CompiledGarment, GarmentTemplate,
        presets::{
            self, DressMeasurements, ShirtMeasurements, SkirtMeasurements, TshirtMeasurements,
        },
    },
    model::State,
    vbd::{VbdSettings, VbdSolver},
};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::Arc};

/// Reference points in the neutral dress-form frame, in metres.
/// The floor is at Y = 0, +X is the wearer's left, and +Z faces forward.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct DressFormLandmarks {
    /// Left high shoulder point at the neck base.
    pub hps: DVec3,
    pub bust_left: DVec3,
    pub bust_right: DVec3,
    /// Front crease of the left armhole.
    pub armhole_front: DVec3,
    /// Rear crease of the left armhole.
    pub armhole_back: DVec3,
    /// Centre-back point on the natural waist.
    pub waist_cb: DVec3,
    /// Outer point on the left hip at the hip girth level.
    pub hip_side: DVec3,
}

/// Nominal adult female dress-form dimensions, in centimetres.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct AvatarPreset {
    pub id: &'static str,
    pub stature_cm: f64,
    pub bust_cm: f64,
    pub waist_cm: f64,
    pub hip_cm: f64,
    /// Across the back between the shoulder points.
    pub shoulder_width_cm: f64,
    /// Nape to natural waist along the centre back.
    pub back_waist_length_cm: f64,
    /// Shoulder to wrist through the elbow.
    pub arm_length_cm: f64,
    /// Vertical distance from the crotch to the floor.
    pub inseam_cm: f64,
    pub landmarks: DressFormLandmarks,
}

/// GB/T 1335.2 A-type dress forms, ordered by stature.
pub const ASIAN_FEMALE_PRESETS: [AvatarPreset; 3] = [
    AvatarPreset {
        id: "gbt_1335_160_84a",
        stature_cm: 160.0,
        bust_cm: 84.0,
        waist_cm: 68.0,
        hip_cm: 90.0,
        shoulder_width_cm: 37.0,
        back_waist_length_cm: 38.5,
        arm_length_cm: 52.0,
        inseam_cm: 73.0,
        landmarks: DressFormLandmarks {
            hps: DVec3::new(0.063, 1.350, 0.018),
            bust_left: DVec3::new(0.085, 1.205, 0.124),
            bust_right: DVec3::new(-0.085, 1.205, 0.124),
            armhole_front: DVec3::new(0.143, 1.238, 0.072),
            armhole_back: DVec3::new(0.146, 1.242, -0.065),
            waist_cb: DVec3::new(0.0, 0.980, -0.082),
            hip_side: DVec3::new(0.158, 0.813, 0.0),
        },
    },
    AvatarPreset {
        id: "gbt_1335_165_88a",
        stature_cm: 165.0,
        bust_cm: 88.0,
        waist_cm: 72.0,
        hip_cm: 94.0,
        shoulder_width_cm: 38.0,
        back_waist_length_cm: 40.0,
        arm_length_cm: 54.0,
        inseam_cm: 75.5,
        landmarks: DressFormLandmarks {
            hps: DVec3::new(0.065, 1.393, 0.019),
            bust_left: DVec3::new(0.089, 1.245, 0.130),
            bust_right: DVec3::new(-0.089, 1.245, 0.130),
            armhole_front: DVec3::new(0.150, 1.278, 0.076),
            armhole_back: DVec3::new(0.151, 1.282, -0.068),
            waist_cb: DVec3::new(0.0, 1.008, -0.088),
            hip_side: DVec3::new(0.165, 0.839, 0.001),
        },
    },
    AvatarPreset {
        id: "gbt_1335_170_92a",
        stature_cm: 170.0,
        bust_cm: 92.0,
        waist_cm: 76.0,
        hip_cm: 98.0,
        shoulder_width_cm: 39.0,
        back_waist_length_cm: 41.5,
        arm_length_cm: 56.0,
        inseam_cm: 78.0,
        landmarks: DressFormLandmarks {
            hps: DVec3::new(0.067, 1.436, 0.020),
            bust_left: DVec3::new(0.093, 1.284, 0.136),
            bust_right: DVec3::new(-0.093, 1.284, 0.136),
            armhole_front: DVec3::new(0.156, 1.318, 0.081),
            armhole_back: DVec3::new(0.158, 1.322, -0.072),
            waist_cb: DVec3::new(0.0, 1.036, -0.092),
            hip_side: DVec3::new(0.172, 0.865, 0.002),
        },
    },
];

pub fn avatar_preset(id: &str) -> Option<&'static AvatarPreset> {
    ASIAN_FEMALE_PRESETS.iter().find(|preset| preset.id == id)
}

pub fn posture_by_id(id: &str) -> Option<TryOnPosture> {
    ten_posture_suite()
        .into_iter()
        .find(|p| p.id.as_str() == id)
}

impl AvatarPreset {
    /// The six native reshape targets in metres. Shoulder width and back waist
    /// length are reference dimensions. The reshaper uses torso sections for
    /// girths and the shoulder–elbow–wrist joint path for arm length.
    pub fn to_body_measurements(&self) -> BodyMeasurements {
        BodyMeasurements {
            height_m: self.stature_cm / 100.0,
            bust_m: self.bust_cm / 100.0,
            waist_m: self.waist_cm / 100.0,
            hip_m: self.hip_cm / 100.0,
            arm_m: self.arm_length_cm / 100.0,
            inseam_m: self.inseam_cm / 100.0,
        }
    }

    /// The adult female Asian base for the avatar maker. The maker calibrates
    /// stature before the native reshaper applies the other measurement targets.
    pub fn to_macro_body(&self, targets: &MacroTargets) -> Result<MacroBody, String> {
        let mut body = MacroBody {
            african: 0.0,
            asian: 1.0,
            european: 0.0,
            ..MacroBody::typical(0.0, 25.0)
        };
        body.height = targets.height_for(&body, self.stature_cm)?;
        Ok(body)
    }

    /// Make a rest mesh and its Anny joint landmarks using the bundled targets
    /// and the native six-measurement reshaper.
    pub fn make_body(&self) -> Result<(SurfaceMesh, BTreeMap<String, DVec3>), String> {
        let targets = MacroTargets::bundled()?;
        let made = targets.make(&self.to_macro_body(targets)?)?;
        avatar_shape::reshape(&made.surface, &made.joints, &self.to_body_measurements())
    }

    /// Build a posed Asian dress-form surface mesh grounded to `y = 0.0` for cloth simulation.
    pub fn build_posed_surface(
        &self,
        posture: Option<PostureId>,
    ) -> Result<(SurfaceMesh, BTreeMap<String, DVec3>), String> {
        let (mut surface, mut joints) = self.make_body()?;
        if let Some(id) = posture {
            let suite = ten_posture_suite();
            let entry = suite
                .iter()
                .find(|p| p.id == id)
                .ok_or_else(|| format!("Unknown posture id: {}", id.as_str()))?;
            let rig = crate::avatar_rig::Rig::new(&joints, &surface)?;
            let transforms = rig.transforms(|bone| entry.pose.rotation(bone));
            surface = rig.skin(&surface, &transforms);
            let posed_bones = rig.posed_bones(&entry.pose);
            for (name, pos) in &mut joints {
                if let Some(idx) = rig.bone(name) {
                    *pos = posed_bones[idx].0;
                }
            }
        }
        // Ground lowest mesh vertex to y = 0.0 so seated and stride poses never sink or float.
        let min_y = surface
            .vertices
            .iter()
            .map(|v| v.y)
            .fold(f64::INFINITY, f64::min);
        if min_y.is_finite() && min_y.abs() > 1e-6 {
            for v in &mut surface.vertices {
                v.y -= min_y;
            }
            for pos in joints.values_mut() {
                pos.y -= min_y;
            }
        }
        Ok((surface, joints))
    }

    /// Measure the reshaped 3D surface mesh and return real measured dimensions alongside
    /// reference-only tailoring values.
    pub fn measured_body_summary(
        &self,
        surface: &SurfaceMesh,
        joints: &BTreeMap<String, DVec3>,
    ) -> Result<serde_json::Value, String> {
        let m = avatar_shape::measure(surface, joints)?;
        Ok(serde_json::json!({
            "preset_id": self.id,
            "measured_3d_cm": {
                "stature_cm": (m.height_m * 100.0 * 100.0).round() / 100.0,
                "bust_cm": (m.bust_m * 100.0 * 100.0).round() / 100.0,
                "waist_cm": (m.waist_m * 100.0 * 100.0).round() / 100.0,
                "hip_cm": (m.hip_m * 100.0 * 100.0).round() / 100.0,
                "arm_length_cm": (m.arm_m * 100.0 * 100.0).round() / 100.0,
                "inseam_cm": (m.inseam_m * 100.0 * 100.0).round() / 100.0,
            },
            "reference_only_cm": {
                "shoulder_width_cm": self.shoulder_width_cm,
                "back_waist_length_cm": self.back_waist_length_cm,
            },
            "vertex_count": surface.vertices.len(),
            "triangle_count": surface.triangles.len(),
        }))
    }

    /// Draft a T-shirt tailored to this preset's grounded neutral standing body so initial
    /// panel placement clears the shoulders and arms instead of using 1.75 m mannequin heights.
    pub fn draft_tshirt(&self, subdivisions: u32) -> Result<GarmentTemplate, String> {
        let (surface, joints) = self.build_posed_surface(None)?;
        let m = avatar_shape::measure(&surface, &joints)?;
        let l_sh = joints
            .get("joint-l-shoulder")
            .copied()
            .ok_or("Missing joint-l-shoulder landmark")?;
        let r_sh = joints
            .get("joint-r-shoulder")
            .copied()
            .ok_or("Missing joint-r-shoulder landmark")?;
        let d = TshirtMeasurements::default();
        let scale = m.height_m / 1.75;
        presets::tshirt(
            &TshirtMeasurements {
                bust_m: m.bust_m,
                hip_m: m.hip_m,
                ease_m: d.ease_m,
                length_m: d.length_m * scale,
                shoulder_m: l_sh.distance(r_sh) + 0.08,
                sleeve_m: d.sleeve_m * scale,
                cuff_m: d.cuff_m,
                top_m: l_sh.y.max(r_sh.y) + 0.09,
            },
            subdivisions,
        )
    }

    /// Draft a skirt tailored to this preset's grounded neutral standing body.
    pub fn draft_skirt(&self, subdivisions: u32) -> Result<GarmentTemplate, String> {
        let (surface, joints) = self.build_posed_surface(None)?;
        let m = avatar_shape::measure(&surface, &joints)?;
        let [_, waist_y, hip_y] = avatar_shape::girth_heights(&surface, &joints)?;
        let d = SkirtMeasurements::default();
        presets::skirt(
            &SkirtMeasurements {
                waist_m: m.waist_m,
                hip_m: m.hip_m,
                ease_m: d.ease_m,
                hip_depth_m: (waist_y - hip_y).max(0.10),
                length_m: d.length_m * m.height_m / 1.75,
                flare_m: d.flare_m,
                waist_height_m: waist_y,
            },
            subdivisions,
        )
    }

    /// Draft a sleeveless dress tailored to this preset's grounded neutral standing body.
    pub fn draft_dress(&self, subdivisions: u32) -> Result<GarmentTemplate, String> {
        let (surface, joints) = self.build_posed_surface(None)?;
        let m = avatar_shape::measure(&surface, &joints)?;
        let l_sh = joints
            .get("joint-l-shoulder")
            .copied()
            .ok_or("Missing joint-l-shoulder landmark")?;
        let r_sh = joints
            .get("joint-r-shoulder")
            .copied()
            .ok_or("Missing joint-r-shoulder landmark")?;
        let d = DressMeasurements::default();
        let scale = m.height_m / 1.75;
        presets::dress(
            &DressMeasurements {
                bust_m: m.bust_m,
                hip_m: m.hip_m,
                ease_m: d.ease_m,
                length_m: d.length_m * scale,
                shoulder_m: l_sh.distance(r_sh) + 0.03,
                hip_depth_m: d.hip_depth_m * scale,
                flare_m: d.flare_m,
                top_m: l_sh.y.max(r_sh.y) + 0.09,
            },
            subdivisions,
        )
    }

    /// Draft a set-in sleeve shirt tailored around this preset's grounded neutral standing body.
    pub fn draft_shirt(&self, subdivisions: u32) -> Result<GarmentTemplate, String> {
        let (surface, joints) = self.build_posed_surface(None)?;
        let m = avatar_shape::measure(&surface, &joints)?;
        let mut arms = [
            [
                joints
                    .get("joint-l-shoulder")
                    .copied()
                    .ok_or("Missing joint-l-shoulder landmark")?,
                joints
                    .get("joint-l-elbow")
                    .copied()
                    .ok_or("Missing joint-l-elbow landmark")?,
            ],
            [
                joints
                    .get("joint-r-shoulder")
                    .copied()
                    .ok_or("Missing joint-r-shoulder landmark")?,
                joints
                    .get("joint-r-elbow")
                    .copied()
                    .ok_or("Missing joint-r-elbow landmark")?,
            ],
        ];
        if arms[0][0].x < arms[1][0].x {
            arms.swap(0, 1);
        }
        let s = ShirtMeasurements::default();
        let scale = m.height_m / 1.75;
        presets::shirt_around(
            &ShirtMeasurements {
                bust_m: m.bust_m,
                hip_m: m.hip_m,
                ease_m: s.ease_m,
                length_m: s.length_m * scale,
                shoulder_m: arms[0][0].distance(arms[1][0]) + 0.05,
                upper_arm_m: s.upper_arm_m * m.bust_m / 0.88,
                sleeve_m: s.sleeve_m * scale,
                cuff_m: s.cuff_m * m.bust_m / 0.88,
                top_m: arms[0][0].y.max(arms[1][0].y) + 0.09,
                arms,
            },
            subdivisions,
            Some(&surface.vertices),
        )
    }

    /// Seed a draft measurement document in the preset's neutral frame.
    /// The caller identifies the frame and meshes. The reference points need
    /// placement on the actual body before the caller confirms measurement paths.
    pub fn to_avatar_measurements(
        &self,
        frame: AvatarFrame,
        meshes: MeshRoles,
    ) -> AvatarMeasurements {
        let points = self.landmarks;
        let landmarks = [
            ("hps", points.hps),
            ("bust_left", points.bust_left),
            ("bust_right", points.bust_right),
            ("armhole_front", points.armhole_front),
            ("armhole_back", points.armhole_back),
            ("waist_cb", points.waist_cb),
            ("hip_side", points.hip_side),
        ]
        .into_iter()
        .map(|(id, position_m)| Landmark {
            id: id.into(),
            position_m,
        })
        .collect();
        AvatarMeasurements {
            version: 1,
            units: LengthUnit::Metres,
            frame,
            meshes,
            landmarks,
            measurements: Vec::new(),
        }
    }
}

/// Stable identifiers for the ten diagnostic postures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PostureId {
    APoseNeutral,
    TPoseCalibration,
    ArmsRaisedHigh,
    ArmsForwardReach,
    ArmsCrossedHug,
    TorsoBendForward,
    #[serde(rename = "seated_90deg")]
    Seated90Deg,
    WalkLeftStride,
    WalkRightStride,
    TorsoTwistEditorial,
}

impl PostureId {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::APoseNeutral => "a_pose_neutral",
            Self::TPoseCalibration => "t_pose_calibration",
            Self::ArmsRaisedHigh => "arms_raised_high",
            Self::ArmsForwardReach => "arms_forward_reach",
            Self::ArmsCrossedHug => "arms_crossed_hug",
            Self::TorsoBendForward => "torso_bend_forward",
            Self::Seated90Deg => "seated_90deg",
            Self::WalkLeftStride => "walk_left_stride",
            Self::WalkRightStride => "walk_right_stride",
            Self::TorsoTwistEditorial => "torso_twist_editorial",
        }
    }
}

/// A native pose and the garment features to inspect at that pose.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TryOnPosture {
    pub id: PostureId,
    /// XYZ Euler degrees about FashionCraft's rest axes, keyed by Anny bone.
    pub pose: Pose,
    pub diagnostic_focus: Vec<String>,
}

fn posture(id: PostureId, focus: &[&str], rotations: &[(&str, [f64; 3])]) -> TryOnPosture {
    TryOnPosture {
        id,
        pose: Pose(
            rotations
                .iter()
                .map(|&(bone, angles)| (bone.into(), angles))
                .collect(),
        ),
        diagnostic_focus: focus.iter().map(|&item| item.into()).collect(),
    }
}

/// Ten repeatable diagnostic snapshots in test order. Sitting and walking
/// articulate the limbs about the standing root. Use a scene transform when
/// placing the seated avatar on furniture or aligning the stride with a floor.
pub fn ten_posture_suite() -> [TryOnPosture; 10] {
    use PostureId::*;

    [
        posture(
            APoseNeutral,
            &["Shoulder seam balance", "Baseline hem level"],
            &[
                ("upperarm01.L", [0., 0., 0.]),
                ("upperarm01.R", [0., 0., 0.]),
            ],
        ),
        posture(
            TPoseCalibration,
            &["Armhole symmetry", "Sleeve hang"],
            &[
                ("upperarm01.L", [0., 0., 50.]),
                ("upperarm01.R", [0., 0., -50.]),
            ],
        ),
        posture(
            ArmsRaisedHigh,
            &["Armhole binding", "Underarm lift"],
            &[
                ("clavicle.L", [0., 0., 8.]),
                ("clavicle.R", [0., 0., -8.]),
                ("upperarm01.L", [0., 0., 112.]),
                ("upperarm01.R", [0., 0., -112.]),
            ],
        ),
        posture(
            ArmsForwardReach,
            &["Upper-back tension", "Sleeve-cap pull"],
            &[
                ("clavicle.L", [0., -6., 0.]),
                ("clavicle.R", [0., 6., 0.]),
                ("upperarm01.L", [-87., 0., -40.]),
                ("upperarm01.R", [-87., 0., 40.]),
            ],
        ),
        posture(
            ArmsCrossedHug,
            &["Back-width strain"],
            &[
                ("clavicle.L", [0., -7., 0.]),
                ("clavicle.R", [0., 7., 0.]),
                ("upperarm01.L", [-78., 0., -30.]),
                ("upperarm01.R", [-64., 0., 30.]),
                ("lowerarm01.L", [0., 0., -98.]),
                ("lowerarm01.R", [0., 0., 98.]),
            ],
        ),
        posture(
            TorsoBendForward,
            &["Back waist strain", "Hem ride-up"],
            &[
                ("spine04", [10., 0., 0.]),
                ("spine03", [13., 0., 0.]),
                ("spine02", [12., 0., 0.]),
                ("spine01", [10., 0., 0.]),
                ("upperarm01.L", [-32., 0., -20.]),
                ("upperarm01.R", [-32., 0., 20.]),
            ],
        ),
        posture(
            Seated90Deg,
            &["Hip and thigh tension", "Front lap creasing"],
            &[
                ("upperleg01.L", [-90., 0., 0.]),
                ("upperleg01.R", [-90., 0., 0.]),
                // Compensate for the rest knee angle in the bundled skeleton.
                ("lowerleg01.L", [83., 0., 0.]),
                ("lowerleg01.R", [83., 0., 0.]),
                ("upperarm01.L", [-12., 0., -24.]),
                ("upperarm01.R", [-12., 0., 24.]),
            ],
        ),
        posture(
            WalkLeftStride,
            &["Hem swing", "Left stride clearance"],
            &[
                ("root", [0., -5., 0.]),
                ("spine04", [0., 6., 0.]),
                ("spine02", [0., 6., 0.]),
                ("upperleg01.L", [-26., 0., 0.]),
                ("upperleg01.R", [13., 0., 0.]),
                ("lowerleg01.L", [12., 0., 0.]),
                ("lowerleg01.R", [23., 0., 0.]),
                ("upperarm01.L", [15., 0., -24.]),
                ("upperarm01.R", [-20., 0., 24.]),
            ],
        ),
        posture(
            WalkRightStride,
            &["Hem swing", "Right stride clearance"],
            &[
                ("root", [0., 5., 0.]),
                ("spine04", [0., -6., 0.]),
                ("spine02", [0., -6., 0.]),
                ("upperleg01.L", [13., 0., 0.]),
                ("upperleg01.R", [-26., 0., 0.]),
                ("lowerleg01.L", [23., 0., 0.]),
                ("lowerleg01.R", [12., 0., 0.]),
                ("upperarm01.L", [-20., 0., -24.]),
                ("upperarm01.R", [15., 0., 24.]),
            ],
        ),
        posture(
            TorsoTwistEditorial,
            &["Diagonal bodice drag"],
            &[
                ("spine04", [0., 8., 0.]),
                ("spine03", [0., 9., 0.]),
                ("spine02", [0., 10., 0.]),
                ("spine01", [0., 9., -4.]),
                ("upperarm01.L", [-10., 0., -20.]),
                ("upperarm01.R", [6., 0., 22.]),
            ],
        ),
    ]
}

/// Configuration for staged A-pose settle followed by progressive pose-interpolation VBD cloth
/// simulation on an Anny-rigged Asian dress form.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PostureSimConfig {
    /// VBD steps to close seams and settle cloth on neutral standing A-pose.
    pub settle_steps: usize,
    /// Post-transition VBD relaxation steps at the target posture.
    pub relax_steps: usize,
    /// Physical duration (seconds) of the A-pose -> target-pose motion.
    pub transition_duration_s: f64,
    /// Maximum per-substep displacement (m) for avatar vertices inside the cloth proximity halo.
    /// Kept strictly below half the OGC contact radius (3 mm -> 1.5 mm) so limbs push cloth cleanly.
    pub max_near_body_step_m: f64,
    /// Maximum per-substep displacement (m) for avatar vertices outside the cloth proximity halo.
    pub max_far_body_step_m: f64,
    /// Half-width margin (m) expanding the cloth AABB to form the proximity halo.
    pub proximity_margin_m: f64,
    /// Optional RMS speed threshold (m/s) for early stopping during Stage 1 / Stage 3 once seams close.
    pub settle_rms: Option<f64>,
}

impl Default for PostureSimConfig {
    fn default() -> Self {
        Self {
            settle_steps: 45,
            relax_steps: 15,
            transition_duration_s: 1.0,
            max_near_body_step_m: BODY_STEP_M,
            max_far_body_step_m: 0.015,
            proximity_margin_m: 0.06,
            settle_rms: Some(0.02),
        }
    }
}

/// Reusable neutral A-pose base for simulating one or all 10 diagnostic postures without
/// repeating Stage-1 garment sewing and draping.
pub struct SettledAPose {
    pub rest_surface: SurfaceMesh,
    pub rest_joints: BTreeMap<String, DVec3>,
    pub rig: Rig,
    pub a_pose_state: State,
    pub settle_steps_accepted: usize,
    pub settle_stop_reason: Option<String>,
}

/// End-to-end result of staged VBD cloth simulation for one diagnostic posture.
pub struct PostureSimResult {
    pub posture: TryOnPosture,
    /// Floor-grounded (`min_y = 0`) posed avatar mesh matching `state.x`.
    pub surface: SurfaceMesh,
    /// Cloth state co-translated with `surface` to `y = 0`.
    pub state: State,
    pub stage1_steps: usize,
    pub transition_steps: usize,
    pub relax_steps: usize,
    pub total_steps: usize,
    pub stop_reason: Option<String>,
    /// Mean vertex displacement (m) from the initial flat pattern placement (in root frame).
    pub mean_displacement_from_initial_m: f64,
    /// Mean vertex displacement (m) from the settled A-pose baseline (in shared root frame,
    /// measured before floor-grounding so rigid Y grounding does not inflate motion).
    pub mean_displacement_from_a_pose_m: f64,
    /// Maximum vertex displacement (m) from the settled A-pose baseline (in shared root frame).
    pub max_displacement_from_a_pose_m: f64,
}

fn free_rms_speed(garment: &CompiledGarment, state: &State) -> f64 {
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

fn cloth_aabb(x: &[DVec3], margin: f64) -> (DVec3, DVec3) {
    let (min, max) = x.iter().fold(
        (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY)),
        |(lo, hi), &p| (lo.min(p), hi.max(p)),
    );
    let pad = DVec3::splat(margin);
    (min - pad, max + pad)
}

fn in_box(p: DVec3, lo: DVec3, hi: DVec3) -> bool {
    p.x >= lo.x && p.x <= hi.x && p.y >= lo.y && p.y <= hi.y && p.z >= lo.z && p.z <= hi.z
}

fn skin_blended(
    rig: &Rig,
    rest: &SurfaceMesh,
    from: &Pose,
    to: &Pose,
    fraction: f64,
) -> SurfaceMesh {
    let blend = from.blend(to, fraction);
    let transforms = rig.transforms(|bone| blend.get(bone).copied().unwrap_or_default());
    rig.skin(rest, &transforms)
}

/// Intermediate pose waypoints from neutral A-pose to `entry.pose` so articulated limbs
/// follow a collision-free human kinematic path (e.g., lifting arms forward clear of the
/// bust before crossing forearms in `arms_crossed_hug`).
fn transition_waypoints(entry: &TryOnPosture) -> Vec<Pose> {
    if entry.pose.is_empty() {
        return Vec::new();
    }
    match entry.id {
        PostureId::ArmsCrossedHug => {
            // Waypoint 1: lift upper arms forward clear of the bust while keeping elbows open so
            // forearms never sweep through the chest mesh before crossing.
            let mut forward_clear = Pose::default();
            for &(bone, angles) in &[
                ("clavicle.L", [0., -7., 0.]),
                ("clavicle.R", [0., 7., 0.]),
                ("upperarm01.L", [-78., 0., -10.]),
                ("upperarm01.R", [-64., 0., 10.]),
            ] {
                forward_clear.0.insert(bone.into(), angles);
            }
            vec![forward_clear, entry.pose.clone()]
        }
        _ => vec![entry.pose.clone()],
    }
}

fn ground_pair(surface: &mut SurfaceMesh, state: &mut State) {
    let min_y = surface
        .vertices
        .iter()
        .map(|v| v.y)
        .fold(f64::INFINITY, f64::min);
    if min_y.is_finite() && min_y.abs() > 1e-6 {
        for v in &mut surface.vertices {
            v.y -= min_y;
        }
        for p in &mut state.x {
            p.y -= min_y;
        }
    }
}

fn mean_max_displacement(a: &[DVec3], b: &[DVec3]) -> (f64, f64) {
    if a.is_empty() || a.len() != b.len() {
        return (0.0, 0.0);
    }
    let mut sum = 0.0;
    let mut max_d = 0.0_f64;
    for (p, q) in a.iter().zip(b) {
        let d = p.distance(*q);
        sum += d;
        max_d = max_d.max(d);
    }
    (sum / a.len() as f64, max_d)
}

/// Stage 1: Settle `garment` cleanly onto the neutral standing A-pose of `preset`.
pub fn settle_on_a_pose(
    preset: &AvatarPreset,
    garment: Arc<CompiledGarment>,
    settings: &VbdSettings,
    config: &PostureSimConfig,
) -> Result<SettledAPose, String> {
    let (rest_surface, rest_joints) = preset.build_posed_surface(None)?;
    let rig = Rig::new(&rest_joints, &rest_surface)?;
    let mut state = garment.initial_state.clone();
    let mut steps_accepted = 0usize;
    let mut run = || -> Result<(), String> {
        let mut solver = VbdSolver::new(garment.clone(), Some(&rest_surface), &state)?;
        for step_idx in 0..config.settle_steps {
            let metrics = solver.step(&mut state, settings, None)?;
            steps_accepted += 1;
            if let Some(threshold) = config.settle_rms
                && step_idx + 1 >= 20
                && metrics.max_seam_gap_m < 0.005
                && free_rms_speed(&garment, &state) <= threshold
            {
                break;
            }
        }
        Ok(())
    };
    let settle_stop_reason = run().err();
    Ok(SettledAPose {
        rest_surface,
        rest_joints,
        rig,
        a_pose_state: state,
        settle_steps_accepted: steps_accepted,
        settle_stop_reason,
    })
}

/// Stage 2 + 3: Progressively interpolate the avatar collider from the settled A-pose in `base`
/// to `target`, stepping VBD with cloth-proximity displacement control and atomic bisection
/// retry, then relax at the target pose and co-ground both avatar and cloth to `y = 0`.
pub fn simulate_posture_from_a_pose(
    base: &SettledAPose,
    garment: Arc<CompiledGarment>,
    target: PostureId,
    settings: &VbdSettings,
    config: &PostureSimConfig,
) -> Result<PostureSimResult, String> {
    let entry = posture_by_id(target.as_str())
        .ok_or_else(|| format!("Unknown posture id: {}", target.as_str()))?;
    let mut state = base.a_pose_state.clone();
    let mut current_surface = base.rest_surface.clone();
    let mut transition_steps = 0usize;
    let mut relax_steps = 0usize;
    let mut stop_reason = base.settle_stop_reason.clone();

    if stop_reason.is_none() && !entry.pose.is_empty() {
        let waypoints = transition_waypoints(&entry);
        let segment_duration = config.transition_duration_s / waypoints.len().max(1) as f64;
        let mut run_pose = || -> Result<(), String> {
            let mut solver = VbdSolver::new(garment.clone(), Some(&current_surface), &state)?;
            let max_transition_iters = 1600usize;
            let mut prev_pose = Pose::default();
            for target_pose in &waypoints {
                let mut frac = 0.0_f64;
                let mut hint_step = 0.05_f64;
                while frac < 1.0 - 1e-12 {
                    if transition_steps >= max_transition_iters {
                        return Err(format!(
                            "Progressive pose transition exceeded {max_transition_iters} steps at frac={frac:.4}"
                        ));
                    }
                    let (cmin, cmax) = cloth_aabb(&state.x, config.proximity_margin_m);
                    let mut step_frac = (1.0 - frac).min(hint_step);
                    let mut next_surface = skin_blended(
                        &base.rig,
                        &base.rest_surface,
                        &prev_pose,
                        target_pose,
                        (frac + step_frac).min(1.0),
                    );
                    for _ in 0..10 {
                        let mut near_moved = 0.0_f64;
                        let mut far_moved = 0.0_f64;
                        for (a, b) in current_surface.vertices.iter().zip(&next_surface.vertices) {
                            let d = a.distance(*b);
                            far_moved = far_moved.max(d);
                            if in_box(*a, cmin, cmax) || in_box(*b, cmin, cmax) {
                                near_moved = near_moved.max(d);
                            }
                        }
                        if near_moved <= config.max_near_body_step_m
                            && far_moved <= config.max_far_body_step_m
                        {
                            break;
                        }
                        let near_ratio = if near_moved > config.max_near_body_step_m {
                            config.max_near_body_step_m / near_moved
                        } else {
                            1.0
                        };
                        let far_ratio = if far_moved > config.max_far_body_step_m {
                            config.max_far_body_step_m / far_moved
                        } else {
                            1.0
                        };
                        let shrink = (0.9 * near_ratio.min(far_ratio)).clamp(0.1, 0.9);
                        let candidate = step_frac * shrink;
                        if candidate < 1e-5 {
                            break;
                        }
                        step_frac = candidate;
                        next_surface = skin_blended(
                            &base.rig,
                            &base.rest_surface,
                            &prev_pose,
                            target_pose,
                            (frac + step_frac).min(1.0),
                        );
                    }

                    // Step VBD against next_surface; guard against obstacle tunneling across cloth
                    // vertices (signed_distance <= 0) and bisect on tight-contact OGC rejection.
                    let mut accepted = false;
                    let mut last_err = None;
                    let mut try_frac = step_frac;
                    for retry in 0..10 {
                        let next_frac = (frac + try_frac).min(1.0);
                        if retry > 0 {
                            next_surface = skin_blended(
                                &base.rig,
                                &base.rest_surface,
                                &prev_pose,
                                target_pose,
                                next_frac,
                            );
                        }
                        // Prevent the moving avatar skin from jumping across a compressed cloth
                        // vertex onto its interior side where OGC's unsigned barrier would trap it.
                        if let Ok(next_collider) =
                            MeshCollider::new(Arc::new(next_surface.clone()), 500_000.0)
                        {
                            let min_sd = state
                                .x
                                .iter()
                                .map(|&p| next_collider.signed_distance(p))
                                .fold(f64::INFINITY, f64::min);
                            if min_sd <= 1e-4 && try_frac > 1e-5 && retry < 9 {
                                last_err = Some(format!(
                                    "Avatar surface approached cloth within {min_sd:.6} m at frac={next_frac:.4}"
                                ));
                                try_frac *= 0.5;
                                continue;
                            }
                        }
                        let delta = next_frac - frac;
                        let dt = (delta * segment_duration).clamp(1e-4, settings.dt);
                        let mut step_cfg = settings.clone();
                        step_cfg.dt = dt;
                        step_cfg.iterations = ((settings.iterations as f64 * dt / settings.dt)
                            .ceil() as usize)
                            .clamp(MIN_ITERATIONS.min(settings.iterations), settings.iterations);
                        solver.set_obstacle(&state.x, &next_surface)?;
                        match solver.step(&mut state, &step_cfg, None) {
                            Ok(_) => {
                                frac = next_frac;
                                current_surface = next_surface;
                                transition_steps += 1;
                                hint_step = (try_frac * 1.25).min(0.10);
                                accepted = true;
                                break;
                            }
                            Err(e) => {
                                let _ = solver.set_obstacle(&state.x, &current_surface);
                                last_err = Some(e);
                                try_frac *= 0.5;
                                if try_frac < 1e-5 {
                                    break;
                                }
                            }
                        }
                    }
                    if !accepted {
                        return Err(last_err.unwrap_or_else(|| {
                            format!("Pose transition rejected at frac={frac:.4}")
                        }));
                    }
                }
                prev_pose = target_pose.clone();
            }

            // Stage 3: Relax at the target posture so inertial motion damps into true drape.
            for r in 0..config.relax_steps {
                solver.step(&mut state, settings, None)?;
                relax_steps += 1;
                if let Some(threshold) = config.settle_rms
                    && r + 1 >= 8
                    && free_rms_speed(&garment, &state) <= threshold
                {
                    break;
                }
            }
            Ok(())
        };
        stop_reason = run_pose().err();
    }

    let (mean_disp_init, _) = mean_max_displacement(&state.x, &garment.initial_state.x);
    let (mean_disp_a, max_disp_a) = mean_max_displacement(&state.x, &base.a_pose_state.x);
    ground_pair(&mut current_surface, &mut state);

    Ok(PostureSimResult {
        posture: entry,
        surface: current_surface,
        state,
        stage1_steps: base.settle_steps_accepted,
        transition_steps,
        relax_steps,
        total_steps: base.settle_steps_accepted + transition_steps + relax_steps,
        stop_reason,
        mean_displacement_from_initial_m: mean_disp_init,
        mean_displacement_from_a_pose_m: mean_disp_a,
        max_displacement_from_a_pose_m: max_disp_a,
    })
}

/// Convenience helper: settle on neutral A-pose and simulate a single target posture.
pub fn simulate_posture_on_preset(
    preset: &AvatarPreset,
    garment: Arc<CompiledGarment>,
    target: PostureId,
    settings: &VbdSettings,
    config: &PostureSimConfig,
) -> Result<PostureSimResult, String> {
    let base = settle_on_a_pose(preset, garment.clone(), settings, config)?;
    simulate_posture_from_a_pose(&base, garment, target, settings, config)
}

/// Run staged progressive cloth simulation across ALL 10 diagnostic postures from one shared
/// settled A-pose baseline.
pub fn simulate_ten_postures(
    preset: &AvatarPreset,
    garment: Arc<CompiledGarment>,
    settings: &VbdSettings,
    config: &PostureSimConfig,
) -> Result<(SettledAPose, Vec<PostureSimResult>), String> {
    let base = settle_on_a_pose(preset, garment.clone(), settings, config)?;
    let mut results = Vec::with_capacity(10);
    for entry in ten_posture_suite() {
        results.push(simulate_posture_from_a_pose(
            &base,
            garment.clone(),
            entry.id,
            settings,
            config,
        )?);
    }
    Ok((base, results))
}

/// A diagnostic timeline with a half-second hold at each posture and 1.5-second
/// transitions. Markers use the same identifiers as the JSON posture suite.
pub fn ten_posture_animation() -> AvatarAnimation {
    let mut animation = AvatarAnimation {
        keys: Vec::new(),
        ..AvatarAnimation::default()
    };
    for (index, posture) in ten_posture_suite().into_iter().enumerate() {
        let time_s = 2.0 * index as f64;
        animation.markers.push(Marker {
            time_s,
            name: posture.id.as_str().into(),
        });
        animation.keys.push(PoseKey {
            time_s,
            pose: posture.pose.clone(),
        });
        animation.keys.push(PoseKey {
            time_s: time_s + 0.5,
            pose: posture.pose,
        });
    }
    animation
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::avatar_rig::{Rig, bone_names};
    use std::collections::HashSet;

    fn dimensions(preset: &AvatarPreset) -> [f64; 8] {
        [
            preset.stature_cm,
            preset.bust_cm,
            preset.waist_cm,
            preset.hip_cm,
            preset.shoulder_width_cm,
            preset.back_waist_length_cm,
            preset.arm_length_cm,
            preset.inseam_cm,
        ]
    }

    fn native_dimensions(body: BodyMeasurements) -> [f64; 6] {
        [
            body.height_m,
            body.bust_m,
            body.waist_m,
            body.hip_m,
            body.arm_m,
            body.inseam_m,
        ]
    }

    #[test]
    fn a_type_presets_are_ordered_and_convert_to_native_units() {
        for (preset, (id, stature, bust, waist)) in ASIAN_FEMALE_PRESETS.iter().zip([
            ("gbt_1335_160_84a", 160., 84., 68.),
            ("gbt_1335_165_88a", 165., 88., 72.),
            ("gbt_1335_170_92a", 170., 92., 76.),
        ]) {
            assert_eq!(avatar_preset(id), Some(preset));
            assert_eq!(
                [preset.stature_cm, preset.bust_cm, preset.waist_cm],
                [stature, bust, waist]
            );
            assert!((14.0..=18.0).contains(&(preset.bust_cm - preset.waist_cm)));
            assert!(preset.hip_cm > preset.bust_cm && preset.hip_cm <= 105.0);
            assert!((0.22..=0.25).contains(&(preset.shoulder_width_cm / stature)));
            assert!((0.23..=0.26).contains(&(preset.back_waist_length_cm / stature)));
            assert!((0.30..=0.35).contains(&(preset.arm_length_cm / stature)));
            assert!((0.44..=0.49).contains(&(preset.inseam_cm / stature)));
            assert_eq!(
                native_dimensions(preset.to_body_measurements()),
                [
                    stature,
                    bust,
                    waist,
                    preset.hip_cm,
                    preset.arm_length_cm,
                    preset.inseam_cm
                ]
                .map(|cm| cm / 100.0)
            );
        }
        for pair in ASIAN_FEMALE_PRESETS.windows(2) {
            for (smaller, larger) in dimensions(&pair[0]).into_iter().zip(dimensions(&pair[1])) {
                assert!(smaller < larger, "{smaller} must precede {larger}");
            }
        }
        assert!(avatar_preset("gbt_1335_165_88b").is_none());
    }

    #[test]
    fn preset_landmarks_round_trip_in_a_native_measurement_draft() {
        for preset in &ASIAN_FEMALE_PRESETS {
            let draft = preset.to_avatar_measurements(
                AvatarFrame {
                    avatar_id: preset.id.into(),
                    revision: 1,
                },
                MeshRoles {
                    visible_asset: "body".into(),
                    collision_asset: None,
                },
            );
            let readback = AvatarMeasurements::from_json(&draft.to_json().unwrap()).unwrap();
            assert_eq!(readback, draft);
            assert_eq!(readback.units, LengthUnit::Metres);
            assert!(readback.measurements.is_empty());
            let points: Vec<_> = readback.landmarks.iter().map(|p| p.id.as_str()).collect();
            assert_eq!(
                points,
                [
                    "hps",
                    "bust_left",
                    "bust_right",
                    "armhole_front",
                    "armhole_back",
                    "waist_cb",
                    "hip_side"
                ]
            );
            let p = preset.landmarks;
            assert!(p.hps.y < preset.stature_cm / 100.0);
            assert!(p.hps.y > p.bust_left.y && p.bust_left.y > p.waist_cb.y);
            assert!(p.waist_cb.y > p.hip_side.y && p.hip_side.y > preset.inseam_cm / 100.0);
            assert!(p.bust_left.x > 0.0 && p.bust_right.x < 0.0);
            assert!(p.armhole_front.z > 0.0 && p.armhole_back.z < 0.0);
            assert!(p.waist_cb.z < 0.0 && p.hip_side.x > 0.0);
        }
    }

    #[test]
    fn presets_make_anny_bodies_with_the_requested_native_measurements() {
        let targets = MacroTargets::bundled().unwrap();
        for preset in &ASIAN_FEMALE_PRESETS {
            let settings = preset.to_macro_body(targets).unwrap();
            settings.validate().unwrap();
            assert_eq!([settings.gender, settings.asian], [0.0, 1.0]);
            let (surface, joints) = preset
                .make_body()
                .unwrap_or_else(|err| panic!("{} could not be made: {err}", preset.id));
            let rig = Rig::new(&joints, &surface).unwrap();
            assert!(rig.is_anny());
            assert_eq!(rig.bones.len(), 104);
            let measured = native_dimensions(avatar_shape::measure(&surface, &joints).unwrap());
            let target = native_dimensions(preset.to_body_measurements());
            for (got, want) in measured.into_iter().zip(target) {
                assert!(
                    (got - want).abs() < 0.01,
                    "{} measured {measured:?}, target {target:?}",
                    preset.id
                );
            }
        }
    }

    #[test]
    fn posture_suite_round_trips_with_exact_ids_and_anny_bones() {
        let suite = ten_posture_suite();
        let json = serde_json::to_string(&suite).unwrap();
        assert_eq!(json, serde_json::to_string(&ten_posture_suite()).unwrap());
        let wire: serde_json::Value = serde_json::from_str(&json).unwrap();
        let ids: Vec<_> = wire
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["id"].as_str().unwrap())
            .collect();
        assert_eq!(
            ids,
            [
                "a_pose_neutral",
                "t_pose_calibration",
                "arms_raised_high",
                "arms_forward_reach",
                "arms_crossed_hug",
                "torso_bend_forward",
                "seated_90deg",
                "walk_left_stride",
                "walk_right_stride",
                "torso_twist_editorial",
            ]
        );
        assert_eq!(
            serde_json::from_str::<[TryOnPosture; 10]>(&json).unwrap(),
            suite
        );

        let anny: HashSet<_> = bone_names().collect();
        assert_eq!(anny.len(), 104);
        let unique: HashSet<_> = suite.iter().map(|p| p.id).collect();
        assert_eq!(unique.len(), 10);
        for (posture, id) in suite.iter().zip(ids) {
            assert_eq!(posture.id.as_str(), id);
            assert!(!posture.diagnostic_focus.is_empty());
            assert!(
                posture
                    .diagnostic_focus
                    .iter()
                    .all(|focus| !focus.trim().is_empty())
            );
            assert!(!posture.pose.0.is_empty());
            posture.pose.validate().unwrap();
            for (bone, angles) in &posture.pose.0 {
                assert!(anny.contains(bone.as_str()), "{id} uses {bone}");
                assert!(
                    angles.iter().all(|angle| angle.is_finite()),
                    "{id} uses {angles:?}"
                );
            }
        }
    }

    #[test]
    fn postures_produce_finite_transforms_and_the_expected_joint_motion() {
        use PostureId::*;

        let surface =
            SurfaceMesh::parse_obj(include_str!("../assets/makehuman/mannequin.obj")).unwrap();
        #[derive(Deserialize)]
        struct Mannequin {
            landmarks: BTreeMap<String, DVec3>,
        }
        let mannequin: Mannequin =
            serde_json::from_str(include_str!("../assets/makehuman/measurements.json")).unwrap();
        let rig = Rig::new(&mannequin.landmarks, &surface).unwrap();
        assert!(rig.is_anny());
        let suite = ten_posture_suite();
        for posture in &suite {
            let transforms = rig.transforms(|bone| posture.pose.rotation(bone));
            assert_eq!(transforms.len(), 104);
            assert!(
                transforms
                    .iter()
                    .all(|t| t.matrix3.is_finite() && t.translation.is_finite()),
                "{:?} generated a non-finite transform",
                posture.id
            );
            assert!(
                rig.skin(&surface, &transforms)
                    .vertices
                    .iter()
                    .all(|p| p.is_finite())
            );
        }

        let joint = |id, bone| {
            let pose = &suite.iter().find(|p| p.id == id).unwrap().pose;
            rig.posed_bones(pose)[rig.bone(bone).unwrap()].0
        };
        for (shoulder, wrist) in [("upperarm01.L", "wrist.L"), ("upperarm01.R", "wrist.R")] {
            assert!(joint(APoseNeutral, wrist).y < joint(APoseNeutral, shoulder).y - 0.25);
            assert!(
                (joint(TPoseCalibration, wrist).y - joint(TPoseCalibration, shoulder).y).abs()
                    < 0.04
            );
            assert!(joint(ArmsRaisedHigh, wrist).y > joint(ArmsRaisedHigh, "head").y + 0.10);
            assert!(joint(ArmsForwardReach, wrist).z > joint(ArmsForwardReach, shoulder).z + 0.30);
            assert!(joint(ArmsCrossedHug, wrist).z > joint(ArmsCrossedHug, shoulder).z + 0.10);
        }
        assert!(joint(ArmsCrossedHug, "wrist.L").x < -0.04);
        assert!(joint(ArmsCrossedHug, "wrist.R").x > 0.04);
        assert!(joint(TorsoBendForward, "head").z > joint(APoseNeutral, "head").z + 0.18);

        for (hip, knee, ankle) in [
            ("upperleg01.L", "lowerleg01.L", "foot.L"),
            ("upperleg01.R", "lowerleg01.R", "foot.R"),
        ] {
            let thigh = (joint(Seated90Deg, knee) - joint(Seated90Deg, hip)).normalize();
            let calf = (joint(Seated90Deg, ankle) - joint(Seated90Deg, knee)).normalize();
            assert!(thigh.z > 0.97 && calf.y < -0.97);
            assert!(thigh.dot(calf).abs() < 0.03);
        }
        assert!(joint(WalkLeftStride, "foot.L").z > joint(WalkLeftStride, "foot.R").z + 0.30);
        assert!(joint(WalkRightStride, "foot.R").z > joint(WalkRightStride, "foot.L").z + 0.30);
        assert!(joint(WalkLeftStride, "wrist.R").z > joint(WalkLeftStride, "wrist.L").z);
        assert!(joint(WalkRightStride, "wrist.L").z > joint(WalkRightStride, "wrist.R").z);
        assert!(
            joint(TorsoTwistEditorial, "upperarm01.R").z
                > joint(TorsoTwistEditorial, "upperarm01.L").z + 0.14
        );
    }

    #[test]
    fn animation_reaches_and_holds_each_diagnostic_posture() {
        let animation = ten_posture_animation();
        animation.validate().unwrap();
        assert_eq!(animation.markers.len(), 10);
        assert_eq!(animation.keys.len(), 20);
        assert_eq!(animation.duration(), 18.5);
        let anny: Vec<_> = bone_names().collect();
        for (marker, posture) in animation.markers.iter().zip(ten_posture_suite()) {
            assert_eq!(marker.name, posture.id.as_str());
            for offset in [0.0, 0.25, 0.5] {
                let held = animation.pose_at(marker.time_s + offset);
                for bone in &anny {
                    let angle = |p: &Pose| p.0.get(*bone).copied().unwrap_or([0.; 3]);
                    assert_eq!(
                        angle(&held),
                        angle(&posture.pose),
                        "{} at {bone}",
                        marker.name
                    );
                }
            }
        }
        let transition = animation.pose_at(1.25);
        transition.validate().unwrap();
        let roll = transition.0["upperarm01.L"][2];
        assert!(roll > 0.0 && roll < 50.0);
    }

    #[test]
    fn build_posed_surface_grounds_seated_avatar_and_measures_3d_body() {
        let preset = avatar_preset("gbt_1335_165_88a").unwrap();
        let (rest, rest_joints) = preset.build_posed_surface(None).unwrap();
        let summary = preset.measured_body_summary(&rest, &rest_joints).unwrap();
        assert!((summary["measured_3d_cm"]["stature_cm"].as_f64().unwrap() - 165.0).abs() < 1.0);
        let (seated, _) = preset
            .build_posed_surface(Some(PostureId::Seated90Deg))
            .unwrap();
        let min_y = seated
            .vertices
            .iter()
            .map(|v| v.y)
            .fold(f64::INFINITY, f64::min);
        assert!(min_y.abs() < 1e-4, "seated avatar should be floor-grounded, got min_y={min_y}");
        assert!(posture_by_id("seated_90deg").is_some());
    }

    #[test]
    fn ten_posture_cloth_simulation_succeeds_on_gbt_1335_165_88a() {
        let preset = avatar_preset("gbt_1335_165_88a").unwrap();
        let template = preset.draft_tshirt(1).unwrap();
        let garment = Arc::new(template.compile().unwrap());
        let settings = crate::atelier_bridge::recommended_vbd_settings(50.0);
        let config = PostureSimConfig::default();

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let (base, results) = pool
            .install(|| simulate_ten_postures(preset, garment.clone(), &settings, &config))
            .unwrap();

        assert!(base.settle_stop_reason.is_none());
        assert_eq!(results.len(), 10);

        let expected_ids: Vec<_> = ten_posture_suite().iter().map(|p| p.id).collect();
        let got_ids: Vec<_> = results.iter().map(|r| r.posture.id).collect();
        assert_eq!(got_ids, expected_ids);

        let mut root_positions: BTreeMap<PostureId, Vec<DVec3>> = BTreeMap::new();
        for res in &results {
            let pid = res.posture.id.as_str();
            assert!(
                res.stop_reason.is_none(),
                "{pid} stopped early: {:?}",
                res.stop_reason
            );
            assert!(res.total_steps > 0, "{pid} accepted 0 steps");
            assert!(res.state.time.is_finite(), "{pid} non-finite time");
            assert!(
                res.state
                    .x
                    .iter()
                    .chain(&res.state.v)
                    .all(|v| v.length_squared().is_finite()),
                "{pid} produced non-finite cloth state"
            );
            assert!(
                res.surface
                    .vertices
                    .iter()
                    .all(|v| v.length_squared().is_finite()),
                "{pid} produced non-finite avatar surface"
            );

            // Floor grounding check on posed avatar surface.
            let min_y = res
                .surface
                .vertices
                .iter()
                .map(|v| v.y)
                .fold(f64::INFINITY, f64::min);
            assert!(min_y.abs() < 1e-4, "{pid} avatar not grounded: min_y={min_y}");

            // Valid non-degenerate cloth surface normals on every triangle (matching OGC / fit-maps).
            for tri in &garment.mesh.triangles {
                let [a, b, c] = tri.vertices.map(|i| res.state.x[i]);
                assert!(
                    !crate::ogc::initial_face_is_degenerate(a, b, c),
                    "{pid} has degenerate cloth triangle"
                );
                let unit_n = (b - a).cross(c - a).normalize();
                assert!(
                    unit_n.is_finite() && (unit_n.length() - 1.0).abs() < 1e-6,
                    "{pid} has invalid cloth triangle normal: {unit_n:?}"
                );
            }

            // Zero avatar penetration and bounded seam gap / strain.
            let collider = MeshCollider::new(Arc::new(res.surface.clone()), 500_000.0).unwrap();
            let max_pen_mm = res
                .state
                .x
                .iter()
                .map(|&p| (-1000.0 * collider.signed_distance(p)).max(0.0))
                .fold(0.0_f64, f64::max);
            assert!(
                max_pen_mm <= 1e-6,
                "{pid} penetrated avatar by {max_pen_mm:.4} mm"
            );

            let max_seam_gap_mm = garment
                .seams
                .iter()
                .flat_map(|s| &s.probes)
                .map(|probe| 1000.0 * probe.gap(&res.state.x).length())
                .fold(0.0_f64, f64::max);
            assert!(
                max_seam_gap_mm < 5.0,
                "{pid} open seam gap too large: {max_seam_gap_mm:.2} mm"
            );

            let mut strains: Vec<f64> = garment
                .mesh
                .triangles
                .iter()
                .map(|tri| {
                    let mat = &garment.materials[tri.material];
                    let fiber = crate::energy::fiber_frame(&res.state.x, tri, mat);
                    let [warp, weft] = fiber.stretch;
                    let [a, b] = [warp * warp, weft * weft];
                    let shear = warp * weft * fiber.shear_cosine;
                    let largest = (0.5 * (a + b + (a - b).hypot(2.0 * shear))).sqrt();
                    100.0 * (largest - 1.0).max(0.0)
                })
                .collect();
            let max_strain_pct = strains.iter().copied().fold(0.0_f64, f64::max);
            let rank = strains.len() - strains.len() / 20 - 1;
            let p95_strain_pct = *strains.select_nth_unstable_by(rank, f64::total_cmp).1;
            assert!(
                p95_strain_pct < 25.0 && max_strain_pct < 75.0,
                "{pid} excessive strain: p95={p95_strain_pct:.2}%, max={max_strain_pct:.2}%"
            );

            // Real posture-driven cloth motion (never identical static geometry).
            assert!(
                res.mean_displacement_from_initial_m > 0.05,
                "{pid} did not drape away from initial flat placement: {:.4} m",
                res.mean_displacement_from_initial_m
            );
            if res.posture.id != PostureId::APoseNeutral {
                assert!(
                    res.transition_steps > 0,
                    "{pid} took 0 transition steps"
                );
                assert!(
                    res.mean_displacement_from_a_pose_m > 0.01
                        && res.max_displacement_from_a_pose_m > 0.05,
                    "{pid} did not deform distinctly from A-pose: mean={:.4} m, max={:.4} m",
                    res.mean_displacement_from_a_pose_m,
                    res.max_displacement_from_a_pose_m
                );
            }
            // Shift back to centroid-free frame to compare pure garment shapes across key poses.
            let mean = res.state.x.iter().copied().sum::<DVec3>() / res.state.x.len() as f64;
            root_positions.insert(
                res.posture.id,
                res.state.x.iter().map(|&p| p - mean).collect(),
            );
        }

        // Verify extreme diagnostic postures produce distinct draped garment shapes.
        let key_poses = [
            PostureId::APoseNeutral,
            PostureId::ArmsRaisedHigh,
            PostureId::ArmsCrossedHug,
            PostureId::TorsoBendForward,
            PostureId::Seated90Deg,
        ];
        for i in 0..key_poses.len() {
            for j in (i + 1)..key_poses.len() {
                let (a, b) = (&root_positions[&key_poses[i]], &root_positions[&key_poses[j]]);
                let rms = (a
                    .iter()
                    .zip(b)
                    .map(|(p, q)| p.distance_squared(*q))
                    .sum::<f64>()
                    / a.len() as f64)
                    .sqrt();
                assert!(
                    rms > 0.025,
                    "Postures {:?} and {:?} produced near-identical garment shape (rms={rms:.4} m)",
                    key_poses[i],
                    key_poses[j]
                );
            }
        }
    }
}
