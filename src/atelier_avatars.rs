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
    avatar::SurfaceMesh,
    avatar_animation::{AvatarAnimation, Marker, PoseKey},
    avatar_maker::{MacroBody, MacroTargets},
    avatar_measurements::{AvatarFrame, AvatarMeasurements, Landmark, LengthUnit, MeshRoles},
    avatar_rig::Pose,
    avatar_shape::{self, BodyMeasurements},
};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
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
                ("upperarm01.L", [-74., 0., -48.]),
                ("upperarm01.R", [-57., 0., 48.]),
                ("lowerarm01.L", [0., 0., -86.]),
                ("lowerarm01.R", [0., 0., 86.]),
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
}
