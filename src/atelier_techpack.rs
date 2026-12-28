//! Versioned JSON tech pack for the authored base pattern. Style, BOM fields, and seam
//! locations follow the open Kobo schema. The piece list and provenance are FashionCraft
//! extensions. The CoatsDigital OpenTechPack example supplies a BOM and separate pattern
//! assets rather than a shared JSON schema for these fields.
//!
//! Schema references:
//! - <https://github.com/coatsdigital/opentechpack/tree/80002b71cb38035277b6e4e7cb181e04a372551e/examples/std%200.1>
//! - <https://github.com/kobo-labs-open-source/fashion-tech-pack-schema/tree/d15f203fe5f9f57f9f63ea3e14a7df6393be29f0/schema>

use crate::{
    atelier_bridge::export_seam_edge_graph,
    fcraft::sha256_hex,
    garment::{GarmentTemplate, seam::BoundaryRef, trims::TrimKind},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub const FORMAT: &str = "fashioncraft-open-tech-pack";
pub const SCHEMA_VERSION: &str = "1.0.0";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OpenTechPackExport {
    pub format: String,
    pub schema_version: String,
    pub style: StyleHeader,
    pub bill_of_materials: Vec<BomItem>,
    pub pieces: Vec<CutPiece>,
    pub construction: Construction,
    #[serde(default)]
    pub pom_measurements: Vec<PomMeasurement>,
    #[serde(default)]
    pub colorways: Vec<Colorway>,
    pub provenance: Provenance,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PomMeasurement {
    pub code: String,
    pub label: String,
    pub source_id: String,
    pub value_mm: f64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Colorway {
    pub id: String,
    pub name: String,
    pub fabrics: Vec<ColorwayFabric>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ColorwayFabric {
    pub fabric_id: String,
    pub fabric_name: String,
    pub hex_color: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StyleHeader {
    pub name: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BomItem {
    /// Stable fabric or trim ID within its category.
    pub source_id: String,
    #[serde(flatten)]
    pub material: BomComponent,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BomComponent {
    pub component: String,
    pub category: BomCategory,
    pub placement: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weight: Option<Quantity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub consumption: Option<Quantity>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BomCategory {
    Fabric,
    Button,
    Zipper,
    Trim,
    Hardware,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Quantity {
    pub value: f64,
    pub unit: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CutPiece {
    pub id: String,
    pub name: String,
    pub fabric_id: String,
    pub category: String,
    pub cut_right: u32,
    pub cut_left: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cut_on_fold_edge: Option<String>,
    /// All net boundary lengths of the piece as drawn, including cutouts, before allowances.
    pub net_perimeter_mm: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Construction {
    pub notes: Vec<String>,
    pub seams: Vec<ConstructionSeam>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConstructionSeam {
    pub id: String,
    pub location: String,
    pub side_a: Vec<SeamBoundary>,
    pub side_b: Vec<SeamBoundary>,
    pub length_a_mm: f64,
    pub length_b_mm: f64,
    pub ease_mm: f64,
    pub allow_ease: bool,
    pub reverse_b: bool,
    pub notch_count: usize,
    pub active: bool,
    pub has_fold: bool,
    pub has_zipper: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SeamBoundary {
    pub piece_id: String,
    pub edge: String,
    pub range: [f64; 2],
    pub reversed: bool,
}

impl From<&BoundaryRef> for SeamBoundary {
    fn from(boundary: &BoundaryRef) -> Self {
        use crate::garment::seam::Side;
        let edge = boundary.edge.as_deref().unwrap_or(match boundary.side {
            Side::Top => "top",
            Side::Right => "right",
            Side::Bottom => "bottom",
            Side::Left => "left",
        });
        Self {
            piece_id: boundary.panel.clone(),
            edge: edge.into(),
            range: boundary.range,
            reversed: boundary.reversed,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Provenance {
    pub plan_sha256: String,
    /// SHA-256 of the compact, key-sorted JSON document with this field omitted.
    pub sha256: String,
}

impl OpenTechPackExport {
    pub fn from_template(template: &GarmentTemplate) -> Result<Self, String> {
        template.compile()?;
        let graph = export_seam_edge_graph(template);
        let mut notes = Vec::new();
        let mut bill_of_materials: Vec<_> = template
            .fabrics
            .iter()
            .filter_map(|fabric| {
                let placement: Vec<_> = graph
                    .pieces
                    .iter()
                    .filter(|piece| piece.fabric_id == fabric.id)
                    .map(|piece| piece.piece_id.as_str())
                    .collect();
                if placement.is_empty() {
                    return None;
                }
                Some(BomItem {
                    source_id: fabric.id.clone(),
                    material: BomComponent {
                        component: fabric.name.clone(),
                        category: BomCategory::Fabric,
                        placement: placement.join(", "),
                        weight: Some(Quantity {
                            value: fabric.properties.density * 1000.0,
                            unit: "gsm".into(),
                        }),
                        consumption: None,
                    },
                })
            })
            .collect();
        for trim in &template.trims {
            let (category, component, consumption) = match &trim.kind {
                TrimKind::Button { .. } => (BomCategory::Button, "Button", Some((1.0, "pieces"))),
                // The drafting presets may draw the two zipper halves as separate trims.
                TrimKind::Zipper { .. } => (BomCategory::Zipper, "Zipper tape", None),
                TrimKind::Object { name, .. } => {
                    (BomCategory::Hardware, name.as_str(), Some((1.0, "pieces")))
                }
                TrimKind::Piping { path_m, .. } => {
                    let length_m = path_m.windows(2).map(|p| p[0].distance(p[1])).sum::<f64>();
                    (BomCategory::Trim, "Piping", Some((length_m, "meters")))
                }
                TrimKind::Buttonhole { .. }
                | TrimKind::Topstitch { .. }
                | TrimKind::Fray { .. } => {
                    let operation = match &trim.kind {
                        TrimKind::Buttonhole { .. } => "Buttonhole",
                        TrimKind::Topstitch { .. } => "Topstitch",
                        _ => "Frayed edge",
                    };
                    notes.push(format!("{operation} {} on {}", trim.id, trim.panel_id));
                    continue;
                }
            };
            bill_of_materials.push(BomItem {
                source_id: trim.id.clone(),
                material: BomComponent {
                    component: component.into(),
                    category,
                    placement: trim.panel_id.clone(),
                    weight: None,
                    consumption: consumption.map(|(value, unit)| Quantity {
                        value,
                        unit: unit.into(),
                    }),
                },
            });
        }
        for edge in graph
            .seam_edges
            .iter()
            .filter(|edge| edge.active && edge.has_zipper)
        {
            bill_of_materials.push(BomItem {
                source_id: format!("seam:{}", edge.seam_id),
                material: BomComponent {
                    component: "Zipper".into(),
                    category: BomCategory::Zipper,
                    placement: format!("{} / {}", edge.edge_a, edge.edge_b),
                    weight: None,
                    consumption: Some(Quantity {
                        value: 1.0,
                        unit: "pieces".into(),
                    }),
                },
            });
        }
        let pieces = graph
            .pieces
            .into_iter()
            .zip(&template.panels)
            .map(|(piece, panel)| {
                let holes_m = panel
                    .polygon
                    .iter()
                    .flat_map(|poly| &poly.holes)
                    .map(|hole| {
                        hole.points
                            .iter()
                            .zip(hole.points.iter().cycle().skip(1))
                            .map(|(a, b)| a.distance(*b))
                            .sum::<f64>()
                    })
                    .sum::<f64>();
                CutPiece {
                    id: piece.piece_id,
                    name: piece.name,
                    fabric_id: piece.fabric_id,
                    category: piece.category,
                    cut_right: piece.cut_right,
                    cut_left: piece.cut_left,
                    cut_on_fold_edge: panel.cutting.fold_edge.clone(),
                    net_perimeter_mm: ((piece.net_perimeter_mm + holes_m * 1000.0) * 100.0).round()
                        / 100.0,
                }
            })
            .collect();
        let seams: Vec<ConstructionSeam> = graph
            .seam_edges
            .into_iter()
            .zip(&template.seams)
            .map(|(edge, seam)| ConstructionSeam {
                id: edge.seam_id,
                location: format!("{} / {}", edge.edge_a, edge.edge_b),
                side_a: seam.side(false).map(SeamBoundary::from).collect(),
                side_b: seam.side(true).map(SeamBoundary::from).collect(),
                length_a_mm: edge.arc_length_a_mm,
                length_b_mm: edge.arc_length_b_mm,
                ease_mm: edge.ease_mm,
                allow_ease: edge.allow_ease,
                reverse_b: seam.reverse_b,
                notch_count: edge.notch_count,
                active: edge.active,
                has_fold: edge.has_fold,
                has_zipper: edge.has_zipper,
            })
            .collect();

        let mut pom_measurements = Vec::new();
        for panel in &template.panels {
            let (width_m, height_m) = if let Some(poly) = &panel.polygon {
                let mut min_x = f64::INFINITY;
                let mut min_y = f64::INFINITY;
                let mut max_x = f64::NEG_INFINITY;
                let mut max_y = f64::NEG_INFINITY;
                for pt in &poly.points {
                    min_x = min_x.min(pt.x);
                    min_y = min_y.min(pt.y);
                    max_x = max_x.max(pt.x);
                    max_y = max_y.max(pt.y);
                }
                ((max_x - min_x).max(0.0), (max_y - min_y).max(0.0))
            } else {
                (panel.pattern.width, panel.pattern.height)
            };
            pom_measurements.push(PomMeasurement {
                code: format!("POM_{}_WIDTH", panel.id.to_ascii_uppercase()),
                label: format!("{} max width", panel.name),
                source_id: panel.id.clone(),
                value_mm: (width_m * 1000.0 * 100.0).round() / 100.0,
            });
            pom_measurements.push(PomMeasurement {
                code: format!("POM_{}_LENGTH", panel.id.to_ascii_uppercase()),
                label: format!("{} max length", panel.name),
                source_id: panel.id.clone(),
                value_mm: (height_m * 1000.0 * 100.0).round() / 100.0,
            });
        }
        for seam in seams.iter().filter(|s| s.active) {
            pom_measurements.push(PomMeasurement {
                code: format!("POM_SEAM_{}", seam.id.to_ascii_uppercase()),
                label: format!("Seam {} length", seam.location),
                source_id: seam.id.clone(),
                value_mm: seam.length_a_mm,
            });
        }

        let colorway_fabrics: Vec<ColorwayFabric> = template
            .fabrics
            .iter()
            .map(|f| {
                let rgb = template
                    .fabric_appearance
                    .get(&f.id)
                    .map(|a| a.color_srgb)
                    .unwrap_or([235, 232, 224]);
                ColorwayFabric {
                    fabric_id: f.id.clone(),
                    fabric_name: f.name.clone(),
                    hex_color: format!("#{:02X}{:02X}{:02X}", rgb[0], rgb[1], rgb[2]),
                }
            })
            .collect();
        let colorways = vec![Colorway {
            id: "cw_default".into(),
            name: "Default".into(),
            fabrics: colorway_fabrics,
        }];

        let mut pack = Self {
            format: FORMAT.into(),
            schema_version: SCHEMA_VERSION.into(),
            style: StyleHeader {
                name: graph.style_name,
            },
            bill_of_materials,
            pieces,
            construction: Construction { notes, seams },
            pom_measurements,
            colorways,
            provenance: Provenance {
                plan_sha256: graph.plan_sha256,
                sha256: String::new(),
            },
        };
        pack.provenance.sha256 = pack.compute_digest()?;
        Ok(pack)
    }

    /// The sections accepted by Kobo's schema. The receiving application supplies its own
    /// required colorways and measurements. Keep this export as the source for piece geometry
    /// references, construction dimensions, and provenance.
    pub fn kobo_sections(&self) -> Value {
        json!({
            "style": self.style,
            "billOfMaterials": self.bill_of_materials.iter().map(|row| &row.material).collect::<Vec<_>>(),
            "construction": {
                "notes": self.construction.notes,
                "seams": self.construction.seams.iter().filter(|seam| seam.active)
                    .map(|seam| json!({"location": seam.location})).collect::<Vec<_>>(),
            }
        })
    }

    pub fn verify_digest(&self) -> Result<bool, String> {
        Ok(self.compute_digest()? == self.provenance.sha256)
    }

    fn compute_digest(&self) -> Result<String, String> {
        let mut payload = serde_json::to_value(self).map_err(|e| e.to_string())?;
        if let Some(provenance) = payload["provenance"].as_object_mut() {
            provenance.remove("sha256");
        }
        payload.sort_all_objects();
        let bytes = serde_json::to_vec(&payload).map_err(|e| e.to_string())?;
        Ok(sha256_hex(&bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::garment::trims::Trim;
    use glam::DVec2;

    fn template() -> GarmentTemplate {
        let mut template: GarmentTemplate =
            serde_json::from_str(include_str!("../examples/templates/two-panel.json")).unwrap();
        template.panels[0].cutting.left = 2;
        template.panels[0].cutting.fold_edge = Some("left".into());
        template.trims = vec![
            Trim {
                id: "closure".into(),
                panel_id: "left".into(),
                kind: TrimKind::Button {
                    center_m: DVec2::splat(0.2),
                    diameter_m: 0.015,
                },
            },
            Trim {
                id: "closure-hole".into(),
                panel_id: "right".into(),
                kind: TrimKind::Buttonhole {
                    start_m: DVec2::splat(0.2),
                    end_m: DVec2::new(0.22, 0.2),
                    width_m: 0.002,
                },
            },
        ];
        template
    }

    #[test]
    fn export_round_trips_style_bom_cut_pieces_and_construction() {
        let pack = OpenTechPackExport::from_template(&template()).unwrap();
        let wire = serde_json::to_string_pretty(&pack).unwrap();
        let readback: OpenTechPackExport = serde_json::from_str(&wire).unwrap();
        assert_eq!(readback, pack);
        assert!(readback.verify_digest().unwrap());
        assert_eq!(readback.style.name, "Two panels / nonmatching seam");
        let [fabric, button] = readback.bill_of_materials.as_slice() else {
            panic!("expected the fabric and physical button");
        };
        assert_eq!(fabric.material.category, BomCategory::Fabric);
        assert_eq!(fabric.material.weight.as_ref().unwrap().value, 200.0);
        assert_eq!(button.material.category, BomCategory::Button);
        assert_eq!(button.material.consumption.as_ref().unwrap().value, 1.0);
        assert_eq!(readback.pieces[0].fabric_id, fabric.source_id);
        assert_eq!(readback.pieces[0].cut_right, 1);
        assert_eq!(readback.pieces[0].cut_left, 2);
        assert_eq!(readback.pieces[0].cut_on_fold_edge.as_deref(), Some("left"));
        assert_eq!(readback.pieces[0].net_perimeter_mm, 2000.0);
        assert_eq!(readback.construction.seams[0].length_a_mm, 600.0);
        assert_eq!(readback.construction.seams[0].side_b[0].piece_id, "right");
        assert_eq!(
            readback.construction.notes,
            ["Buttonhole closure-hole on right"]
        );
        assert!(readback.pom_measurements.len() >= 5);
        assert_eq!(readback.colorways.len(), 1);
        assert!(readback.colorways[0].fabrics[0].hex_color.starts_with('#'));
    }

    #[test]
    fn digest_is_deterministic_and_covers_manufacturing_fields() {
        let template = template();
        let first = OpenTechPackExport::from_template(&template).unwrap();
        let mut second = OpenTechPackExport::from_template(&template).unwrap();
        assert_eq!(first.provenance, second.provenance);
        assert_eq!(first.provenance.sha256.len(), 64);
        assert_ne!(first.provenance.sha256, first.provenance.plan_sha256);
        second.pieces[0].cut_right += 1;
        assert!(!second.verify_digest().unwrap());
        second.pieces[0].cut_right -= 1;
        second.provenance.plan_sha256 = "other-plan".into();
        assert!(!second.verify_digest().unwrap());
    }

    #[test]
    fn sewn_zipper_counts_once_with_two_drawn_tapes() {
        let mut template = template();
        template
            .seam_zippers
            .insert("centre-seam".into(), Default::default());
        for panel in &template.panels {
            template.trims.push(Trim {
                id: format!("{}-tape", panel.id),
                panel_id: panel.id.clone(),
                kind: TrimKind::Zipper {
                    path_m: vec![DVec2::new(0.1, 0.1), DVec2::new(0.1, 0.5)],
                    width_m: 0.01,
                },
            });
        }
        let pack = OpenTechPackExport::from_template(&template).unwrap();
        let zipper_rows: Vec<_> = pack
            .bill_of_materials
            .iter()
            .filter(|row| row.material.category == BomCategory::Zipper)
            .collect();
        assert_eq!(zipper_rows.len(), 3);
        assert!(
            zipper_rows[..2]
                .iter()
                .all(|row| row.material.consumption.is_none())
        );
        assert_eq!(zipper_rows[2].source_id, "seam:centre-seam");
        assert_eq!(
            zipper_rows[2].material.consumption.as_ref().unwrap().value,
            1.0
        );
    }

    #[test]
    fn kobo_projection_uses_standard_keys_and_units() {
        let pack = OpenTechPackExport::from_template(&template()).unwrap();
        let sections = pack.kobo_sections();
        assert_eq!(
            sections["style"],
            json!({"name":"Two panels / nonmatching seam"})
        );
        assert_eq!(
            sections["billOfMaterials"][0],
            json!({
                "component": "Uncalibrated woven reference",
                "category": "fabric",
                "placement": "left, right",
                "weight": {"value": 200.0, "unit": "gsm"},
            })
        );
        assert_eq!(
            sections["billOfMaterials"][1]["consumption"]["unit"],
            "pieces"
        );
        assert_eq!(
            sections["construction"]["seams"][0],
            json!({"location": "left.right / right.left"})
        );
    }
}
