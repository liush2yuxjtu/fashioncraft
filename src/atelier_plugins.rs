//! Optional company configuration. The host explicitly loads an external JSON file or leaves
//! the plugin disabled. Archive SKUs correspond to the garment template's fabric IDs.

use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::BufReader,
    path::Path,
};

pub const COMPANY_PLUGIN_ENV: &str = "ATELIER_COMPANY_PLUGIN";

#[derive(Default)]
pub enum CompanyPluginConfig {
    #[default]
    Disabled,
    Enabled(CompanyPlugin),
}

pub struct CompanyPlugin {
    fabrics: BTreeMap<String, FabricArchiveEntry>,
    et_prj: Option<EtPrjNaming>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PluginFile {
    fabrics: Vec<FabricArchiveEntry>,
    #[serde(default)]
    et_prj: Option<EtPrjNaming>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FabricArchiveEntry {
    pub sku: String,
    pub name: String,
    pub weave: String,
    pub gsm: f64,
    pub warp_stretch_pct: Option<f64>,
    pub weft_stretch_pct: Option<f64>,
    #[serde(default)]
    pub stretch_verified: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EtPrjNaming {
    strip_prefix: Option<String>,
    #[serde(default)]
    piece_aliases: BTreeMap<String, String>,
}

impl EtPrjNaming {
    /// An exact alias takes precedence over stripping the optional prefix.
    pub fn piece_name<'a>(&'a self, source_name: &'a str) -> &'a str {
        if let Some(alias) = self.piece_aliases.get(source_name) {
            return alias;
        }
        self.strip_prefix
            .as_deref()
            .and_then(|prefix| source_name.strip_prefix(prefix))
            .filter(|rest| !rest.is_empty())
            .unwrap_or(source_name)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StretchProblem {
    UnknownFabric,
    Unverified,
    MissingWarp,
    MissingWeft,
}

#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct StretchIssue {
    pub fabric_id: String,
    pub problems: Vec<StretchProblem>,
}

#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct StretchPreflight {
    pub issues: Vec<StretchIssue>,
}

impl StretchPreflight {
    pub fn passed(&self) -> bool {
        self.issues.is_empty()
    }
}

impl CompanyPluginConfig {
    /// Missing measurements and unverified entries may be retained in the archive. They
    /// block preflight if a piece actually uses that SKU.
    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("Cannot open company plugin: {e}"))?;
        let config: PluginFile = serde_json::from_reader(BufReader::new(file)).map_err(|e| {
            format!(
                "Invalid company plugin JSON at line {}, column {}",
                e.line(),
                e.column()
            )
        })?;
        let mut fabrics = BTreeMap::new();
        for entry in config.fabrics {
            if [&entry.sku, &entry.name, &entry.weave]
                .iter()
                .any(|value| value.trim().is_empty())
                || !entry.gsm.is_finite()
                || entry.gsm <= 0.0
                || [entry.warp_stretch_pct, entry.weft_stretch_pct]
                    .into_iter()
                    .flatten()
                    .any(|pct| !pct.is_finite() || pct < 0.0)
            {
                return Err("Invalid company fabric identity, weight, or stretch value".into());
            }
            if fabrics.insert(entry.sku.clone(), entry).is_some() {
                return Err("Duplicate SKU in company fabric archive".into());
            }
        }
        if config.et_prj.as_ref().is_some_and(|naming| {
            naming
                .piece_aliases
                .iter()
                .any(|(source, target)| source.trim().is_empty() || target.trim().is_empty())
        }) {
            return Err("ET PRJ piece aliases must have non-empty source and target names".into());
        }
        Ok(Self::Enabled(CompanyPlugin {
            fabrics,
            et_prj: config.et_prj,
        }))
    }

    /// An unset variable disables the plugin. An explicitly configured but unreadable file
    /// produces an error so a company run cannot proceed with the gate accidentally disabled.
    pub fn load_from_env(variable: &str) -> Result<Self, String> {
        match std::env::var_os(variable) {
            Some(path) => Self::load_from_path(path),
            None => Ok(Self::Disabled),
        }
    }

    pub fn fabric(&self, sku: &str) -> Option<&FabricArchiveEntry> {
        match self {
            Self::Enabled(plugin) => plugin.fabrics.get(sku),
            Self::Disabled => None,
        }
    }

    pub fn et_prj_naming(&self) -> Option<&EtPrjNaming> {
        match self {
            Self::Enabled(plugin) => plugin.et_prj.as_ref(),
            Self::Disabled => None,
        }
    }

    /// Disabled preflight returns before reading the input. Reports contain only the caller's
    /// fabric IDs and diagnostics. They omit the private measurements and naming rules.
    pub fn preflight_stretch<'a>(
        &self,
        fabric_ids: impl IntoIterator<Item = &'a str>,
    ) -> Option<StretchPreflight> {
        let Self::Enabled(plugin) = self else {
            return None;
        };
        let mut issues = Vec::new();
        for fabric_id in fabric_ids.into_iter().collect::<BTreeSet<_>>() {
            let mut problems = Vec::new();
            if let Some(entry) = plugin.fabrics.get(fabric_id) {
                if !entry.stretch_verified {
                    problems.push(StretchProblem::Unverified);
                }
                if entry.warp_stretch_pct.is_none() {
                    problems.push(StretchProblem::MissingWarp);
                }
                if entry.weft_stretch_pct.is_none() {
                    problems.push(StretchProblem::MissingWeft);
                }
            } else {
                problems.push(StretchProblem::UnknownFabric);
            }
            if !problems.is_empty() {
                issues.push(StretchIssue {
                    fabric_id: fabric_id.into(),
                    problems,
                });
            }
        }
        Some(StretchPreflight { issues })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn fixture() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sample_company_plugin.json")
    }

    #[test]
    fn disabled_does_not_consume_fabric_ids() {
        let config = CompanyPluginConfig::default();
        let ids = std::iter::once_with(|| panic!("Disabled preflight read its input"));
        assert!(matches!(config, CompanyPluginConfig::Disabled));
        assert!(config.preflight_stretch(ids).is_none());
        assert!(config.fabric("SYN-WOVEN").is_none());
        assert!(config.et_prj_naming().is_none());
        assert!(matches!(
            CompanyPluginConfig::load_from_env("FASHIONCRAFT_TEST_UNSET_COMPANY_PLUGIN").unwrap(),
            CompanyPluginConfig::Disabled
        ));
    }

    #[test]
    fn verified_woven_and_knit_pass() {
        let config = CompanyPluginConfig::load_from_path(fixture()).unwrap();
        let preflight = config.preflight_stretch(["SYN-WOVEN", "SYN-KNIT"]).unwrap();
        assert!(preflight.passed());
        let woven = config.fabric("SYN-WOVEN").unwrap();
        assert_eq!(woven.weave, "woven");
        assert_eq!(woven.warp_stretch_pct, Some(0.0));
        let knit = config.fabric("SYN-KNIT").unwrap();
        assert_eq!(knit.weave, "knit");
        assert!(knit.weft_stretch_pct.unwrap() > knit.warp_stretch_pct.unwrap());
    }

    #[test]
    fn missing_unverified_and_unknown_fabrics_block_once_per_sku() {
        let config = CompanyPluginConfig::load_from_path(fixture()).unwrap();
        let preflight = config
            .preflight_stretch(["SYN-MISSING", "UNKNOWN", "SYN-KNIT", "SYN-MISSING"])
            .unwrap();
        assert!(!preflight.passed());
        assert_eq!(preflight.issues.len(), 2);
        assert_eq!(preflight.issues[0].fabric_id, "SYN-MISSING");
        assert_eq!(
            preflight.issues[0].problems,
            [
                StretchProblem::Unverified,
                StretchProblem::MissingWarp,
                StretchProblem::MissingWeft,
            ]
        );
        assert_eq!(
            preflight.issues[1].problems,
            [StretchProblem::UnknownFabric]
        );
    }

    #[test]
    fn each_missing_axis_blocks_even_if_marked_verified() {
        let CompanyPluginConfig::Enabled(mut plugin) =
            CompanyPluginConfig::load_from_path(fixture()).unwrap()
        else {
            panic!("fixture did not enable the plugin")
        };
        let woven = plugin.fabrics.get_mut("SYN-WOVEN").unwrap();
        woven.warp_stretch_pct = None;
        let knit = plugin.fabrics.get_mut("SYN-KNIT").unwrap();
        knit.weft_stretch_pct = None;
        let report = CompanyPluginConfig::Enabled(plugin)
            .preflight_stretch(["SYN-WOVEN", "SYN-KNIT"])
            .unwrap();
        assert_eq!(report.issues[0].problems, [StretchProblem::MissingWeft]);
        assert_eq!(report.issues[1].problems, [StretchProblem::MissingWarp]);
    }

    #[test]
    fn et_prj_naming_is_opt_in() {
        let config = CompanyPluginConfig::load_from_path(fixture()).unwrap();
        let naming = config.et_prj_naming().unwrap();
        assert_eq!(naming.piece_name("TEST-FRT"), "front");
        assert_eq!(naming.piece_name("TEST-collar"), "collar");
        assert_eq!(naming.piece_name("back"), "back");
        assert_eq!(naming.piece_name("TEST-"), "TEST-");
    }

    #[test]
    fn invalid_archive_fails_instead_of_disabling_gate() {
        let dir = tempfile::tempdir_in(env!("CARGO_MANIFEST_DIR")).unwrap();
        let path = dir.path().join("plugin.json");
        let mut file: serde_json::Value =
            serde_json::from_reader(File::open(fixture()).unwrap()).unwrap();
        file["fabrics"][1]["sku"] = file["fabrics"][0]["sku"].clone();
        std::fs::write(&path, file.to_string()).unwrap();
        assert_eq!(
            CompanyPluginConfig::load_from_path(&path).err().unwrap(),
            "Duplicate SKU in company fabric archive"
        );
        file["fabrics"][0]["warp_stretch_pct"] = serde_json::json!(-1);
        std::fs::write(&path, file.to_string()).unwrap();
        assert!(CompanyPluginConfig::load_from_path(&path).is_err());
        assert!(CompanyPluginConfig::load_from_path(dir.path().join("absent.json")).is_err());
    }
}
