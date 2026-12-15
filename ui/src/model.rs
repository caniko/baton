use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;

type Index<T> = BTreeMap<String, T>;

#[derive(Deserialize)]
pub struct Recent {
    pub id: String,
    pub name: String,
    #[serde(skip)]
    pub cover: Option<Cover>,
}
#[derive(Deserialize)]
pub struct Cover {
    pub rate: String,
    pub size: [u32; 2],
    pub shots: Vec<CoverShot>,
}
#[derive(Deserialize)]
pub struct CoverShot {
    pub source: String,
    pub start: u32,
}
impl Cover {
    pub fn path(&self, project: &str) -> Option<String> {
        let s = self.shots.first()?;
        Some(crate::api::scoped(
            project,
            &format!("sources/{}/frames/{}", s.source, s.start),
        ))
    }
}
#[derive(Deserialize, Default)]
pub struct Caps {
    pub worker: bool,
    pub tracking: bool,
    pub rates: Vec<String>,
}
#[derive(Deserialize, Default)]
pub struct Project {
    pub id: String,
    pub name: String,
    pub revision: u64,
    pub rate: String,
    pub size: [u32; 2],
    pub shots: Vec<Shot>,
    pub sources: Index<Source>,
    pub versions: Index<Take>,
    pub notes: Index<Note>,
    pub assets: Index<Asset>,
    pub looks: Vec<Look>,
    pub masks: Index<Mask>,
    pub plans: Index<Bundle>,
    pub authorizations: Index<Value>,
    pub reviews: Vec<Review>,
    pub jobs: Vec<Job>,
    pub budget: Budget,
    pub exports: Vec<Export>,
}
#[derive(Deserialize)]
pub struct Shot {
    pub id: String,
    pub source: String,
    pub revision: String,
    pub start: u32,
    pub end: u32,
    pub locked: bool,
    pub note: Option<String>,
    pub preview: Option<String>,
    pub selection: Option<String>,
    pub mask: Option<String>,
}
impl Shot {
    pub fn len(&self) -> u32 {
        self.end - self.start
    }
}
#[derive(Deserialize)]
pub struct Source {
    pub name: String,
    pub artifact: String,
    pub canonical: String,
    pub count: u32,
    pub cuts: Vec<u32>,
    pub rect: [u32; 4],
}
#[derive(Deserialize)]
pub struct Take {
    pub id: String,
    pub shot: String,
    pub revision: String,
    pub stage: String,
    pub plan: String,
    pub plan_sha: String,
    pub preview: Option<String>,
    pub parent: Option<String>,
    pub artifact: String,
    pub canonical: String,
    pub created: String,
    pub canceled: bool,
    pub view: [u32; 2],
}
impl Take {
    pub fn binding(&self) -> Value {
        json!({"version":self.id,"artifact":self.artifact,"plan_sha":self.plan_sha})
    }
    pub fn status(&self, p: &Project, s: &Shot) -> &'static str {
        if self.canceled {
            return "Canceled";
        }
        let op = p.plans[&self.plan]
            .plan
            .operations
            .iter()
            .find(|o| o.shot == s.id);
        if self.revision != s.revision
            || op.map(|o| &o.note.id) != s.note.as_ref()
            || self.stage == "final" && self.preview != s.preview
        {
            return "Stale";
        }
        match p
            .reviews
            .iter()
            .rev()
            .find(|r| r.version.as_ref() == Some(&self.id))
        {
            Some(r) if r.accept => "Accepted",
            Some(_) => "Rejected",
            None => "Ready",
        }
    }
}
#[derive(Deserialize)]
pub struct Review {
    pub version: Option<String>,
    pub mask: Option<String>,
    pub accept: bool,
}
#[derive(Deserialize)]
pub struct Asset {
    pub kind: String,
    pub name: String,
    pub image: Option<String>,
}
#[derive(Deserialize, Serialize, Clone, Default)]
pub struct Look {
    pub references: Vec<Reference>,
    pub intent: String,
    pub preserve: String,
}
#[derive(Deserialize, Serialize, Clone)]
pub struct Reference {
    pub id: String,
    pub role: String,
}
#[derive(Deserialize, Serialize, Clone, Copy, Debug, PartialEq)]
pub struct Vertex {
    pub x: f64,
    pub y: f64,
}
#[derive(Deserialize, Serialize, Clone)]
pub struct Anchor {
    pub frame: u32,
    pub points: Vec<Vertex>,
}
#[derive(Deserialize, Serialize, Clone, Default)]
pub struct Grade {
    pub exposure: f64,
    pub contrast: f64,
    pub warmth: f64,
    pub pivot: f64,
    pub strength: f64,
    pub lut: Option<String>,
}
#[derive(Deserialize, Serialize, Clone, Default)]
pub struct Note {
    #[serde(skip_serializing)]
    pub id: String,
    pub text: String,
    pub primitive: String,
    pub start: u32,
    pub end: u32,
    pub anchor: u32,
    pub grade: Grade,
    pub parent: Option<String>,
    pub reference: Option<String>,
    pub anchors: Vec<Anchor>,
    pub feather: u32,
    pub dilation: u32,
}
impl Note {
    pub fn empty(s: &Shot) -> Self {
        Self {
            end: s.len(),
            primitive: "deterministic".into(),
            grade: Grade {
                contrast: 1.,
                strength: 1.,
                pivot: 0.5,
                ..Default::default()
            },
            ..Default::default()
        }
    }
}
#[derive(Deserialize)]
pub struct Mask {
    pub id: String,
    pub note: String,
    pub support_sha: String,
    pub missing: u32,
    pub tracking: Option<String>,
    #[serde(default)]
    pub blocked: Vec<u32>,
    #[serde(default)]
    pub alerts: BTreeMap<u32, Vec<String>>,
    #[serde(default)]
    pub overlays: BTreeMap<u32, String>,
    pub anchors: BTreeMap<u32, Authored>,
}
#[derive(Deserialize)]
pub struct Authored {
    pub overlay: String,
}
#[derive(Deserialize)]
pub struct Bundle {
    pub plan: Plan,
    pub quote: Quote,
}
#[derive(Deserialize)]
pub struct Plan {
    pub id: String,
    pub sha: String,
    pub stage: String,
    pub blocked: bool,
    pub view: [u32; 2],
    pub excluded: Vec<String>,
    pub operations: Vec<Operation>,
}
#[derive(Deserialize)]
pub struct Operation {
    pub shot: String,
    pub note: Note,
    pub blockers: Vec<String>,
    pub windows: Option<Vec<Value>>,
    pub controls: Option<Vec<String>>,
}
#[derive(Deserialize)]
pub struct Quote {
    pub sha: String,
    pub upper: Option<i64>,
    pub expires: i64,
}
#[derive(Deserialize)]
pub struct Job {
    pub id: String,
    pub state: String,
    pub stage: String,
    pub kind: String,
    pub error: Option<JobError>,
}
#[derive(Deserialize)]
pub struct JobError {
    pub message: String,
}
impl Job {
    pub fn active(&self) -> bool {
        !matches!(self.state.as_str(), "succeeded" | "failed" | "canceled")
    }
}
#[derive(Deserialize, Default)]
pub struct Budget {
    pub available: i64,
    pub reserved: i64,
    pub spent: i64,
    pub unresolved: i64,
}
#[derive(Deserialize)]
pub struct Export {
    pub artifact: String,
    pub revision: u64,
}
#[derive(Deserialize)]
pub struct Receipt {
    pub resource_id: String,
    pub conflicts: Index<String>,
    pub revision: u64,
}

impl Project {
    pub fn fps(&self) -> f64 {
        let (p, q) = self.rate.split_once('/').unwrap_or((&self.rate, "1"));
        p.parse::<f64>().unwrap_or_default() / q.parse::<f64>().unwrap_or(1.)
    }
    pub fn timecode(&self, frame: u32) -> String {
        let rate = self.fps().round() as u32;
        let seconds = frame / rate;
        format!(
            "{:02}:{:02}:{:02}:{:02}",
            seconds / 3600,
            seconds / 60 % 60,
            seconds % 60,
            frame % rate
        )
    }
    pub fn mask(&self, s: &Shot) -> Option<&Mask> {
        let n = s.note.as_ref()?;
        if let Some(id) = &s.mask {
            self.masks.get(id)
        } else {
            self.masks.values().find(|m| &m.note == n)
        }
    }
    pub fn route(&self, suffix: &str) -> String {
        format!("projects/{}/{suffix}", self.id)
    }
    pub fn ready(&self) -> usize {
        self.shots.iter().filter(|s| s.selection.is_some()).count()
    }
}
pub fn money(micros: i64) -> String {
    format!("${:.2}", micros as f64 / 1e6)
}
pub fn short(id: &str) -> &str {
    id.get(..8).unwrap_or(id)
}
