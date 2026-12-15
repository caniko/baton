use crate::{
    model::Receipt,
    platform::{self, Upload},
};
use anyhow::{Result, bail, ensure};
use gpui::BackgroundExecutor;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use std::sync::Arc;
use uuid::Uuid;

#[derive(Clone)]
pub struct Client {
    pub executor: BackgroundExecutor,
    pub key: Arc<str>,
}
pub enum Body {
    Get,
    Json(Value),
    File(Upload),
}
pub struct Request {
    pub path: String,
    pub body: Body,
    pub revision: Option<u64>,
    pub key: String,
}
pub struct Response {
    pub status: u16,
    pub data: Vec<u8>,
    pub metadata: Option<String>,
}
impl Request {
    pub fn get(path: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            body: Body::Get,
            revision: None,
            key: String::new(),
        }
    }
    pub fn post(project: &str, revision: Option<u64>, path: &str, data: Value) -> Self {
        Self {
            path: scoped(project, path),
            body: Body::Json(data),
            revision,
            key: Uuid::new_v4().to_string(),
        }
    }
    pub fn headers(&self, token: &str) -> Vec<(&'static str, String)> {
        let mut h = Vec::new();
        if !token.is_empty() {
            h.push(("Authorization", format!("Bearer {token}")))
        }
        if !matches!(self.body, Body::Get) {
            h.extend([
                ("X-Baton", "1".into()),
                ("Idempotency-Key", self.key.clone()),
            ]);
        }
        if matches!(self.body, Body::Json(_)) {
            h.push(("Content-Type", "application/json".into()))
        }
        if let Some(n) = self.revision {
            h.push(("If-Match", n.to_string()))
        }
        h
    }
}
pub fn scoped(project: &str, path: &str) -> String {
    if project.is_empty() {
        path.into()
    } else {
        format!("{path}?project={project}")
    }
}
pub fn artifact(project: &str, sha: &str) -> String {
    scoped(project, &format!("artifacts/{sha}"))
}
impl Client {
    pub async fn request(&self, r: Request) -> Result<Response> {
        let response = platform::send(self, r).await?;
        if !(200..300).contains(&response.status) {
            let data: Value = serde_json::from_slice(&response.data)?;
            let msg = data["message"].as_str().unwrap_or("Request failed");
            bail!("{} · {msg}", response.status)
        }
        Ok(response)
    }
    pub async fn get<T: DeserializeOwned>(&self, path: impl Into<String>) -> Result<T> {
        let r = self.request(Request::get(path)).await?;
        Ok(serde_json::from_slice(&r.data)?)
    }
    pub async fn submit(&self, r: Request) -> Result<Receipt> {
        let res = self.request(r).await?;
        Ok(serde_json::from_slice(&res.data)?)
    }
    pub async fn events(&self, project: &str, cursor: u64) -> Result<u64> {
        let res = self
            .request(Request::get(format!(
                "projects/{project}/events?cursor={cursor}"
            )))
            .await?;
        Ok(std::str::from_utf8(&res.data)?
            .lines()
            .rev()
            .find_map(|s| s.strip_prefix("id: "))
            .map(str::parse)
            .transpose()?
            .unwrap_or(cursor))
    }
    pub async fn upload(
        &self,
        project: &str,
        files: Vec<Upload>,
        mut options: Value,
        mut progress: impl FnMut(String),
    ) -> Result<()> {
        let len = files.len();
        ensure!(len > 0, "Choose media first");
        let mut ids = Vec::new();
        for (i, file) in files.into_iter().enumerate() {
            let (name, bytes) = platform::details(&file)?;
            progress(format!("Uploading {} / {len} · {name}", i + 1));
            let id = self
                .submit(Request::post(
                    project,
                    None,
                    &format!("projects/{project}/uploads"),
                    json!({"name":name,"bytes":bytes}),
                ))
                .await?
                .resource_id;
            let mut r = Request::post(project, None, &format!("uploads/{id}/content"), Value::Null);
            r.body = Body::File(file);
            let sha = self.submit(r).await?.resource_id;
            if ids.is_empty() {
                options["sha"] = sha.into()
            }
            ids.push(id);
            if options["kind"] != "sequence" || i + 1 == len {
                options["others"] = json!(ids[1..]);
                self.submit(Request::post(
                    project,
                    None,
                    &format!("uploads/{}/complete", ids[0]),
                    options.clone(),
                ))
                .await?;
                ids.clear();
            }
        }
        Ok(())
    }
}
