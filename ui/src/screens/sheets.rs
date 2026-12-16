use super::*;
use crate::{model::short, platform};
impl Ui<'_> {
    pub(super) fn sheet(&self, sheet: &Sheet) -> Div {
        self.within(&self.room.controls.sheet).dialog(sheet, self)
    }

    fn dialog(&self, sheet: &Sheet, fixed: &Ui<'_>) -> Div {
        let r = self.room;
        let p = &r.project;
        let title = match sheet {
            Sheet::Jobs => "Jobs and costs",
            Sheet::Import => "Import media",
            Sheet::Reference => "Import reference",
            Sheet::Trim => "Trim / cuts",
            Sheet::Export => "Export",
            Sheet::Plan(id) => match p.plans.get(id).map(|b| b.plan.stage.as_str()) {
                Some("tracking") => "Tracking plan",
                Some("final") => "Finish accepted",
                _ => "Preview plan",
            },
        };
        let header = row()
            .flex_shrink_0()
            .child(heading(title))
            .child(space())
            .child(fixed.button("Close", A::Close));
        let mut content = col()
            .gap(px(12.))
            .id("sheet")
            .track_scroll(&r.controls.sheet)
            .overflow_y_scroll()
            .min_h_0();
        match sheet {
            Sheet::Import | Sheet::Reference => {
                let v = &r.import;
                content = content
                    .child(self.select(
                        "Import as",
                        &v.kind,
                        vec![
                            ("video".into(), "Video".into()),
                            ("sequence".into(), "PNG sequence".into()),
                            ("reference".into(), "Reference still".into()),
                            ("lut".into(), "3D LUT · .cube".into()),
                        ],
                    ))
                    .child(self.button("Choose files", A::Pick))
                    .child(sub("Or drop files here. Review settings before importing."));
                for file in v.files.iter().take(4) {
                    if let Ok((name, bytes)) = platform::details(file) {
                        content = content.child(mono(format!("{name} · {bytes} B")))
                    }
                }
                if v.kind == "sequence" {
                    content=content.child(sub("Use zero-padded consecutive filenames. The sequence is sorted by name.")).child(self.select("PNG rate",&v.rate,r.caps.rates.iter().map(|v|(v.clone(),v.clone())).collect()))
                }
                if matches!(v.kind.as_str(), "sequence" | "reference") {
                    content = content
                        .child(sub("Still images use sRGB."))
                        .child(self.select(
                            "Alpha",
                            &v.flatten,
                            vec![
                                (String::new(), "Reject transparency".into()),
                                ("black".into(), "Flatten on black".into()),
                                ("white".into(), "Flatten on white".into()),
                            ],
                        ))
                }
                if v.kind == "video" {
                    content = content
                        .child(self.select(
                            "Color",
                            &v.color,
                            choice(&["tags", "bt709-limited", "bt709-full"]),
                        ))
                        .child(self.field("Audio stream", &v.audio, Kind::Number))
                        .child(sub("Leave empty for single-stream video. SDR only."))
                }
                content = content.child(self.btn(
                    format!("Import {}", v.files.len()),
                    A::Import,
                    !v.files.is_empty() && r.caps.worker,
                    true,
                ));
            }
            Sheet::Trim => {
                if let Some(s) = r.shot() {
                    let src = &p.sources[&s.source];
                    let w = &r.work;
                    content=content.child(sub("Picture and audio move together. Trimming or cutting retires the shot’s notes and approvals."))
                    .child(row().child(self.field("Source in",w.trim_start,Kind::Number)).child(self.field("Source out",w.trim_end,Kind::Number)))
                    .child(self.btn("Apply trim",A::Edit("trim"),w.trim_end>w.trim_start&&w.trim_end<=src.count,false)).child(section("Proposed cuts"));
                    for &n in src.cuts.iter().filter(|i| **i > s.start && **i < s.end) {
                        let mut cut = row()
                            .flex_shrink_0()
                            .child(self.check(
                                format!("Cut at {n}"),
                                A::Cut(n),
                                w.cuts.contains(&n),
                            ))
                            .child(mono(n.to_string()));
                        for i in [n - 1, n] {
                            if let Some(img_data) = r.viewer.thumb(&Room::thumbnail_path(p, s, i)) {
                                cut = cut.child(
                                    img(img_data)
                                        .flex_1()
                                        .min_w_0()
                                        .h(px(72.))
                                        .object_fit(ObjectFit::Contain),
                                )
                            }
                        }
                        content = content.child(cut);
                    }
                    content = content
                        .child(self.button("Detect cuts", A::Detect))
                        .child(self.btn(
                            "Confirm cuts",
                            A::Edit("confirm"),
                            !w.cuts.is_empty(),
                            true,
                        ))
                        .child(self.button("Remove from strip", A::Edit("remove")));
                }
            }
            Sheet::Jobs => {
                let b = &p.budget;
                content = content
                    .child(sub("External processing off · USD"))
                    .child(mono(format!(
                        "Available {} · Reserved {}",
                        money(b.available),
                        money(b.reserved)
                    )))
                    .child(mono(format!(
                        "Spent {} · Unresolved {}",
                        money(b.spent),
                        money(b.unresolved)
                    )));
                if p.jobs.is_empty() {
                    content = content.child(sub("No jobs yet"))
                }
                for j in &p.jobs {
                    let mut item = row()
                        .flex_wrap()
                        .child(line(j.kind.clone()))
                        .child(mono(j.stage.clone()))
                        .child(space());
                    if j.active() {
                        item = item.child(self.button("Cancel", A::Cancel(j.id.clone())))
                    }
                    content = content.child(item);
                    if let Some(error) = &j.error {
                        content = content.child(sub(error.message.clone()).text_color(rgb(ERROR)))
                    }
                }
            }
            Sheet::Plan(id) => {
                if let Some(b) = p.plans.get(id) {
                    let plan = &b.plan;
                    let q = &b.quote;
                    content = content.child(mono(format!(
                        "{}×{} → {}×{}  ·  {} fps",
                        plan.view[0], plan.view[1], p.size[0], p.size[1], p.rate
                    )));
                    for o in &plan.operations {
                        let n = &o.note;
                        let index = p
                            .shots
                            .iter()
                            .position(|s| s.id == o.shot)
                            .map_or(0, |i| i + 1);
                        content = content
                            .child(section(format!(
                                "Shot {index:02} · {}",
                                n.primitive.replace('_', " ")
                            )))
                            .child(line(format!("{}  ·  [{}, {})", n.text, n.start, n.end)));
                        if plan.stage == "tracking" {
                            content=content.child(sub(format!("SAM 2.1 Hiera small · {} anchors · {} px dilation · {} px feather. Up to 90 seconds of GPU time. Inspect the new matte. No generation.",n.anchors.len(),n.dilation,n.feather)))
                        } else if let Some(w) = &o.windows {
                            content = content.child(sub(format!(
                                "{} proposed windows · {} · native size unverified",
                                w.len(),
                                o.controls
                                    .as_ref()
                                    .map_or_else(|| "tracked mask".into(), |c| c.join(" + "))
                            )))
                        } else {
                            content = content.child(sub(format!(
                                "Exposure {} EV · contrast {} · warmth {} · {}",
                                n.grade.exposure,
                                n.grade.contrast,
                                n.grade.warmth,
                                n.grade
                                    .lut
                                    .as_ref()
                                    .map_or("No LUT", |id| p.assets[id].name.as_str())
                            )))
                        }
                        for reason in &o.blockers {
                            content = content.child(line(reason.clone()).text_color(rgb(ERROR)))
                        }
                    }
                    if !plan.excluded.is_empty() {
                        content = content.child(sub(format!(
                            "{} locked shots excluded",
                            plan.excluded.len()
                        )))
                    }
                    if plan.stage == "final" {
                        content=content.child(sub("Reuse the accepted canonical pixels. Review the final candidate separately."))
                    }
                    let label = match plan.stage.as_str() {
                        "tracking" => "Run tracking",
                        "final" => "Render final candidates",
                        _ => "Run previews",
                    };
                    content = content
                        .child(mono(format!(
                            "Upper bound: {} · plan {}",
                            q.upper.map_or_else(|| "Unknown".into(), money),
                            short(&plan.sha)
                        )))
                        .child(mono(format!("Quote expires {} UTC", expiry(q.expires))))
                        .child(self.btn(
                            label,
                            A::Authorize(plan.id.clone()),
                            r.caps.worker
                                && !plan.blocked
                                && q.upper == Some(0)
                                && !p.authorizations.contains_key(&plan.id),
                            true,
                        ));
                }
            }
            Sheet::Export => {
                content = content.child(section(format!(
                    "{} of {} shots ready",
                    p.ready(),
                    p.shots.len()
                )));
                for (i, s) in p.shots.iter().enumerate() {
                    content = content.child(mono(format!(
                        "Shot {:02}   ·   {}",
                        i + 1,
                        match s.selection.as_deref() {
                            None => "Choose delivery",
                            Some("original") => "Original",
                            Some(_) => "Approved final",
                        }
                    )))
                }
                content=content.child(sub("ZIP contains OTIO, selected media, notes, references, rejected alternatives and reviewed mattes. Inspect before sharing."))
                    .child(self.btn("Build package",A::Export,r.caps.worker&&!p.shots.is_empty()&&p.ready()==p.shots.len()&&!p.jobs.iter().any(|j|j.kind=="export"&&j.active()),true));
                if let Some(job) = p.jobs.iter().find(|j| j.kind == "export") {
                    content = content.child(sub(job
                        .error
                        .as_ref()
                        .map_or(&job.stage, |e| &e.message)
                        .clone()))
                }
                for x in p.exports.iter().rev() {
                    content = content.child(
                        row()
                            .child(mono(format!(
                                "Revision {} · {}",
                                x.revision,
                                short(&x.artifact)
                            )))
                            .child(self.button("Download ZIP", A::Download(x.artifact.clone()))),
                    );
                }
            }
        }
        col().min_h_0().child(header).child(content)
    }
}
fn expiry(epoch: i64) -> String {
    format!(
        "{:02}:{:02}:{:02}",
        epoch / 3600 % 24,
        epoch / 60 % 60,
        epoch % 60
    )
}
