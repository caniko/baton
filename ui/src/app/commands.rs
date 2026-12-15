use super::*;
impl Room {
    pub(super) fn set(&mut self, field: &str, value: String) {
        let n = &mut self.work.note;
        let v = &mut self.import;
        macro_rules! number {
            ($slot:expr) => {
                if let Ok(x) = value.parse() {
                    $slot = x
                } else {
                    return;
                }
            };
        }
        match field {
            "Owner key" => self.key = value,
            "Project name" => self.name = value,
            "Rate" => self.rate = value,
            "Canvas" => self.size = value,
            "Import as" => v.kind = value,
            "Color" => v.color = value,
            "PNG rate" => v.rate = value,
            "Alpha" => v.flatten = value,
            "Audio stream" => v.audio = value,
            "Visual intent" => self.work.look.intent = value,
            "Preserve" => self.work.look.preserve = value,
            "Reason" => self.work.reason = value,
            "Frame" | "Position" => {
                if let Ok(i) = value.parse() {
                    self.seek(i)
                }
            }
            "Wipe position" => number!(self.viewer.wipe),
            "Source in" => number!(self.work.trim_start),
            "Source out" => number!(self.work.trim_end),
            _ => {
                let selected = || (!value.is_empty()).then(|| value.clone());
                match field {
                    "Revision note" => n.text = value,
                    "Operation" => {
                        n.primitive = value;
                        if n.primitive != "localized_edit" {
                            n.anchors.clear()
                        }
                        self.viewer.mode = Mode::Parent;
                        self.viewer.stop()
                    }
                    "In" => number!(n.start),
                    "Out" => number!(n.end),
                    "Feather" => number!(n.feather),
                    "Dilation" => number!(n.dilation),
                    "Exposure" => number!(n.grade.exposure),
                    "Contrast" => number!(n.grade.contrast),
                    "Warmth" => number!(n.grade.warmth),
                    "Pivot" => number!(n.grade.pivot),
                    "Strength" => number!(n.grade.strength),
                    "LUT" => n.grade.lut = selected(),
                    "Reference" => n.reference = selected(),
                    "Parent take" => {
                        n.parent = selected();
                        n.anchors.clear();
                        self.viewer.stop();
                        self.viewer.mode = Mode::Parent
                    }
                    _ => return,
                }
                self.work.dirty = true;
            }
        }
    }
    pub(super) fn shot_action(&mut self, a: Action, cx: &mut Context<Self>) {
        let Some(s) = self.shot() else { return };
        let p = &self.project;
        match a {
            Action::Anchor => {
                self.work.note.anchor = self.viewer.frame;
                self.work.dirty = true
            }
            Action::Clear(all) => {
                self.work
                    .note
                    .anchors
                    .retain(|a| !all && a.frame != self.viewer.frame);
                self.work.dirty = true
            }
            Action::Reset => {
                self.work.note = saved(p, s);
                self.work.dirty = false
            }
            Action::Lock => self.submit(
                &format!("shots/{}/lock", s.id),
                json!({"locked":!s.locked}),
                After::Refresh,
                cx,
            ),
            Action::Detect => self.submit(&p.route("detect-cuts"), Value::Null, After::Refresh, cx),
            Action::Edit(op) => {
                let index = p
                    .shots
                    .iter()
                    .position(|v| v.id == s.id)
                    .unwrap_or_default();
                let mut data = json!({"action":op,"target":s.id});
                match op {
                    "trim" => {
                        data["start"] = self.work.trim_start.into();
                        data["end"] = self.work.trim_end.into()
                    }
                    "split" => data["index"] = self.viewer.frame.into(),
                    "earlier" | "later" => {
                        data["action"] = "move".into();
                        data["index"] = if op == "earlier" {
                            index.saturating_sub(1)
                        } else {
                            index + 1
                        }
                        .into()
                    }
                    "insert" => data["target"] = json!(s.source),
                    "confirm" => {
                        data["cuts"] = json!(
                            self.work
                                .cuts
                                .iter()
                                .map(|n| n - s.start)
                                .collect::<Vec<_>>()
                        )
                    }
                    _ => (),
                }
                self.submit(&p.route("timeline-revisions"), data, After::Edited, cx)
            }
            Action::Save => {
                let targets: Vec<_> = self.group().into_iter().filter(|s| !s.locked).collect();
                let revisions = targets.iter().map(|v| v.revision.clone()).collect();
                let (route, data) = if targets.len() == 1 && targets[0].id == s.id {
                    (format!("shots/{}/annotations", s.id), json!(self.work.note))
                } else {
                    (
                        p.route("annotations"),
                        json!({"shots":targets.iter().map(|s|&s.id).collect::<Vec<_>>(),"note":self.work.note}),
                    )
                };
                self.submit(&route, data, After::Saved(revisions), cx)
            }
            Action::Plan(stage) => {
                let (path, data) = match stage {
                    "tracking" => {
                        let Some(m) = self.mask() else { return };
                        (
                            format!("annotations/{}/tracking-plans", m.note),
                            json!({"mask":m.id,"support_sha":m.support_sha}),
                        )
                    }
                    "final" => (
                        p.route("final-plans"),
                        json!({"previews":self.group().iter().filter(|s|!s.locked).filter_map(|s|s.preview.as_ref()).map(|id|p.versions[id].binding()).collect::<Vec<_>>() }),
                    ),
                    _ => (
                        p.route("plans"),
                        json!({"shots":self.group().iter().map(|s|&s.id).collect::<Vec<_>>() }),
                    ),
                };
                self.submit(&path, data, After::Plan, cx)
            }
            Action::Matte(accept) => {
                if let Some(m) = self.mask() {
                    self.submit(
                        &format!("masks/{}/reviews", m.id),
                        json!({"support_sha":m.support_sha,"accept":accept}),
                        After::Refresh,
                        cx,
                    )
                }
            }
            Action::Review(accept, bulk) => {
                let ids = if bulk {
                    self.work.checked_takes.iter().collect::<Vec<_>>()
                } else {
                    vec![&self.work.take]
                };
                let decisions: Vec<_> = ids
                    .into_iter()
                    .filter_map(|id| p.versions.get(id))
                    .map(|v| {
                        let mut d = v.binding();
                        d["stage"] = json!(v.stage);
                        d["accept"] = accept.into();
                        d["reason"] = json!(self.work.reason);
                        d
                    })
                    .collect();
                self.submit(
                    &p.route("reviews"),
                    json!({"decisions":decisions}),
                    After::Reviewed,
                    cx,
                )
            }
            _ => unreachable!("not a shot command"),
        }
    }
}
fn saved(p: &Project, s: &Shot) -> Note {
    s.note
        .as_ref()
        .and_then(|k| p.notes.get(k))
        .cloned()
        .unwrap_or_else(|| Note::empty(s))
}
