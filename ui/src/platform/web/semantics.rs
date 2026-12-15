use super::{document, window};
use crate::{
    app::{Action, Room},
    controls::{Control, Kind},
    viewer::Mode,
};
use gpui::{AsyncApp, Bounds, Context, Pixels, WeakEntity};
use wasm_bindgen::{JsCast, closure::Closure};
use web_sys::{Element, Event, HtmlInputElement, HtmlSelectElement};

fn node(tag: &str, id: &str) -> Element {
    let d = document();
    if let Some(e) = d.get_element_by_id(id) {
        if e.tag_name().eq_ignore_ascii_case(tag) {
            return e;
        }
        e.remove()
    }
    let e = d.create_element(tag).unwrap();
    e.set_id(id);
    let parent = d
        .get_element_by_id("controls")
        .unwrap_or_else(|| d.body().unwrap().into());
    parent.append_child(&e).unwrap();
    e
}
fn attr(el: &Element, k: &str, v: &str) {
    if el.get_attribute(k).as_deref() != Some(v) {
        el.set_attribute(k, v).unwrap();
    }
}
fn listener(name: &str, handler: impl FnMut(Event) + 'static) {
    let f = Closure::<dyn FnMut(Event)>::new(handler);
    window()
        .add_event_listener_with_callback(name, f.as_ref().unchecked_ref())
        .unwrap();
    f.forget();
}
fn update(view: &WeakEntity<Room>, cx: &AsyncApp, f: impl FnOnce(&mut Room, &mut Context<Room>)) {
    let mut cx = cx.clone();
    let _ = view.update(&mut cx, f);
}
pub fn listen(cx: &Context<Room>) {
    let controls = node("div", "controls");
    controls.set_attribute("aria-label", "Baton").unwrap();
    let files = node("input", "files");
    for (k, v) in [
        ("type", "file"),
        ("multiple", ""),
        ("hidden", ""),
        ("aria-label", "Media files"),
    ] {
        attr(&files, k, v)
    }
    for event in [
        "click",
        "input",
        "change",
        "focusin",
        "focusout",
        "keydown",
        "hashchange",
        "dragover",
        "drop",
    ] {
        let view = cx.weak_entity();
        let app = cx.to_async();
        listener(event, move |e| {
            if event == "hashchange" {
                let id = super::hash();
                update(&view, &app, |room, cx| {
                    if room.project.id != id && room.recent.is_some() {
                        room.act(Action::Open(id), cx)
                    }
                });
                return;
            }
            if event == "dragover" || event == "drop" {
                e.prevent_default();
            }
            let target = e.target().and_then(|v| v.dyn_into::<Element>().ok());
            if event == "drop"
                || event == "change" && target.as_ref().is_some_and(|t| t.id() == "files")
            {
                let list = if event == "drop" {
                    e.dyn_ref::<web_sys::DragEvent>()
                        .and_then(|d| d.data_transfer())
                        .and_then(|d| d.files())
                } else {
                    target.and_then(|t| t.unchecked_into::<HtmlInputElement>().files())
                };
                if let Some(files) = list {
                    let data = (0..files.length()).filter_map(|i| files.get(i)).collect();
                    if let Some(input) = document().get_element_by_id("files") {
                        input.unchecked_into::<HtmlInputElement>().set_value("");
                    }
                    update(&view, &app, |room, cx| {
                        if event == "drop" {
                            room.drop_files(data, cx);
                        } else {
                            room.set_files(data);
                            cx.notify()
                        }
                    });
                }
                return;
            }
            let Some(t) = target else { return };
            let Some(i) = t
                .id()
                .strip_prefix("cmd-")
                .and_then(|id| id.parse::<usize>().ok())
            else {
                return;
            };
            if event == "focusin" {
                update(&view, &app, |room, cx| {
                    room.controls.reveal = Some(i);
                    cx.notify()
                });
                return;
            }
            if event == "focusout" {
                if t.dyn_ref::<HtmlInputElement>()
                    .is_some_and(|input| input.type_() == "number" && input.value().is_empty())
                {
                    let (view, app) = (view.clone(), app.clone());
                    wasm_bindgen_futures::spawn_local(async move {
                        update(&view, &app, |_, cx| cx.notify())
                    });
                }
                return;
            }
            update(&view, &app, |room, cx| {
                let Some(c) = room
                    .controls
                    .list
                    .borrow()
                    .iter()
                    .find(|c| c.id == i)
                    .cloned()
                else {
                    return;
                };
                if c.disabled {
                    return;
                }
                let a = match event {
                    "keydown" => {
                        let key = e.unchecked_ref::<web_sys::KeyboardEvent>();
                        match key.key().as_str() {
                            "Escape" => Action::Close,
                            "Enter" if c.label == "Owner key" => Action::Connect,
                            "Enter" if c.label == "Project name" => Action::Create,
                            _ => return,
                        }
                    }
                    "click" if matches!(c.kind, Kind::Button | Kind::Checked(_)) => c.action,
                    "input" if !matches!(c.kind, Kind::Checked(_)) => {
                        let Action::Field(field) = c.action else {
                            return;
                        };
                        let value = if let Some(s) = t.dyn_ref::<HtmlSelectElement>() {
                            s.value()
                        } else {
                            t.unchecked_ref::<HtmlInputElement>().value()
                        };
                        Action::Set(field, value)
                    }
                    _ => return,
                };
                room.act(a, cx);
            });
        });
    }
}
pub fn begin(modal: bool) {
    let root = node("div", "controls");
    let was_modal = root.has_attribute("aria-modal");
    if modal != was_modal {
        if modal {
            if let Some(el) = document().active_element() {
                attr(&root, "data-return", &el.id());
            }
            attr(&root, "aria-modal", "true");
        } else {
            root.remove_attribute("aria-modal").ok();
        }
        wasm_bindgen_futures::spawn_local(async move {
            let root = node("div", "controls");
            let target = if modal {
                root.query_selector("[tabindex='1']").ok().flatten()
            } else {
                root.get_attribute("data-return")
                    .and_then(|id| document().get_element_by_id(&id))
            };
            if let Some(el) = target {
                let _ = el.unchecked_into::<web_sys::HtmlElement>().focus();
            }
        });
    }
    attr(&root, "role", if modal { "dialog" } else { "group" });
    if let Some(e) = document().get_element_by_id("monitor") {
        attr(&e, "hidden", "")
    }
}
pub fn finish(controls: &[Control]) {
    let active = controls
        .iter()
        .map(|c| c.id)
        .collect::<std::collections::HashSet<_>>();
    let children = node("div", "controls").children();
    for i in (0..children.length()).rev() {
        if let Some(el) = children.item(i)
            && let Some(id) = el
                .id()
                .strip_prefix("cmd-")
                .and_then(|i| i.parse::<usize>().ok())
            && !active.contains(&id)
        {
            el.remove();
        }
    }
}
fn position(el: &Element, b: Bounds<Pixels>) {
    let val = |p: Pixels| f32::from(p);
    attr(
        el,
        "style",
        &format!(
            "left:{}px;top:{}px;width:{}px;height:{}px",
            val(b.left()),
            val(b.top()),
            val(b.size.width).max(0.),
            val(b.size.height).max(0.)
        ),
    );
}
pub fn describe_frame(
    area: Bounds<Pixels>,
    bounds: Bounds<Pixels>,
    label: &str,
    count: usize,
    mode: Mode,
) {
    if node("div", "controls").has_attribute("aria-modal") {
        return;
    }
    let el = node("div", "monitor");
    el.remove_attribute("hidden").ok();
    attr(&el, "role", "img");
    attr(&el, "aria-label", label);
    attr(&el, "data-layers", &count.to_string());
    attr(&el, "data-mode", &format!("{mode:?}"));
    position(&el, area);
    attr(
        &el,
        "data-picture",
        &format!(
            "{},{},{},{}",
            f32::from(bounds.left()),
            f32::from(bounds.top()),
            f32::from(bounds.size.width),
            f32::from(bounds.size.height)
        ),
    );
}
pub fn announce(status: &str, error: &str) {
    let el = node("div", "notice");
    attr(
        &el,
        "role",
        if error.is_empty() { "status" } else { "alert" },
    );
    let value = if error.is_empty() { status } else { error };
    if el.text_content().as_deref() != Some(value) {
        el.set_text_content(Some(value))
    }
}
pub fn attach(order: usize, c: &Control, b: Bounds<Pixels>, clip: Bounds<Pixels>) {
    let tag = match c.kind {
        Kind::Options(_) => "select",
        Kind::Button => "button",
        _ => "input",
    };
    let el = node(tag, &format!("cmd-{}", c.id));
    attr(&el, "aria-label", &c.label);
    attr(&el, "title", &c.label);
    if c.disabled {
        attr(&el, "disabled", "")
    } else {
        el.remove_attribute("disabled").ok();
    }
    attr(&el, "tabindex", &(order + 1).to_string());
    position(&el, b.intersect(&clip));
    match &c.kind {
        Kind::Options(options) => {
            let s = el.unchecked_ref::<HtmlSelectElement>();
            let sig = format!("{options:?}");
            if el.get_attribute("data-options").as_ref() != Some(&sig) {
                el.set_text_content(None);
                for (key, label) in options {
                    let o = document().create_element("option").unwrap();
                    attr(&o, "value", key);
                    o.set_text_content(Some(label));
                    el.append_child(&o).unwrap();
                }
                attr(&el, "data-options", &sig);
            }
            s.set_value(&c.value);
        }
        Kind::Button => {
            if el.text_content().as_ref() != Some(&c.label) {
                el.set_text_content(Some(&c.label))
            }
        }
        kind => {
            let input = el.unchecked_ref::<HtmlInputElement>();
            let t = match kind {
                Kind::Slider(_, _, _) => "range",
                Kind::Number => "number",
                Kind::Checked(_) => "checkbox",
                _ if c.label == "Owner key" => "password",
                _ => "text",
            };
            attr(&el, "type", t);
            attr(&el, "autocomplete", "off");
            if let Kind::Checked(checked) = kind {
                input.set_checked(*checked);
                return;
            }
            if let Kind::Slider(lo, hi, step) = kind {
                attr(&el, "min", &lo.to_string());
                attr(&el, "max", &hi.to_string());
                attr(&el, "step", &step.to_string());
            }
            let current = input.value();
            let editing_empty = matches!(kind, Kind::Number)
                && current.is_empty()
                && document().active_element().as_ref() == Some(&el);
            if current != c.value && !editing_empty {
                input.set_value(&c.value)
            }
        }
    }
}
