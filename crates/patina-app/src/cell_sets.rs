//! Sets of cells kept beside a slide's current ones: what the window knows
//! of them, how they are drawn, the part of the Layers panel that lists
//! them, and the `cell-sets.*` commands (see `viewer/cell_sets.rs`).

use std::cell::RefCell;

use egui::{Color32, Pos2, Rect as ERect};
use patina_api::{Command, CommandResult, Extension, Menu, Registry, Viewer, json};
use patina_core::cell_sets::name_of;
use patina_core::prediction::{KeptCells, PredictionData, PredictionLayer, PredictionSummary};
use patina_core::{Detections, Rect, Viewport};
use serde_json::Value;

use crate::analysis::to_screen;

/// Outlines of kept sets, told apart from each other and from the usual
/// class colours. By place in the list.
const COLORS: [[u8; 3]; 6] = [
    [255, 140, 0],
    [0, 190, 255],
    [170, 220, 0],
    [255, 90, 170],
    [255, 215, 60],
    [150, 120, 255],
];

/// Most cells of a kept set drawn at once; from further away, a sample.
const MOST_DRAWN: usize = 10_000;

struct KeptSet {
    summary: PredictionSummary,
    /// Read when the set is first shown, switched to or compared.
    layer: Option<PredictionLayer>,
    visible: bool,
}

#[derive(Default)]
pub struct KeptSets {
    sets: Vec<KeptSet>,
    /// Bumped whenever the list or what is shown changes.
    pub generation: u64,
    /// What the current cells are called, at one generation of them.
    current: RefCell<Option<(u64, usize, String)>>,
    /// The last comparison: with which set, at which generation of the
    /// current cells, and what came out.
    pub compared: Option<(String, u64, Value)>,
}

impl KeptSets {
    pub fn is_empty(&self) -> bool {
        self.sets.is_empty()
    }

    fn at(&self, id: &str) -> Option<&KeptSet> {
        self.sets.iter().find(|s| s.summary.id == id)
    }

    pub fn has(&self, id: &str) -> bool {
        self.at(id).is_some()
    }

    pub fn shows(&self, id: &str) -> bool {
        self.at(id).is_some_and(|s| s.visible)
    }

    pub fn show(&mut self, id: &str, on: bool) -> Result<(), String> {
        let set = self.sets.iter_mut().find(|s| s.summary.id == id);
        set.ok_or_else(|| format!("this slide has no kept set of cells {id:?}"))?
            .visible = on;
        self.generation += 1;
        Ok(())
    }

    /// The set, if there is one, and its cells if they were read.
    pub fn layer(&self, id: &str) -> Option<Option<&PredictionLayer>> {
        self.at(id).map(|s| s.layer.as_ref())
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn summaries(&self) -> Vec<PredictionSummary> {
        self.sets.iter().map(|s| s.summary.clone()).collect()
    }

    pub fn put(&mut self, layer: PredictionLayer) {
        self.generation += 1;
        self.forget_comparison(&layer.id);
        let summary = layer.summary();
        let visible = self.shows(&layer.id);
        self.sets.retain(|s| s.summary.id != layer.id);
        self.sets.push(KeptSet {
            summary,
            layer: Some(layer),
            visible,
        });
        self.sort();
    }

    pub fn remove(&mut self, id: &str) {
        self.generation += 1;
        self.forget_comparison(id);
        self.sets.retain(|s| s.summary.id != id);
    }

    fn forget_comparison(&mut self, id: &str) {
        self.compared.take_if(|c| c.0 == id);
    }

    fn sort(&mut self) {
        self.sets
            .sort_by(|a, b| a.summary.name.cmp(&b.summary.name));
    }

    /// Follow what the project has: `stored` are all of the slide's layers.
    pub fn follow(&mut self, stored: &[PredictionSummary]) {
        let mut was = std::mem::take(&mut self.sets);
        for s in stored.iter().filter(|s| s.kind == "cells") {
            let old = was.iter().position(|w| w.summary.id == s.id);
            let mut set = old.map(|i| was.swap_remove(i)).unwrap_or(KeptSet {
                summary: s.clone(),
                layer: None,
                visible: false,
            });
            if set.summary.content != s.content {
                // Other cells: nobody asked to see these yet.
                (set.layer, set.visible) = (None, false);
                self.compared.take_if(|c| c.0 == s.id);
                self.generation += 1;
            }
            self.generation += u64::from(old.is_none());
            set.summary = s.clone();
            self.sets.push(set);
        }
        self.generation += was.len() as u64;
        for gone in was {
            self.forget_comparison(&gone.summary.id);
        }
        self.sort();
    }

    fn current_name(&self, cells: &Detections) -> String {
        let (generation, n) = (cells.generation(), cells.len());
        let mut known = self.current.borrow_mut();
        match &*known {
            Some((g, m, name)) if (*g, *m) == (generation, n) => name.clone(),
            _ => {
                let name = name_of(cells);
                *known = Some((generation, n, name.clone()));
                name
            }
        }
    }

    /// The current cells and the kept sets, as commands and the page around
    /// the browser's canvas read them.
    pub fn json(&self, cells: &Detections) -> Value {
        let current = (!cells.is_empty())
            .then(|| json!({ "name": self.current_name(cells), "cells": cells.len() }));
        let kept: Vec<Value> = self
            .sets
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let p = &s.summary.provenance;
                json!({
                    "id": s.summary.id,
                    "name": s.summary.name,
                    "cells": s.summary.count,
                    "visible": s.visible,
                    "color": COLORS[i % COLORS.len()],
                    "model": p.method,
                    "kept_at": p.created_at,
                    "kept_by": p.created_by,
                })
            })
            .collect();
        let compared = self.compared.as_ref();
        let compared = compared.filter(|c| c.1 == cells.generation());
        json!({
            "current": current,
            "kept": kept,
            "compared": compared.map(|(id, _, r)| json!({ "id": id, "result": r })),
        })
    }

    /// Draw the outlines of the sets that are shown, over the current cells.
    pub fn paint(&self, painter: &egui::Painter, vp: &Viewport, screen: Rect, opacity: f32) {
        for (i, set) in self.sets.iter().enumerate().filter(|(_, s)| s.visible) {
            let Some(PredictionData::Cells(KeptCells(cells))) = set.layer.as_ref().map(|l| &l.data)
            else {
                continue;
            };
            let [r, g, b] = COLORS[i % COLORS.len()];
            let color = Color32::from_rgba_unmultiplied(r, g, b, (opacity * 242.0) as u8);
            paint_set(painter, cells, vp, screen, color);
        }
    }
}

fn paint_set(
    painter: &egui::Painter,
    cells: &Detections,
    vp: &Viewport,
    screen: Rect,
    color: Color32,
) {
    let v = vp.visible_slide_rect(screen);
    let rect = [v.min.x, v.min.y, v.max.x, v.max.y].map(|n| n as f32);
    let mut mesh = egui::Mesh::default();
    if vp.zoom < 0.02 || cells.more_in_rect_than(rect, MOST_DRAWN) {
        let step = cells.len().div_ceil(2 * MOST_DRAWN).max(1);
        for i in (0..cells.len()).step_by(step) {
            let [x, y] = cells.centroid(i);
            if (rect[0]..=rect[2]).contains(&x) && (rect[1]..=rect[3]).contains(&y) {
                let at = to_screen(vp, screen, [x, y]);
                mesh.add_colored_rect(ERect::from_center_size(at, egui::vec2(1.5, 1.5)), color);
            }
        }
    } else {
        for i in cells.in_rect(rect) {
            let ring = cells.items()[i].outline().iter();
            let ring: Vec<Pos2> = ring.map(|p| to_screen(vp, screen, *p)).collect();
            crate::analysis::ring_quads(&mut mesh, &ring, 1.5, color);
        }
    }
    painter.add(mesh);
}

/// "1,204 cells".
fn cells(n: &Value) -> String {
    crate::viewer::count_cells(n.as_u64().unwrap_or(0) as usize)
}

/// What a comparison came to, in words: a line each.
pub fn compared_text(r: &Value) -> Vec<String> {
    let n = |k: &str| r[k].as_u64().unwrap_or(0) as usize;
    let count = |k: &str| crate::viewer::count_cells(n(k));
    let name = |k: &str| r[k].as_str().unwrap_or_default().to_owned();
    let mut lines = vec![
        format!("In both: {}", count("both")),
        format!(
            "Only in {} (current): {}",
            name("current"),
            count("only_current")
        ),
        format!("Only in {} (kept): {}", name("kept"), count("only_kept")),
    ];
    let reach = match r["reach_um"].as_f64() {
        Some(um) => format!("{um} µm"),
        None => format!("{} pixels", r["reach_px"].as_f64().unwrap_or(0.0).round()),
    };
    lines.push(format!(
        "Counted as the same cell when the centres are at most {reach} apart. Neither set is the truth."
    ));
    if let Some(k) = r["kappa"].as_f64() {
        lines.push(format!("Classes of the shared cells: Cohen's kappa {k:.2}"));
    }
    if n("left_out") > 0 {
        lines.push(format!(
            "{} left out: outside the area searched for both sets",
            count("left_out")
        ));
    } else if r["area_known"] == false {
        lines.push(
            "Where cells were looked for isn't recorded for both, so all cells are compared"
                .to_owned(),
        );
    }
    lines
}

/// Being typed in the panel: the id of the set to rename (none for the
/// current one) and its new name.
pub type Renaming = Option<(Option<String>, String)>;

/// A small button that is told apart from the same one of another set.
fn button(ui: &mut egui::Ui, text: &str, name: &str) -> egui::Response {
    let r = ui.small_button(text);
    r.widget_info(|| egui::WidgetInfo::labeled(egui::accesskit::Role::Button, true, name));
    r
}

/// The kept sets in the Cells card. Returns commands to run.
pub fn panel_section(
    ui: &mut egui::Ui,
    sets: &KeptSets,
    current: &Detections,
    renaming: &mut Renaming,
    editable: bool,
) -> Vec<(&'static str, Value)> {
    let mut run = Vec::new();
    if current.is_empty() && sets.is_empty() {
        return run;
    }
    let v = sets.json(current);
    ui.add_space(6.0);
    ui.strong("Sets of cells");
    if let Some(name) = v["current"]["name"].as_str() {
        ui.horizontal_wrapped(|ui| {
            ui.label(name);
            ui.weak(format!("{} · current", cells(&v["current"]["cells"])));
        });
        if editable {
            ui.horizontal(|ui| {
                if ui
                    .small_button("Keep a copy")
                    .on_hover_text("Keep these cells as they are now, beside the current ones")
                    .clicked()
                {
                    run.push(("cell-sets.keep", json!({})));
                }
                if button(ui, "Rename", &format!("Rename {name}, current")).clicked() {
                    *renaming = Some((None, name.to_owned()));
                }
            });
            rename_field(ui, None, renaming, &mut run);
        }
    }
    let kept = v["kept"].as_array().cloned().unwrap_or_default();
    for s in &kept {
        let id = s["id"].as_str().unwrap_or_default();
        let name = s["name"].as_str().unwrap_or_default();
        let part = |c: usize| s["color"][c].as_u64().unwrap_or(0) as u8;
        egui::Frame::group(ui.style())
            .inner_margin(egui::Margin::same(6))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    let mut on = s["visible"] == true;
                    let show = ui.checkbox(&mut on, "");
                    show.widget_info(|| {
                        let name = format!("Show {name}");
                        egui::WidgetInfo::selected(egui::accesskit::Role::CheckBox, true, on, name)
                    });
                    if show
                        .on_hover_text("Show its outlines over the current cells")
                        .changed()
                    {
                        run.push(("cell-sets.set", json!({ "id": id, "visible": on })));
                    }
                    let (dot, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                    let color = Color32::from_rgb(part(0), part(1), part(2));
                    ui.painter().rect_filled(dot, 2.0, color);
                    ui.label(name);
                    ui.weak(cells(&s["cells"]));
                });
                let day = s["kept_at"].as_str().and_then(|t| t.split('T').next());
                let model = s["model"].as_str().filter(|m| !m.is_empty() && *m != name);
                let about: Vec<&str> = model.into_iter().chain(day).collect();
                if !about.is_empty() {
                    ui.weak(about.join(" · "));
                }
                ui.horizontal_wrapped(|ui| {
                    if editable
                        && button(ui, "Switch to this", &format!("Switch to {name}"))
                            .on_hover_text(
                                "Measure, classify and explore these cells. The current ones are kept as a set",
                            )
                            .clicked()
                    {
                        run.push(("cell-sets.use", json!({ "id": id })));
                    }
                    if !v["current"].is_null() && button(ui, "Compare", &format!("Compare {name} with the current cells")).clicked() {
                        run.push(("cell-sets.compare", json!({ "id": id })));
                    }
                    if editable {
                        if button(ui, "Rename", &format!("Rename {name}")).clicked() {
                            *renaming = Some((Some(id.to_owned()), name.to_owned()));
                        }
                        if button(ui, "Remove", &format!("Remove {name}")).clicked() {
                            run.push(("cell-sets.remove", json!({ "id": id })));
                        }
                    }
                });
                rename_field(ui, Some(id), renaming, &mut run);
                if v["compared"]["id"] == id {
                    let r = &v["compared"]["result"];
                    for line in compared_text(r) {
                        ui.label(line);
                    }
                    if r["only_current"].as_u64().unwrap_or(0) > 0
                        && ui.small_button("Select those only in the current set").clicked()
                    {
                        run.push((
                            "cell-sets.compare",
                            json!({ "id": id, "select": "only_current" }),
                        ));
                    }
                }
            });
    }
    run
}

fn rename_field(
    ui: &mut egui::Ui,
    id: Option<&str>,
    renaming: &mut Renaming,
    run: &mut Vec<(&'static str, Value)>,
) {
    let Some((of, name)) = renaming else { return };
    if of.as_deref() != id {
        return;
    }
    let mut done = false;
    ui.horizontal(|ui| {
        let field = ui.add(egui::TextEdit::singleline(name).desired_width(140.0));
        let enter = field.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
        if (ui.small_button("Save").clicked() || enter) && !name.trim().is_empty() {
            let mut args = json!({ "name": name.trim() });
            if let Some(id) = id {
                args["id"] = id.into();
            }
            run.push(("cell-sets.rename", args));
            done = true;
        }
        done |= ui.small_button("Cancel").clicked();
    });
    if done {
        *renaming = None;
    }
}

pub struct CellSetCommands;

impl Extension for CellSetCommands {
    fn name(&self) -> &'static str {
        "cell-sets"
    }

    fn register(&self, r: &mut Registry) {
        use patina_core::Action::Annotate;

        let id =
            json!({ "type": "string", "description": "Id of a kept set, from cell-sets.list" });
        let mut add = |name: &'static str,
                       title: &'static str,
                       required: &[&str],
                       properties: Value,
                       about: &'static str,
                       changes: bool| {
            let op = name.split_once('.').expect("a dotted name").1;
            let schema =
                json!({ "type": "object", "required": required, "properties": properties });
            let c = Command::with_args(
                name,
                title,
                Menu::Analyze,
                schema,
                move |v: &mut dyn Viewer, args: &Value| -> CommandResult { v.cell_sets(op, args) },
            )
            .needs_slide()
            .hidden()
            .describe(about);
            r.add(match (changes, op) {
                (true, _) => c.requires(Annotate),
                (false, "list") => c.read_only(),
                _ => c,
            });
        };
        add(
            "cell-sets.list",
            "List sets of cells",
            &[],
            json!({}),
            "The open slide's current cells and the sets of cells kept beside them, each with its name, number of cells and the model that found it. The other commands on cells (detections.*, multiplex.*, explore.*) work on the current ones. When another model takes the place of the current cells, those are kept as a set by themselves.",
            false,
        );
        add(
            "cell-sets.keep",
            "Keep a copy of the cells",
            &[],
            json!({ "name": { "type": "string", "description": "What to call it (default: the name of the current cells, with \"copy\")" } }),
            "Keep the current cells as they are now, with their classes and measurements, as a set beside the current ones. With Undo.",
            true,
        );
        add(
            "cell-sets.add",
            "Add a set of cells",
            &["name", "cells"],
            json!({
                "name": { "type": "string" },
                "cells": { "type": "object", "description": "GeoJSON FeatureCollection of cell outlines in level-0 pixels, as detections.import-geojson takes" },
                "provenance": { "type": "object", "description": "Where they came from: method, version, digest" },
            }),
            "Add cells found elsewhere as a set of their own, without touching the current ones. With Undo.",
            true,
        );
        add(
            "cell-sets.use",
            "Switch to a set of cells",
            &["id"],
            json!({ "id": id }),
            "Make a kept set the current cells, to measure, classify and explore. The cells that were current are kept as a set in turn, so nothing is lost. With Undo.",
            true,
        );
        add(
            "cell-sets.set",
            "Show a set of cells",
            &["id", "visible"],
            json!({ "id": id, "visible": { "type": "boolean" } }),
            "Show or hide the outlines of a kept set over the current cells, in a colour of its own. Only in this window.",
            false,
        );
        add(
            "cell-sets.rename",
            "Rename a set of cells",
            &["name"],
            json!({ "id": { "type": "string", "description": "Id of a kept set (default: the current cells)" }, "name": { "type": "string" } }),
            "Give a set of cells another name. A kept set gets another id with it. With Undo.",
            true,
        );
        add(
            "cell-sets.remove",
            "Remove a set of cells",
            &["id"],
            json!({ "id": id }),
            "Remove a kept set of cells from the slide. The current cells stay. With Undo.",
            true,
        );
        add(
            "cell-sets.compare",
            "Compare two sets of cells",
            &["id"],
            json!({
                "id": id,
                "reach_um": { "type": "number", "description": "Most distance between the centres of the same cell, in µm (default 3)" },
                "select": { "type": "string", "enum": ["both", "only_current"], "description": "Also select these of the current cells" },
            }),
            "Compare the current cells with a kept set: how many cells both have, how many only one has, and how their classes agree on the shared ones. Cells are paired by how close their centres are, only in the area searched for both sets when that is recorded. It says nothing about the outlines, and neither set is the truth.",
            false,
        );
    }
}
