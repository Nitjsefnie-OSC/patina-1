//! The cells of a project's slides in numbers, one row for each slide, so
//! that they stand beside what else is known about the patients
//! ([`crate::measured`]): how many cells there are, the share of each class,
//! and how many there are for each mm².
//!
//! A density needs an area. It is the area of the outlines the cells are
//! counted in, and only where the cells were looked for in all of it. A
//! detection over a whole slide has looked at bare glass too, so without
//! outlines there is no density.

use std::collections::{BTreeMap, BTreeSet};

use geo::{Area, MultiPolygon, Rect, unary_union};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::analysis::Region;
use crate::annotation::{Annotation, difference};
use crate::clinical::{Measured, Origin, Row, Table};
use crate::detection::Detections;
use crate::multiplex::{RegionCounts, region_counts};
use crate::project::Slide;
use crate::setup::CASE_KEY;

const SLIDE: &str = "Slide";
const BY: &str = "Cells found by";
const CHECKED: &str = "Cells checked by a person";
const AREA: &str = "Area counted";
const CELLS: &str = "Cells counted";
const ALL: &str = "All cells";
const SHARE: &str = ": share of cells";
const DENSITY: &str = ": density";
const PER_MM2: &str = "per mm²";

/// Farther than any slide reaches, in its pixels.
const EVERYWHERE: f64 = 1e8;

/// Slides named in a report.
const NAMED: usize = 50;

/// How much of the outlined area may lie outside what was searched, for
/// edges drawn a pixel apart.
const MISSED: f64 = 0.01;

/// The cells of one slide.
#[derive(Debug, Clone, PartialEq)]
pub struct Counted {
    /// What found them.
    pub by: String,
    /// Whether a person checked them: "no", or "not stated" for cells that
    /// came with a dataset or a file.
    pub checked: &'static str,
    pub counts: RegionCounts,
    /// Why there is no density.
    pub no_density: Option<&'static str>,
}

/// A slide that gave no numbers, or none for each mm², and why.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct Left {
    pub slide: String,
    pub name: String,
    pub why: String,
}

/// The patient a slide is of.
pub fn patient(s: &Slide) -> Result<&str, &'static str> {
    let case = s.value(CASE_KEY).map(str::trim).filter(|c| !c.is_empty());
    case.ok_or("it has no case, so its cells can't join a patient")
}

fn areas<'a>(all: impl Iterator<Item = &'a Annotation>) -> MultiPolygon<f64> {
    let areas: Vec<MultiPolygon<f64>> = all
        .filter(|a| a.shape.is_area())
        .filter_map(|a| a.shape.to_multi_polygon())
        .collect();
    unary_union(&areas)
}

/// Where the runs that left these cells looked for them, as far as they say,
/// and whether every run kept to an outline that is still there.
fn searched(runs: &[Value], drawn: &[Annotation]) -> (MultiPolygon<f64>, bool) {
    let mut out = Vec::new();
    let mut outlined = !runs.is_empty();
    for r in runs {
        let parent = r["parent"].as_str();
        let within = parent.and_then(|id| drawn.iter().find(|a| a.id == id && a.shape.is_area()));
        if let Some(a) = within {
            out.extend(a.shape.to_multi_polygon());
            continue;
        }
        outlined = false;
        let b: Option<[f64; 4]> = serde_json::from_value(r["region"].clone()).ok();
        if let (Some([x0, y0, x1, y1]), None) = (b, parent) {
            out.push(MultiPolygon::from(
                Rect::new((x0, y0), (x1, y1)).to_polygon(),
            ));
        }
    }
    (unary_union(&out), outlined)
}

fn region(area: &MultiPolygon<f64>) -> Option<Region> {
    use geo::BoundingRect;
    let b = area.bounding_rect()?;
    let rings = area
        .iter()
        .flat_map(|p| std::iter::once(p.exterior()).chain(p.interiors()))
        .map(|r| r.0.iter().map(|c| [c.x as f32, c.y as f32]).collect())
        .collect();
    Some(Region {
        bounds: [b.min().x, b.min().y, b.max().x, b.max().y],
        rings,
        parent: None,
    })
}

fn found_by(runs: &[Value]) -> (String, &'static str) {
    let names: BTreeSet<&str> = runs
        .iter()
        .filter_map(|r| r["model"].as_str().or_else(|| r["detector"].as_str()))
        .collect();
    let ours = !runs.is_empty() && runs.iter().all(|r| r["catalogLayer"].is_null());
    let by = match names.is_empty() {
        true => "not stated".to_owned(),
        false => names.into_iter().collect::<Vec<_>>().join(" + "),
    };
    (by, if ours { "no" } else { "not stated" })
}

/// Count a slide's cells: inside the outlines of the class `within`, or all
/// of them where it is empty.
pub fn count(
    dets: &Detections,
    drawn: &[Annotation],
    within: &str,
    microns_per_pixel: Option<f64>,
) -> Result<Counted, String> {
    if dets.is_empty() {
        return Err("no cells have been detected on it".into());
    }
    let marks = dets.gating.as_ref().filter(|g| !g.markers.is_empty());
    let marks = marks.map(|g| g.positivity(dets)).transpose()?;
    let (looked, outlined) = searched(&dets.runs, drawn);
    let mut no_density = None;
    let area = if within.is_empty() {
        if !outlined {
            no_density = Some("the cells were not searched for inside outlines alone");
        }
        outlined.then_some(looked)
    } else {
        let of_class = |a: &&Annotation| a.class.as_deref() == Some(within);
        let area = areas(drawn.iter().filter(of_class));
        let size = area.unsigned_area();
        if size <= 0.0 {
            return Err(format!("nothing on it is outlined as {within}"));
        }
        if difference(&area, &looked).unsigned_area() > size * MISSED {
            no_density = Some("the cells may not have been searched for in all of the outlines");
        }
        Some(area)
    };
    let size = area.as_ref().map(|a| a.unsigned_area());
    let place = match &area {
        Some(a) => region(a).ok_or("the outlines enclose no area")?,
        None => Region::rect(-EVERYWHERE, -EVERYWHERE, EVERYWHERE, EVERYWHERE),
    };
    if size.is_some() && microns_per_pixel.is_none() {
        no_density = Some("its pixel size is not known");
    }
    if dets.runs.iter().any(|r| r["rejected"] == true) {
        no_density = Some("the makers of its cells marked them as not acceptable");
    }
    let place = [(String::new(), None, place, size)];
    let mut counts = region_counts(dets, marks.as_ref(), &place, microns_per_pixel);
    let counts = counts.pop().ok_or("nothing was counted")?;
    let (by, checked) = found_by(&dets.runs);
    Ok(Counted {
        by,
        checked,
        counts,
        no_density,
    })
}

/// The id and name of the table that cells counted `within` go in.
pub fn table_name(within: &str) -> (String, String) {
    if within.is_empty() {
        return ("cells".into(), "Cells on slides".into());
    }
    let mut id = String::from("cells-in-");
    for c in within.chars() {
        // No two classes share a table.
        match c.is_ascii_alphanumeric() {
            true => id.push(c),
            false => id.push_str(&format!("_{:x}", u32::from(c))),
        }
    }
    (id, format!("Cells in outlines of {within}"))
}

fn number(n: f64) -> String {
    format!("{n}")
}

/// A row by its columns.
type Line = (String, BTreeMap<String, String>);

fn line(patient: &str, slide: &str, c: &Counted) -> Line {
    let mut v = BTreeMap::new();
    let mut put = |k: String, to: String| {
        v.insert(k, to);
    };
    put(SLIDE.into(), slide.to_owned());
    put(BY.into(), c.by.clone());
    put(CHECKED.into(), c.checked.into());
    put(CELLS.into(), c.counts.cells.to_string());
    let metric = c.counts.area.filter(|_| c.counts.area_unit == "µm^2");
    let mm2 = metric.map(|a| a / 1e6);
    if let Some(a) = mm2 {
        put(AREA.into(), number(a));
    }
    let mm2 = mm2.filter(|_| c.no_density.is_none());
    if let Some(a) = mm2 {
        put(format!("{ALL}{DENSITY}"), number(c.counts.cells as f64 / a));
    }
    let classes = c.counts.classes.iter().filter(|(k, _)| !k.is_empty());
    let classes = classes.map(|(k, n)| (k.clone(), *n));
    let marks = c.counts.positive.iter();
    let marks = marks.map(|(k, n)| (format!("{k} positive"), *n));
    for (name, n) in classes.chain(marks) {
        if c.counts.cells > 0 {
            let share = 100.0 * n as f64 / c.counts.cells as f64;
            put(format!("{name}{SHARE}"), number(share));
        }
        if let Some(a) = mm2 {
            put(format!("{name}{DENSITY}"), number(n as f64 / a));
        }
    }
    (patient.to_owned(), v)
}

/// The table with the slides that were counted now, beside those it has of
/// other slides. `asked` are the slides it was asked about: one that gave
/// nothing now loses its earlier row.
pub fn table(
    old: Option<&Table>,
    within: &str,
    asked: &BTreeSet<&str>,
    counted: &[(&str, &str, Counted)],
) -> Table {
    let mut lines: Vec<Line> = Vec::new();
    for r in old.iter().flat_map(|t| t.rows.iter().map(move |r| (t, r))) {
        let (t, r) = r;
        let v: BTreeMap<String, String> = t
            .headers
            .iter()
            .cloned()
            .zip(r.values.iter().cloned())
            .filter(|(_, v)| !v.is_empty())
            .collect();
        if v.get(SLIDE).is_some_and(|s| !asked.contains(s.as_str())) {
            lines.push((r.patient.clone(), v));
        }
    }
    lines.extend(counted.iter().map(|(p, s, c)| line(p, s, c)));
    lines.sort_by(|a, b| (&a.0, &a.1[SLIDE]).cmp(&(&b.0, &b.1[SLIDE])));

    // A class that one slide has and another lacks is none of its cells,
    // where the same model looked at both and gave this one classes too.
    // Otherwise nobody looked for it, and its place stays empty.
    let mut named: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (_, v) in &lines {
        let names = v.keys().filter_map(|k| k.strip_suffix(SHARE));
        let by = named.entry(v[BY].clone()).or_default();
        by.extend(names.map(str::to_owned));
    }
    for (_, v) in &mut lines {
        if !v.keys().any(|k| k.ends_with(SHARE)) {
            continue;
        }
        let dense = v.contains_key(&format!("{ALL}{DENSITY}"));
        for name in &named[&v[BY]] {
            v.entry(format!("{name}{SHARE}")).or_insert("0".into());
            if dense {
                v.entry(format!("{name}{DENSITY}")).or_insert("0".into());
            }
        }
    }

    let first = [SLIDE, BY, CHECKED, CELLS, AREA].map(str::to_owned);
    let dense = format!("{ALL}{DENSITY}");
    let has = |h: &String| lines.iter().any(|(_, v)| v.contains_key(h));
    let mut headers: Vec<String> = first.into_iter().chain([dense]).collect();
    let names: BTreeSet<&String> = named.values().flatten().collect();
    for n in names {
        headers.extend([format!("{n}{SHARE}"), format!("{n}{DENSITY}")]);
    }
    headers.retain(|h| [SLIDE, BY, CHECKED, CELLS].contains(&h.as_str()) || has(h));
    let unit = |h: &String| match h.as_str() {
        SLIDE | BY | CHECKED => None,
        CELLS => Some(""),
        AREA => Some("mm²"),
        h if h.ends_with(SHARE) => Some("%"),
        _ => Some(PER_MM2),
    };
    let units = headers.iter();
    let units = units.filter_map(|h| Some((h.clone(), unit(h)?.to_owned())));
    let units = units.collect();
    let rows = lines.into_iter().map(|(patient, mut v)| Row {
        patient,
        sample: String::new(),
        values: headers
            .iter()
            .map(|h| v.remove(h).unwrap_or_default())
            .collect(),
    });
    let rows = rows.collect();
    let (id, name) = table_name(within);
    Table {
        id,
        name,
        origin: Origin {
            from: "Counted by Patina on the project's slides".into(),
            ..Origin::default()
        },
        rows,
        headers,
        measured: Some(Measured {
            by: "Patina".into(),
            version: env!("CARGO_PKG_VERSION").into(),
            scan_column: SLIDE.into(),
            outlines_column: BY.into(),
            checked_column: CHECKED.into(),
            units,
        }),
        ..Table::default()
    }
}

/// What was done, for people and agents alike.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Report {
    /// The table the numbers are in, where there are any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub table: Option<String>,
    pub name: String,
    /// Slides counted.
    pub slides: usize,
    /// Slides that gave no numbers: the first of them, and how many.
    pub left_out: Vec<Left>,
    pub left_out_count: usize,
    /// Slides counted without cells for each mm², likewise.
    pub no_density: Vec<Left>,
    pub no_density_count: usize,
}

/// What is on a slide.
pub struct OnSlide {
    pub cells: Detections,
    pub drawn: Vec<Annotation>,
    pub microns_per_pixel: Option<f64>,
}

/// A slide's pixel size as its record has it.
pub fn pixel_size(s: &Slide) -> Option<f64> {
    s.pixel_size.map(|[x, y]| (x + y) / 2.0)
}

/// Count slide after slide, then make the table. `read` gives what
/// is on a slide; `step` is called after each and stops the work
/// with an error.
pub fn run<R, S>(slides: &[Slide], within: &str, mut read: R, mut step: S) -> Result<Work, String>
where
    R: FnMut(&Slide) -> Result<OnSlide, String>,
    S: FnMut(&Slide) -> Result<(), String>,
{
    let mut out = Work {
        within: within.to_owned(),
        report: Report {
            name: table_name(within).1,
            ..Report::default()
        },
        ..Work::default()
    };
    for s in slides {
        let left = |why: &str| Left {
            slide: s.id.clone(),
            name: s.name.clone(),
            why: why.to_owned(),
        };
        let one = patient(s).map_err(str::to_owned).and_then(|p| {
            let on = read(s)?;
            let c = count(&on.cells, &on.drawn, within, on.microns_per_pixel)?;
            Ok((p, c))
        });
        match one {
            Ok((p, c)) => {
                if let Some(why) = c.no_density {
                    out.report.no_density.push(left(why));
                }
                out.counted.push((p.to_owned(), s.id.clone(), c));
            }
            Err(why) => out.report.left_out.push(left(&why)),
        }
        out.asked.insert(s.id.clone());
        step(s)?;
    }
    out.report.slides = out.counted.len();
    Ok(out)
}

/// Slides counted and not stored yet.
#[derive(Debug, Clone, Default)]
pub struct Work {
    within: String,
    asked: BTreeSet<String>,
    counted: Vec<(String, String, Counted)>,
    pub report: Report,
}

impl Work {
    /// The table to store in place of the one in `had`, and what to report.
    /// No slide counted is an error that says why.
    pub fn table(mut self, had: &[Table]) -> Result<(Table, Report), String> {
        if self.counted.is_empty() {
            let mut why: BTreeMap<&str, usize> = BTreeMap::new();
            for l in &self.report.left_out {
                *why.entry(&l.why).or_default() += 1;
            }
            let why: Vec<String> = why.iter().map(|(w, n)| format!("{w} ({n})")).collect();
            return Err(match why.is_empty() {
                true => "no slides were named".into(),
                false => format!("no slide could be counted: {}", why.join("; ")),
            });
        }
        let id = table_name(&self.within).0;
        let asked = self.asked.iter().map(String::as_str).collect();
        let refs: Vec<(&str, &str, Counted)> = self
            .counted
            .iter()
            .map(|(p, s, c)| (p.as_str(), s.as_str(), c.clone()))
            .collect();
        let t = table(had.iter().find(|t| t.id == id), &self.within, &asked, &refs);
        self.report.table = Some(id);
        for (list, n) in [
            (&mut self.report.left_out, &mut self.report.left_out_count),
            (
                &mut self.report.no_density,
                &mut self.report.no_density_count,
            ),
        ] {
            *n = list.len();
            list.truncate(NAMED);
        }
        Ok((t, self.report))
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::annotation::Shape;
    use crate::detection::Detection;

    /// Cells at these places, with a class each.
    fn cells(at: &[(f32, f32, &str)], run: Value) -> Detections {
        let mut d = Detections::new();
        let rows = at.iter().map(|(x, y, class)| {
            let nucleus = vec![[x - 1.0, y - 1.0], [x + 1.0, y - 1.0], [*x, y + 1.0]];
            let class = (!class.is_empty()).then(|| (*class).to_owned());
            let cell = Detection {
                nucleus,
                class,
                ..Detection::default()
            };
            (cell, Vec::new())
        });
        d.append(&[], rows.collect());
        d.runs.push(run);
        d
    }

    fn outline(id: &str, class: &str, [x0, y0, x1, y1]: [f64; 4]) -> Annotation {
        let mut a = Annotation::new(id.into(), Shape::rect_from_corners([x0, y0], [x1, y1]));
        a.class = Some(class.into());
        a
    }

    fn whole() -> Value {
        json!({ "model": "Net", "region": [0.0, 0.0, 4000.0, 4000.0], "parent": null })
    }

    #[test]
    fn counts_in_overlapping_outlines_once() {
        // Two outlines of 1000 by 1000 px that share half: 1.5 mm² at 1 µm.
        let drawn = [
            outline("a", "Tumor", [0.0, 0.0, 1000.0, 1000.0]),
            outline("b", "Tumor", [500.0, 0.0, 1500.0, 1000.0]),
            outline("c", "Stroma", [2000.0, 0.0, 3000.0, 1000.0]),
        ];
        let at = [
            (100.0, 100.0, "Tumor"),
            (700.0, 100.0, "Tumor"),
            (1400.0, 100.0, "Immune cells"),
            (2500.0, 100.0, "Immune cells"),
        ];
        let c = count(&cells(&at, whole()), &drawn, "Tumor", Some(1.0)).unwrap();
        assert_eq!((c.counts.cells, c.no_density), (3, None));
        assert!((c.counts.area.unwrap() - 1.5e6).abs() < 1.0);
        assert_eq!((c.by.as_str(), c.checked), ("Net", "no"));
        let err = count(&cells(&at, whole()), &drawn, "Necrosis", Some(1.0)).unwrap_err();
        assert!(err.contains("Necrosis"), "{err}");
    }

    #[test]
    fn no_density_without_a_known_searched_area() {
        let drawn = [outline("a", "Tumor", [0.0, 0.0, 1000.0, 1000.0])];
        let at = [(100.0, 100.0, ""), (2000.0, 100.0, "")];
        // The whole slide has glass on it.
        let c = count(&cells(&at, whole()), &drawn, "", Some(1.0)).unwrap();
        assert_eq!((c.counts.cells, c.counts.area), (2, None));
        assert!(c.no_density.is_some());
        // Half of the outline was searched.
        let half = json!({ "model": "Net", "region": [0.0, 0.0, 500.0, 1000.0] });
        let c = count(&cells(&at, half), &drawn, "Tumor", Some(1.0)).unwrap();
        assert!(c.no_density.unwrap().contains("searched"));
        // Searched in the outline alone, which gives the area by itself.
        let run = json!({ "model": "Net", "region": [0.0, 0.0, 1000.0, 1000.0], "parent": "a" });
        let c = count(&cells(&at[..1], run), &drawn, "", Some(1.0)).unwrap();
        assert_eq!((c.counts.cells, c.no_density), (1, None));
        // A published layer says nothing of where it looked, nor who checked.
        let run = json!({ "model": "Published", "catalogLayer": "x/cells" });
        let c = count(&cells(&at, run), &drawn, "Tumor", Some(1.0)).unwrap();
        assert!(c.no_density.is_some());
        assert_eq!(c.checked, "not stated");
        // One that does say where it looked, and one its makers rejected.
        let mut run = json!({ "model": "Published", "catalogLayer": "x/cells", "region": [0, 0, 4000, 4000] });
        let c = count(&cells(&at, run.clone()), &drawn, "Tumor", Some(1.0)).unwrap();
        assert_eq!((c.no_density, c.checked), (None, "not stated"));
        let c = count(&cells(&at, run.clone()), &drawn, "", Some(1.0)).unwrap();
        assert!(c.no_density.is_some());
        run["rejected"] = json!(true);
        let c = count(&cells(&at, run), &drawn, "Tumor", Some(1.0)).unwrap();
        assert!(c.no_density.unwrap().contains("not acceptable"));
        let c = count(&cells(&at, whole()), &drawn, "Tumor", None).unwrap();
        assert!(c.no_density.unwrap().contains("pixel size"));
        assert!(count(&Detections::new(), &drawn, "", None).is_err());
    }

    fn get<'a>(t: &'a Table, slide: &str, column: &str) -> &'a str {
        let at = |c: &str| t.headers.iter().position(|h| h == c);
        let r = t.rows.iter().find(|r| r.values[0] == slide).unwrap();
        at(column).map_or("no column", |i| &r.values[i])
    }

    #[test]
    fn a_class_nobody_looked_for_is_not_zero() {
        let drawn = [outline("a", "Tumor", [0.0, 0.0, 1000.0, 1000.0])];
        let on = |at: &[(f32, f32, &str)], model: &str| {
            let mut run = whole();
            run["model"] = model.into();
            count(&cells(at, run), &drawn, "Tumor", Some(1.0)).unwrap()
        };
        let both = [(1.0, 1.0, "T cell"), (2.0, 2.0, "B cell")];
        let counted = [
            ("P1", "s1", on(&both, "Net")),
            ("P1", "s2", on(&both[..1], "Net")),
            ("P2", "s3", on(&[(1.0, 1.0, "")], "Net")),
            ("P2", "s4", on(&[(1.0, 1.0, "Plasma cell")], "Other")),
        ];
        let asked: BTreeSet<&str> = ["s1", "s2", "s3", "s4"].into();
        let t = table(None, "Tumor", &asked, &counted);
        t.check().unwrap();
        assert_eq!(get(&t, "s1", "B cell: share of cells"), "50");
        assert_eq!(get(&t, "s1", "B cell: density"), "1");
        assert_eq!(get(&t, "s2", "B cell: share of cells"), "0");
        assert_eq!(get(&t, "s2", "B cell: density"), "0");
        assert_eq!(get(&t, "s3", "B cell: share of cells"), "");
        assert_eq!(get(&t, "s4", "B cell: share of cells"), "");
        assert_eq!(
            t.measured.as_ref().unwrap().units["All cells: density"],
            "per mm²"
        );

        // Counting one slide again leaves the others, and one that has
        // nothing any more loses its row.
        let asked: BTreeSet<&str> = ["s1", "s4"].into();
        let again = [("P1", "s1", on(&both[..1], "Net"))];
        let t = table(Some(&t), "Tumor", &asked, &again);
        assert_eq!(t.rows.len(), 3);
        assert_eq!(get(&t, "s1", "T cell: share of cells"), "100");
        assert!(t.rows.iter().all(|r| r.values[0] != "s4"));
    }

    #[test]
    fn classes_never_share_a_table() {
        assert_ne!(table_name("Tumor*").0, table_name("Tumor").0);
        assert_ne!(table_name("CD3+").0, table_name("CD3-").0);
    }
}
