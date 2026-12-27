//! Single transcripts of a Xenium run as points on its image. They are read
//! from the run's folder when a gene is chosen and only drawn, never kept
//! with the project: they are not cells, and there can be millions.
//!
//! The file is read by [`patina_analysis::xenium`].

use egui::{Color32, Pos2};
use patina_analysis::xenium::{Folder, Transcripts as Found};
use patina_api::json;
use patina_core::{Rect, Vec2, Viewport};
use serde_json::Value;

use crate::genes::{POINT_COLORS, PointCard, PointRow, mark};
use crate::trident::Key;

/// The finest squares that points are thinned by: 1/8 pixel, which keeps
/// every point.
const FINEST: i32 = -3;
/// With more points than this on screen, they have no dark edge.
const EDGES: usize = 20_000;

/// A point for each square of a slide that has any, in the order of the
/// squares. Drawing one mark a square looks the same as drawing all of
/// them, and takes no longer for millions.
///
/// Where a square has several, one is picked as if by lot. So a gene gets
/// marks by its share of the transcripts there, not by when it is drawn.
struct Thinned {
    level: i32,
    /// The genes in it, by their looks.
    looks: Vec<usize>,
    points: Vec<Point>,
}

#[derive(Clone, Copy)]
struct Point {
    place: u64,
    /// Its lot: the lowest in a square is picked.
    lot: u32,
    look: usize,
    at: [f32; 2],
}

/// A number that looks random, but is the same each time.
fn lot(look: usize, i: usize) -> u32 {
    let mut n = ((look as u64) << 40 | i as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
    n = (n ^ (n >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    n = (n ^ (n >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (n >> 32) as u32
}

/// Squares are sorted by the block of 64 x 64 they are in, so that those in
/// view are next to each other.
fn place(p: [f32; 2], level: i32) -> u64 {
    let side = 2f64.powi(level);
    let [x, y] = p.map(|v| (f64::from(v.max(0.0)) / side) as u64);
    (block(x >> 6, y >> 6) << 12) | ((y & 63) << 6) | (x & 63)
}

fn block(x: u64, y: u64) -> u64 {
    (y << 26) | x.min((1 << 26) - 1)
}

impl Thinned {
    fn new(genes: &[(usize, &[[f32; 2]])], level: i32) -> Self {
        let of = |&(look, points): &(usize, &[[f32; 2]])| -> Vec<Point> {
            let one = |(i, &at): (usize, &[f32; 2])| Point {
                place: place(at, level),
                lot: lot(look, i),
                look,
                at,
            };
            points.iter().enumerate().map(one).collect()
        };
        let mut points: Vec<Point> = genes.iter().flat_map(of).collect();
        points.sort_unstable_by_key(|p| (p.place, p.lot));
        if level > FINEST {
            points.dedup_by_key(|p| p.place);
        }
        Self {
            level,
            looks: genes.iter().map(|g| g.0).collect(),
            points,
        }
    }

    /// The points in `[x0, y0, x1, y1]`, and some around it.
    fn within(&self, rect: [f64; 4]) -> impl Iterator<Item = &Point> {
        let side = 64.0 * 2f64.powi(self.level);
        let [x0, y0, x1, y1] = rect.map(|v| (v.max(0.0) / side) as u64);
        (y0..=y1).flat_map(move |y| {
            let at = |b: u64| self.points.partition_point(|p| p.place >> 12 < b);
            &self.points[at(block(x0, y))..at(block(x1, y) + 1)]
        })
    }
}

struct Gene {
    name: String,
    /// Which colour and shape it has.
    look: usize,
    on: bool,
    /// None while it is being read.
    found: Option<Found>,
}

type Job = crate::loader::Job<Result<Vec<Found>, String>>;

/// The genes whose transcripts are shown on the open slide.
#[derive(Default)]
pub struct Shown {
    slide: Option<Key>,
    genes: Vec<Gene>,
    job: Option<Job>,
    problem: Option<String>,
    drawn: Option<Thinned>,
}

impl Shown {
    /// Forget them when another slide is opened.
    pub fn follow(&mut self, slide: Option<Key>) {
        if self.slide != slide {
            *self = Self {
                slide,
                ..Self::default()
            };
        }
    }

    pub fn busy(&self) -> bool {
        self.job.is_some()
    }

    /// Show these genes and no others.
    pub fn choose(&mut self, names: Vec<String>, run: &Folder, ctx: &egui::Context) {
        self.problem = None;
        // A new gene can get the looks of one that left.
        self.drawn = None;
        self.genes.retain(|g| names.contains(&g.name));
        for name in names {
            if self.genes.iter().any(|g| g.name == name) {
                continue;
            }
            let free = (0..).find(|k| self.genes.iter().all(|g| g.look != *k));
            self.genes.push(Gene {
                name,
                look: free.unwrap_or_default(),
                on: true,
                found: None,
            });
        }
        self.read(run, ctx);
    }

    pub fn hide(&mut self, names: &[String]) {
        for g in &mut self.genes {
            g.on = !names.contains(&g.name);
        }
    }

    /// Start reading the genes that have not been, unless some are.
    fn read(&mut self, run: &Folder, ctx: &egui::Context) {
        let missing = self.genes.iter().filter(|g| g.found.is_none());
        let missing: Vec<String> = missing.map(|g| g.name.clone()).collect();
        if self.job.is_none() && !missing.is_empty() {
            let run = run.clone();
            let job = Job::spawn(ctx, move || run.transcripts(&missing));
            self.job = Some(job);
        }
    }

    /// Take in what has been read; the reason, if it could not be.
    pub fn poll(&mut self, run: Option<&Folder>, ctx: &egui::Context) -> Option<String> {
        let done = self.job.as_mut()?.take();
        let Some(done) = done else {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
            return None;
        };
        self.job = None;
        match done {
            Ok(all) => {
                for f in all {
                    if let Some(g) = self.genes.iter_mut().find(|g| g.name == f.gene) {
                        g.found = Some(f);
                    }
                }
                // More may have been chosen since.
                if let Some(run) = run {
                    self.read(run, ctx);
                }
                None
            }
            Err(e) => {
                self.genes.retain(|g| g.found.is_some());
                self.problem = Some(e.clone());
                Some(e)
            }
        }
    }

    pub fn status(&self) -> Value {
        let genes = self.genes.iter().map(|g| {
            let [r, gr, b] = POINT_COLORS[g.look % POINT_COLORS.len()];
            let mut v = json!({
                "gene": g.name, "visible": g.on, "color": format!("#{r:02x}{gr:02x}{b:02x}"),
            });
            if let Some(f) = &g.found {
                v["transcripts"] = json!(f.points.len());
                v["in_cells"] = json!(f.in_cells);
                v["low_quality_left_out"] = json!(f.left_out);
            }
            v
        });
        let state = match (&self.job, &self.problem) {
            (Some(_), _) => "running",
            (None, Some(_)) => "failed",
            _ => "done",
        };
        json!({ "state": state, "error": self.problem, "genes": genes.collect::<Vec<_>>() })
    }

    pub fn card(&self) -> PointCard {
        let row = |g: &Gene| PointRow {
            gene: g.name.clone(),
            look: g.look,
            on: g.on,
            count: g.found.as_ref().map(|f| f.points.len()),
            in_cells: g.found.as_ref().map_or(0, |f| f.in_cells),
            left_out: g.found.as_ref().map_or(0, |f| f.left_out),
        };
        PointCard {
            rows: self.genes.iter().map(row).collect(),
        }
    }

    /// Draw the points in view.
    pub fn paint(&mut self, painter: &egui::Painter, vp: &Viewport, screen: Rect) {
        let genes = self.genes.iter().filter(|g| g.on);
        let genes: Vec<(usize, &[[f32; 2]])> = genes
            .filter_map(|g| Some((g.look, g.found.as_ref()?.points.as_slice())))
            .collect();
        if genes.is_empty() {
            self.drawn = None;
            return;
        }
        // Across, in points: larger the closer one looks.
        let size = (vp.zoom * 8.0).clamp(3.0, 7.0);
        let level = (size / vp.zoom).log2().floor() as i32;
        let level = level.max(FINEST);
        let same =
            |d: &Thinned| d.level == level && d.looks.iter().copied().eq(genes.iter().map(|g| g.0));
        if !self.drawn.as_ref().is_some_and(same) {
            self.drawn = Some(Thinned::new(&genes, level));
        }
        let drawn = self.drawn.as_ref().expect("just made");
        let vis = vp.visible_slide_rect(screen);
        let seen: Vec<&Point> = drawn
            .within([vis.min.x, vis.min.y, vis.max.x, vis.max.y])
            .collect();
        let mut mesh = egui::Mesh::default();
        let r = size as f32 / 2.0;
        let edges = seen.len() <= EDGES && r > 2.0;
        for p in seen {
            let [x, y] = p.at.map(f64::from);
            let at = vp.slide_to_screen(Vec2::new(x, y), screen);
            let at = Pos2::new(at.x as f32, at.y as f32);
            if edges {
                mark(
                    &mut mesh,
                    at,
                    r + 1.0,
                    p.look,
                    Color32::from_black_alpha(200),
                );
            }
            let [red, green, blue] = POINT_COLORS[p.look % POINT_COLORS.len()];
            mark(
                &mut mesh,
                at,
                r,
                p.look,
                Color32::from_rgb(red, green, blue),
            );
        }
        painter.add(mesh);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thinning_keeps_one_point_a_square_and_finds_those_in_view() {
        let points: Vec<[f32; 2]> = (0..20_000)
            .map(|i| [(i % 200) as f32 * 7.3, (i / 200) as f32 * 11.7])
            .collect();
        let inside =
            |p: &[f32; 2]| (300.0..700.0).contains(&p[0]) && (200.0..420.0).contains(&p[1]);
        let view = [300.0, 200.0, 700.0, 420.0];
        // Close by, every point, also two in one place.
        let mut twice = points.clone();
        twice.extend(&points);
        let all = Thinned::new(&[(0, &twice)], FINEST);
        let seen = all.within(view).filter(|p| inside(&p.at)).count();
        assert_eq!(seen, 2 * points.iter().filter(|p| inside(p)).count());
        // From afar, one for every square of 32 pixels that has any.
        let far = Thinned::new(&[(0, &points)], 5);
        let square = |p: &[f32; 2]| p.map(|v| (v / 32.0) as u32);
        let squares = |p: Vec<[f32; 2]>| {
            let mut s: Vec<_> = p.iter().map(square).collect();
            s.sort_unstable();
            s
        };
        let mut want = squares(points);
        want.dedup();
        assert_eq!(
            squares(
                far.within([0.0, 0.0, 2000.0, 2000.0])
                    .map(|p| p.at)
                    .collect()
            ),
            want
        );
    }

    /// Two genes over each other, one ten times as common: from afar, the
    /// rare one must not hide it.
    #[test]
    fn from_afar_a_gene_has_marks_by_its_share() {
        let spread = |n: usize| -> Vec<[f32; 2]> {
            let at = |i: usize, k: usize| (lot(k, i) % 6400) as f32;
            (0..n).map(|i| [at(i, 7), at(i, 8)]).collect()
        };
        let (common, rare) = (spread(1_000_000), spread(100_000));
        let far = Thinned::new(&[(0, &common), (1, &rare)], 6);
        assert_eq!(far.points.len(), 100 * 100);
        let marks = far.points.iter().filter(|p| p.look == 1).count();
        assert!((700..1100).contains(&marks), "{marks} of 10,000");
    }
}
