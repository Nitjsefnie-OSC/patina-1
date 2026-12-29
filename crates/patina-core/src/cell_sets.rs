//! Two sets of cells on the same slide, such as two models' results: which
//! cells both found, which only one did, and where their classes differ.
//!
//! Cells are paired one to one by how close their centres are, nearest pair
//! first. That suits sets whose outlines differ in kind (a nucleus in one, a
//! whole cell in the other), and stays quick on a whole slide. It says
//! nothing about how well the outlines agree, and neither set is the truth.

use std::collections::{BTreeMap, HashMap};

use crate::Detections;
use crate::multiplex::cohen_kappa;

/// How far apart two centres may be and still be the same cell, when nobody
/// says otherwise: about the radius of a small nucleus.
pub const REACH_UM: f64 = 3.0;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Comparison {
    /// Indices of the same cell in the first set and in the second.
    pub both: Vec<(usize, usize)>,
    pub only_a: Vec<usize>,
    pub only_b: Vec<usize>,
}

impl Comparison {
    /// How much the sets agree on where cells are, from 0 to 1: twice the
    /// shared cells over all cells of both. `None` without any cells.
    pub fn agreement(&self) -> Option<f64> {
        patina_stats::f1(self.both.len(), self.only_a.len(), self.only_b.len())
    }

    /// The class each set gave the shared cells, with how many have that
    /// pair, and Cohen's kappa over them. Cells without a class in either
    /// set are left out: no class is no opinion.
    pub fn classes<'a>(&self, a: &'a Detections, b: &'a Detections) -> Classes<'a> {
        let pairs: Vec<(&str, &str)> = self
            .both
            .iter()
            .filter_map(|&(i, j)| {
                let (a, b) = (&a.items()[i].class, &b.items()[j].class);
                Some((a.as_deref()?, b.as_deref()?))
            })
            .collect();
        let mut counts = BTreeMap::new();
        for pair in &pairs {
            *counts.entry(*pair).or_insert(0) += 1;
        }
        Classes {
            counts,
            kappa: cohen_kappa(&pairs).1,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Classes<'a> {
    pub counts: BTreeMap<(&'a str, &'a str), usize>,
    /// `None` when there is nothing to compare, or only one class.
    pub kappa: Option<f64>,
}

/// Pair the cells of `a` and `b` whose centres are at most `reach` full-size
/// pixels apart, among those `inside` says to look at. Sets found in
/// different areas should be compared only where both looked: elsewhere,
/// every cell counts as missed by the other.
pub fn compare(
    a: &Detections,
    b: &Detections,
    reach: f32,
    inside: impl Fn([f32; 2]) -> bool,
) -> Comparison {
    let reach = if reach.is_finite() {
        reach.max(0.0)
    } else {
        0.0
    };
    let side = reach.max(1.0);
    let square = |c: [f32; 2]| c.map(|v| (v / side).floor() as i64);
    let looked_at = |d: &Detections| -> Vec<(usize, [f32; 2])> {
        let all = (0..d.len()).map(|i| (i, d.centroid(i)));
        all.filter(|(_, c)| inside(*c)).collect()
    };
    let (in_a, in_b) = (looked_at(a), looked_at(b));

    let mut squares: HashMap<[i64; 2], Vec<(usize, [f32; 2])>> = HashMap::new();
    for &(j, c) in &in_b {
        squares.entry(square(c)).or_default().push((j, c));
    }
    let mut near: Vec<(f32, usize, usize)> = Vec::new();
    for &(i, c) in &in_a {
        let [x, y] = square(c);
        for at in (x - 1..=x + 1).flat_map(|x| (y - 1..=y + 1).map(move |y| [x, y])) {
            for &(j, d) in squares.get(&at).into_iter().flatten() {
                let far = (c[0] - d[0]).hypot(c[1] - d[1]);
                if far <= reach {
                    near.push((far, i, j));
                }
            }
        }
    }
    // By place in the sets where the distance is the same, so that the
    // answer never depends on the order of a hash map.
    near.sort_unstable_by(|p, q| p.0.total_cmp(&q.0).then((p.1, p.2).cmp(&(q.1, q.2))));
    let (mut had_a, mut had_b) = (vec![false; a.len()], vec![false; b.len()]);
    let mut both = Vec::new();
    for (_, i, j) in near {
        if !had_a[i] && !had_b[j] {
            (had_a[i], had_b[j]) = (true, true);
            both.push((i, j));
        }
    }
    both.sort_unstable();
    let rest = |all: Vec<(usize, _)>, had: &[bool]| {
        let left = all.into_iter().map(|(i, _)| i);
        left.filter(|i| !had[*i]).collect()
    };
    Comparison {
        only_a: rest(in_a, &had_a),
        only_b: rest(in_b, &had_b),
        both,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Detection;

    fn set(cells: &[(f32, f32, Option<&str>)]) -> Detections {
        let mut d = Detections::new();
        let rows = cells.iter().map(|&(x, y, class)| {
            let nucleus = vec![
                [x - 4.0, y - 4.0],
                [x + 4.0, y - 4.0],
                [x + 4.0, y + 4.0],
                [x - 4.0, y + 4.0],
            ];
            let cell = Detection {
                nucleus,
                class: class.map(str::to_owned),
                ..Detection::default()
            };
            (cell, Vec::new())
        });
        d.append(&[], rows.collect());
        d
    }

    fn at(cells: &[(f32, f32)]) -> Detections {
        set(&cells.iter().map(|&(x, y)| (x, y, None)).collect::<Vec<_>>())
    }

    #[test]
    fn cells_pair_with_the_nearest_and_only_once() {
        // The second of `a` is nearer to the only cell in reach of both.
        let a = at(&[(100.0, 100.0), (106.0, 100.0), (500.0, 500.0)]);
        let b = at(&[(108.0, 100.0), (900.0, 900.0)]);
        let c = compare(&a, &b, 12.0, |_| true);
        assert_eq!(c.both, [(1, 0)]);
        assert_eq!(
            (c.only_a.as_slice(), c.only_b.as_slice()),
            (&[0, 2][..], &[1][..])
        );
        assert_eq!(c.agreement(), Some(0.4));
        assert_eq!(compare(&a, &b, 1.0, |_| true).both, []);
        assert_eq!(
            compare(&at(&[]), &at(&[]), 12.0, |_| true).agreement(),
            None
        );
    }

    #[test]
    fn pairs_are_found_across_the_edges_of_the_squares() {
        // Either side of a corner where four search squares meet.
        let (a, b) = (at(&[(119.0, 119.0)]), at(&[(121.0, 121.0)]));
        assert_eq!(compare(&a, &b, 12.0, |_| true).both, [(0, 0)]);
        assert_eq!(compare(&b, &a, 12.0, |_| true).both, [(0, 0)]);
    }

    #[test]
    fn cells_outside_the_area_are_not_counted_as_missed() {
        let a = at(&[(10.0, 10.0), (500.0, 10.0)]);
        let b = at(&[(11.0, 10.0)]);
        let c = compare(&a, &b, 12.0, |c| c[0] < 100.0);
        assert_eq!((c.both.len(), c.only_a.len()), (1, 0));
    }

    #[test]
    fn classes_are_compared_only_where_both_gave_one() {
        let a = set(&[
            (0.0, 0.0, Some("Tumor")),
            (50.0, 0.0, Some("Tumor")),
            (100.0, 0.0, Some("Immune cells")),
            (150.0, 0.0, None),
        ]);
        let b = set(&[
            (0.0, 0.0, Some("Tumor")),
            (50.0, 0.0, Some("Immune cells")),
            (100.0, 0.0, Some("Immune cells")),
            (150.0, 0.0, Some("Tumor")),
        ]);
        let c = compare(&a, &b, 12.0, |_| true);
        assert_eq!(c.both.len(), 4);
        let classes = c.classes(&a, &b);
        assert_eq!(classes.counts.values().sum::<usize>(), 3);
        assert_eq!(classes.counts[&("Tumor", "Immune cells")], 1);
        // Same in 2 of 3; by chance 4 in 9: (2/3 - 4/9) / (1 - 4/9).
        assert!((classes.kappa.unwrap() - 0.4).abs() < 1e-9);
    }

    /// `cargo test --release -p patina-core --lib cell_sets -- --ignored --nocapture`
    #[test]
    #[ignore = "a measurement, not a check"]
    fn a_million_cells() {
        let grid = |shift: f32| -> Detections {
            let cell = |i: usize| ((i % 1000) as f32 * 30.0 + shift, (i / 1000) as f32 * 30.0);
            at(&(0..1_000_000).map(cell).collect::<Vec<_>>())
        };
        let (a, b) = (grid(10.0), grid(13.0));
        let start = std::time::Instant::now();
        let c = compare(&a, &b, 12.0, |_| true);
        println!("{} pairs in {:?}", c.both.len(), start.elapsed());
        assert_eq!(c.both.len(), 1_000_000);
    }
}
