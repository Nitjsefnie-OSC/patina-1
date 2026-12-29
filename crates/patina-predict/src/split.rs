//! Which patients the model learns from, and which it is tried on.
//!
//! A model can tell which hospital a slide came from, by its stain and its
//! scanner. If one hospital has most of the positive patients, that is
//! enough to look right (Howard et al. 2021,
//! doi:10.1038/s41467-021-24698-1). So a hospital is never divided.

use std::collections::BTreeMap;

use patina_stats::Rng;

use crate::study::{Patient, Patients, Split};

/// With fewer patients than this on either side of the outcome, nothing is
/// trained.
pub const FEWEST: usize = 10;

/// The fold each patient is tried in, in their order; `None` for the test
/// set. The same patients, folds and seed always give the same answer, in
/// whatever order the table lists them.
pub fn divide(patients: &[Patient], how: &Split) -> Result<Vec<Option<usize>>, String> {
    let training = || patients.iter().filter(|p| !p.test);
    let (positive, negative) = Patients::count(training());
    if positive.min(negative) < FEWEST {
        return Err(format!(
            "too few patients to train on: {positive} positive and {negative} negative, \
             and each has to be {FEWEST} or more"
        ));
    }
    if patients.iter().any(|p| p.test) {
        let (positive, negative) = Patients::count(patients.iter().filter(|p| p.test));
        if positive.min(negative) == 0 {
            return Err(format!(
                "the test set has {positive} positive and {negative} negative patients, \
                 and needs both"
            ));
        }
    }
    let tested: BTreeMap<&str, &str> = patients
        .iter()
        .filter(|p| p.test)
        .filter_map(|p| Some((p.hospital.as_deref()?, p.name.as_str())))
        .collect();
    let both = training().find_map(|p| Some((p, tested.get(p.hospital.as_deref()?)?)));
    if let Some((p, other)) = both {
        return Err(format!(
            "hospital {} is on two sides: {} is for training and {other} for the test",
            p.hospital.as_deref().unwrap_or_default(),
            p.name
        ));
    }

    // What stays whole: a hospital, or a patient where none are named.
    let mut whole: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for p in training() {
        let n = whole.entry(unit(p)).or_default();
        *if p.positive { &mut n.0 } else { &mut n.1 } += 1;
    }
    let mut order: Vec<(&str, (usize, usize))> = whole.into_iter().collect();
    Rng::new(how.seed).shuffle(&mut order);
    // The largest first, so that the small ones can even things out.
    order.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
    let mut folds = vec![(0, 0); how.folds];
    let mut fold_of = BTreeMap::new();
    for (name, n) in order {
        // How far the fold would then be from its share of each side.
        let cost = |f: &(usize, usize)| {
            let grows = |has: usize, more: usize, all: usize| {
                let (has, more, all) = (has as f64, more as f64, all as f64);
                ((has + more).powi(2) - has.powi(2)) / all.powi(2)
            };
            grows(f.0, n.0, positive) + grows(f.1, n.1, negative)
        };
        let to = (0..how.folds).min_by(|a, b| {
            let size = |f: usize| folds[f].0 + folds[f].1;
            let by_cost = cost(&folds[*a]).total_cmp(&cost(&folds[*b]));
            by_cost.then(size(*a).cmp(&size(*b)))
        });
        let to = to.unwrap_or(0);
        folds[to].0 += n.0;
        folds[to].1 += n.1;
        fold_of.insert(name, to);
    }
    if let Some(f) = folds.iter().position(|f| f.0 == 0 || f.1 == 0) {
        let what = if folds[f].0 == 0 {
            "positive"
        } else {
            "negative"
        };
        return Err(format!(
            "fold {} of {} has no {what} patients, because hospitals stay whole. \
             Use fewer folds, or name more hospitals",
            f + 1,
            how.folds
        ));
    }
    let fold = |p: &Patient| (!p.test).then(|| fold_of[unit(p)]);
    Ok(patients.iter().map(fold).collect())
}

fn unit(p: &Patient) -> &str {
    p.hospital.as_deref().unwrap_or(&p.name)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::BTreeSet;

    use super::*;

    /// `n` patients of 12 hospitals, a quarter of them positive, and as many
    /// again of others for the test.
    pub fn cohort(n: usize) -> Vec<Patient> {
        let mut rng = Rng::new(3);
        let one = |test: bool, i: usize, rng: &mut Rng| Patient {
            name: format!("{}{i:03}", if test { "T" } else { "P" }),
            positive: rng.below(4) == 0,
            hospital: Some(format!("{}{}", if test { "t" } else { "h" }, rng.below(12))),
            test,
            slides: Vec::new(),
            clinical: Vec::new(),
        };
        let all = (0..2 * n).map(|i| one(i >= n, i, &mut rng));
        all.collect()
    }

    #[test]
    fn no_hospital_is_on_two_sides_and_the_folds_are_alike() {
        for seed in 0..50 {
            let p = cohort(200);
            let folds = divide(&p, &Split { folds: 5, seed }).unwrap();
            let mut of: BTreeMap<&str, BTreeSet<Option<usize>>> = BTreeMap::new();
            for (p, f) in p.iter().zip(&folds) {
                assert_eq!(p.test, f.is_none());
                of.entry(unit(p)).or_default().insert(*f);
            }
            assert!(of.values().all(|f| f.len() == 1), "seed {seed}: {of:?}");
            for f in 0..5 {
                let n = folds.iter().filter(|x| **x == Some(f)).count();
                assert!(
                    (20..=60).contains(&n),
                    "seed {seed}: fold {f} has {n} of 200"
                );
            }
        }
    }

    #[test]
    fn the_order_of_the_table_changes_nothing_and_the_seed_does() {
        let p = cohort(200);
        let named = |p: &[Patient], seed| -> BTreeMap<String, Option<usize>> {
            let folds = divide(p, &Split { folds: 5, seed }).unwrap();
            p.iter().map(|p| p.name.clone()).zip(folds).collect()
        };
        let mut other = p.clone();
        other.reverse();
        assert!(named(&p, 1) == named(&other, 1));
        for p in &mut other {
            p.hospital = None;
        }
        assert!(named(&other, 1) != named(&other, 2));
    }

    #[test]
    fn without_hospitals_patients_are_divided_evenly() {
        let mut p = cohort(200);
        for p in &mut p {
            p.hospital = None;
        }
        let folds = divide(&p, &Split::default()).unwrap();
        let count = |f| {
            let mine = p.iter().zip(&folds).filter(|(_, x)| **x == Some(f));
            Patients::count(mine.map(|x| x.0))
        };
        let (positive, negative) = Patients::count(p.iter().filter(|p| !p.test));
        for (a, b) in (0..5).map(count) {
            assert!(a.abs_diff(positive / 5) <= 1 && b.abs_diff(negative / 5) <= 1);
        }
    }

    #[test]
    fn divisions_that_would_mislead_are_refused() {
        let how = Split::default();
        let refused = |p: &[Patient]| divide(p, &how).unwrap_err();
        assert!(refused(&cohort(12)).contains("too few"));
        let mut p = cohort(200);
        p[0].hospital = p[200].hospital.clone();
        assert!(refused(&p).contains("two sides"));
        let mut p = cohort(200);
        for p in p.iter_mut().filter(|p| p.test) {
            p.positive = false;
        }
        assert!(refused(&p).contains("needs both"));
        // Every positive patient from one hospital.
        let mut p = cohort(200);
        for p in p.iter_mut().filter(|p| !p.test) {
            p.hospital = Some(if p.positive {
                "a".into()
            } else {
                p.name.clone()
            });
        }
        assert!(refused(&p).contains("no positive patients"));
    }
}
