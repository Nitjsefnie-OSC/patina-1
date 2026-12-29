//! Logistic regression with a penalty on large weights: what the network is
//! held against. Every column is brought to the same scale first.

use serde::{Deserialize, Serialize};

use crate::model::logistic;

/// How strongly weights are held back, on columns of the same scale.
const PENALTY: f64 = 1.0;
const MOST_STEPS: usize = 20_000;

/// What was learned. A column without a value counts as an average one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Fit {
    mean: Vec<f64>,
    /// Weights on the columns as they come.
    weights: Vec<f64>,
    add: f64,
}

impl Fit {
    /// Learn `y` from the rows `x`, by Nesterov's method. The answer is the
    /// only one there is, whatever the order of the rows.
    pub fn new(x: &[Vec<f64>], y: &[bool]) -> Result<Fit, String> {
        let columns = x.first().map_or(0, Vec::len);
        if x.len() != y.len() || x.iter().any(|r| r.len() != columns) {
            return Err("rows of different lengths".into());
        }
        let (positive, n) = (y.iter().filter(|y| **y).count(), y.len());
        if positive == 0 || positive == n {
            return Err("nothing to tell apart".into());
        }
        let known = |c: usize| x.iter().map(move |r| r[c]).filter(|v| v.is_finite());
        let mean = |v: &mut dyn Iterator<Item = f64>| {
            let (sum, n) = v.fold((0.0, 0), |(s, n), v| (s + v, n + 1));
            if n == 0 { 0.0 } else { sum / f64::from(n) }
        };
        let means: Vec<f64> = (0..columns).map(|c| mean(&mut known(c))).collect();
        let spread = |c: usize| {
            let far = |r: &Vec<f64>| filled(r[c], means[c]).powi(2);
            mean(&mut x.iter().map(far)).sqrt()
        };
        // A column that is the same for all says nothing.
        let scale: Vec<f64> = (0..columns)
            .map(|c| match spread(c) {
                s if s > 1e-9 * means[c].abs().max(1e-9) => 1.0 / s,
                _ => 0.0,
            })
            .collect();
        let rows: Vec<Vec<f64>> = x
            .iter()
            .map(|r| {
                let v = r.iter().zip(&means).zip(&scale);
                v.map(|((v, m), s)| filled(*v, *m) * s).collect()
            })
            .collect();

        // The steepest the slope can change: a quarter of the largest
        // eigenvalue of the rows' products, here with their constant 1.
        let mut w = vec![1.0; columns + 1];
        let mut largest = 0.0;
        for _ in 0..100 {
            let along: Vec<f64> = rows.iter().map(|r| on(&w, r)).collect();
            w = back(&rows, &along, columns);
            largest = w.iter().map(|v| v * v).sum::<f64>().sqrt();
            w.iter_mut().for_each(|v| *v /= largest);
        }
        let step = 1.0 / (0.25 * largest * 1.05 + PENALTY);
        let prior = positive as f64 / n as f64;
        let mut now = vec![0.0; columns + 1];
        now[columns] = (prior / (1.0 - prior)).ln();
        let (mut ahead, mut t) = (now.clone(), 1.0f64);
        for _ in 0..MOST_STEPS {
            let off: Vec<f64> = rows
                .iter()
                .zip(y)
                .map(|(r, y)| logistic(on(&ahead, r)) - f64::from(u8::from(*y)))
                .collect();
            let mut slope = back(&rows, &off, columns);
            for (s, w) in slope.iter_mut().zip(&ahead).take(columns) {
                *s += PENALTY * w;
            }
            let next: Vec<f64> = ahead
                .iter()
                .zip(&slope)
                .map(|(w, s)| w - step * s)
                .collect();
            let turned: f64 = (slope.iter().zip(next.iter().zip(&now)))
                .map(|(s, (a, b))| s * (a - b))
                .sum();
            // Going uphill: start afresh from here.
            let later = if turned > 0.0 {
                1.0
            } else {
                (1.0 + (1.0 + 4.0 * t * t).sqrt()) / 2.0
            };
            let on_by = if turned > 0.0 { 0.0 } else { (t - 1.0) / later };
            ahead = (next.iter().zip(&now))
                .map(|(a, b)| a + on_by * (a - b))
                .collect();
            now = next;
            t = later;
            if slope.iter().all(|s| s.abs() < 1e-7 * n as f64) {
                break;
            }
        }
        let add = now.pop().unwrap_or_default();
        Ok(Fit {
            weights: now.iter().zip(&scale).map(|(w, s)| w * s).collect(),
            mean: means,
            add,
        })
    }

    /// How likely the outcome is for a row.
    pub fn predict(&self, row: &[f64]) -> f64 {
        let each = row.iter().zip(&self.mean).zip(&self.weights);
        logistic(self.add + each.map(|((v, m), w)| filled(*v, *m) * w).sum::<f64>())
    }
}

/// How far a value is from the mean, 0 if there is none.
fn filled(v: f64, mean: f64) -> f64 {
    if v.is_finite() { v - mean } else { 0.0 }
}

/// The weighted sum of a row, whose last weight stands alone.
fn on(w: &[f64], row: &[f64]) -> f64 {
    let sum: f64 = w.iter().zip(row).map(|(w, v)| w * v).sum();
    sum + w[row.len()]
}

/// The sum of the rows, each times its number.
fn back(rows: &[Vec<f64>], by: &[f64], columns: usize) -> Vec<f64> {
    let mut out = vec![0.0; columns + 1];
    for (r, b) in rows.iter().zip(by) {
        for (o, v) in out.iter_mut().zip(r) {
            *o += v * b;
        }
        out[columns] += b;
    }
    out
}

/// A column of words or numbers, as a regression reads it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Coding {
    Number,
    /// One yes or no for each of these.
    Words(Vec<String>),
}

impl Coding {
    /// Read off the values it is learned from.
    pub fn of<'a>(values: impl Iterator<Item = &'a str> + Clone) -> Coding {
        let given = values.filter(|v| !v.is_empty());
        if given.clone().all(|v| number(v).is_some()) {
            return Coding::Number;
        }
        let words: std::collections::BTreeSet<&str> = given.collect();
        Coding::Words(words.into_iter().map(str::to_owned).collect())
    }

    /// A value in numbers, and whether it is missing.
    pub fn code(&self, value: &str, out: &mut Vec<f64>) {
        match self {
            Coding::Number => out.push(number(value).unwrap_or(f64::NAN)),
            Coding::Words(words) => {
                out.extend(words.iter().map(|w| f64::from(u8::from(w == value))));
            }
        }
        out.push(f64::from(u8::from(value.is_empty())));
    }
}

fn number(v: &str) -> Option<f64> {
    v.parse().ok().filter(|v: &f64| v.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_agrees_with_scikit_learn() {
        #[derive(Deserialize)]
        struct Known {
            x: Vec<Vec<f64>>,
            y: Vec<bool>,
            p: Vec<f64>,
        }
        let k: Known = serde_json::from_str(include_str!("../tests/data/logistic.json")).unwrap();
        let fit = Fit::new(&k.x, &k.y).unwrap();
        for (x, p) in k.x.iter().zip(&k.p) {
            assert!(
                (fit.predict(x) - p).abs() < 1e-5,
                "{} is not {p}",
                fit.predict(x)
            );
        }
    }

    #[test]
    fn columns_without_a_value_or_a_difference_do_no_harm() {
        let x = |a: f64, b: f64| vec![a, b, 7.0];
        let rows = [x(0.0, 1.0), x(1.0, f64::NAN), x(4.0, 1.5), x(5.0, 1.0)];
        let fit = Fit::new(&rows, &[false, false, true, true]).unwrap();
        assert!(fit.predict(&x(6.0, f64::NAN)) > 0.6);
        assert!(fit.predict(&x(-1.0, 1.0)) < 0.4);
        assert!(Fit::new(&rows, &[true; 4]).is_err());
    }

    #[test]
    fn words_and_numbers_are_told_apart() {
        let code = |values: &[&str], v: &str| {
            let mut out = Vec::new();
            Coding::of(values.iter().copied()).code(v, &mut out);
            out
        };
        assert_eq!(code(&["61", "", "70.5"], "70.5"), [70.5, 0.0]);
        assert!(code(&["61", ""], "")[0].is_nan());
        assert_eq!(code(&["left", "right", "left"], "right"), [0.0, 1.0, 0.0]);
        // Seen only in the test: none of the words it knows.
        assert_eq!(code(&["left", "right"], "both"), [0.0, 0.0, 0.0]);
    }
}
