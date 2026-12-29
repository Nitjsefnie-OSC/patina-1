//! The division of the patients, written down before anything is learned.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::split::divide;
use crate::study::{Outcome, Patients, Recipe, Split, Test, many};

/// The file's name in a study's folder of results.
pub const FILE: &str = "split.json";
/// Changes when the same patients would be divided another way.
const VERSION: u32 = 1;

/// A study's locked division.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Locked {
    pub version: u32,
    pub study: String,
    /// When it was locked.
    pub locked: String,
    pub outcome: Outcome,
    pub hospital: Option<String>,
    pub test: Option<Test>,
    pub split: Split,
    pub patients: Vec<Place>,
}

/// Where a patient went.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Place {
    pub patient: String,
    pub positive: bool,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub hospital: Option<String>,
    /// The fold they are tried in, from 1; `None` for the test set.
    pub fold: Option<usize>,
    pub slides: Vec<String>,
}

impl Locked {
    pub fn new(recipe: &Recipe, patients: &Patients) -> Result<Locked, String> {
        let folds = divide(&patients.all, &recipe.split)?;
        let place = |(p, fold): (&crate::study::Patient, Option<usize>)| Place {
            patient: p.name.clone(),
            positive: p.positive,
            hospital: p.hospital.clone(),
            fold: fold.map(|f| f + 1),
            slides: p.slides.iter().map(|s| s.0.clone()).collect(),
        };
        Ok(Locked {
            version: VERSION,
            study: recipe.name.clone(),
            locked: patina_core::time::now_rfc3339().unwrap_or_default(),
            outcome: recipe.outcome.clone(),
            hospital: recipe.hospital.clone(),
            test: recipe.test.clone(),
            split: recipe.split.clone(),
            patients: patients.all.iter().zip(folds).map(place).collect(),
        })
    }

    /// What of the study is not as it was when `self` was locked.
    pub fn changed(&self, now: &Locked) -> Vec<String> {
        let mut out = Vec::new();
        let mut say = |is: bool, what: &str| {
            if is {
                out.push(what.to_owned());
            }
        };
        say(
            self.version != now.version,
            "the way Patina divides patients",
        );
        say(self.outcome != now.outcome, "the outcome");
        say(self.hospital != now.hospital, "the column of hospitals");
        say(self.test != now.test, "the test set");
        say(self.split != now.split, "the folds or the seed");
        let find = |l: &Locked, name: &str| -> Option<Place> {
            let at = l
                .patients
                .binary_search_by(|p| p.patient.as_str().cmp(name));
            Some(l.patients[at.ok()?].clone())
        };
        let gone = |a: &Locked, b: &Locked| {
            let lost = a.patients.iter().filter(|p| find(b, &p.patient).is_none());
            lost.count()
        };
        let (added, removed) = (gone(now, self), gone(self, now));
        say(added > 0, &format!("{} added", many(added, "patient")));
        say(removed > 0, &format!("{} gone", many(removed, "patient")));
        let differ = |same: fn(&Place, &Place) -> bool| {
            let both = self.patients.iter();
            both.filter(|p| find(now, &p.patient).is_some_and(|n| !same(p, &n)))
                .count()
        };
        let outcome = differ(|a, b| a.positive == b.positive);
        say(
            outcome > 0,
            &format!("the outcome of {}", many(outcome, "patient")),
        );
        let hospital = differ(|a, b| a.hospital == b.hospital);
        say(
            hospital > 0,
            &format!("the hospital of {}", many(hospital, "patient")),
        );
        let slides = differ(|a, b| a.slides == b.slides);
        say(
            slides > 0,
            &format!("the slides of {}", many(slides, "patient")),
        );
        let moved = differ(|a, b| a.fold == b.fold);
        say(
            moved > 0,
            &format!("the place of {}", many(moved, "patient")),
        );
        out
    }

    /// Read the locked file of the results in `folder`, if there is one.
    pub fn open(folder: &Path) -> Result<Option<Locked>, String> {
        let at = folder.join(FILE);
        let text = match std::fs::read_to_string(&at) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            text => text.map_err(|e| format!("{}: {e}", at.display()))?,
        };
        let locked: Locked =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", at.display()))?;
        Ok(Some(locked))
    }

    /// Lock the study in `folder`, or find it locked there already. The lock
    /// stands: a study that has changed since is refused. The flag says
    /// whether it was locked just now.
    pub fn keep(self, folder: &Path) -> Result<(Locked, bool), String> {
        if let Some(old) = Locked::open(folder)? {
            let changed = old.changed(&self);
            return match changed.is_empty() {
                true => Ok((old, false)),
                false => Err(format!(
                    "this study was locked on {} and has changed since: {}. \
                     Undo the change, or start a new study in another folder",
                    old.locked,
                    changed.join(", ")
                )),
            };
        }
        let e = |e: std::io::Error| format!("{}: {e}", folder.join(FILE).display());
        std::fs::create_dir_all(folder).map_err(e)?;
        let text = serde_json::to_string_pretty(&self).map_err(|e| e.to_string())?;
        // Whole or not at all, and never over another's.
        let part = folder.join(format!("{FILE}.part-{}", std::process::id()));
        std::fs::write(&part, text + "\n").map_err(e)?;
        let linked = std::fs::hard_link(&part, folder.join(FILE));
        let _ = std::fs::remove_file(&part);
        linked.map_err(e)?;
        Ok((self, true))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::split::tests::cohort;
    use crate::study::LeftOut;

    fn study() -> (Recipe, Patients) {
        let recipe = Recipe::parse(crate::study::tests::STUDY).unwrap();
        let mut all = cohort(200);
        all.sort_by(|a, b| a.name.cmp(&b.name));
        let left_out = LeftOut::default();
        (recipe, Patients { all, left_out })
    }

    #[test]
    fn a_locked_study_stays_as_it_was() {
        let dir = tempfile::tempdir().unwrap();
        let (recipe, patients) = study();
        let lock = |r: &Recipe, p: &Patients| Locked::new(r, p)?.keep(dir.path());
        let (first, new) = lock(&recipe, &patients).unwrap();
        assert!(new);
        let bytes = std::fs::read(dir.path().join(FILE)).unwrap();
        let (again, new) = lock(&recipe, &patients).unwrap();
        assert!(!new);
        assert_eq!(first, again);

        let refused = |r: &Recipe, p: &Patients| lock(r, p).unwrap_err();
        let mut other = recipe.clone();
        other.split.seed = 2;
        assert!(refused(&other, &patients).contains("the seed"));
        let mut other = patients.clone();
        other.all.remove(0);
        assert!(refused(&recipe, &other).contains("1 patient gone"));
        let mut other = patients.clone();
        other.all[0].positive = !other.all[0].positive;
        assert!(refused(&recipe, &other).contains("the outcome of 1 patient"));
        let mut other = patients.clone();
        other.all[0].slides.push(("new".into(), "new.h5".into()));
        assert!(refused(&recipe, &other).contains("the slides of 1 patient"));

        // None of that touched the file, and nothing else is left behind.
        assert_eq!(std::fs::read(dir.path().join(FILE)).unwrap(), bytes);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }
}
