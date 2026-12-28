//! Stacks: many sections, one after another, through the same small piece of tissue, each
//! an image of its own. A catalog entry lists one slide for a stack, a section
//! from its middle; `catalog/stacks/<name>.tsv` names all the others, so the
//! viewer can go from one to the next.

use std::collections::HashSet;
use std::io::Read;
use std::sync::OnceLock;

/// The sections of one stack, in the order of their numbers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stack {
    pub name: String,
    /// The file name on either side of the section number.
    before: String,
    after: String,
    digits: usize,
    /// Each section's number, in order, and that of its file on Synapse.
    sections: Vec<(u32, u64)>,
}

impl Stack {
    fn parse(line: &str) -> Result<Self, String> {
        let bad = |what: &str| format!("stack list: bad {what} in {:.60}", line);
        let [name, file, numbers, entities] = line
            .split('\t')
            .collect::<Vec<_>>()
            .try_into()
            .map_err(|_| bad("line"))?;
        let (before, rest) = file.split_once('{').ok_or_else(|| bad("file"))?;
        let (digits, after) = rest.split_once('}').ok_or_else(|| bad("file"))?;
        let mut sections = Vec::new();
        let mut entity = 0i64;
        let mut entities = entities.split(' ');
        for range in numbers.split(',') {
            let (a, b) = range.split_once('-').unwrap_or((range, range));
            let number = |s: &str| s.parse::<u32>().map_err(|_| bad("sections"));
            for n in number(a)?..=number(b)? {
                let step = entities.next().and_then(|e| e.parse::<i64>().ok());
                entity += step.ok_or_else(|| bad("entities"))?;
                sections.push((n, u64::try_from(entity).map_err(|_| bad("entities"))?));
            }
        }
        if entities.next().is_some() || !sections.is_sorted_by(|a, b| a.0 < b.0) {
            return Err(bad("sections"));
        }
        Ok(Self {
            name: name.to_owned(),
            before: before.to_owned(),
            after: after.to_owned(),
            digits: digits.parse().map_err(|_| bad("file"))?,
            sections,
        })
    }

    /// How many sections there are.
    #[allow(clippy::len_without_is_empty)] // A stack always has some.
    pub fn len(&self) -> usize {
        self.sections.len()
    }

    /// The number the publisher gave the section at `place`, counted from 0.
    pub fn number(&self, place: usize) -> u32 {
        self.sections[place.min(self.len() - 1)].0
    }

    /// Where the section numbered `number` is, if there is one.
    pub fn place(&self, number: u32) -> Option<usize> {
        self.sections.binary_search_by_key(&number, |s| s.0).ok()
    }

    /// The address of the section at `place`.
    pub fn url(&self, place: usize) -> String {
        let (n, entity) = self.sections[place.min(self.len() - 1)];
        let digits = self.digits;
        format!(
            "synapse://syn{entity}.1/{}{n:0digits$}{}",
            self.before, self.after
        )
    }

    /// Whether some numbers between the first and the last are missing.
    pub fn has_gaps(&self) -> bool {
        (self.number(self.len() - 1) - self.number(0)) as usize + 1 != self.len()
    }
}

/// Every stack there is.
pub fn all() -> &'static [Stack] {
    static READ: OnceLock<Vec<Stack>> = OnceLock::new();
    READ.get_or_init(|| {
        let mut all = Vec::new();
        for (_, gz) in crate::compiled::STACKS {
            let mut text = String::new();
            // The lists are Patina's own and the tests read every one.
            if flate2::read::GzDecoder::new(*gz)
                .read_to_string(&mut text)
                .is_ok()
            {
                let lines = text.lines().filter(|l| !l.starts_with('#')).skip(1);
                all.extend(lines.filter_map(|l| Stack::parse(l).ok()));
            }
        }
        all
    })
}

/// The stack that the slide at `url` is a section of, and where in it.
pub fn find(url: &str) -> Option<(&'static Stack, usize)> {
    let (_, file) = url.strip_prefix("synapse://")?.split_once('/')?;
    all().iter().find_map(|s| {
        let number = file.strip_prefix(&s.before)?.strip_suffix(&s.after)?;
        let place = s.place(number.parse().ok()?)?;
        (s.url(place) == url).then_some((s, place))
    })
}

/// Whether the image at `url` is an electron microscopy image of the
/// catalog on Synapse, as far as its address tells.
pub fn is_electron_microscopy(url: &str) -> bool {
    static KNOWN: OnceLock<HashSet<String>> = OnceLock::new();
    if !url.starts_with("synapse://") {
        return false;
    }
    let known = KNOWN.get_or_init(|| {
        let of = |e: &crate::Entry| e.modalities.iter().any(|m| m == "electron microscopy");
        crate::builtin()
            .iter()
            .filter(|e| e.source.adapter == "synapse" && of(e))
            .filter_map(|e| crate::resolve_table(e).ok())
            .flat_map(|lock| lock.rows.into_iter().map(|r| r.url))
            .collect()
    });
    known.contains(url) || find(url).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_stack_of_the_catalog_is_listed_whole() {
        let entry = crate::builtin()
            .into_iter()
            .find(|e| e.id == "htan-em-stacks")
            .unwrap();
        let table = crate::table(&entry).unwrap().unwrap();
        let lock = crate::resolve_table(&entry).unwrap();
        assert_eq!((all().len(), lock.rows.len()), (22, 22));
        for (row, listed) in lock.rows.iter().zip(&table.rows) {
            let (stack, place) = find(&row.url).unwrap();
            assert_eq!(place, stack.len() / 2, "{}", stack.name);
            assert_eq!(stack.name, table.get(listed, "specimen"));
            assert_eq!(stack.len().to_string(), table.get(listed, "sections"));
        }
        // HTAN's portal, 2026-12-27: how many files, and the sum of Synapse's
        // number times the section number of each.
        let sections = || all().iter().flat_map(|s| &s.sections);
        assert_eq!(sections().count(), 36_051);
        let sum = sections().fold(0, |t, (n, e)| (t + e * u64::from(*n)) % 1_000_000_007);
        assert_eq!(sum, 947_447_646);
    }

    #[test]
    fn a_section_is_found_by_its_address_alone() {
        let first = "synapse://syn31779439.1/HTA9_1_35_3DEM_0001.ome.tif";
        let (stack, place) = find(first).unwrap();
        assert_eq!((stack.name.as_str(), place), ("HTA9_1_35", 0));
        assert_eq!(
            stack.url(1),
            "synapse://syn31779433.1/HTA9_1_35_3DEM_0002.ome.tif"
        );
        assert!(!stack.has_gaps());
        assert!(is_electron_microscopy(first));
        assert!(is_electron_microscopy(
            "synapse://syn31778960.1/HTA9_1_22_FULLmap.ome.tif"
        ));
        assert!(!is_electron_microscopy("synapse://syn1.1/slide.tif"));
        // Another file under that name, and a slide that is in no stack.
        assert!(find("synapse://syn1.1/HTA9_1_35_3DEM_0001.ome.tif").is_none());
        assert!(find("synapse://syn31778960.1/HTA9_1_22_FULLmap.ome.tif").is_none());
        // Section 3 of this one was not published.
        let gaps = all().iter().find(|s| s.name == "HTA9_8_29").unwrap();
        assert!(gaps.has_gaps());
        assert_eq!((gaps.place(3), gaps.number(2)), (None, 4));
    }

    #[test]
    fn a_damaged_list_is_an_error() {
        assert!(Stack::parse("s\tf_{2}.tif\t1-3\t10 1 1").is_ok());
        for bad in [
            "s\tf_{2}.tif\t1-3\t10 1",
            "s\tf_{2}.tif\t1-3\t10 1 1 1",
            "s\tf_{2}.tif\t1-3\t10 -11 1",
            "s\tf_{2}.tif\t2,1\t10 1",
            "s\tf.tif\t1\t10",
            "s\tf_{2}.tif\t1",
        ] {
            assert!(Stack::parse(bad).is_err(), "{bad}");
        }
    }
}
