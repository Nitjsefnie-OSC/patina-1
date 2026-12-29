# Predicting an outcome from slides

`patina predict` sets up a study that asks whether an outcome, such as microsatellite instability, can be read from a patient's
slides. It counts who has the outcome, divides the patients into a test set and folds for training, and locks that division.

**It does not train a model yet.** That is the [next step](https://github.com/jim-bo/patina/blob/main/planning/designs/slide-level-prediction.md).
It is for research use only: nothing it says is for the care of a patient.

## Describe the study

A study is a folder with three files. `study.toml` says what is asked:

```toml
name = "MSI from H&E in colorectal cancer"
patients = "patients.csv"
slides = "slides.csv"
hospital = "site"                     # the column that names each patient's hospital

[outcome]
column = "msi"
positive = ["MSI-H"]
negative = ["MSS"]

[test]                                # patients kept back for the test
column = "cohort"
values = ["CPTAC"]

[split]                               # may be left out: these are the defaults
folds = 5
seed = 1
```

`patients.csv` has a row for each patient, named in the column `patient`, with the columns that the study names:

```csv
patient,msi,site,cohort
P1,MSI-H,hospital-a,TCGA
P2,MSS,hospital-b,CPTAC
```

`slides.csv` has a row for each slide. `embedding` is a file, from the table's folder:

```csv
slide,patient,embedding
P1-1,P1,embeddings/P1-1.h5
P1-2,P1,embeddings/P1-2.h5
P2-1,P2,embeddings/P2-1.h5
```

An embedding holds each tile of the slide's tissue as a row of numbers. Patina makes them on a [server](compute.md) or a
[cluster](clusters.md). Files from other tools work if they hold `features` and `coords` in the same layout.

## Check it

```sh
patina predict check study.toml
```

This prints the patients and slides on each side, who is left out and why, the outcome in each hospital and in each fold, and
whether the embeddings belong together. It writes nothing.

## Lock the patients' places

```sh
patina predict split study.toml --out results
```

This writes `results/split.json`: every patient's outcome, hospital, slides and place. Run it again and it finds the same places.
**If the study has changed since, it is refused**, and the message says what changed. Lock the study before anyone sees a result.
To ask something else, start another folder.

## What it won't do

| It stops when | Because |
| --- | --- |
| A slide names no patient, or a patient is in the table twice | The same patient could be on both sides |
| A hospital has patients in training and in the test set | A model can tell hospitals apart by their stain and scanner, and use that as a shortcut ([Howard et al. 2021](https://doi.org/10.1038/s41467-021-24698-1)) |
| Fewer than 10 training patients are positive, or negative | There is too little to learn from |
| A fold would have no positive or no negative patients | It could not be scored. Use fewer folds |
| An embedding is missing, or was made by another encoder or at another pixel size | The numbers would not mean the same thing |

It goes on, with a note, when no hospitals are named, when there is no test set, and when the test set has fewer than 10 patients
who are positive, or negative.

**A hospital always stays whole**, so folds are only as even as the hospitals allow. Patients whose outcome is empty, or is not
one of the values you named, are left out and counted.
