# Predicting an outcome from slides

`patina predict` runs a study that asks whether an outcome, such as microsatellite instability, can be read from a patient's
slides. It counts who has the outcome, divides the patients into a test set and folds for training, locks that division, trains a
model and tests it.

**No result on real slides has been checked yet**, and it works on the command line only. The
[plan](https://github.com/jim-bo/patina/blob/main/planning/designs/slide-level-prediction.md) has both. It is for research use only: nothing it says is for the care of a patient.

## Describe the study

A study is a folder with three files. `study.toml` says what is asked:

```toml
name = "MSI from H&E in colorectal cancer"
patients = "patients.csv"
slides = "slides.csv"
hospital = "site"                     # the column that names each patient's hospital
clinical = ["age", "sex"]             # may be left out: columns to compare the model with
encoder_saw_slides = false            # may be left out: was the encoder trained on these slides?
sensitivity = 0.9                     # the cut-off finds this share of positive training patients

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
patient,msi,site,cohort,age,sex
P1,MSI-H,hospital-a,TCGA,71,female
P2,MSS,hospital-b,CPTAC,64,male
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

## Train

```sh
patina predict train study.toml --out results
```

This teaches a model for each fold on the patients of the other folds, and scores each patient with the model that never saw them
or their hospital. It locks the patients' places first if you haven't. It leaves in `results`:

| File | What it holds |
| --- | --- |
| `report.html` | The results, and how they were reached. It opens in any browser |
| `scores.csv` | Each patient's score by each model |
| `models-1` | The trained models |

The model is attention pooling ([Ilse et al. 2018](https://arxiv.org/abs/1802.04712)): it gives every tile a weight and predicts
from the weighted average. Two simpler models are trained beside it: one on the plain average of all tiles, one on the clinical
columns. **If the attention model isn't better than those, the slides' details added nothing.**

Allow a few hours for some hundreds of patients on an ordinary computer: one round of all five folds took under 7 minutes with 498
patients on a cloud machine with 4 processors, and the usual settings have 20 rounds. If training is stopped, run the same command
again: folds that were finished are kept, unless a setting changed. On a processor the folds are taught side by side, so they
finish at about the same time.

Training again needs `--again`. The report says how often a study was trained.

The usual settings can be changed in `study.toml`:

```toml
[learning]
rounds = 20             # times through all patients
rate = 0.0001           # size of the first steps; they shrink to nothing
weight_decay = 0.00001
dropout = 0.25          # share of numbers left out at random
hidden = 512            # numbers a tile is brought down to
tiles = 4096            # most tiles of a patient in one round, drawn anew each time
```

## Test

```sh
patina predict test study.toml --out results
```

This scores the test set with the mean of all the models and writes the report again. **Do it once, at the end.** Every time is
counted and shown in the report, because settings changed after a look at the test set make its result too good.

## Read the report

- **AUROC** is the chance that a positive patient scores higher than a negative one: 0.5 is guessing, 1 is perfect. It comes with
  a 95% interval over patients. Training patients are compared within their fold, because each fold has its own model.
- **Sensitivity and specificity** use a cut-off chosen on the training patients, never on the test set.
- **Are the scores true as percentages?** Of patients who score about 30%, about 30% should be positive.
- **By hospital** shows whether the result holds everywhere or comes from one place.
- **Furthest off** lists the patients whose slides to look at first.
- **How it was done** has the settings, the encoder and its licence. Some licences also cover models trained on an encoder's
  output, so check it before you share a model.

Say whether the encoder was trained on the study's slides. If it was, the result may be better than on new slides.

## How it is checked

The model and its training give PyTorch's numbers, and the simpler models give scikit-learn's. On made-up slides, a signal placed
in 3 of 30 tiles is found. With the same outcomes dealt out at random 20 times, the mean AUROC was 0.50 on the training patients
and 0.52 on the test set.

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
