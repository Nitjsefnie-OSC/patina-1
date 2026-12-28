# External methods and prediction layers

**Proposed, not agreed.** Written 2026-12-28. For review before any code starts.
Related: [One compute layer](compute.md),
[Institutional storage and compute](storage-and-studies.md),
[Adding a method](../../docs/new-methods.md),
[Training networks](../../docs/training.md),
[Trident folders](../../docs/trident.md).

## Why

Patina today runs only the networks hand-ported into Rust (`candle`: StarDist,
Cellpose-SAM, DINOv2 small, UNI2-h, CONCH v1.5, TotalSegmentator) and CPU-only
ONNX models (`tract`). Adding a new method requires writing a Rust crate against
`patina-api` and recompiling the app ([EXTENDING.md](../../EXTENDING.md)).

Almost all method development in computational pathology, multiplex imaging,
spatial transcriptomics and radiology happens in Python, PyTorch, MONAI and
containers:

- Whole-slide foundation encoders and MIL models (Virchow, Prov-GigaPath,
  H-optimus, TITAN, PRISM, ABMIL, CLAM, TRIDENT).
- Joint H&E cell segmentation and classification (CellViT, HoVer-Net, InstanSeg)
  and rare-event detectors (mitoses per mm², microorganisms).
- Organ- and artefact-specific tissue segmenters (GrandQC, gland and TLS
  segmenters, interactive SAM2 / MedSAM).
- Multiplex and spatial biology tools (Mesmer, Nimbus, Baysor, ProSeg,
  Scanpy/Squidpy/scimap, ASHLAR, spectral unmixing).
- Radiology segmentation and longitudinal tools (nnU-Net v2, MONAI / VISTA-3D).
- A research group's own experimental PyTorch script from last week.

A second, closely linked gap is how model outputs live on a slide. Today the
viewer has `Annotations`, `Detections`, `DensityMaps`, `Notes` and `QcOutlines`,
but no general prediction overlay layer. As a result, `project.show_scores` in
[training](../../docs/training.md#from-a-notebook) replaces the slide's cell
detections to draw patch scores, and [Trident](../../docs/trident.md) folders
cannot run from Patina or show their patch features.

Meanwhile, Patina already has the hardest infrastructure pieces:

- An HTTPS worker protocol (`claim`, `report`, `fail`) and Slurm launcher
  ([compute.md](../../docs/compute.md)).
- Fast tile streaming from Rust into Python (`training/patina_tiles.py`).
- Data-locality and PHI tags governing where images may run and move.
- A JSON-schema command registry shared by menus, scripts and MCP agents.

This design proposes connecting those pieces with a **manifest-driven external
method runner** and **first-class prediction layers**, without embedding a
Python runtime in Patina.

## Principles

1. **No Python inside Patina.** Patina stays a single Rust binary (and browser
   app). External methods run out-of-process in the user's Python environment, a
   container (Docker, Podman or Apptainer), or a local/institutional HTTP
   service.
2. **Same contract as built-in methods.** External methods must meet
   [docs/new-methods.md](../../docs/new-methods.md): runnable from the UI with
   progress and Cancel, Undo, provenance marking every result as unreviewed
   model output, MCP access, batch runs over projects/clusters, workflow human
   review steps, and export into patient/cohort tables.
3. **Six standard output primitives, not bespoke per-model plumbing.** Every
   external method writes one or more fixed output shapes that Patina already
   knows how to store, draw, filter, compare and export.
4. **Human work is never silently overwritten.** External method outputs live in
   their own provenance-tagged layer (`method:<id>@<digest>`), stay separate
   from human annotations and cells until a person accepts or copies them, and
   support side-by-side comparison (`Model A` vs `Model B` vs human).
5. **Explicit trust and PHI boundaries.** A slide, project file or catalog entry
   never carries executable code and never triggers a method automatically.

## The six output primitives

Nearly every method across pathology, multiplex, spatial transcriptomics and
radiology maps onto six standard outputs:

| Primitive | Status today | Examples | How Patina stores and renders it |
| --- | --- | --- | --- |
| 1. **Detections / cells** | Exists (`Detections`) | CellViT, HoVer-Net, InstanSeg, Mesmer, Baysor, Nimbus | Outlines, classes, measurement table, Explore plots, stored as a named detection layer/source |
| 2. **Scored points** | New (lightweight layer) | Mitosis candidates, rare cells, landmarks | Point coordinates + class + score + optional radius; threshold slider; jump-to-top-candidates (ready for a contact-sheet gallery later) |
| 3. **Predicted regions** | Exists as draft annotations | GrandQC, gland/TLS segmenters, SAM2, spatial niches | GeoJSON polygons tagged with method provenance and `reviewed: false`; kept apart from human annotations until approved |
| 4. **Tiled / patch score map** (`PredictionMap`) | **New** | MIL attention (ABMIL/CLAM/TITAN), patch classifiers, uncertainty maps, foundation-model PCA/RGB | Grid or arbitrary level-0 patch boxes + 1..K float channels (scores, class probabilities, RGB features); translucent GPU overlay with colourmap, opacity, threshold, hover readout and "top tiles" navigation |
| 5. **Dense pixel / voxel mask** | Partial (DICOM SEG on CT; missing on slides) | Semantic tissue segmentation, virtual staining, nnU-Net / VISTA-3D | Pyramid-tiled multi-class raster (OME-TIFF / OME-Zarr) for slides; DICOM SEG (or NIfTI converted on import) for scans |
| 6. **Slide / patient / cell tables** | Partial (slide key-values + CSV import) | Slide-level MIL predictions, Ki-67/PD-L1 estimates, spatial niche metrics, Squidpy/scimap outputs | Structured slide/case cards (value, unit, denominator, area, model provenance) + columns merged into cohort tables or joined to existing cells by `Object ID` |

Adding **#4 (`PredictionMap`)** and **#2 (`ScoredPoints`)** immediately fixes
the `show_scores` hack in `training/patina_project.py` and makes patch/MIL
workflows usable even before the runner itself lands.

## Method manifest (`method.toml`)

An external method is described by a single declarative TOML file (placed in
`PATINA_METHODS` / `<data_dir>/methods/<id>/method.toml` on desktop, or listed
in `[methods]` in `server.toml` on a server):

```toml
schema = 1
id = "lab.mitosis-detector"
name = "Mitosis candidate finder"
version = "0.4.1"
licence = "Apache-2.0"
description = "Finds candidate mitotic figures on brightfield H&E slides at 0.25 µm per pixel."
modalities = ["brightfield"]         # brightfield | multiplex | xenium | ct | mri | pet
scope = "roi"                        # roi | slide | scan | project | interactive_prompt

[runtime]
kind = "container"                   # command | container | http
image = "ghcr.io/example/mitosis@sha256:..."
network = "none"                     # none (default) | host (requires admin approval on server)
gpu = "optional"                     # none | optional | required

# Alternative: kind = "command"
# argv = ["uv", "run", "--frozen", "--script", "run.py"]
#
# Alternative: kind = "http"
# endpoint = "http://127.0.0.1:8090/v1/infer"
# auth = "none"                      # none | bearer_env | keychain

[inputs]
slide = "tiles"                      # tiles | file_ro | none
um_per_px = 0.25                     # optional requested pixel size
tile_px = 512
overlap_px = 64
annotations = ["Tumor"]              # optional: pass ROI / class outlines
detections = false                   # optional: pass existing cells & measurements

[outputs]
scored_points = true
prediction_map = true
summary_table = true

[params_schema]                      # JSON Schema (inline table or path to schema.json)
type = "object"
[params_schema.properties.threshold]
type = "number"
default = 0.5
minimum = 0.0
maximum = 1.0
description = "Minimum candidate score to return."

[resources]
cpus = 4
memory_gb = 16
max_wall_minutes = 30
```

From this manifest alone, Patina can:

- List the method in **Analyze > Run method…** (filtered by open modality) and
  expose it as an MCP command (`method.list`, `method.run`, `method.status`).
- Render a parameter form from `params_schema` in both the desktop app and the
  browser shell.
- Validate arguments before launching a local process or queueing a Slurm job.
- Display licence, version, GPU requirement and data-locality badge before the
  user clicks Run.

## Execution and I/O contract

### 1. Job directory (`command` and `container`)

Patina creates an isolated job directory `$PATINA_JOB_DIR` (mounted at `/job`
inside a container) containing:

- `request.json` — job ID, method ID/version, validated `params`, slide/scan
  metadata (dimensions, pixel size in µm/px, stain, channel names), ROI polygon
  in level-0 pixels, and paths to any requested input snapshots
  (`annotations.geojson`, `detections.parquet` or `.csv`, `prompts.json`).
- **Reading image pixels** — two modes, chosen by `[inputs].slide`:
  - `tiles` (default): Patina exposes a local read-only tile bridge (reusing the
    `patina_tiles` protocol over a Unix domain socket or stdin/stdout pipe, with
    a tiny zero-dependency Python helper `patina_method` wrapping it). The
    method requests level-0 regions or grid tiles at any requested µm/px and
    channel list. **Advantage:** the external method automatically inherits
    every format Patina reads (SVS, NDPI, MRXS, OME-Zarr, DICOM, remote server
    tiles) without installing OpenSlide, bioformats or storage credentials.
  - `file_ro`: read-only bind-mount of the slide file or DICOM folder (for tools
    like nnU-Net or TRIDENT that insist on a path on disk). Refused when the
    slide only exists on a remote server unless policy allows a local copy.
- `out/` — the method writes any declared outputs:
  - `detections.geojson` (or Patina's compact detection binary)
  - `scored_points.json` (or `.parquet`)
  - `regions.geojson`
  - `prediction_map.json` + `.bin` (or `.parquet`): patch boxes/grid,
    channel names, float32 values, optional class labels and colourmap hint
  - `mask.ome.tif` or `mask.seg.dcm`
  - `summary.json` (slide/case scalar metrics with units, denominators and areas)
  - `provenance.json` (model weights digest, framework versions, device, warnings)

### 2. Progress, cancellation and errors

- While running, the method writes newline-delimited JSON progress lines to
  stdout: `{"done": 12, "total": 40, "message": "Scoring tiles"}`.
- Cancel sends `SIGTERM` (and `SIGKILL` after a grace period, or `docker stop` /
  `scancel` on Slurm).
- Non-zero exit marks the run failed and surfaces stderr's tail and any
  structured `{"error": "..."}` message—matching the conformance tests in
  [docs/compute.md](../../docs/compute.md#the-conformance-tests).

### 3. Server and Slurm execution

No new server architecture is needed:

- `POST /api/v1/worker/claim` already sends `detectors` and `kinds`. Extend it
  to advertise `methods: [{ id, version, manifest_sha256 }]` that the worker is
  configured to execute.
- `POST /api/v1/projects/{id}/runs` accepts `step = "method:<id>"` alongside the
  built-in steps, using the same batching, resumability, skip-already-done
  (keyed on `method_id + manifest_sha256 + params`), movement log, and data-tag
  enforcement.
- Existing `Launcher` implementations (`Processes`, `Slurm`, future cloud batch)
  run `patina-server worker exec`, which delegates to the external runtime
  adapter (`command` / `container` / `http`) inside the worker.

### 4. Interactive prompt methods (Phase 4)

For click/box-prompted segmentation (SAM2, MedSAM, VISTA-3D), cold-starting a
container per click is too slow. The `http` runtime (or a warm persistent
sidecar process started on demand and stopped after idle timeout) keeps the
image encoder warm in GPU memory and handles:

- `POST /session` (send ROI or slide tile crop, cache embedding)
- `POST /prompt` (positive/negative points or box → GeoJSON polygon in < 1 s)

## Prediction layers and comparison UX

On the viewer side (`patina-core`, `patina-app`, `web-shell`):

- **Layers panel** gains a **Predictions** section alongside Annotations and
  Detections. Each entry shows: method name, version/digest, timestamp,
  "Unreviewed model output" badge, visibility eye, opacity slider, and Remove
  (with Undo).
- **`PredictionMap` rendering:** drawn via the GPU renderer from a compact tile
  grid or quadtree (no 100k egui meshes), supporting continuous colourmaps
  (viridis, magma, diverging blue-red for diff maps), categorical class colours,
  threshold cut-off, hover tooltip showing exact value(s), and a **"Top tiles"**
  navigator that steps through the highest-scoring or most-uncertain patches.
- **Comparison mode:** pick two prediction maps (or a prediction map and human
  annotations) to render a difference/disagreement map (`A - B` or `A != B`) and
  jump straight to the highest-disagreement regions.
- **Provenance and approval:** results remain marked unreviewed until accepted
  in a workflow step (or copied into human annotations/cells with explicit user
  action).

## Security, PHI and governance

This is the highest-risk surface in the proposal, so defaults must be
fail-closed:

1. **No code in data.** `.patina` project files, GeoJSON, catalogs and remote
   servers never distribute executable manifests. On desktop, the user installs
   manifests locally and confirms on first run (pinned by `manifest_sha256`,
   re-prompting if the manifest or command changes). On a server, only methods
   listed by an administrator in `server.toml` (with pinned container digests or
   approved paths) can be run.
2. **Network off by default.** Container runs default to `--network none` with
   `PATINA_MODELS` mounted read-only, so a method cannot exfiltrate slide pixels
   or phone home. Enabling network access requires an explicit manifest flag and
   admin approval.
3. **PHI locality rules apply identically.** Using the same locality model as
   [built-in AI](../../docs/reference/built-in-ai.md) (`machine`, `institution`,
   `external`) and `patina_core::phi`: identified slides never leave `machine`
   or an admin-attested `institution` worker/endpoint; untagged data counts as
   identified.
4. **Audit and reproducibility.** Every server run logs user, method ID,
   manifest SHA-256, container/model digest, parameters, slide IDs, device, and
   output layer ID.

## Phased delivery

Each phase delivers standalone value and can be reviewed and shipped on its own:

| Phase | Scope | Immediate payoff |
| --- | --- | --- |
| **1. Prediction layers** | `PredictionMap` and `ScoredPoints` data model, storage, desktop + browser rendering, MCP commands, and updating `training/patina_project.py` `show_scores` + Trident patch views | Stops overwriting cells with patch scores; gives PyTorch notebooks and Trident folders a real heatmap & top-tile viewer |
| **2. Local runner (`command` + `container`)** | `method.toml` loader, tile-bridge helper (`patina_method` Python package), parameter dialog, progress/cancel, Undo, provenance, `method.*` MCP commands, plus 2 reference methods (a fast test method + one real open-weight pathology method) | Method developers can run their own Python/container models from the desktop app without touching Rust |
| **3. Server, Slurm & workflows** | Admin allowlist, worker capability advertisement, project batch runs (`step = "method:<id>"`), workflow review step for external outputs, scalar metrics into patient/cohort tables | Labs and core facilities can run custom/SOTA models across whole cohorts with full PHI governance and human review |
| **4. Dense masks & interactive HTTP sidecars** | Pyramid mask overlays on slides, DICOM SEG round-trip on scans, persistent `http` / sidecar adapter for SAM2 / MedSAM / MONAI Label | Enables interactive click-to-segment foundation models and full semantic/3D segmentation |

## Out of scope (for now)

- A public app store or automatic remote installation of third-party code.
- Bundling Python, PyTorch or conda inside Patina installers.
- Replacing the built-in Rust models (StarDist, Cellpose-SAM, TotalSegmentator,
  IBSI radiomics): built-ins stay zero-setup and work offline out of the box;
  external methods are the open tier above them.
- In-app training orchestration (training stays on Slurm/PyTorch via
  [docs/training.md](../../docs/training.md); this design closes the inference,
  inspection and correction half of the loop).

## Open questions for review

1. **Tile bridge vs. file paths as the primary interface:** Should Phase 2 start
   with the Rust tile-bridge (`patina_tiles` socket/pipe, so methods work on
   every Patina format and remote server automatically), or start with read-only
   local file paths (`file_ro`) for zero-friction wrapping of existing tools
   like TRIDENT/nnU-Net, and add the tile bridge second?
2. **`PredictionMap` storage format for desktop + browser:** What is the best
   compact representation that streams cleanly to `patina.bio` (including phones)
   without pulling heavy dependencies into `patina-core` (wasm32)—a simple
   custom binary header + gzipped float32 grid/box array (like compact
   detections `format=4`), or Parquet/OME-Zarr?
3. **Desktop onboarding for non-developers:** Containers (`docker`/`apptainer`)
   are cleanest for reproducibility and `--network none` isolation, but many
   pathologists and bench scientists do not have Docker Desktop installed (and
   hospital IT often restricts it). Should Phase 2 support both `command`
   (e.g. `uv` / local venv) and `container`, or focus first on server/cluster
   containers plus local Python `command` for developers?
4. **Relationship to `Detections` layers:** When an external cell model (e.g.
   CellViT or Mesmer) runs on a slide that already has StarDist cells, should
   Patina support **multiple named detection layers** on one slide (enabling
   direct model-vs-model comparison), or keep one active detection set with
   named snapshots?
5. **Scope of Phase 1:** Does starting with `PredictionMap` + `ScoredPoints`
   (and migrating `training/patina_project.py` `show_scores` onto it) feel like
   the right first PR to de-risk the data model and UI before introducing
   out-of-process execution?
