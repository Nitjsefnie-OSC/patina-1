"""A Patina project, for a notebook that trains a network on its slides.

    from patina_project import Patina

    project = Patina("http://127.0.0.1:7272", token).project("Metastases")
    data = project.training_set("sets/v1", ["Tumor", "Normal"], rest="Normal")
    ...                                      # train, with PyTorch or anything
    project.show_scores(slide, data, tiles, scores, "Tumor score")

The outlines people draw in Patina become labelled tiles, and what a network
says of the tiles comes back as a colour over the slide. The pictures come from
the server, so this runs on any computer that reaches it and has the program
`patina-server`, which cuts the tiles. Needs numpy.
"""

import csv
import json
import re
import os
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Dict, Iterable, List, NamedTuple, Optional, Sequence, Union

import numpy as np

from patina_tiles import TrainingSet, program


class PatinaError(RuntimeError):
    """The server refused; the text says why."""


class Slide(NamedTuple):
    """A slide of a project. `values` are its key-values, such as `Case`."""

    id: str
    name: str
    uri: str
    values: Dict[str, str]
    pixel_size_um: Optional[float]


class Patina:
    """A Patina server and an API token for it. The one that the app runs on this
    computer keeps its token in `server/local-token`, in Patina's settings folder."""

    def __init__(self, url: str, token: str):
        self.url = url.rstrip("/")
        self._token = token.strip()

    def call(self, method: str, path: str, body=None, kind: str = "application/json"):
        """One call of the API (docs/api.md), with its answer read from JSON."""
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(f"{self.url}/api/v1{path}", data, method=method)
        request.add_header("Authorization", f"Bearer {self._token}")
        if data is not None:
            request.add_header("Content-Type", kind)
        try:
            with urllib.request.urlopen(request, timeout=300) as answer:
                text = answer.read()
        except urllib.error.HTTPError as e:
            said = e.read().decode(errors="replace")
            try:
                error = json.loads(said)
                said = error.get("message") or error["error"]
            except (ValueError, KeyError, TypeError, AttributeError):
                pass
            raise PatinaError(f"{said} ({e.code})") from None
        return json.loads(text) if text else None

    def environment(self) -> Dict[str, str]:
        """What `patina-server` needs to read slides from this server."""
        return {"PATINA_SERVER": self.url, "PATINA_TOKEN": self._token}

    def project(self, name: str, create: bool = False) -> "Project":
        """The project of that name or id."""
        found = [p for p in self.call("GET", "/projects") if name in (p["name"], p["id"])]
        if len(found) > 1:
            raise PatinaError(f"{len(found)} projects are called {name}: give the id of one")
        if not found and not create:
            raise PatinaError(f"no project {name}")
        return Project(self, found[0] if found else self.call("POST", "/projects", {"name": name}))


class Project:
    def __init__(self, server: Patina, info: dict):
        self.server = server
        self.id: str = info["id"]
        self.name: str = info["name"]

    def _call(self, method: str, path: str, body=None, **more):
        return self.server.call(method, f"/projects/{self.id}{path}", body, **more)

    def slides(self) -> List[Slide]:
        def of(s):
            size = s.get("pixel_size")
            values = {v["key"]: v["value"] for v in s["metadata"]}
            uri = urllib.parse.urljoin(self.server.url, s["uri"])
            return Slide(s["id"], s["name"], uri, values, size[0] if size else None)

        return [of(s) for s in self._call("GET", "/slides/query")]

    def add_from_catalog(self, dataset: str, slides: Sequence[str]) -> None:
        """Add slides of a public dataset, with the outlines published for them."""
        job = self._call("POST", f"/catalog/{dataset}/load", {"slides": list(slides)})
        while job["state"] in ("queued", "running"):
            time.sleep(1)
            job = self.server.call("GET", f"/jobs/{job['id']}")
        if job["state"] != "done":
            raise PatinaError(job.get("error") or f"adding slides ended as {job['state']}")

    def set_value(self, slides: Iterable[Slide], key: str, value: str) -> None:
        """Give slides a key-value, which people see beside them in Patina."""
        body = {"slides": [s.id for s in slides], "source": "user", "pairs": [[key, value]]}
        self._call("POST", "/metadata/set", body)

    def outlines(self, slide: Slide) -> dict:
        """The annotations on a slide: `features` as GeoJSON, and their `revision`."""
        got = self._call("GET", f"/slides/{slide.id}/annotations")
        if got.get("others_hidden"):
            raise PatinaError(f"{slide.name}: other people's outlines are hidden while it is read")
        return {"features": got["features"]["features"], "revision": got["revision"]}

    def training_set(
        self,
        folder: Union[str, Path],
        classes: Union[Sequence[str], Dict[str, Sequence[str]]],
        *,
        rest: Optional[str] = None,
        slides: Optional[Sequence[Slide]] = None,
        held_out: Union[float, Callable[[Slide], bool]] = 0.1,
        complete: Callable[[Slide], bool] = lambda slide: True,
        patient: str = "Case",
        tile: int = 224,
        pixel_size_um: float = 0.5,
        cover: float = 0.75,
    ) -> TrainingSet:
        """Freeze the project's outlines, as they are now, into labelled tiles.

        `classes` names the classes to tell apart; a dict says which of the
        project's classes each is made of. `rest` is the one that all tissue
        outside of the outlines belongs to, except on slides that are not
        `complete`: some of what was looked for is not outlined there.
        `held_out` is the part of the patients to test on, or says it of a
        slide. `patient` is the key-value that names the patient.

        A folder holds one set for good. Outlines that changed since make
        another one, which needs another folder.
        """
        folder = Path(folder)
        of = classes if isinstance(classes, dict) else {c: [c] for c in classes}
        renamed = {theirs: ours for ours, all_ in of.items() for theirs in all_}
        slides = self.slides() if slides is None else slides
        tags = {t["slide"]: t["tag"] for t in self._call("GET", "/data-tags")}
        folder.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".new-set-") as new:
            new = Path(new)
            (new / "outlines").mkdir()
            rows = []
            for s in slides:
                got = self.outlines(s)
                features = [_with_class(f, renamed) for f in got["features"]]
                file = f"outlines/{s.id}.geojson"
                collection = {"type": "FeatureCollection", "features": features}
                (new / file).write_text(json.dumps(collection))
                row = {
                    "id": s.name,
                    "uri": s.uri,
                    "patient": s.values.get(patient, ""),
                    "data": tags[s.id]["class"],
                    "sensitive": "yes" if tags[s.id]["sensitive"] else "no",
                    "outlines": file,
                    "revision": got["revision"],
                    "complete": "yes" if complete(s) else "no",
                    "pixel_size_um": s.pixel_size_um or "",
                }
                if callable(held_out):
                    row["held_out"] = "yes" if held_out(s) else "no"
                rows.append(row)
            if not rows:
                raise PatinaError("no slides")
            with open(new / "list.csv", "w", newline="") as f:
                out = csv.DictWriter(f, rows[0].keys())
                out.writeheader()
                out.writerows(rows)
            command = [program(), "training-set", "--slides", str(new / "list.csv")]
            command += ["--out", str(new / "set.json"), "--classes", ",".join(of)]
            command += ["--tile", str(tile), "--pixel-size", str(pixel_size_um)]
            command += ["--cover", str(cover)]
            command += ["--rest", rest] if rest else []
            command += [] if callable(held_out) else ["--held-out", str(held_out)]
            env = {**os.environ, **self.server.environment()}
            made = subprocess.run(command, capture_output=True, text=True, env=env)
            if made.returncode != 0:
                raise PatinaError(made.stderr.strip())
            print((made.stderr + made.stdout).strip())
            if folder.exists():
                before, now = TrainingSet(folder / "set.json"), TrainingSet(new / "set.json")
                if before.id != now.id:
                    raise PatinaError(
                        f"{folder} holds {before.id}, and the project now gives {now.id}: "
                        "choose another folder for it"
                    )
            else:
                os.rename(new, folder)
                new.mkdir()  # for the end of the `with` to remove
        return self.read_set(folder)

    def read_set(self, folder: Union[str, Path]) -> TrainingSet:
        """A set that was made before, with its slides read from this server."""
        return TrainingSet(Path(folder) / "set.json", environment=self.server.environment())

    def predictions(self, slide: Slide) -> List[dict]:
        """Prediction layers currently saved on `slide`."""
        return self._call("GET", f"/slides/{slide.id}/predictions")

    def show_scores(
        self,
        slide: Slide,
        data: TrainingSet,
        tiles: np.ndarray,
        scores: np.ndarray,
        name: str,
        *,
        scale=(0.0, 1.0),
        replace: bool = False,
        method: str = "notebook",
        colormap: str = "viridis",
    ) -> str:
        """Save patch `scores` as a named prediction layer on `slide`.

        Stored alongside the slide's cell detections without overwriting them;
        multiple score layers with different names can coexist on one slide.
        Returns the layer id.
        """
        del replace  # kept for backwards compatibility; layers no longer overwrite cells
        if len(tiles) != len(scores):
            raise ValueError(f"{len(tiles)} tiles and {len(scores)} scores")
        if len(tiles) and any(data.slides[n]["id"] != slide.name for n in np.unique(tiles["slide"])):
            raise ValueError(f"not all of these tiles are on {slide.name}")
        side = float(data.slides[int(tiles["slide"][0])]["side"]) if len(tiles) else 0.0
        layer_id = _slugify_layer_id(name)
        body = {
            "id": layer_id,
            "name": name,
            "kind": "map",
            "channels": [name],
            "tiles": [
                [float(x), float(y), side, side]
                for x, y in zip(tiles["x"].tolist(), tiles["y"].tolist())
            ],
            "values": [float(s) for s in scores],
            "provenance": {"method": method, "reviewed": False},
            "display": {
                "colormap": colormap,
                "opacity": 0.55,
                "range": [float(scale[0]), float(scale[1])],
            },
        }
        self._call("PUT", f"/slides/{slide.id}/predictions/{layer_id}", body)
        return layer_id

    def show_points(
        self,
        slide: Slide,
        points,
        name: str,
        *,
        method: str = "notebook",
        colormap: str = "viridis",
    ) -> str:
        """Save scored candidate points (e.g. mitotic figures) as a prediction layer on `slide`.

        Each item in `points` may be a dict `{x, y, score, class?, radius?}` or
        a tuple `(x, y, score[, class_name[, radius]])`. Returns the layer id.
        """
        layer_id = _slugify_layer_id(name)
        items = []
        for p in points:
            if isinstance(p, dict):
                items.append(p)
            else:
                item = {"x": float(p[0]), "y": float(p[1]), "score": float(p[2])}
                if len(p) > 3 and p[3] is not None:
                    item["class"] = str(p[3])
                if len(p) > 4 and p[4] is not None:
                    item["radius"] = float(p[4])
                items.append(item)
        body = {
            "id": layer_id,
            "name": name,
            "kind": "points",
            "points": items,
            "provenance": {"method": method, "reviewed": False},
            "display": {"colormap": colormap, "opacity": 0.85},
        }
        self._call("PUT", f"/slides/{slide.id}/predictions/{layer_id}", body)
        return layer_id

    def remove_scores(self, slide: Slide, name: Optional[str] = None) -> None:
        """Remove one prediction layer (by `name`), or all prediction layers on `slide`.

        Leaves cell detections untouched.
        """
        if name is not None:
            layer_id = _slugify_layer_id(name)
            self._call("DELETE", f"/slides/{slide.id}/predictions/{layer_id}")
            return
        for layer in self.predictions(slide):
            self._call("DELETE", f"/slides/{slide.id}/predictions/{layer['id']}")

    def ask(self, slide: Slide, data: TrainingSet, tile: np.void, question: str) -> None:
        """Pin a question to a tile, for people to answer beside the slide."""
        side = data.slides[int(tile["slide"])]["side"]
        x, y = float(tile["x"]), float(tile["y"])
        anchor = {"type": "region", "rect": [x, y, x + side, y + side]}
        body = {"op": "post", "kind": "question", "text": question, "anchor": anchor}
        self._call("POST", f"/slides/{slide.id}/notes", body)


def _slugify_layer_id(name: str) -> str:
    """The id of the layer called `name`, as `slugify_layer_id` in Rust gives it.

    A name that says more than its id can hold gets a short code from the whole
    name too, so that two names never take each other's place.
    """
    slug = re.sub(r"[^A-Za-z0-9]+", "-", name).lstrip("-").lower()
    exact = re.fullmatch(r"[A-Za-z0-9 _-]*", name) and len(slug) <= 64
    slug = slug[:64].strip("-") or "layer"
    if exact:
        return slug
    code = 0x811C9DC5
    for byte in name.encode():
        code = (code ^ byte) * 0x01000193 & 0xFFFFFFFF
    return f"{slug}-{code:08x}"


def _with_class(feature: dict, renamed: Dict[str, str]) -> dict:
    """The feature, with its class under the name the training set gives it."""
    properties = feature.get("properties") or {}
    was = properties.get("classification") or {}
    name = was.get("name") or ": ".join(was.get("names") or [])
    if name not in renamed:
        return feature
    now = {**was, "name": renamed[name]}
    now.pop("names", None)
    return {**feature, "properties": {**properties, "classification": now}}
