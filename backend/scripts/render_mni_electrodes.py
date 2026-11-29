"""
Group visualization: every patient's MNI-registered electrodes on one standard
brain (ICBM 2009c nonlinear asymmetric MNI152).

Purely a figure/video generator -- it reads what the MNI export already wrote
(``<recon>/export/electrodes_mni.json``) and changes nothing in the app.

Cohort: reconstructions that are not deleted, are marked complete, are not
dev copies (``_dev`` in the patient id or label) and have an MNI export.
Stale exports are skipped by default (their contacts changed after the export
ran); pass ``--include-stale`` to plot them anyway. If a patient has more than
one qualifying reconstruction, the most recently exported one is used.

Brain: a FreeSurfer pial surface of the 2009c template itself (recon-all run on
``mni_icbm152_t1_tal_nlin_asym_09c.nii.gz``), so surface and electrodes share
one coordinate frame with no extra registration. Stills and video share one
look: an opaque grey brain with a mild curvature tint, and every contact drawn
on top of it as a small outlined sphere, so depth contacts stay visible.

Contacts outside the brain are not drawn: a contact is kept if it lands on any
label of the template's FreeSurfer aseg (grey matter, white matter or CSF) and
hidden if it lands on unlabeled space. Pass ``--show-outside-brain`` to draw
everything.

Outputs (in ``--out``):
  stills/view_<name>.png      six orthographic standard views + an oblique one
  stills/montage.png          the six standard views on one 3 x 2 sheet
  electrodes_build.mp4        electrodes appear one at a time, accelerating,
                              then a full rotation around the brain
  cohort.csv                  which reconstruction each patient's contacts came
                              from, and how many of them are drawn

Runs in its own conda env (VTK must not touch the pipeline env)::

    conda create -n neuro-viz -c conda-forge python=3.11 pyvista imageio imageio-ffmpeg nibabel numpy
    conda activate neuro-viz
    python backend/scripts/render_mni_electrodes.py --out mni_group_figures

Log output stays ASCII (Windows consoles are cp1252).
"""

import argparse
import csv
import json
import math
import os
import re
import sqlite3
import sys
from dataclasses import dataclass, field

import numpy as np

_BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB = os.path.join(_BACKEND, "brain_viewer.db")
DEFAULT_DATA_DIR = os.path.join(os.environ.get("NEURO_DATA_DIR") or _BACKEND, "data")
DEFAULT_SURFACE = os.path.join(_BACKEND, "assets", "mni_icbm152_2009c",
                               "fs_pial_2009c.npz")
DEFAULT_ASEG = os.path.join(_BACKEND, "assets", "mni_icbm152_2009c", "aseg_2009c.nii.gz")

# aseg label for "not in any brain region": FreeSurfer leaves everything
# outside the brain unlabeled. Grey matter, white matter and CSF all count as in.
NOT_BRAIN_ASEG = 0

DEV_PATTERN = re.compile(r"_dev", re.IGNORECASE)

# Contact colours, from the dataviz reference palette: slot 8 red for the
# single series; --color-by hemisphere uses slots 1/2 blue/orange.
# gyri/sulci: the opaque brain's curvature tint.
THEMES = {
    "light": {
        "background": "#ffffff", "text": "#0b0b0b", "text_muted": "#52514e",
        "gyri": "#c4c4c4", "sulci": "#9a9a9a",
        "contact": "#e34948", "left": "#2a78d6", "right": "#eb6834",
    },
    "dark": {
        "background": "#000000", "text": "#f0efec", "text_muted": "#c3c2b7",
        "gyri": "#d9d8d4", "sulci": "#aaa8a2",
        "contact": "#ff3b3b", "left": "#3987e5", "right": "#ff7a45",
    },
}


# --------------------------------------------------------------------------
# Cohort
# --------------------------------------------------------------------------

@dataclass
class Shaft:
    patient_id: str
    name: str
    points: np.ndarray            # (n, 3) MNI mm, ordered by contact number


@dataclass
class Patient:
    patient_id: str
    recon_id: int
    folder: str
    export_status: str
    exported_at: str
    shafts: list = field(default_factory=list)

    @property
    def n_contacts(self):
        return int(sum(len(s.points) for s in self.shafts))


def collect_cohort(db_path=DEFAULT_DB, data_dir=DEFAULT_DATA_DIR,
                   include_stale=False, verbose=True):
    """
    Completed, non-dev reconstructions with an MNI export, one per patient.

    Returns (patients, skipped) where skipped is a list of (label, reason).
    Reads the SQLite DB read-only.
    """
    uri = "file:" + os.path.abspath(db_path).replace("\\", "/") + "?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    rows = con.execute(
        "SELECT id, patient_id, label, is_complete, export_status, exported_at, "
        "mri_path, deleted_at FROM reconstructions ORDER BY id").fetchall()
    con.close()

    skipped, candidates = [], {}
    for rid, pid, label, complete, exp_status, exported_at, mri_path, deleted in rows:
        tag = f"{pid} (id {rid})"
        if deleted:
            continue                                  # deleted: not worth a log line
        if DEV_PATTERN.search(pid or "") or DEV_PATTERN.search(label or ""):
            skipped.append((tag, "dev reconstruction"))
            continue
        if not complete:
            skipped.append((tag, "not marked complete"))
            continue
        if exp_status not in ("exported", "stale"):
            skipped.append((tag, f"no MNI export (export_status={exp_status})"))
            continue
        if exp_status == "stale" and not include_stale:
            skipped.append((tag, "MNI export is stale (re-run it, or --include-stale)"))
            continue
        folder = os.path.dirname(mri_path or "")
        mni_json = os.path.join(data_dir, folder, "export", "electrodes_mni.json")
        if not folder or not os.path.exists(mni_json):
            skipped.append((tag, f"electrodes_mni.json missing ({mni_json})"))
            continue

        with open(mni_json) as f:
            contacts = json.load(f)
        by_shaft = {}
        for c in contacts:
            if c.get("x_mni") is None:
                continue
            by_shaft.setdefault(c.get("shaft_name") or "?", []).append(
                (c.get("contact_number") or 0, c["x_mni"], c["y_mni"], c["z_mni"]))
        if not by_shaft:
            skipped.append((tag, "export has no contacts"))
            continue

        p = Patient(pid, rid, folder, exp_status, exported_at or "")
        for name in sorted(by_shaft, key=_natural_key):
            pts = sorted(by_shaft[name], key=lambda t: t[0])
            p.shafts.append(Shaft(pid, name, np.array([t[1:] for t in pts], dtype=float)))

        prev = candidates.get(pid)
        if prev is None or (p.exported_at, p.recon_id) > (prev.exported_at, prev.recon_id):
            if prev is not None:
                skipped.append((f"{pid} (id {prev.recon_id})",
                                f"superseded by id {p.recon_id} (newer export)"))
            candidates[pid] = p
        else:
            skipped.append((tag, f"superseded by id {prev.recon_id} (newer export)"))

    patients = [candidates[k] for k in sorted(candidates, key=_natural_key)]
    if verbose:
        n_sh = sum(len(p.shafts) for p in patients)
        n_ct = sum(p.n_contacts for p in patients)
        print(f"[cohort] {len(patients)} patients, {n_sh} electrodes, {n_ct} contacts")
        for tag, why in skipped:
            print(f"[cohort]   skipped {tag}: {why}")
    return patients, skipped


def write_cohort_csv(path, patients, shown=None):
    """``shown``: the filtered patients, to report how many contacts are drawn."""
    drawn = {p.patient_id: p.n_contacts for p in (shown if shown is not None else patients)}
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["patient_id", "recon_id", "folder", "export_status",
                    "exported_at", "n_electrodes", "n_contacts", "n_contacts_drawn"])
        for p in patients:
            w.writerow([p.patient_id, p.recon_id, p.folder, p.export_status,
                        p.exported_at, len(p.shafts), p.n_contacts,
                        drawn.get(p.patient_id, 0)])


def _natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


# --------------------------------------------------------------------------
# Template surface
# --------------------------------------------------------------------------

def load_template_surface(path=DEFAULT_SURFACE):
    """
    Pial surfaces of the template in MNI (scanner RAS) mm.

    ``path`` is either the bundled ``.npz`` (lh_vertices, lh_faces, lh_curv,
    rh_...) or a FreeSurfer ``surf/`` directory holding ?h.pial and ?h.curv.
    FreeSurfer stores vertices in tkr RAS; the volume-geometry ``cras`` in the
    surface header is added back so they land in scanner RAS, which is MNI for
    a recon-all run on the template.

    Returns {"lh": (verts, faces, curv), "rh": (...)}.
    """
    out = {}
    if os.path.isdir(path):
        import nibabel.freesurfer as fs
        for h in ("lh", "rh"):
            v, f, meta = fs.read_geometry(os.path.join(path, f"{h}.pial"),
                                          read_metadata=True)
            v = v + np.asarray(meta["cras"], dtype=float)
            cpath = os.path.join(path, f"{h}.curv")
            curv = fs.read_morph_data(cpath) if os.path.exists(cpath) else np.zeros(len(v))
            out[h] = (v.astype(np.float32), f.astype(np.int64), curv.astype(np.float32))
    else:
        d = np.load(path)
        for h in ("lh", "rh"):
            out[h] = (d[f"{h}_vertices"], d[f"{h}_faces"].astype(np.int64),
                      d[f"{h}_curv"])
    return out


def save_template_surface_npz(surf_dir, npz_path):
    """Bundle a FreeSurfer surf/ dir (pial + curv) as the compact npz asset."""
    s = load_template_surface(surf_dir)
    arrays = {}
    for h, (v, f, c) in s.items():
        arrays[f"{h}_vertices"] = v.astype(np.float32)
        arrays[f"{h}_faces"] = f.astype(np.int32)
        # Only the sign of curvature is drawn; int8 keeps the asset small.
        arrays[f"{h}_curv"] = np.sign(c).astype(np.int8)
    np.savez_compressed(npz_path, **arrays)
    return npz_path


# --------------------------------------------------------------------------
# Which contacts to draw
# --------------------------------------------------------------------------
#
# Contacts outside the brain (the outer contacts of a shaft often sit in bone
# or soft tissue) are not drawn. A contact is "in the brain" when it lands on
# any label of the template's own FreeSurfer aseg -- grey matter, white matter
# or CSF -- and outside when it lands on unlabeled space. (Not the pial surface:
# a FreeSurfer pial surface closes the medial wall across the medial temporal
# lobe, so it puts most hippocampus / amygdala contacts "outside".)

def contacts_inside_brain(points, aseg_path=DEFAULT_ASEG):
    """Boolean per point: True where the template aseg has any brain label."""
    import nibabel as nib

    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    img = nib.load(aseg_path)
    vol = np.asarray(img.dataobj).astype(np.int32)
    ijk = np.rint(np.c_[pts, np.ones(len(pts))] @ np.linalg.inv(img.affine).T)[:, :3]
    ijk = ijk.astype(int)
    ok = np.all((ijk >= 0) & (ijk < vol.shape), axis=1)
    label = np.full(len(pts), NOT_BRAIN_ASEG, dtype=np.int32)
    label[ok] = vol[tuple(ijk[ok].T)]
    return label != NOT_BRAIN_ASEG


def drop_contacts_outside_brain(patients, aseg_path=DEFAULT_ASEG):
    """
    Copies of ``patients`` without the contacts outside the brain (shafts left
    empty are dropped). Returns (patients, number of contacts hidden).
    """
    from dataclasses import replace

    all_pts = np.vstack([s.points for p in patients for s in p.shafts])
    keep = contacts_inside_brain(all_pts, aseg_path)
    out, i = [], 0
    for p in patients:
        shafts = []
        for s in p.shafts:
            k = keep[i:i + len(s.points)]
            i += len(s.points)
            if k.any():
                shafts.append(Shaft(s.patient_id, s.name, s.points[k]))
        if shafts:
            out.append(replace(p, shafts=shafts))
    hidden = int((~keep).sum())
    print(f"[filter] {hidden} of {len(keep)} contacts are outside the brain and not drawn")
    return out, hidden


# --------------------------------------------------------------------------
# Scene
# --------------------------------------------------------------------------

def _hex_rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=float) / 255.0


def _brain_meshes(surface, theme):
    import pyvista as pv
    gyri, sulci = _hex_rgb(theme["gyri"]), _hex_rgb(theme["sulci"])
    meshes = []
    for h in ("lh", "rh"):
        v, f, curv = surface[h]
        faces = np.hstack([np.full((len(f), 1), 3, dtype=np.int64), f]).ravel()
        m = pv.PolyData(np.asarray(v, dtype=float), faces)
        # FreeSurfer convention: curv > 0 is sulcal (dark), <= 0 gyral (light)
        rgb = np.where((np.asarray(curv) > 0)[:, None], sulci, gyri)
        m.point_data["rgb"] = (rgb * 255).astype(np.uint8)
        m = m.compute_normals(split_vertices=False, auto_orient_normals=False)
        meshes.append(m)
    return meshes


def _shaft_color(shaft, theme, color_by):
    if color_by == "hemisphere":
        return theme["left"] if np.mean(shaft.points[:, 0]) < 0 else theme["right"]
    return theme["contact"]


def _brain_frame(surface):
    allv = np.vstack([surface["lh"][0], surface["rh"][0]])
    lo, hi = allv.min(0), allv.max(0)
    return (lo + hi) / 2.0, hi - lo


# Camera direction (from focal point toward camera) and view-up, MNI RAS axes.
STANDARD_VIEWS = {
    "left":      ((-1, 0, 0), (0, 0, 1)),
    "right":     ((1, 0, 0), (0, 0, 1)),
    "anterior":  ((0, 1, 0), (0, 0, 1)),
    "posterior": ((0, -1, 0), (0, 0, 1)),
    "superior":  ((0, 0, 1), (0, 1, 0)),
    "inferior":  ((0, 0, -1), (0, 1, 0)),
}
OBLIQUE_VIEW = ((-0.75, 0.45, 0.48), (0, 0, 1))      # left, anterior, from above
VIEW_TITLES = {
    "left": "Left lateral", "right": "Right lateral", "anterior": "Anterior",
    "posterior": "Posterior", "superior": "Superior", "inferior": "Inferior",
    "oblique": "Oblique (left-anterior-superior)",
}


def _set_camera(p, center, direction, up, distance):
    d = np.asarray(direction, dtype=float)
    d /= np.linalg.norm(d)
    p.camera.focal_point = tuple(center)
    p.camera.position = tuple(center + d * distance)
    p.camera.up = tuple(up)


def _count_line(n_pat, n_sh, n_ct):
    def n(v, word):
        return f"{v:,} {word}" + ("" if v == 1 else "s")
    return "     ".join((n(n_pat, "patient"), n(n_sh, "electrode"), n(n_ct, "contact")))


# --------------------------------------------------------------------------
# Static image set
# --------------------------------------------------------------------------
#
# Snapshot style: an opaque, lit grey brain with every contact drawn on top of
# it (an overlay layer that ignores the brain's depth), so depth contacts show
# without a see-through cortex. Lateral views show only that hemisphere's
# contacts; the montage puts the six standard views on a 3 x 2 sheet.

CONTACT_RADIUS_MM = 0.65
RIM_SCALE = 1.3              # dark outline shell, relative to the contact sphere

# Which hemispheres' contacts each view shows (by the contact's own x).
VIEW_HEMIS = {"left": ("L",), "right": ("R",), "oblique": ("L",)}


def _overlay_renderer(p):
    """A second renderer layer sharing the camera; it clears depth, not colour,
    so whatever it draws lands on top of the brain."""
    import vtk
    ren = vtk.vtkRenderer()
    ren.SetLayer(1)
    ren.SetInteractive(False)
    ren.SetActiveCamera(p.renderer.GetActiveCamera())
    p.ren_win.SetNumberOfLayers(2)
    p.ren_win.AddRenderer(ren)
    return ren


# Depth cue for contacts drawn on top of an opaque brain (which otherwise gives
# them none). "fade": colour moves toward the background with distance from the
# viewer. "fade-size": the same, and nearer contacts are also drawn larger.
DEPTH_CUES = ("none", "fade", "fade-size")
DEPTH_FADE = 0.7             # farthest contacts move this far toward the background
DEPTH_SIZE = (1.15, 0.85)    # radius multiplier, nearest / farthest ("fade-size")


class ContactLayer:
    """
    A set of contacts in the overlay layer: a shaded sphere each plus a dark
    back-face shell as its outline. Spheres are instanced by hand (not with a
    glyph filter) so every contact owns a known block of vertices, which lets
    ``shade`` recolour and resize each contact per view / per frame.
    """

    def __init__(self, p, overlay, points, base_rgb, cue="fade"):
        import pyvista as pv
        self.centers = np.asarray(points, dtype=float).reshape(-1, 3)
        n = len(self.centers)
        self.base = np.broadcast_to(np.asarray(base_rgb, dtype=float), (n, 3)).copy()
        self.cue = cue
        self.parts = []                  # (drawn mesh, unit geometry, rgb scale)
        self.actors = []
        ball = pv.Sphere(radius=CONTACT_RADIUS_MM, theta_resolution=16, phi_resolution=16)
        rim = pv.Sphere(radius=CONTACT_RADIUS_MM * RIM_SCALE,
                        theta_resolution=16, phi_resolution=16)
        for geom, rgb_scale, kw in (
                (ball, 1.0, dict(smooth_shading=True, specular=0.4, specular_power=30,
                                 ambient=0.15)),
                (rim, 0.4, dict(lighting=False, culling="front"))):
            mesh = self._instances(geom)
            actor = p.add_mesh(mesh, scalars="rgb", rgb=True, show_scalar_bar=False, **kw)
            drawn = actor.mapper.dataset            # the dataset actually rendered
            if drawn.n_points != n * geom.n_points:
                raise RuntimeError("contact mesh was re-meshed; per-contact shading needs "
                                   "its vertex blocks intact")
            p.renderer.RemoveActor(actor)           # move to the overlay layer
            overlay.AddActor(actor)
            self.parts.append((drawn, np.asarray(geom.points, dtype=float), rgb_scale))
            self.actors.append(actor)

    def _instances(self, geom):
        import pyvista as pv
        n, nv = len(self.centers), geom.n_points
        unit = np.asarray(geom.points, dtype=float)
        pts = (self.centers[:, None, :] + unit[None]).reshape(-1, 3)
        f = np.asarray(geom.faces).reshape(-1, 4)
        F = np.broadcast_to(f, (n,) + f.shape).copy()
        F[:, :, 1:] += (np.arange(n) * nv)[:, None, None]
        mesh = pv.PolyData(pts, F.ravel())
        mesh.point_data["Normals"] = np.tile(np.asarray(geom.point_normals), (n, 1))
        mesh.point_data.active_normals_name = "Normals"
        mesh.point_data["rgb"] = np.zeros((n * nv, 3), dtype=np.uint8)
        return mesh

    def set_visible(self, visible):
        for a in self.actors:
            a.SetVisibility(bool(visible))

    def shade(self, toward_camera, center, half_depth, fade_to):
        """Recolour (and for "fade-size" resize) each contact by its depth:
        0 at the near side of the brain, 1 at the far side."""
        n = len(self.centers)
        if self.cue == "none":
            t = np.zeros(n)
        else:
            depth = (self.centers - center) @ np.asarray(toward_camera, dtype=float)
            t = np.clip(0.5 - depth / (2.0 * half_depth), 0.0, 1.0)
        fade = (DEPTH_FADE * t)[:, None] if self.cue != "none" else np.zeros((n, 1))
        color = self.base * (1.0 - fade) + np.asarray(fade_to, dtype=float) * fade
        scale = (DEPTH_SIZE[0] + (DEPTH_SIZE[1] - DEPTH_SIZE[0]) * t
                 if self.cue == "fade-size" else np.ones(n))
        for mesh, unit, rgb_scale in self.parts:
            nv = len(unit)
            rgb = np.repeat(np.clip(color * rgb_scale, 0, 1) * 255, nv, axis=0)
            mesh.point_data["rgb"][:] = rgb.astype(np.uint8)
            mesh.GetPointData().GetArray("rgb").Modified()
            if self.cue == "fade-size":
                pts = (self.centers[:, None, :] + unit[None] * scale[:, None, None])
                mesh.points[:] = pts.reshape(-1, 3)
                mesh.GetPoints().Modified()


def _half_depth(direction, extent):
    """Half the brain's extent along a viewing direction (its bounding box)."""
    d = np.abs(np.asarray(direction, dtype=float))
    d /= np.linalg.norm(d)
    return 0.5 * float(d @ extent)


def render_static_views(patients, surface, out_dir, theme_name="light",
                        color_by="single", size=1600, supersample=2, n_hidden=0,
                        depth_cue="fade-size"):
    """
    Seven orthographic views (six standard + a left oblique) as PNGs, plus the
    3 x 2 montage of the six standard ones. ``n_hidden`` (contacts filtered out
    as outside the brain) is reported in the montage footnote. Same scale in every view. Rendered at ``size * supersample``
    and downsampled for clean edges. Returns the list of files written.
    """
    from PIL import Image
    import pyvista as pv

    theme = THEMES[theme_name]
    os.makedirs(out_dir, exist_ok=True)
    center, extent = _brain_frame(surface)
    big = size * supersample

    p = pv.Plotter(off_screen=True, window_size=[big, big])
    p.set_background(theme["background"])
    for m in _brain_meshes(surface, theme):
        p.add_mesh(m, scalars="rgb", rgb=True, smooth_shading=True,
                   specular=0.12, specular_power=15, show_scalar_bar=False)
    overlay = _overlay_renderer(p)

    pts = np.vstack([s.points for pt in patients for s in pt.shafts])
    hemi = {"L": pts[pts[:, 0] < 0], "R": pts[pts[:, 0] >= 0]}
    layers = {}
    for h, hp in hemi.items():
        if color_by == "hemisphere":
            color = theme["left"] if h == "L" else theme["right"]
        else:
            color = theme["contact"]
        if len(hp):
            layers[h] = ContactLayer(p, overlay, hp, _hex_rgb(color), cue=depth_cue)
    fade_to = _hex_rgb(theme["background"])

    p.enable_parallel_projection()
    distance = float(np.linalg.norm(extent)) * 3.0
    scale = float(extent.max()) * 0.56          # one scale for every view

    written, tiles = [], {}
    views = dict(STANDARD_VIEWS, oblique=OBLIQUE_VIEW)
    bg = tuple(int(c * 255) for c in _hex_rgb(theme["background"]))
    for name, (direction, up) in views.items():
        shown = VIEW_HEMIS.get(name, ("L", "R"))
        toward = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
        for h, layer in layers.items():
            layer.set_visible(h in shown)
            layer.shade(toward, center, _half_depth(direction, extent), fade_to)
        _set_camera(p, center, direction, up, distance)
        p.camera.parallel_scale = scale
        p.render()                       # camera edits only take effect on render
        rgba = Image.fromarray(p.screenshot(transparent_background=True, return_img=True))
        rgba = rgba.resize((size, size), Image.LANCZOS)
        flat = Image.new("RGB", rgba.size, bg)
        flat.paste(rgba, mask=rgba.split()[3])
        _mark_sides(flat, name, theme)
        tiles[name] = flat
        path = os.path.join(out_dir, f"view_{name}.png")
        flat.save(path)
        written.append(path)
        print(f"[stills] {path}")
    p.close()

    written.append(_montage(tiles, patients, theme, color_by,
                            os.path.join(out_dir, "montage.png"), n_hidden=n_hidden))
    return written


# Which edge of the image shows the patient's left, for the views where it is
# not obvious (derived from camera direction x view-up; see STANDARD_VIEWS).
PATIENT_LEFT_ON = {"anterior": "right", "posterior": "left",
                   "superior": "left", "inferior": "right"}


def _mark_sides(im, view, theme):
    """Put L / R at the image's side edges for front/back/top/bottom views."""
    from PIL import ImageDraw
    side = PATIENT_LEFT_ON.get(view)
    if side is None:
        return
    d = ImageDraw.Draw(im)
    w, h = im.size
    f = _font(int(w * 0.04), True)
    left_txt, right_txt = ("L", "R") if side == "left" else ("R", "L")
    m = int(w * 0.04)
    d.text((m, h // 2), left_txt, fill=theme["text_muted"], font=f, anchor="lm")
    d.text((w - m, h // 2), right_txt, fill=theme["text_muted"], font=f, anchor="rm")


def _font(px, bold=False):
    from PIL import ImageFont
    names = (["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold
             else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"])
    for n in names:
        try:
            return ImageFont.truetype(n, px)
        except OSError:
            continue
    return ImageFont.load_default()


def _montage(tiles, patients, theme, color_by, path, n_hidden=0):
    """Six standard views on a 3 x 2 sheet, one common scale."""
    from PIL import Image, ImageDraw
    order = [["left", "anterior", "right"], ["superior", "posterior", "inferior"]]
    t = tiles["left"].size[0]
    label_h, header_h, footer_h = int(t * 0.06), int(t * 0.11), int(t * 0.05)
    W, H = 3 * t, header_h + 2 * (t + label_h) + footer_h
    sheet = Image.new("RGB", (W, H), theme["background"])
    d = ImageDraw.Draw(sheet)
    f_title, f_sub, f_lab = (_font(int(t * 0.045), True), _font(int(t * 0.028)),
                             _font(int(t * 0.03)))

    n_sh = sum(len(p.shafts) for p in patients)
    n_ct = sum(p.n_contacts for p in patients)
    d.text((int(t * 0.04), int(t * 0.025)),
           "sEEG electrode coverage in MNI space", fill=theme["text"], font=f_title)
    d.text((int(t * 0.04), int(t * 0.025) + int(t * 0.058)),
           _count_line(len(patients), n_sh, n_ct)
           + "   |   ICBM 2009c nonlinear asymmetric, FreeSurfer pial surface",
           fill=theme["text_muted"], font=f_sub)
    if color_by == "hemisphere":
        x = W - int(t * 0.9)
        for i, (lab, key) in enumerate((("Left hemisphere", "left"),
                                        ("Right hemisphere", "right"))):
            y = int(t * 0.03) + i * int(t * 0.04)
            r = int(t * 0.011)
            d.ellipse((x, y + r // 2, x + 2 * r, y + r // 2 + 2 * r), fill=theme[key])
            d.text((x + 3 * r, y), lab, fill=theme["text"], font=f_sub)

    for r, row in enumerate(order):
        for c, name in enumerate(row):
            x, y = c * t, header_h + r * (t + label_h)
            d.text((x + int(t * 0.04), y + int(label_h * 0.2)), VIEW_TITLES[name],
                   fill=theme["text_muted"], font=f_lab)
            sheet.paste(tiles[name], (x, y + label_h))
    note = ("Orthographic views, common scale. Lateral views show that hemisphere's "
            "contacts only. L / R mark the patient's left and right.")
    if n_hidden:
        note += f" {n_hidden:,} contacts outside the brain are not shown."
    d.text((int(t * 0.04), H - footer_h + int(footer_h * 0.25)), note,
           fill=theme["text_muted"], font=f_sub)
    sheet.save(path)
    print(f"[stills] {path}")
    return path


# --------------------------------------------------------------------------
# Video
# --------------------------------------------------------------------------

def reveal_schedule(n, build_s, hold_s=1.0, power=2.0):
    """
    Time (s) each of ``n`` electrodes appears: the first at ``hold_s``, then
    cumulative count grows like t**power, so the gaps shrink steadily (slow
    start, a flood at the end). Returns an increasing array of length n.
    """
    if n <= 1:
        return np.array([hold_s] * n)
    k = np.arange(n) / (n - 1)
    return hold_s + build_s * k ** (1.0 / power)


def render_build_video(patients, surface, out_path, theme_name="light",
                       color_by="single", size=(1920, 1080), fps=30,
                       build_s=22.0, rotate_s=24.0, supersample=2, depth_cue="fade-size"):
    """
    Same look as the stills: opaque brain, small outlined contacts drawn on top
    of it. Electrodes appear one at a time (patient by patient, accelerating;
    each simply appears), then the camera makes a full turn around the brain
    with a gentle tilt so the dorsal and ventral surfaces come into view.
    Frames are rendered at ``supersample`` x the size and downsampled.
    """
    import imageio.v2 as imageio
    import pyvista as pv
    from PIL import Image

    theme = THEMES[theme_name]
    shafts = [s for p in patients for s in p.shafts]
    patient_of = [s.patient_id for s in shafts]
    n = len(shafts)
    if n == 0:
        raise ValueError("no electrodes to render")

    t_hold0 = 1.2
    appear = reveal_schedule(n, build_s, hold_s=t_hold0)
    t_build_end = appear[-1] + 1.0
    t_rot_end = t_build_end + rotate_s
    t_total = t_rot_end + 1.0
    n_frames = int(math.ceil(t_total * fps))

    center, extent = _brain_frame(surface)
    distance = float(extent.max()) * 2.45
    az0 = 90.0                                   # anterior (midline) view, sweep centre
    sweep = 50.0                                 # placement: 50 deg left -> 50 deg right
    el_build = 22.0
    tilt = 10.0                                  # +/- elevation swing during the turn
    # the turn runs from 50 deg right, once round, on to 50 deg left (460 deg)
    turn = 360.0 + 2.0 * sweep

    W, H = size[0] * supersample, size[1] * supersample
    p = pv.Plotter(off_screen=True, window_size=[W, H])
    p.set_background(theme["background"])
    for m in _brain_meshes(surface, theme):
        p.add_mesh(m, scalars="rgb", rgb=True, smooth_shading=True,
                   specular=0.12, specular_power=15, show_scalar_bar=False)
    overlay = _overlay_renderer(p)
    p.camera.view_angle = 26.0

    # Text is laid out for 1080 p and scaled with the frame height. No patient
    # IDs on screen: the video is meant to be shown outside the lab.
    k = H / 1080.0
    pad = int(36 * k)
    p.add_text("sEEG electrode coverage", position=(pad, H - int(70 * k)),
               font_size=max(int(20 * k), 6), color=theme["text"])
    p.add_text("MNI152 ICBM 2009c, FreeSurfer pial surface",
               position=(pad, H - int(108 * k)),
               font_size=max(int(13 * k), 5), color=theme["text_muted"])
    counter = p.add_text(_count_line(0, 0, 0), position=(pad, pad),
                         font_size=max(int(16 * k), 6), color=theme["text_muted"])

    # every electrode's contacts exist up front, hidden; appearing = made visible
    layers = []
    for sh in shafts:
        layer = ContactLayer(p, overlay, sh.points,
                             _hex_rgb(_shaft_color(sh, theme, color_by)), cue=depth_cue)
        layer.set_visible(False)
        layers.append(layer)
    fade_to = _hex_rgb(theme["background"])
    added = 0
    seen_pat, n_ct = set(), 0

    writer = imageio.get_writer(out_path, fps=fps, codec="libx264", quality=None,
                                ffmpeg_params=["-crf", "20", "-preset", "slow"],
                                pixelformat="yuv420p", macro_block_size=2)
    print(f"[video] {n} electrodes, {n_frames} frames ({t_total:.1f} s) -> {out_path}")
    try:
        for fi in range(n_frames):
            t = fi / fps
            while added < n and appear[added] <= t:
                layers[added].set_visible(True)
                seen_pat.add(patient_of[added])
                n_ct += len(shafts[added].points)
                added += 1
            counter.SetInput(_count_line(len(seen_pat), added, n_ct))

            # camera: sweep +sweep -> -sweep while placing, then one full turn
            # the other way (with a tilt); both eased, so the reversal is smooth
            if t < t_build_end:
                e = 0.5 - 0.5 * math.cos(math.pi * min(t / t_build_end, 1.0))
                az = az0 + sweep - 2.0 * sweep * e
                el = el_build
            elif t < t_rot_end:
                f = (t - t_build_end) / rotate_s
                e = 0.5 - 0.5 * math.cos(math.pi * f)
                az = az0 - sweep + turn * e
                el = el_build + tilt * math.sin(2 * math.pi * e)
            else:
                az, el = az0 - sweep + turn, el_build
            toward = _orbit(p, center, distance, az, el)
            half = _half_depth(toward, extent)
            for layer in layers[:added]:
                layer.shade(toward, center, half, fade_to)
            p.render()
            frame = p.screenshot(return_img=True)
            if supersample > 1:
                frame = np.asarray(Image.fromarray(frame).resize(size, Image.LANCZOS))
            writer.append_data(frame)
            if fi % (fps * 5) == 0:
                print(f"[video]   t={t:5.1f}s  electrodes {added}/{n}")
    finally:
        writer.close()
        p.close()
    print(f"[video] {out_path}")
    return out_path


def _orbit(p, center, distance, az_deg, el_deg):
    """Azimuth about the superior axis (0 = +x right, 90 = +y anterior)."""
    az, el = math.radians(az_deg), math.radians(el_deg)
    d = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    p.camera.focal_point = tuple(center)
    p.camera.position = tuple(center + d * distance)
    p.camera.up = (0.0, 0.0, 1.0)
    return d


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--surface", default=DEFAULT_SURFACE,
                    help="template pial surface: bundled .npz or a FreeSurfer surf/ dir")
    ap.add_argument("--aseg", default=DEFAULT_ASEG,
                    help="template aseg; contacts on unlabeled space are not drawn")
    ap.add_argument("--show-outside-brain", action="store_true",
                    help="draw contacts outside the brain too (default: hidden)")
    ap.add_argument("--depth-cue", choices=DEPTH_CUES, default="fade-size",
                    help="contact depth cue: colour fade, fade + size, or none")
    ap.add_argument("--include-stale", action="store_true")
    ap.add_argument("--color-by", choices=["single", "hemisphere"], default="single")
    ap.add_argument("--stills-theme", choices=list(THEMES), default="light")
    ap.add_argument("--video-theme", choices=list(THEMES), default="light")
    ap.add_argument("--still-size", type=int, default=1600)
    ap.add_argument("--video-size", default="1920x1080")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--build-seconds", type=float, default=22.0)
    ap.add_argument("--rotate-seconds", type=float, default=24.0)
    ap.add_argument("--no-stills", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--bundle-surface-from", metavar="SURF_DIR",
                    help="write --surface (.npz) from a FreeSurfer surf/ dir and exit")
    a = ap.parse_args(argv)

    if a.bundle_surface_from:
        print(save_template_surface_npz(a.bundle_surface_from, a.surface))
        return 0

    patients, _ = collect_cohort(a.db, a.data_dir, include_stale=a.include_stale)
    if not patients:
        print("[cohort] nothing to plot")
        return 1
    os.makedirs(a.out, exist_ok=True)

    surface = load_template_surface(a.surface)
    center, extent = _brain_frame(surface)
    print(f"[surface] centre {np.round(center, 1)} mm, extent {np.round(extent, 1)} mm")

    all_patients, n_hidden = patients, 0
    if not a.show_outside_brain:
        patients, n_hidden = drop_contacts_outside_brain(patients, a.aseg)
    write_cohort_csv(os.path.join(a.out, "cohort.csv"), all_patients, shown=patients)

    if not a.no_stills:
        render_static_views(patients, surface, os.path.join(a.out, "stills"),
                            theme_name=a.stills_theme, color_by=a.color_by,
                            size=a.still_size, n_hidden=n_hidden,
                            depth_cue=a.depth_cue)
    if not a.no_video:
        w, h = (int(v) for v in a.video_size.lower().split("x"))
        render_build_video(patients, surface, os.path.join(a.out, "electrodes_build.mp4"),
                           theme_name=a.video_theme, color_by=a.color_by,
                           size=(w, h), fps=a.fps, build_s=a.build_seconds,
                           rotate_s=a.rotate_seconds, depth_cue=a.depth_cue)
    return 0


if __name__ == "__main__":
    sys.exit(main())
