"""Human reference points for the figures, read from literature/ (copied from csiyer/vision-memory@921ba64,
literature/, 2026-11-17; CANDIDATES.md there records which values were checked against the papers).

points(figure, dataset) -> [(x, y, label)], x = study length on the figure's axis, y in the figure's units.
A figure gets human points only where the human task has the same response format as ours; left out on purpose:
  paired associates   humans: image-image cue + 2AFC; ours: image -> word recall (chance 1/n)
  named color         humans: 2AFC vs a 180-degree-rotated foil; ours: 6-way named choice
  continuous-recognition lag curves (Brady 2008, Konkle 2010)   we have no continuous-recognition task
  THINGS memorability (Kramer 2023)   reported as HR - FA, not 2AFC accuracy
Recognition points go on Brady2008 only (same stimulus set). Serial order has no stimulus-matched human data
(DuBrow used faces + objects), so its points go on every dataset.
"""
import json
import math
from pathlib import Path

LIT = Path(__file__).resolve().parent.parent / "literature"

# Brady, Konkle, Gill, Oliva & Alvarez 2013 continuous-report set-size curve: CANDIDATES.md section 5 (values
# read verbatim from the paper). color_memory.json holds only n=3 and n=232; these fill in the rest.
# n = items presented, as color_memory.json counts its "180 items" condition (232 presentations).
BRADY2013_EXTRA = {5: (19.5, 0.28), 20: (18.9, 0.29), 360: (19.6, 0.73)}

# Standard MST study phase is 128 items (64 later tested as repeats, 64 as lures); the 192 in
# mnemonic_similarity.json is the test-phase count (64 targets + 64 lures + 64 foils). Our x is study length.
MST_STUDY_LENGTH = 128

MARKERS = ["*", "P", "X", "d", "h"]
COLOR = "#222222"
_SHAPE_OF = {}   # one shape per study for the whole process, so a grid figure never reuses a shape across rows


def _load(name):
    return json.loads((LIT / f"{name}.json").read_text())


def expected_abs_error(sd, guess):
    """Mean absolute error implied by the standard mixture fit: a normal of `sd` degrees with weight 1 - guess,
    uniform guessing (mean |error| 90) with weight `guess`. Wrapping is ignored; at sd ~20 it moves nothing."""
    return (1 - guess) * sd * math.sqrt(2 / math.pi) + guess * 90


def points(figure, dataset=None):
    if figure == "afc_novel":
        if dataset != "Brady2008":
            return []
        rec = _load("recognition")
        return [(rec["Brady2008AFC"]["n_images_train"], 100 * rec["Brady2008AFC"]["accuracy"]["novel"], "Brady et al. 2008"),
                (rec["Konkle2010AFC"]["n_images_train"], 100 * rec["Konkle2010AFC"]["accuracy"]["novel"], "Konkle et al. 2010")]

    if figure == "serial_afc":
        afc = _load("serial_order")["2afc"]
        return [(afc["Dubrow2014"]["sequence_length"], 100 * afc["Dubrow2014"]["accuracy"], "DuBrow & Davachi 2014"),
                (afc["Dubrow2013"]["sequence_length"], 100 * afc["Dubrow2013"]["accuracy"], "DuBrow & Davachi 2013"),
                (afc["Sherman 2025"]["sequence_length"], 100 * afc["Sherman 2025"]["accuracy"], "Sherman & Yousif 2025")]

    if figure in ("direct_ab", "direct_bc", "inference"):
        key = {"direct_ab": "AB_accuracy", "direct_bc": "BC_accuracy", "inference": "AC_accuracy"}[figure]
        out = []
        for study, r in _load("associative_inference").items():
            # sequence_length counts pairs (AB + BC), so chains = triads = half of it.
            reps = r["n_repetitions_per_pair"]
            label = f"{study[:-4]} {study[-4:]}" + (f", {reps} study reps" if reps > 1 else "")
            out.append((r["sequence_length"] // 2, 100 * r[key], label))
        return out

    if figure in ("mst_accuracy", "mst_ldi"):
        r = _load("mnemonic_similarity")["VanderlipStark2024_pooled"]
        # Our probes are ~equal thirds target/lure/foil, as the human test (64/64/64), so the plain mean matches.
        y = r["ldi"] if figure == "mst_ldi" else 100 * (r["target_accuracy"] + r["lure_accuracy"] + r["foil_accuracy"]) / 3
        return [(MST_STUDY_LENGTH, y, "Vanderlip & Stark 2024")]

    if figure == "color_mae":
        brady = _load("color_memory")["Brady2013Color"]
        fits = {int(k.removeprefix("sequence_length_")): (v["precision"], v["guess_rate"])
                for k, v in brady.items() if k != "sequence_length_0"}   # 0 = perception, no memory load
        fits.update(BRADY2013_EXTRA)
        return [(n, expected_abs_error(sd, g), "Brady et al. 2013, implied by mixture fit")
                for n, (sd, g) in sorted(fits.items())]

    raise ValueError(f"no human mapping for {figure!r}")


def draw(ax, pts, scale=1.0, markersize=13):
    """Black markers, one shape per study, labelled once each. Returns the largest x (0 if none) so callers
    can widen the axis. `scale` converts y units (0.01 for a 0-1 axis)."""
    shapes = {}
    for x, y, label in pts:
        first = label not in shapes
        shape = shapes[label] = _SHAPE_OF.setdefault(label, MARKERS[len(_SHAPE_OF) % len(MARKERS)])
        ax.plot(x, y * scale, marker=shape, markersize=markersize, color=COLOR, linestyle="None",
                label=f"Human ({label})" if first else None, zorder=5)
    # Several points from one study (the color set-size curve) read better joined.
    for label in shapes:
        xs = [(x, y * scale) for x, y, l in pts if l == label]
        if len(xs) > 1:
            ax.plot(*zip(*sorted(xs)), color=COLOR, linewidth=1, linestyle=":", zorder=4)
    return max((x for x, _, _ in pts), default=0)
