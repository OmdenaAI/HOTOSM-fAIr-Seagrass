"""Evidence that the ignore-label change (commit 93911eb) leaves fAIr training and scoring unchanged.

Runs the `ss_hot` library from before the change (`--old-ref`, default `93911eb^`) and from the working tree on every
chip of a fAIr dataset (all splits) and compares, chip by chip:

1. the label mask (`LabelSource.mask` through `scale_pair`, as training and scoring draw it): byte-identical, and
   its values (the new code must give only 0 and 1 on fAIr: no 255);
2. the scoring counts (`evaluate.pixel_counts`: TP / FP / FN at every default threshold) for a fixed pseudo-random
   probability map per chip: identical;
3. the training loss (`train.loss_parts`: BCE and Dice) for fixed pseudo-random logits per chip: equal (the new BCE is
   a masked mean, so equal up to float rounding; the largest difference is reported).

The old library is exported with `git archive` into a temporary folder; each side runs in its own process, so the two
`ss_hot` packages never meet. Nothing is trained and no model is needed.

usage (from the repo root):
    python experiments/massimal_comparison/pretrain_finetune_z23/check_fair_unchanged.py <fair_v2_z23> [out.json]
"""

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def side(src_dir: str, data_dir: str) -> dict:
    """One library version over every chip: mask hash and values, pixel counts, loss terms."""
    sys.path.insert(0, src_dir)
    import numpy as np
    import torch

    from ss_hot.dataset import load_label_source, scale_pair
    from ss_hot.evaluate import DEFAULT_THRESHOLDS, pixel_counts
    from ss_hot.params import parse_preprocess_params
    from ss_hot.train import loss_parts

    pre = parse_preprocess_params({"model_gsd_m": 0.0184})
    out = {}
    for split in ("train", "validation", "test"):
        root = Path(data_dir) / split
        labels = load_label_source(root / "labels" / "labels.geojson")
        for chip in sorted((root / "chips").glob("*.tif")):
            _, mask = scale_pair(chip, labels, pre)
            rng = np.random.default_rng(zlib.crc32(chip.name.encode()))
            probability = rng.random(mask.shape, dtype=np.float32)
            logits = torch.from_numpy(rng.standard_normal((1, 1, *mask.shape), dtype=np.float32) * 3)
            parts = loss_parts(logits, torch.from_numpy(mask[None].astype(np.int64)))
            out[f"{split}/{chip.name}"] = {
                "mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
                "mask_values": sorted(int(v) for v in np.unique(mask)),
                "seagrass_px": int((mask == 1).sum()),
                "counts": pixel_counts(probability, mask, DEFAULT_THRESHOLDS).tolist(),
                "bce": float(parts["bce"]),
                "dice": float(parts["dice"]),
            }
    return out


def export_old(ref: str, into: Path) -> Path:
    tar = subprocess.run(["git", "-C", str(REPO), "archive", ref, "src"], check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as archive:
        archive.extractall(into, filter="data")
    return into / "src"


def run_side(src_dir: Path, data_dir: str, out_file: Path) -> dict:
    subprocess.run([sys.executable, "-I", __file__, "--side", str(src_dir), data_dir, str(out_file)], check=True)
    return json.loads(out_file.read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", help="a fAIr dataset in the fAIr layout, e.g. fair_v2_z23")
    ap.add_argument("out_json", nargs="?", help="where to write the summary (default: print only)")
    ap.add_argument("--old-ref", default="93911eb^", help="git revision of the library before the change")
    ap.add_argument("--side", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.side:  # child process: one library version
        Path(a.out_json).write_text(json.dumps(side(a.side, a.data_dir)))
        return

    commit = lambda ref: subprocess.run(  # noqa: E731
        ["git", "-C", str(REPO), "rev-parse", "--short", ref], check=True, capture_output=True, text=True
    ).stdout.strip()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        old = run_side(export_old(a.old_ref, tmp / "old"), a.data_dir, tmp / "old.json")
        new = run_side(REPO / "src", a.data_dir, tmp / "new.json")

    assert old.keys() == new.keys()
    per_split = {}
    for key in old:
        split = key.split("/")[0]
        s = per_split.setdefault(split, {"chips": 0, "mask_identical": 0, "counts_identical": 0, "seagrass_px": 0})
        s["chips"] += 1
        s["mask_identical"] += old[key]["mask_sha256"] == new[key]["mask_sha256"]
        s["counts_identical"] += old[key]["counts"] == new[key]["counts"]
        s["seagrass_px"] += new[key]["seagrass_px"]
    values = sorted({v for r in new.values() for v in r["mask_values"]})
    diff = {t: max(abs(old[k][t] - new[k][t]) for k in old) for t in ("bce", "dice")}
    summary = {
        "data": Path(a.data_dir).name,
        "old_library": f"{a.old_ref} ({commit(a.old_ref)})",
        "new_library": f"working tree at {commit('HEAD')}",
        "per_split": per_split,
        "mask_values_new_library": values,
        "loss_max_abs_difference": diff,
    }
    summary["unchanged"] = (
        all(s["mask_identical"] == s["chips"] == s["counts_identical"] for s in per_split.values())
        and values in ([0], [0, 1], [1])
        and max(diff.values()) < 1e-6
    )
    text = json.dumps(summary, indent=1)
    print(text)
    if a.out_json:
        Path(a.out_json).write_text(text + "\n")
    sys.exit(0 if summary["unchanged"] else 1)


if __name__ == "__main__":
    main()
