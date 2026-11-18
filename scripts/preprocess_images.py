"""Preprocess EyePACS: a validation sample from train first, then everything.

The full run processes images with an EyeQ label first, so that a delay leaves the
evaluation partitions complete. Every image gets a record; failures are never dropped.
"""

from __future__ import annotations

from functools import partial
from multiprocessing import Pool
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig
from PIL import Image

from retdx.data.external import aptos2019_files
from retdx.data.labels import build_label_table
from retdx.data.preprocess import preprocess_file
from retdx.data.splits import assign_partitions
from retdx.engine.traceability import get_git_state, get_image_tag, require_traceable


def _process(item: tuple[str, str], size: int) -> dict:
    source, destination = item
    return preprocess_file(Path(source), Path(destination), size)


def _write_grid(records: pd.DataFrame, per_stratum: int, path: Path, seed: int) -> None:
    """Contact sheet for visual review: one row block per quality stratum, 8 images per row."""
    thumb = 160
    columns = 8
    rng = np.random.default_rng(seed)
    blocks = []
    for quality in ("Good", "Usable", "Reject"):
        subset = records[(records["quality"] == quality) & (records["error"] == "")]
        chosen = subset.sample(min(per_stratum, len(subset)), random_state=int(rng.integers(1 << 31)))
        rows = int(np.ceil(len(chosen) / columns))
        sheet = Image.new("RGB", (columns * thumb, rows * thumb), (40, 40, 40))
        for index, destination in enumerate(chosen["destination"]):
            with Image.open(destination) as image:
                sheet.paste(image.resize((thumb, thumb)), ((index % columns) * thumb, (index // columns) * thumb))
        blocks.append(sheet)
    total = Image.new("RGB", (columns * thumb, sum(b.height for b in blocks) + 20 * (len(blocks) - 1)), (255, 255, 255))
    offset = 0
    for block in blocks:
        total.paste(block, (0, offset))
        offset += block.height + 20
    total.save(path)


def _messidor2_table(images_dir: Path) -> pd.DataFrame:
    """Every Messidor-2 image, named by file stem; the external test set has no partitions."""
    files = sorted(path for path in images_dir.iterdir() if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif"})
    stems = [path.stem for path in files]
    if len(set(stems)) != len(stems):
        raise ValueError("Two Messidor-2 files share a stem; output names would collide.")
    return pd.DataFrame(
        {"image": stems, "file": [path.name for path in files], "source": [str(path) for path in files],
         "quality": None, "partition": "external_test"}
    )


@hydra.main(version_base=None, config_path="../configs", config_name="preprocess")
def main(cfg: DictConfig) -> None:
    state = get_git_state()
    # Every log names the code and the environment that produced the images.
    print(f"dataset={cfg.dataset} commit={state.commit} dirty={state.dirty} image={get_image_tag()} size={cfg.size}", flush=True)
    require_traceable(state, debug=cfg.debug)

    if cfg.dataset == "messidor2":
        if cfg.validation:
            raise ValueError("Messidor-2 is test data: no validation sample is drawn from it.")
        table = _messidor2_table(Path(cfg.messidor2_images_dir))
        output_dir = Path(cfg.messidor2_output_dir)
    elif cfg.dataset == "aptos2019":
        # APTOS 2019, for H4: the same crop and size as EyePACS.
        if cfg.validation:
            raise ValueError("APTOS 2019 is test data: no validation sample is drawn from it.")
        table = aptos2019_files(Path(cfg.aptos2019_images_dir), Path(cfg.aptos2019_labels))
        output_dir = Path(cfg.aptos2019_output_dir)
    elif cfg.dataset == "eyepacs":
        table = build_label_table(cfg.labels_dir)
        table = assign_partitions(table, cfg.eyeq_fractions, cfg.other_fractions, cfg.seed)
        table["source"] = [
            str(Path(cfg.images_dir) / split / f"{image}.jpeg")
            for split, image in zip(table["kaggle_split"], table["image"], strict=True)
        ]
        output_dir = Path(cfg.output_dir)
    else:
        raise ValueError(f"Unknown dataset: {cfg.dataset}")

    if cfg.validation:
        chosen = []
        train = table[table["partition"] == "train"]
        for quality, count in cfg.validation_per_stratum.items():
            chosen.append(train[train["quality"] == quality].sample(count, random_state=cfg.seed))
        selection = pd.concat(chosen)
        output_dir = output_dir / "validation"
    else:
        selection = table.sort_values("quality", key=lambda q: q.isna(), kind="stable") if cfg.eyeq_first else table

    items = [
        (source, str(output_dir / "images" / f"{image}.jpeg"))
        for source, image in zip(selection["source"], selection["image"], strict=True)
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    with Pool(cfg.workers) as pool:
        results = pool.imap(partial(_process, size=cfg.size), items, chunksize=16)
        records = []
        for count, record in enumerate(results, start=1):
            records.append(record)
            if count % 2000 == 0:
                print(f"{count}/{len(items)}", flush=True)

    frame = pd.DataFrame(records)
    frame.insert(0, "image", selection["image"].to_numpy())
    frame.insert(1, "quality", selection["quality"].to_numpy())
    frame.insert(2, "partition", selection["partition"].to_numpy())
    frame["commit"] = state.commit
    frame["image_tag"] = get_image_tag()
    frame.to_csv(output_dir / "records.csv", index=False)

    summary = frame.assign(quality=frame["quality"].fillna("no_eyeq"))
    print(summary.groupby("quality")["status"].value_counts().unstack(fill_value=0).to_string())
    print(f"errors={int((frame['status'] == 'error').sum())}")
    ok = frame[frame["status"] != "error"]
    print("field_fraction by status:")
    print(ok.groupby("status")["field_fraction"].describe(percentiles=[0.05, 0.5]).to_string())

    if not cfg.validation and cfg.dataset == "eyepacs":
        # Fallback review only on train: the evaluation partitions are not looked at.
        train_fallbacks = ok[(ok["status"] != "circle") & (ok["partition"] == "train")]
        if len(train_fallbacks):
            shown = train_fallbacks.sample(min(100, len(train_fallbacks)), random_state=cfg.seed)
            _write_flat_grid(shown, output_dir / "fallback_grid_train.png")
            print(f"fallback_grid_train={output_dir / 'fallback_grid_train.png'} shown={len(shown)} of {len(train_fallbacks)}")

    if cfg.validation:
        _write_grid(frame, cfg.grid_images_per_stratum, output_dir / "validation_grid.png", cfg.seed)
        print(f"grid={output_dir / 'validation_grid.png'}")
        # Every crop that did not fit a circle, so the fallbacks are always reviewed.
        fallbacks = frame[(frame["status"] != "circle") & (frame["error"].fillna("") == "")]
        if len(fallbacks):
            _write_flat_grid(fallbacks, output_dir / "fallback_grid.png")
            print(f"fallback_grid={output_dir / 'fallback_grid.png'} images={len(fallbacks)}")


def _write_flat_grid(records: pd.DataFrame, path: Path, thumb: int = 200, columns: int = 5) -> None:
    """All given crops in reading order, labelled with image name and status."""
    from PIL import ImageDraw

    rows = int(np.ceil(len(records) / columns))
    sheet = Image.new("RGB", (columns * thumb, rows * (thumb + 16)), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for index, (name, status, destination) in enumerate(
        zip(records["image"], records["status"], records["destination"], strict=True)
    ):
        x, y = (index % columns) * thumb, (index // columns) * (thumb + 16)
        with Image.open(destination) as image:
            sheet.paste(image.resize((thumb, thumb)), (x, y + 16))
        draw.text((x + 4, y + 2), f"{name} {status}", fill=(0, 0, 0))
    sheet.save(path)


if __name__ == "__main__":
    main()
