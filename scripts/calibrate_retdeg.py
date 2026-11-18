"""Compare degraded Good images with real Usable and Reject images, train partition only.

For a sample of each EyeQ stratum of `train`, the quality descriptors (retdeg.descriptors)
are measured on the real images; the Good sample is also degraded once per severity level
with the full evaluation range (no training truncation) and measured again. The goal is
that degraded Good images resemble real Usable (moderate) and Reject (severe) images.

Outputs: per-image descriptors, quantiles per group, the distance between each degraded
level and each real stratum per descriptor, overlaid histograms, and side-by-side grids of
real and degraded images. Only `train` images are read.
"""

from __future__ import annotations

from pathlib import Path

import hydra
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig
from PIL import Image
from scipy.stats import wasserstein_distance

from retdeg import SEVERITIES, FieldOfView, degrade, load_config, sample_params, support_from_bands
from retdeg.descriptors import DESCRIPTORS, describe
from retdx.engine.traceability import get_git_state, get_image_tag, require_traceable

STRATA = ("Good", "Usable", "Reject")


def _sample(cfg: DictConfig) -> pd.DataFrame:
    records = pd.read_csv(cfg.records, dtype={"quality": "string", "partition": "string"})
    # records.csv holds the partition proposal of the preprocessing; the frozen list rules.
    frozen = pd.read_csv(cfg.partitions, dtype={"partition": "string"}).set_index("image")["partition"]
    records["partition"] = records["image"].map(frozen)
    if records["partition"].isna().any():
        raise ValueError("Some preprocessed images are missing from the frozen partition list.")
    train = records[(records["partition"] == "train") & records["quality"].isin(STRATA)]
    # Bands are unreliable on near-black crops; they are left out of the calibration.
    train = train[train["status"] != "fallback_full"]
    if cfg.exclude_patients:
        linked = pd.read_csv(cfg.exclude_patients)["patient"].str.removeprefix("e").astype(str)
        patient = train["image"].str.split("_").str[0]
        train = train[~patient.isin(set(linked))]
    if (train["partition"] != "train").any():
        raise ValueError("Calibration may only read train.")
    # Two disjoint samples per stratum from one draw: the first `per_stratum` images calibrate,
    # the next `per_stratum` validate.
    offset = {"calibration": 0, "validation": cfg.per_stratum}[cfg.split]
    chosen = [
        train[train["quality"] == stratum]
        .sample(2 * cfg.per_stratum, random_state=cfg.seed)
        .iloc[offset : offset + cfg.per_stratum]
        for stratum in STRATA
    ]
    return pd.concat(chosen, ignore_index=True)


def _load_batch(rows: pd.DataFrame, size: int) -> tuple[torch.Tensor, FieldOfView, torch.Tensor]:
    arrays = []
    for path in rows["destination"]:
        with Image.open(path) as opened:
            arrays.append(np.asarray(opened.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)))
    images = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).float() / 255
    n = len(rows)
    fov = FieldOfView.centered(n, size)
    scale = size / rows["size"].to_numpy()

    def band(column: str) -> torch.Tensor:
        return torch.from_numpy(np.round(rows[column].to_numpy() * scale).astype(np.int64))

    support = support_from_bands(fov, size, size, band("field_top"), band("field_bottom"), band("field_left"), band("field_right"))
    return images, fov, support


def _measure(images, fov, support) -> pd.DataFrame:
    return pd.DataFrame({name: value.cpu().numpy() for name, value in describe(images, fov, support).items()})


def scale_level(level: dict, nominal: dict, alpha: float) -> dict:
    """A copy of a per-cause level with every range moved towards no effect by `alpha`.

    Additive parameters are multiplied by alpha; the pupil and the exposure gain move towards
    their nominal values (dilated pupil, gain 1); JPEG quality towards 100. Cause weights and
    the number of causes are unchanged (alpha sweep).
    """
    import copy

    scaled = copy.deepcopy(level)
    towards = {"pupil_mm": float(nominal["pupil_mm"]), "exposure_gain": 1.0}
    for cause in scaled["causes"].values():
        for key, bounds in list(cause.items()):
            if key == "weight":
                continue
            anchor = towards.get(key, 0.0)
            cause[key] = [anchor + alpha * (float(value) - anchor) for value in bounds]
    if "jpeg_quality" in scaled:
        scaled["jpeg_quality"] = [100 - alpha * (100 - float(q)) for q in scaled["jpeg_quality"]]
    return scaled


def scale_noise(config: dict, factor: float) -> dict:
    """A copy of a per-cause configuration with every sensor-noise range multiplied by `factor`."""
    import copy

    scaled = copy.deepcopy(config)
    for level in scaled["severity"].values():
        exposure = level.get("causes", {}).get("exposure", {})
        for key in ("shot_noise", "read_noise"):
            if key in exposure:
                exposure[key] = [factor * float(value) for value in exposure[key]]
    return scaled


def noise_sweep(cfg: DictConfig, config: dict, sample: pd.DataFrame, output: Path) -> None:
    """Decision score of moderate and severe for each noise factor, with the same draws."""
    factors = [float(k) for k in cfg.noise_sweep]
    configs = {k: scale_noise(config, k) for k in factors}
    measured = []
    for start in range(0, len(sample), cfg.batch):
        rows = sample.iloc[start : start + cfg.batch]
        images, fov, support = _load_batch(rows, cfg.size)
        measured.append(_measure(images, fov, support).assign(group=rows["quality"].to_numpy()))
        good = rows["quality"].to_numpy() == "Good"
        if good.any():
            g_images, g_fov, g_support = images[good], fov[torch.from_numpy(good)], support[good]
            for k, scaled in configs.items():
                for level in ("moderate", "severe"):
                    generator = torch.Generator().manual_seed(cfg.seed + start + (0 if level == "moderate" else 7919))
                    pose, sensor = sample_params(level, int(good.sum()), generator=generator, config=scaled)
                    result = degrade(g_images, g_fov, pose, sensor, generator=generator, config=scaled, support=g_support)
                    measured.append(_measure(result.image, g_fov, g_support).assign(group=f"{level}_{k:.2f}"))
        print(f"{min(start + cfg.batch, len(sample))}/{len(sample)}", flush=True)
    data = pd.concat(measured, ignore_index=True)
    real = data[data["group"].isin(STRATA)]
    spreads = {name: (real[name].std() or 1.0) for name in DESCRIPTORS}

    def mean_distance(a: pd.DataFrame, b: pd.DataFrame) -> float:
        return float(np.mean([wasserstein_distance(a[name], b[name]) / spreads[name] for name in DESCRIPTORS]))

    rows = []
    for k in factors:
        moderate = mean_distance(data[data["group"] == f"moderate_{k:.2f}"], data[data["group"] == "Usable"])
        severe = mean_distance(data[data["group"] == f"severe_{k:.2f}"], data[data["group"] == "Reject"])
        rows.append({"noise_factor": k, "moderate_usable": moderate, "severe_reject": severe,
                     "decision_score": (0.35 * moderate + 0.15 * severe) / 0.5})
    table = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "noise_sweep.csv", index=False)
    print(f"split={cfg.split} config={cfg.retdeg_config}")
    print(table.round(4).to_string(index=False))
    best = table.loc[table["decision_score"].idxmin()]
    print(f"best_noise_factor={best['noise_factor']:.2f} decision_score={best['decision_score']:.4f}")


def alpha_sweep(cfg: DictConfig, config: dict, sample: pd.DataFrame, output: Path) -> None:
    """Moderate level scaled by each alpha, against real Usable, with floor and ceiling."""
    import copy

    alphas = [float(a) for a in cfg.alpha_sweep]
    configs = {}
    for alpha in alphas:
        scaled = copy.deepcopy(config)
        scaled["severity"]["moderate"] = scale_level(config["severity"]["moderate"], config["nominal"], alpha)
        configs[alpha] = scaled
    measured = []
    for start in range(0, len(sample), cfg.batch):
        rows = sample.iloc[start : start + cfg.batch]
        images, fov, support = _load_batch(rows, cfg.size)
        measured.append(_measure(images, fov, support).assign(group=rows["quality"].to_numpy()))
        good = rows["quality"].to_numpy() == "Good"
        if good.any():
            g_images, g_fov, g_support = images[good], fov[torch.from_numpy(good)], support[good]
            for alpha, scaled in configs.items():
                # Same seed per batch and alpha: alphas differ only in intensity, not in draws.
                generator = torch.Generator().manual_seed(cfg.seed + start)
                pose, sensor = sample_params("moderate", int(good.sum()), generator=generator, config=scaled)
                result = degrade(g_images, g_fov, pose, sensor, generator=generator, config=scaled, support=g_support)
                measured.append(_measure(result.image, g_fov, g_support).assign(group=f"alpha_{alpha:.2f}"))
        print(f"{min(start + cfg.batch, len(sample))}/{len(sample)}", flush=True)
    data = pd.concat(measured, ignore_index=True)
    real = data[data["group"].isin(STRATA)]
    spreads = {name: (real[name].std() or 1.0) for name in DESCRIPTORS}

    def mean_distance(a: pd.DataFrame, b: pd.DataFrame) -> float:
        return float(np.mean([wasserstein_distance(a[name], b[name]) / spreads[name] for name in DESCRIPTORS]))

    usable = data[data["group"] == "Usable"].reset_index(drop=True)
    order = np.random.default_rng(cfg.seed).permutation(len(usable))
    floor = mean_distance(usable.iloc[order[: len(order) // 2]], usable.iloc[order[len(order) // 2 :]])
    ceiling = mean_distance(data[data["group"] == "Good"], usable)
    rows = []
    for alpha in alphas:
        value = mean_distance(data[data["group"] == f"alpha_{alpha:.2f}"], usable)
        rows.append({"alpha": alpha, "moderate_usable": value, "floor": floor, "ceiling": ceiling,
                     "fraction_of_the_way": (ceiling - value) / (ceiling - floor)})
    table = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "alpha_sweep.csv", index=False)
    print(f"split={cfg.split} config={cfg.retdeg_config}")
    print(table.round(4).to_string(index=False))
    best = table.loc[table["moderate_usable"].idxmin()]
    print(f"best_alpha={best['alpha']:.2f} moderate_usable={best['moderate_usable']:.4f} fraction={best['fraction_of_the_way']:.3f}")


@hydra.main(version_base=None, config_path="../configs", config_name="calibrate_retdeg")
def main(cfg: DictConfig) -> None:
    state = get_git_state()
    print(f"commit={state.commit} dirty={state.dirty} image={get_image_tag()}", flush=True)
    require_traceable(state, debug=cfg.debug)
    torch.manual_seed(cfg.seed)
    config = load_config(cfg.retdeg_config) if cfg.retdeg_config else load_config()
    sample = _sample(cfg)
    if cfg.get("noise_scale") not in (None, 1, 1.0):
        config = scale_noise(config, float(cfg.noise_scale))
    if cfg.get("noise_sweep"):
        noise_sweep(cfg, config, sample, Path(cfg.output_dir))
        return
    if cfg.get("alpha_sweep"):
        alpha_sweep(cfg, config, sample, Path(cfg.output_dir))
        return
    print(sample["quality"].value_counts().to_string(), flush=True)

    generator = torch.Generator().manual_seed(cfg.seed)
    measured, examples = [], {}
    for start in range(0, len(sample), cfg.batch):
        rows = sample.iloc[start : start + cfg.batch]
        images, fov, support = _load_batch(rows, cfg.size)
        real = _measure(images, fov, support).assign(group=rows["quality"].to_numpy(), image=rows["image"].to_numpy())
        measured.append(real)
        for stratum in STRATA:
            chosen = rows["quality"].to_numpy() == stratum
            have = examples.get(stratum, torch.empty(0, *images.shape[1:]))
            examples[stratum] = torch.cat([have, images[chosen]])[: cfg.grid_images]
        good = rows["quality"].to_numpy() == "Good"
        if good.any():
            g_images, g_fov, g_support = images[good], fov[torch.from_numpy(good)], support[good]
            for level in SEVERITIES:
                pose, sensor = sample_params(level, int(good.sum()), generator=generator, config=config)
                result = degrade(g_images, g_fov, pose, sensor, generator=generator, config=config, support=g_support)
                frame = _measure(result.image, g_fov, g_support)
                measured.append(frame.assign(group=f"degraded_{level}", image=rows["image"].to_numpy()[good]))
                key = f"degraded_{level}"
                have = examples.get(key, torch.empty(0, *result.image.shape[1:]))
                examples[key] = torch.cat([have, result.image])[: cfg.grid_images]
        print(f"{min(start + cfg.batch, len(sample))}/{len(sample)}", flush=True)

    data = pd.concat(measured, ignore_index=True)
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    data.to_csv(output / "descriptors.csv", index=False)

    groups = [*STRATA, *(f"degraded_{level}" for level in SEVERITIES)]
    quantiles = data.groupby("group")[list(DESCRIPTORS)].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).unstack().reindex(groups)
    quantiles.to_csv(output / "quantiles.csv")
    pd.set_option("display.width", 250, "display.max_columns", None)
    print(quantiles.round(4).to_string())

    # Wasserstein distance between each degraded level and each real stratum, normalised per
    # descriptor by the standard deviation of all real images of this sample, so descriptors
    # with different scales can be averaged. Targets: moderate-Usable and severe-Reject.
    real = data[data["group"].isin(STRATA)]
    rows = []
    for name in DESCRIPTORS:
        spread = real[name].std() or 1.0
        for level in SEVERITIES:
            for stratum in STRATA:
                a = data.loc[data["group"] == f"degraded_{level}", name]
                b = data.loc[data["group"] == stratum, name]
                rows.append({"descriptor": name, "level": level, "stratum": stratum,
                             "wasserstein_normalised": wasserstein_distance(a, b) / spread})
    distance = pd.DataFrame(rows).pivot_table(index=["descriptor", "level"], columns="stratum", values="wasserstein_normalised")
    distance = distance[list(STRATA)]
    distance.to_csv(output / "distance.csv")
    print(distance.round(3).to_string())
    targets = {"mild": "Good", "moderate": "Usable", "severe": "Reject"}
    summary = pd.DataFrame(
        [{"level": level, "target": target, "mean_normalised_wasserstein": distance.xs(level, level="level")[target].mean()}
         for level, target in targets.items()]
    )
    summary.to_csv(output / "distance_summary.csv", index=False)
    print(f"split={cfg.split} config={cfg.retdeg_config}")
    print(summary.round(4).to_string(index=False))

    # References to read the distance, on the same sample and descriptors:
    # floor, two random halves of the same real stratum; ceiling, real Good without
    # degradation against the target stratum. Fraction of the way = (ceiling - config) /
    # (ceiling - floor). The halves have half the images, so the floor is slightly high.
    spreads = {name: (real[name].std() or 1.0) for name in DESCRIPTORS}

    def mean_distance(a: pd.DataFrame, b: pd.DataFrame) -> float:
        return float(np.mean([wasserstein_distance(a[name], b[name]) / spreads[name] for name in DESCRIPTORS]))

    halves_rng = np.random.default_rng(cfg.seed)
    references = []
    for level, target in (("moderate", "Usable"), ("severe", "Reject")):
        stratum = data[data["group"] == target].reset_index(drop=True)
        order = halves_rng.permutation(len(stratum))
        floor = mean_distance(stratum.iloc[order[: len(order) // 2]], stratum.iloc[order[len(order) // 2 :]])
        ceiling = mean_distance(data[data["group"] == "Good"], stratum)
        value = float(summary.loc[summary["level"] == level, "mean_normalised_wasserstein"].iloc[0])
        references.append({"level": level, "target": target, "floor": floor, "ceiling": ceiling, "config": value,
                           "fraction_of_the_way": (ceiling - value) / (ceiling - floor)})
    references = pd.DataFrame(references)
    references.to_csv(output / "references.csv", index=False)
    print(references.round(4).to_string(index=False))
    # Decision score: weighted by the training mixture of levels (0.35 moderate, 0.15 severe).
    moderate = float(summary.loc[summary["level"] == "moderate", "mean_normalised_wasserstein"].iloc[0])
    severe = float(summary.loc[summary["level"] == "severe", "mean_normalised_wasserstein"].iloc[0])
    print(f"decision_score={(0.35 * moderate + 0.15 * severe) / 0.5:.4f} (weighted 0.35 moderate + 0.15 severe)")

    figure, axes = plt.subplots(2, 3, figsize=(13, 7))
    colours = {"Good": "tab:green", "Usable": "tab:orange", "Reject": "tab:red",
               "degraded_mild": "tab:olive", "degraded_moderate": "tab:brown", "degraded_severe": "tab:purple"}
    for axis, name in zip(axes.flat, DESCRIPTORS, strict=True):
        values = data[name]
        low, high = values.quantile(0.01), values.quantile(0.99)
        bins = np.linspace(low, high, 40)
        for group in groups:
            subset = data.loc[data["group"] == group, name].clip(low, high)
            real = group in STRATA
            axis.hist(subset, bins=bins, density=True, histtype="step" if real else "stepfilled",
                      alpha=1.0 if real else 0.25, linewidth=1.8 if real else 1.0, color=colours[group], label=group)
        axis.set_title(name)
    axes.flat[0].legend(fontsize=7)
    figure.suptitle("Train only: real strata (lines) vs degraded Good (filled)")
    figure.tight_layout()
    figure.savefig(output / "histograms.png", dpi=150)

    thumb = 160
    sheet = Image.new("RGB", (cfg.grid_images * thumb, len(groups) * thumb), (255, 255, 255))
    for row, group in enumerate(groups):
        for column, image in enumerate(examples.get(group, [])):
            array = (image.permute(1, 2, 0).clamp(0, 1) * 255).round().byte().numpy()
            sheet.paste(Image.fromarray(array).resize((thumb, thumb)), (column * thumb, row * thumb))
    sheet.save(output / "grid_real_vs_degraded.png")
    print(f"rows of the grid: {groups}")


if __name__ == "__main__":
    main()
