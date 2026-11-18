"""Make retdeg levels ordered by intensity, cause by cause.

For every cause and parameter, intensity is the distance to no effect (pupil from the nominal
7 mm, JPEG quality from 100, the rest from 0). Rule, in intensity:
    lower(moderate) = max(alpha-scaled lower(moderate), upper(mild))
    upper(moderate) = max(alpha-scaled upper(moderate), lower(moderate))
and the same for severe against the new moderate. The input already holds the alpha-scaled
moderate level.

Exception, the exposure gain: it is two-sided (mild spans 0.75-1.15, around 1), so the rule
would leave moderate with two isolated values. It is applied on the underexposure side:
moderate's lower gain bound is halfway between mild's lower and severe's upper bound, and its
upper bound is max(its own, mild's). Its mean intensity then lies strictly between mild and
severe; tests check every cause on images.

Usage: order_levels.py <in.yaml> <out.yaml>
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

CAUSES = ("pose", "pupil", "blink", "motion", "focus", "exposure", "opacity")


def to_intensity(key: str, value: float, nominal: dict) -> float:
    if key == "pupil_mm":
        return float(nominal["pupil_mm"]) - value
    if key == "jpeg_quality":
        return 100.0 - value
    return value


def from_intensity(key: str, intensity: float, nominal: dict) -> float:
    return to_intensity(key, intensity, nominal)  # the maps are their own inverses


def order(lower_level: dict, upper_level: dict, key: str, bounds, below, nominal) -> list[float]:
    """New bounds for `upper_level`'s parameter, given `below` (the bounds of the level below)."""
    a, b = sorted(to_intensity(key, float(v), nominal) for v in bounds)
    below_high = max(to_intensity(key, float(v), nominal) for v in below)
    low = max(a, below_high)
    high = max(b, low)
    values = sorted(from_intensity(key, v, nominal) for v in (low, high))
    return [round(v, 6) for v in values]


def order_level(below: dict, level: dict, nominal: dict, severe: dict | None) -> dict:
    out = {**level, "causes": {}}
    out["jpeg_quality"] = order(below, level, "jpeg_quality", level["jpeg_quality"], below["jpeg_quality"], nominal)
    for cause in CAUSES:
        spec = dict(level["causes"][cause])
        for key, bounds in level["causes"][cause].items():
            if key == "weight":
                continue
            below_bounds = below["causes"][cause][key]
            if key == "exposure_gain":
                if severe is not None:
                    low = (float(below_bounds[0]) + float(severe["causes"]["exposure"]["exposure_gain"][1])) / 2
                    spec[key] = [round(min(float(bounds[0]), low), 6), round(max(float(bounds[1]), float(below_bounds[1])), 6)]
                else:  # severe: all below the moderate lower bound already, keep
                    spec[key] = [min(float(bounds[0]), float(below_bounds[0])), min(float(bounds[1]), float(below_bounds[0]))]
                continue
            spec[key] = order(below, level, key, bounds, below_bounds, nominal)
        out["causes"][cause] = spec
    return out


def block(name: str, level: dict, comment: str) -> str:
    lines = [f"  {name}:", f"    # {comment}", f"    n_causes: {level['n_causes']}", f"    jpeg_quality: {level['jpeg_quality']}", "    causes:"]
    for cause in CAUSES:
        spec = level["causes"][cause]
        parts = [f"weight: {spec['weight']}"] + [f"{k}: [{', '.join(repr(float(x)) for x in v)}]" for k, v in spec.items() if k != "weight"]
        lines.append(f"      {cause}: {{{', '.join(parts)}}}")
    return "\n".join(lines) + "\n"


def main() -> None:
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    text = source.read_text(encoding="utf-8")
    config = yaml.safe_load(text)
    nominal, levels = config["nominal"], config["severity"]
    moderate = order_level(levels["mild"], levels["moderate"], nominal, levels["severe"])
    severe = order_level(moderate, levels["severe"], nominal, None)
    start, end = text.index("  moderate:\n"), text.index("  severe:\n")
    text = (text[:start] + block("moderate", moderate, "alpha = 0.3, ordered above mild, cause by cause (scripts/order_levels.py)")
            + block("severe", severe, "ordered above moderate (scripts/order_levels.py)"))
    target.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
