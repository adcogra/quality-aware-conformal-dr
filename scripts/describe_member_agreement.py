"""Descriptive: why the mean epistemic uncertainty falls at the severe retdeg level.

For the Good test images at each level, the share of referable images on which all 5 members
agree on "not referable" (every member logit < 0, which is p_m < 0.5 at any temperature > 0),
next to other agreement patterns. No contrast, no new parameter.

    python scripts/describe_member_agreement.py --predictions TEST_DIR/predictions --output FILE.json
"""

import argparse
import csv
import json

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--predictions", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()
base = args.predictions
out = {}
for regime in "abc":
    for level in ("none", "mild", "moderate", "severe"):
        rows = list(csv.DictReader(open(f"{base}/{regime}__test_good_at_{level}.csv")))
        logits = [[float(r[f"logit_member{k}"]) for k in range(5)] for r in rows]
        label = [int(r["label"]) for r in rows]
        epi = [float(r["epistemic"]) for r in rows]
        ale = [float(r["aleatoric"]) for r in rows]
        p = [float(r["p_temperature"]) for r in rows]

        def share(cond, among):
            idx = [i for i in range(len(rows)) if among(i)]
            hit = [i for i in idx if cond(i)]
            return len(hit), len(idx), (len(hit) / len(idx) if idx else float("nan")), hit

        all_neg = lambda i: all(x < 0 for x in logits[i])
        all_pos = lambda i: all(x > 0 for x in logits[i])
        mixed = lambda i: not all_neg(i) and not all_pos(i)
        pos = lambda i: label[i] == 1
        neg = lambda i: label[i] == 0
        n1, d1, s1, hit1 = share(all_neg, pos)
        n2, d2, s2, _ = share(all_pos, pos)
        n3, d3, s3, _ = share(mixed, pos)
        n4, d4, s4, _ = share(all_neg, neg)
        n5, d5, s5, _ = share(mixed, lambda i: True)
        mean = lambda v, idx: sum(v[i] for i in idx) / len(idx) if idx else float("nan")
        out[f"{regime}/{level}"] = {
            "n_images": len(rows), "n_referable": d1,
            "referable_all_members_not_referable": {"n": n1, "share": round(s1, 4)},
            "referable_all_members_referable": {"n": n2, "share": round(s2, 4)},
            "referable_members_disagree": {"n": n3, "share": round(s3, 4)},
            "non_referable_all_members_not_referable": {"n": n4, "share": round(s4, 4)},
            "all_images_members_disagree": {"n": n5, "share": round(s5, 4)},
            "mean_epistemic_all": round(mean(epi, range(len(rows))), 5),
            "mean_aleatoric_all": round(mean(ale, range(len(rows))), 5),
            "mean_epistemic_referable_all_not_referable": round(mean(epi, hit1), 5),
            "mean_p_referable": round(mean(p, [i for i in range(len(rows)) if pos(i)]), 4),
            "mean_p_non_referable": round(mean(p, [i for i in range(len(rows)) if neg(i)]), 4),
        }
print(json.dumps(out, indent=1))
json.dump(out, open(args.output, "w"), indent=2)
