# Pre-registration

This folder holds the analysis plan of the study, as it was written and frozen before the internal
test set was opened.

- **The original plan is in Spanish, and the Spanish text is the one that holds.**
  - `analysis_plan_P1_frozen.md` is the plan as frozen (git tag `analysis-plan-frozen`), byte for byte.
  - `analysis_plan_P1.md` is the current plan, with the errata recorded after the freeze (section 6) and the
    hypothesis H4 (section 7), byte for byte.
- `analysis_plan_P1_frozen.en.md` is an **unofficial English translation** of the frozen plan, for convenience
  only. It has no validity of its own: where it differs from the Spanish text, the Spanish text prevails.
- `TIMELINE.md` lists, from the git history of the development repository, the date, commit and tag of each
  milestone (freeze, opening of the test set, registration of H4, amendments, freeze of the results and the
  exploratory analyses added afterwards), the SHA-256 of each plan version and what each erratum changed.

The plan refers to internal review notes and to the project log of the development repository; those documents
are not part of this repository. Check a file against its hash with `sha256sum analysis_plan_P1_frozen.md`.

The contents of this folder are licensed under CC BY 4.0 (see `LICENSE-data.md` at the root).
