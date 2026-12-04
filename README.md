---
license: other
license_name: upstream-terms-preserved
license_link: LICENSE.md
task_categories:
- tabular-classification
configs:
- config_name: default
  data_files:
  - split: train
    path: extract/public/train.csv
  - split: validation
    path: extract/public/eval.csv
  - split: test
    path: extract/private/holdout.csv
---

<!-- dataset-factory:links -->
**Dataset Factory · v-2e9876ad45fa36c0**

[Dataset website](https://earino.github.io/factory-bsee-offshore-complex-inc/versions/v-2e9876ad45fa36c0/) · [GitHub release](https://github.com/earino/factory-bsee-offshore-complex-inc/releases/tag/v-2e9876ad45fa36c0) · [Hugging Face](https://huggingface.co/datasets/earino/factory-bsee-offshore-complex-inc/tree/v-2e9876ad45fa36c0) · [Catalogue](https://earino.github.io/dataset-factory-site/)

Artifact: b28a86a7321c8ab616debb018b50a5884de01118bdf7a83c950f4228e97ecbce
<!-- /dataset-factory:links -->

# Will a U.S. offshore oil and gas complex be cited for a compliance violation in the next 12 months? Forward prediction from BSEE platform and enforcement records

Will a U.S. offshore oil and gas complex be cited for at least one Incident of Non-Compliance (INC) in the 12 months after a fixed decision date?

Derived from U.S. Bureau of Safety and Environmental Enforcement (BSEE), U.S. Department of the Interior. This is not its official product.

Prediction time: 00:00 UTC on the hash-assigned calendar day within the complex's cohort year (1 January plus a salted CRC32-derived 0-364 day offset); only records dated strictly before that instant are used for features.

Evaluation scope: `retrospective_research`. Public validation is development data. The downloadable labeled holdout is public; it is not cryptographically sealed. No final holdout benchmark score is claimed.

## Measured baseline

The existing runner was used unchanged on public validation. See `evaluation.json` for rows, controls, per-year results and limitations.

```json
{
  "full_model": {
    "auc": 0.6725867593775523,
    "brier": 0.1945602174994846
  },
  "majority_prior": {
    "auc": 0.5,
    "brier": 0.20348371033674853
  },
  "calendar_identity": {
    "auc": 0.5,
    "brier": 0.20348371033674853
  },
  "persistence": {
    "auc": 0.6283850294259326,
    "brier": 0.2421124828532236
  }
}
```

## Limitations

- The extract is a current-vintage snapshot last updated 2026-11-29; platform attributes and flags such as MAJ_STRUC_FLAG, MANNED_24_HR_FL, HELPADORT and company name may reflect post-decision changes. This is retrospective research, not proof of historical operational availability.
- INCs are enforcement events conditioned on BSEE inspection scheduling, and the published data contains no zero-INC inspection records, so the label mixes violation risk with inspection exposure.
- The platform INCS field excludes rescinded INCs, but the documented INC field list has no rescission flag, so the raw INC file may include citations later rescinded.
- Removal dates and the current INCS total are excluded from the features; using either would leak survival or the label. Removal dates are used only to test presence at the decision instant.
- Company and operator identifiers are deliberately excluded from the features because they are current-vintage and entity-linked; pooling operator history across rows would let later cohorts absorb earlier cohorts' labels.
- Complex-level attribution cannot recover INCs recorded against a lease or pipeline segment without a complex identifier.
- Structures removed before their assigned cohort instant are excluded, which introduces survivorship relative to the full historical platform population.
- Enforcement policy and inspection intensity changed after the 2010 Deepwater Horizon spill; the chronological split tests drift but the base rate is not stationary.
- BSEE's disclaimer states the database derives from documents submitted by oil companies; the reuse claim covers BSEE's published tables and federally authored INC records, not any underlying proprietary operator submission.
- Scope is the U.S. federal Outer Continental Shelf and state-lease structures in this table; no foreign or non-BSEE-regulated facilities are covered.
- Current-vintage snapshot; platform attributes, flags and district assignments may reflect post-decision changes, and no full-row historical availability ledger is available.
- The decision day inside the cohort year is a deterministic salted CRC32 offset chosen before any outcome is inspected; it is a construction device to avoid single-day cohort clustering, not a BSEE publication or event date.
- INCs are conditioned on BSEE inspection scheduling; the published INC extract contains no zero-INC inspection records, so labels mix violation risk with inspection exposure.
- The platform INCS total excludes rescinded citations, but the raw INC extract has no documented rescission flag and may include later-rescinded records.
- Removal dates and lifetime INCS totals are not features; removal dates are used only to test presence at the decision instant, which conditions the retained population on survival to that instant.
- Enforcement policy and inspection intensity changed after the 2010 Deepwater Horizon spill; chronological splits test drift but base rates are not stationary.
- Company and operator identifiers are excluded because they are current-vintage and entity-linked.
- Scope is U.S. federal Outer Continental Shelf and state-lease structures in the BSEE platform table; no foreign or non-BSEE facilities are covered.
- The 365-day label windows from the latest assigned day all close well before the 2026-11-29 snapshot, but source coverage of late-period INCs is assumed rather than measured.
- No uncertainty interval; observed differences do not establish universal headroom

## Loading and reproduction

Verify all downloaded files with `verify_dataset.py`. CSV splits live under `extract/`; `meta.json` declares the target and identifiers. `MANIFEST.json` binds data, source snapshot, code and measured evidence.

To reconstruct without network source drift, extract `source-snapshot.tar.gz` into a new cache directory, install `reproduction/requirements.txt` in an isolated Python environment, then run `python reproduction/dataset_run.py --output NEW_EMPTY_DIRECTORY --source-cache CACHE_DIRECTORY`. Compare the qualification artifact digest with this manifest. This performs full validation and baseline evaluation and may need worker resources.

See `LICENSE.md` for source terms and preserved attribution.
