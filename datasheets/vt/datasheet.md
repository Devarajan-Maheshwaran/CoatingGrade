# Datasheet — VT Corrosion CS (Corrosion Condition State Semantic Segmentation Dataset)

<!-- GENERATED from cgl.data.registry — do not edit by hand. -->

## Identity

- id: `vt`
- name: VT Corrosion CS (Corrosion Condition State Semantic Segmentation Dataset)
- source_url: https://doi.org/10.7294/16624663
- download_url: https://data.lib.vt.edu/articles/dataset/Corrosion_Condition_State_Semantic_Segmentation_Dataset/16624663
- doi: 10.7294/16624663
- licence: CC0 1.0 Universal (verified via DataCite)
- image_count: 440

## Annotation and labels

- annotation_type: pixel masks + 4-class condition state (good/fair/poor/severe)
- label_space: 4-level ordinal: good / fair / poor / severe
- label_standard: AASHTO/BIRM
- qualitative_only: False
- allow_augmented_default: False

## Leakage and splits

- known_leakage_risk: Published split 396/44 is random; near-duplicate patches of the same bridge detail can straddle train/test. Re-split by source report/detail.
- published_split: 396 train / 44 test (random)
- split_correction: Published 396/44 split is random and leaks near-duplicates. Re-split by source structural detail (source report/detail).

## Integrity

- checksum_algorithm: sha256
- sha256: None
- sha256 status: not published by source; compute on download with `cgl data register`

## Download instructions

Download the VT Corrosion CS dataset archive from the download URL into data/vt (or set data_root in the config), then run `cgl data register vt --file <archive>` to record its sha256.

## References

- Corrosion Condition State Semantic Segmentation Dataset, University Libraries, Virginia Tech (2021) — doi: 10.7294/16624663 — https://doi.org/10.7294/16624663

## Notes

Primary ordinal-CRC testbed in its own 4-level AASHTO/BIRM space; cannot validate ISO 4628-3 Ri. Sha256 is computed when downloaded and passed to `cgl data register vt --file`.

## Croissant-compatible fields (reserved)

```json
{
  "croissant:description": "pixel masks + 4-class condition state (good/fair/poor/severe)",
  "croissant:identifier": "10.7294/16624663",
  "croissant:label_standard": "AASHTO/BIRM",
  "croissant:license": "CC0 1.0 Universal (verified via DataCite)",
  "croissant:name": "VT Corrosion CS (Corrosion Condition State Semantic Segmentation Dataset)",
  "croissant:sha256": null,
  "croissant:url": "https://data.lib.vt.edu/articles/dataset/Corrosion_Condition_State_Semantic_Segmentation_Dataset/16624663"
}
```
