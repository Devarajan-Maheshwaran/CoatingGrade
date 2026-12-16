# Datasheet — MaVeCoDD marine vessel corrosion ROI dataset

<!-- GENERATED from cgl.data.registry — do not edit by hand. -->

## Identity

- id: `mavecodd`
- name: MaVeCoDD marine vessel corrosion ROI dataset
- source_url: https://data.mendeley.com/datasets/ry392rp8cj/1
- download_url: https://data.mendeley.com/datasets/ry392rp8cj/1
- doi: 10.17632/ry392rp8cj.1
- licence: CC BY 4.0 (verified via DataCite, 2021)
- image_count: 167

## Annotation and labels

- annotation_type: inspector ROI rectangles (approx. 91 labelled + 76 raw images)
- label_space: fuzzy positive ROI: corroded and/or could produce rust
- label_standard: none (no grades, no severity, no pixel masks)
- qualitative_only: True
- allow_augmented_default: False

## Leakage and splits

- known_leakage_risk: 2 sites x 1 vessel each (~91 labelled + 76 raw); camera, resolution, vessel, site and lighting are confounded. Cannot be split by vessel.
- published_split: None
- split_correction: None

## Integrity

- checksum_algorithm: sha256
- sha256: None
- sha256 status: not published by source; compute on download with `cgl data register`

## Download instructions

Download the MaVeCoDD archive from the Mendeley Data URL into data/mavecodd and run `cgl data register mavecodd --file <archive>` to record its sha256.

## References

- MaVeCoDD Dataset: Marine Vessel Hull Corrosion in Dry-Dock Images — doi: 10.17632/ry392rp8cj.1 — https://data.mendeley.com/datasets/ry392rp8cj/1

## Notes

Qualitative / zero-shot hull case study only. Must never enter a metric table. sha256 is computed when the archive is downloaded.

## Croissant-compatible fields (reserved)

```json
{
  "croissant:description": "inspector ROI rectangles (approx. 91 labelled + 76 raw images)",
  "croissant:identifier": "10.17632/ry392rp8cj.1",
  "croissant:label_standard": "none (no grades, no severity, no pixel masks)",
  "croissant:license": "CC BY 4.0 (verified via DataCite, 2021)",
  "croissant:name": "MaVeCoDD marine vessel corrosion ROI dataset",
  "croissant:sha256": null,
  "croissant:url": "https://data.mendeley.com/datasets/ry392rp8cj/1"
}
```
