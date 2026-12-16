# Datasheet — Zhoushan seawater station coating panels

<!-- GENERATED from cgl.data.registry — do not edit by hand. -->

## Identity

- id: `zhoushan`
- name: Zhoushan seawater station coating panels
- source_url: https://www.mdpi.com/2077-1312/13/10/1842
- download_url: https://www.mdpi.com/2077-1312/13/10/1842
- doi: 10.3390/jmse13101842
- licence: See MDPI article terms; request data via the article data availability statement
- image_count: 125

## Annotation and labels

- annotation_type: pixel masks (severe corrosion dominated); ~125 originals, 1,266 with augmentation
- label_space: corrosion masks; area-derived grade (provisional)
- label_standard: ISO 4628-3:2024 area-derived, provisional (not shipped by dataset)
- qualitative_only: False
- allow_augmented_default: False

## Leakage and splits

- known_leakage_risk: 1,266 augmented images derived from ~125 originals (2025 paper: 8 coating systems, 24/60/96 months). Augmented variants must never straddle splits.
- published_split: None
- split_correction: None

## Integrity

- checksum_algorithm: sha256
- sha256: None
- sha256 status: not published by source; compute on download with `cgl data register`

## Download instructions

Obtain the Zhoushan seawater station images from the authors/MDPI article as described in the data availability statement and place only the original (unaugmented) images under data/zhoushan.

## References

- JMSE 2024, 12(7), 1090 — doi: 10.3390/jmse12071090 — https://www.mdpi.com/2077-1312/12/7/1090
- JMSE 2025, 13(10), 1842 — doi: 10.3390/jmse13101842 — https://www.mdpi.com/2077-1312/13/10/1842

## Notes

Loader defaults to unaugmented images only. The 2024 paper (JMSE 12(7):1090) reported 104 originals / 1,246 augmented; the 2025 paper (JMSE 13(10):1842) revises this to 125 originals / 1,266 augmented. sha256 is computed on download.

## Croissant-compatible fields (reserved)

```json
{
  "croissant:description": "pixel masks (severe corrosion dominated); ~125 originals, 1,266 with augmentation",
  "croissant:identifier": "10.3390/jmse13101842",
  "croissant:label_standard": "ISO 4628-3:2024 area-derived, provisional (not shipped by dataset)",
  "croissant:license": "See MDPI article terms; request data via the article data availability statement",
  "croissant:name": "Zhoushan seawater station coating panels",
  "croissant:sha256": null,
  "croissant:url": "https://www.mdpi.com/2077-1312/13/10/1842"
}
```
