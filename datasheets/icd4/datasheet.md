# Datasheet — ICD-4 coating line defect segmentation

<!-- GENERATED from cgl.data.registry — do not edit by hand. -->

## Identity

- id: `icd4`
- name: ICD-4 coating line defect segmentation
- source_url: https://www.sciencedirect.com/science/article/abs/pii/S0263224126015885
- download_url: https://www.sciencedirect.com/science/article/abs/pii/S0263224126015885
- doi: None
- licence: See Measurement (Elsevier) article terms
- image_count: 3099

## Annotation and labels

- annotation_type: 3,099 segmentation instances, 4 defect types (electric arc damage / unplated / crack / wrinkle)
- label_space: 4 coating-line defect classes (arc damage / unplated / crack / wrinkle)
- label_standard: ICD-4 segmentation labels (NOT ISO 4628)
- qualitative_only: False
- allow_augmented_default: False

## Leakage and splits

- known_leakage_risk: Instance-level near-duplicates may exist along a coating line.
- published_split: None
- split_correction: None

## Integrity

- checksum_algorithm: sha256
- sha256: None
- sha256 status: not published by source; compute on download with `cgl data register`

## Download instructions

Request or download ICD-4 from the Measurement (Elsevier) article/repository and extract under data/icd4.

## References

- FreqDETR, Measurement 280 (2026) — doi: n/a — https://www.sciencedirect.com/science/article/abs/pii/S0263224126015885

## Notes

Coating-defect segmentation proxy only; no graded severity labels. Image count is the paper's 3,099 segmentation instances. sha256 is computed on download.

## Croissant-compatible fields (reserved)

```json
{
  "croissant:description": "3,099 segmentation instances, 4 defect types (electric arc damage / unplated / crack / wrinkle)",
  "croissant:identifier": "icd4",
  "croissant:label_standard": "ICD-4 segmentation labels (NOT ISO 4628)",
  "croissant:license": "See Measurement (Elsevier) article terms",
  "croissant:name": "ICD-4 coating line defect segmentation",
  "croissant:sha256": null,
  "croissant:url": "https://www.sciencedirect.com/science/article/abs/pii/S0263224126015885"
}
```
