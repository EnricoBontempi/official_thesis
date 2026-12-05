# Missione 02 (PIV virtuale) — Stato dei run e completezza

- **Manifest:** `/orcd/home/002/bontempi/official_thesis_piv_package_consolidated/piv_manifest_consolidated.json` (sha256 `bee844ca6959aa06...`)
- **Specifica osservazioni:** `607510895c24a324a230e3f96a739daf6507f30c531693ffbc7bb2f0a2d842d2`
- **Completezza stretta (pacchetto confermativo):** `SI`

## Riepilogo stato training (categorie separate)

| Stato training | Conteggio | Run |
|---|---:|---|
| `plateau` | 34 | PIV-T5-piv-glu-s0, PIV-T5-piv-glu-s1, PIV-T5-piv-glu-s2, PIV-T5-ideal-glu-s0, PIV-T5-ideal-glu-s1, PIV-T5-ideal-glu-s2, PIV-T6-piv-glu-s0, PIV-T6-piv-glu-s1, PIV-T6-piv-glu-s2, PIV-T6-ideal-glu-s0, PIV-T6-ideal-glu-s1, PIV-T6-ideal-glu-s2, PIV-T7-glu-s0, PIV-T7-glu-s1, PIV-T7-glu-s2, PIV-T2-unet-s0, PIV-T2-unet-s1, PIV-T2-unet-s2, PIV-T2-unet-s3, PIV-T2-unet-s4, PIV-T1-unet-s1, PIV-T1-unet-s2, PIV-T1-unet-s3, PIV-T1-unet-s4, PIV-T4-unet-s0, PIV-T4-unet-s1, PIV-T4-unet-s2, PIV-T4-unet-s3, PIV-T4-unet-s4, PIV-T3-unet-s0, PIV-T3-unet-s1, PIV-T3-unet-s2, PIV-T3-unet-s3, PIV-T3-unet-s4 |
| `budget_exhausted` | 1 | PIV-T1-unet-s0 |
| `frozen_external` | 0 | — |
| `incomplete` | 0 | — |
| `failed` | 0 | — |
| `missing` | 0 | — |

## Riepilogo stato valutazione (`run_id/checkpoint`)

| Stato valutazione | Conteggio | Unità |
|---|---:|---|
| `complete` | 69 | PIV-T5-piv-glu-s0/best, PIV-T5-piv-glu-s0/last, PIV-T5-piv-glu-s1/best, PIV-T5-piv-glu-s1/last, PIV-T5-piv-glu-s2/best, PIV-T5-piv-glu-s2/last, PIV-T5-ideal-glu-s0/best, PIV-T5-ideal-glu-s0/last, PIV-T5-ideal-glu-s1/best, PIV-T5-ideal-glu-s1/last, PIV-T5-ideal-glu-s2/best, PIV-T5-ideal-glu-s2/last (+57 altri) |
| `same_as_best` | 1 | PIV-T1-unet-s0/last |
| `incomplete` | 0 | — |
| `failed` | 0 | — |
| `missing` | 0 | — |

## Nota su `budget_exhausted`

> budget_exhausted runs are valid 1200-epoch artifacts included and labelled separately (hollow markers); they are NEVER declared converged.

