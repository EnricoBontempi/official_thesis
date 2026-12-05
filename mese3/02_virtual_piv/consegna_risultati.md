# Consegna risultati — Missione 02 (PIV virtuale)

> Guida per il revisore. **Descrive cosa è stato consegnato e dove trovarlo; non contiene conclusioni scientifiche.** Figure e tabelle non sono ancora state revisionate scientificamente. «Completo» (`strict_complete=true`) significa solo completezza operativa del pacchetto (35 run, 70 checkpoint valutati, nessun file mancante), non validità né significatività dei risultati.

## 1. Obiettivo e celle principali

Ricostruire il campo di temperatura da osservazioni di velocità motivate dalla PIV (modello di misura virtuale, specifica congelata v1.1), con U-Net e GLU, valutando perdita dovuta a filtro/errore e a copertura ([roadmap tecnica](roadmap_tecnica_piv.md), [decisione R1](decisione_R1.md), [decisione R2](decisione_R2.md)). Le quattro celle principali (U-Net × 5 seed ciascuna):

| Cella | Osservazione | Ruolo (da roadmap §Campagna) |
|---|---|---|
| T1 | IDEAL-A: stessi nodi validi di PIV-A, valori ideali | controllo di T2 |
| T2 | PIV-A: PIV a pieno campo | cuore della missione |
| T3 | IDEAL-B-in: stessi nodi validi di PIV-B, ideali | controllo di T4 |
| T4 | PIV-B-in: PIV ad alto rateo, campo ridotto | |

Celle di supporto: T5 (GLU su A: ideal e piv, 3+3 seed), T6 (GLU su B, 3+3), T7 (ponte GLU con 5 % di siti casuali come gli originali, 3 seed; riferimento M00 al §5). Le repliche di rumore (0,1,2) non sono campioni indipendenti: l'unità statistica è il seed di training. Ruoli autorizzati: `seen_train_eval`, `val_eval`; TEST non acceduto. VAL123 è usata per la selezione (risultati di sviluppo).

## 2. Le 35 run e i checkpoint best/last

Stato dal pacchetto ([run_status_audit.csv](../../results/piv/final_package/package/run_status_audit.csv)): 34 `plateau`, 1 `budget_exhausted` (**PIV-T1-unet-s0**, 1200 epoche, mai dichiarata convergente; il suo `last` coincide con `best`: valutazione `same_as_best`). 70/70 checkpoint valutati (69 `complete` + 1 `same_as_best`). Colonne: epoche completate; best/last = epoca del checkpoint e primi 10 hex dello sha256 del file; SHA di training. I checkpoint stessi **non** sono nel repository.

| Run (config) | Cella | Osservazione | Stato training | Epoche | best | last | SHA training |
|---|---|---|---|---:|---|---|---|
| [PIV-T5-piv-glu-s0](../../configs/experiments/piv_campaign/PIV-T5-piv-glu-s0.yaml) | T5 | PIV-A | plateau | 1060 | ep 550 `9b0e25a5ee` | ep 1060 `0a460c743c` | `1b3012d` |
| [PIV-T5-piv-glu-s1](../../configs/experiments/piv_campaign/PIV-T5-piv-glu-s1.yaml) | T5 | PIV-A | plateau | 990 | ep 600 `56461befdd` | ep 990 `3541d14a2c` | `1b3012d` |
| [PIV-T5-piv-glu-s2](../../configs/experiments/piv_campaign/PIV-T5-piv-glu-s2.yaml) | T5 | PIV-A | plateau | 920 | ep 520 `3e6d5b7045` | ep 920 `31533f1f61` | `1b3012d` |
| [PIV-T5-ideal-glu-s0](../../configs/experiments/piv_campaign/PIV-T5-ideal-glu-s0.yaml) | T5 | IDEAL-A | plateau | 980 | ep 590 `dd4ef1699c` | ep 980 `d2215dcfd8` | `1b3012d` |
| [PIV-T5-ideal-glu-s1](../../configs/experiments/piv_campaign/PIV-T5-ideal-glu-s1.yaml) | T5 | IDEAL-A | plateau | 820 | ep 430 `d34d9054ad` | ep 820 `2efe239709` | `1b3012d` |
| [PIV-T5-ideal-glu-s2](../../configs/experiments/piv_campaign/PIV-T5-ideal-glu-s2.yaml) | T5 | IDEAL-A | plateau | 1010 | ep 610 `382fc28bdc` | ep 1010 `e612c583c6` | `1b3012d` |
| [PIV-T6-piv-glu-s0](../../configs/experiments/piv_campaign/PIV-T6-piv-glu-s0.yaml) | T6 | PIV-B-in | plateau | 810 | ep 370 `2ecf0fddbe` | ep 810 `4a0d9ae9ba` | `1b3012d` |
| [PIV-T6-piv-glu-s1](../../configs/experiments/piv_campaign/PIV-T6-piv-glu-s1.yaml) | T6 | PIV-B-in | plateau | 1010 | ep 560 `8b49aa7bca` | ep 1010 `965e3385ee` | `1b3012d` |
| [PIV-T6-piv-glu-s2](../../configs/experiments/piv_campaign/PIV-T6-piv-glu-s2.yaml) | T6 | PIV-B-in | plateau | 720 | ep 150 `e43a247867` | ep 720 `25dc4c86bc` | `1b3012d` |
| [PIV-T6-ideal-glu-s0](../../configs/experiments/piv_campaign/PIV-T6-ideal-glu-s0.yaml) | T6 | IDEAL-B-in | plateau | 820 | ep 370 `02c3c6771c` | ep 820 `fa40c6d8eb` | `1b3012d` |
| [PIV-T6-ideal-glu-s1](../../configs/experiments/piv_campaign/PIV-T6-ideal-glu-s1.yaml) | T6 | IDEAL-B-in | plateau | 810 | ep 310 `889518d9e6` | ep 810 `28b08d2527` | `1b3012d` |
| [PIV-T6-ideal-glu-s2](../../configs/experiments/piv_campaign/PIV-T6-ideal-glu-s2.yaml) | T6 | IDEAL-B-in | plateau | 760 | ep 310 `2c20aefcea` | ep 760 `cbc3b0c01e` | `1b3012d` |
| [PIV-T7-glu-s0](../../configs/experiments/piv_campaign/PIV-T7-glu-s0.yaml) | T7 | E0 | plateau | 950 | ep 500 `fa576f4cd8` | ep 950 `a7ebe6ad31` | `1b3012d` |
| [PIV-T7-glu-s1](../../configs/experiments/piv_campaign/PIV-T7-glu-s1.yaml) | T7 | E0 | plateau | 870 | ep 540 `26481e02a7` | ep 870 `d5b2e6c1b3` | `1b3012d` |
| [PIV-T7-glu-s2](../../configs/experiments/piv_campaign/PIV-T7-glu-s2.yaml) | T7 | E0 | plateau | 1080 | ep 630 `1edb87702a` | ep 1080 `a5beb3135d` | `1b3012d` |
| [PIV-T2-unet-s0](../../configs/experiments/piv_campaign/PIV-T2-unet-s0.yaml) | T2 | PIV-A | plateau | 920 | ep 410 `9f8157f5be` | ep 920 `1e105d6d90` | `1b3012d` |
| [PIV-T2-unet-s1](../../configs/experiments/piv_campaign/PIV-T2-unet-s1.yaml) | T2 | PIV-A | plateau | 810 | ep 370 `f916ef8124` | ep 810 `98a83e757f` | `1b3012d` |
| [PIV-T2-unet-s2](../../configs/experiments/piv_campaign/PIV-T2-unet-s2.yaml) | T2 | PIV-A | plateau | 710 | ep 200 `6a8fbf6c9f` | ep 710 `c61cdc2085` | `1b3012d` |
| [PIV-T2-unet-s3](../../configs/experiments/piv_campaign/PIV-T2-unet-s3.yaml) | T2 | PIV-A | plateau | 820 | ep 310 `6900d17988` | ep 820 `7dde92446b` | `1b3012d` |
| [PIV-T2-unet-s4](../../configs/experiments/piv_campaign/PIV-T2-unet-s4.yaml) | T2 | PIV-A | plateau | 840 | ep 330 `573fee5bd3` | ep 840 `c1fbfa7573` | `1b3012d` |
| [PIV-T1-unet-s0](../../configs/experiments/piv_campaign/PIV-T1-unet-s0.yaml) | T1 | IDEAL-A | budget_exhausted **(budget_exhausted)** | 1200 | ep 1200 `8c5d659d12` | = best | `b2749c3` |
| [PIV-T1-unet-s1](../../configs/experiments/piv_campaign/PIV-T1-unet-s1.yaml) | T1 | IDEAL-A | plateau | 1180 | ep 1030 `dbbcb9597b` | ep 1180 `286efe8ce2` | `b2749c3` |
| [PIV-T1-unet-s2](../../configs/experiments/piv_campaign/PIV-T1-unet-s2.yaml) | T1 | IDEAL-A | plateau | 1010 | ep 620 `97246a6199` | ep 1010 `dc2e03aaf8` | `b2749c3` |
| [PIV-T1-unet-s3](../../configs/experiments/piv_campaign/PIV-T1-unet-s3.yaml) | T1 | IDEAL-A | plateau | 790 | ep 280 `96a5e813b8` | ep 790 `ac79d16175` | `1b3012d` |
| [PIV-T1-unet-s4](../../configs/experiments/piv_campaign/PIV-T1-unet-s4.yaml) | T1 | IDEAL-A | plateau | 850 | ep 400 `460e7ab851` | ep 850 `b9cd0a1d43` | `1b3012d` |
| [PIV-T4-unet-s0](../../configs/experiments/piv_campaign/PIV-T4-unet-s0.yaml) | T4 | PIV-B-in | plateau | 670 | ep 220 `1f02e409e8` | ep 670 `af04f7e1fa` | `1b3012d` |
| [PIV-T4-unet-s1](../../configs/experiments/piv_campaign/PIV-T4-unet-s1.yaml) | T4 | PIV-B-in | plateau | 770 | ep 200 `bc99401ecd` | ep 770 `cad67bcb1b` | `1b3012d` |
| [PIV-T4-unet-s2](../../configs/experiments/piv_campaign/PIV-T4-unet-s2.yaml) | T4 | PIV-B-in | plateau | 770 | ep 200 `39872dc797` | ep 770 `98cea8be55` | `1b3012d` |
| [PIV-T4-unet-s3](../../configs/experiments/piv_campaign/PIV-T4-unet-s3.yaml) | T4 | PIV-B-in | plateau | 750 | ep 180 `688298d40f` | ep 750 `5c654ca187` | `1b3012d` |
| [PIV-T4-unet-s4](../../configs/experiments/piv_campaign/PIV-T4-unet-s4.yaml) | T4 | PIV-B-in | plateau | 690 | ep 120 `684dc9b2e3` | ep 690 `5a72f6845a` | `1b3012d` |
| [PIV-T3-unet-s0](../../configs/experiments/piv_campaign/PIV-T3-unet-s0.yaml) | T3 | IDEAL-B-in | plateau | 750 | ep 180 `b8da8f1940` | ep 750 `a8ad315f24` | `1b3012d` |
| [PIV-T3-unet-s1](../../configs/experiments/piv_campaign/PIV-T3-unet-s1.yaml) | T3 | IDEAL-B-in | plateau | 710 | ep 200 `04619966a6` | ep 710 `6276c758c6` | `1b3012d` |
| [PIV-T3-unet-s2](../../configs/experiments/piv_campaign/PIV-T3-unet-s2.yaml) | T3 | IDEAL-B-in | plateau | 710 | ep 200 `d53403ac02` | ep 710 `e18cad85c3` | `1b3012d` |
| [PIV-T3-unet-s3](../../configs/experiments/piv_campaign/PIV-T3-unet-s3.yaml) | T3 | IDEAL-B-in | plateau | 760 | ep 190 `969311ae62` | ep 760 `c4b759ca72` | `1b3012d` |
| [PIV-T3-unet-s4](../../configs/experiments/piv_campaign/PIV-T3-unet-s4.yaml) | T3 | IDEAL-B-in | plateau | 790 | ep 220 `cfef95db92` | ep 790 `a148f742f3` | `1b3012d` |

Note operative (non scientifiche): T1-s0/s1/s2 sono state estese con lo snapshot ops `b2749c3`; l'`eval_git_sha` è sempre `1b3012d`. PIV-T5-ideal-glu-s0 è stata migrata da pool preemptible a normal e ripresa dal proprio checkpoint ([nota](../../results/piv/campaign/ops_update_2026-12-01T1410_ideal_s0_migration.md)). Ledger per run: [ledger/](../../results/piv/final_package/ledger/); `summary.json`/`run_identity.json`: [runs/](../../results/piv/final_package/runs/).

## 3. Dove trovare cosa

Tutto sotto [results/piv/final_package/package/](../../results/piv/final_package/package/). Indice generato: [INDEX.md](../../results/piv/final_package/package/INDEX.md). **Attenzione:** [STATUS_REPORT.md](../../results/piv/final_package/package/STATUS_REPORT.md) è un audit operativo (stato job/run/valutazioni), non un'analisi dei risultati.

- **Confronti principali (confermativi):** [confirmatory_contrasts.csv](../../results/piv/final_package/package/tables/confirmatory/confirmatory_contrasts.csv), [cell_seed_summary.csv](../../results/piv/final_package/package/tables/confirmatory/cell_seed_summary.csv), [hierarchical_bootstrap_val.csv](../../results/piv/final_package/package/tables/confirmatory/hierarchical_bootstrap_val.csv), [r4_decision_indicators.json](../../results/piv/final_package/package/tables/confirmatory/r4_decision_indicators.json), [per_run_scenario.csv](../../results/piv/final_package/package/tables/confirmatory/per_run_scenario.csv).
- **Per condizione e seed:** [per_condition_light.csv.gz](../../results/piv/final_package/package/tables/confirmatory/per_condition_light.csv.gz) (versione ridotta, §4), [macro_by_replica.csv.gz](../../results/piv/final_package/package/tables/confirmatory/macro_by_replica.csv.gz), [condition_vs_vref.csv](../../results/piv/final_package/package/tables/exploratory/condition_vs_vref.csv).
- **Sensibilità:** [sensitivity_summary.csv](../../results/piv/final_package/package/tables/confirmatory/sensitivity_summary.csv), [rej_node_metrics.csv](../../results/piv/final_package/package/tables/confirmatory/rej_node_metrics.csv), figura [figM5](../../results/piv/final_package/package/figures/main/figM5_sensitivities_forest.png).
- **Trasferimento, posizioni B, ponte T7:** [transfer_matrix_best.csv](../../results/piv/final_package/package/tables/confirmatory/transfer_matrix_best.csv), [transfer_matrix_last.csv](../../results/piv/final_package/package/tables/confirmatory/transfer_matrix_last.csv), [b_positions_and_distance.csv](../../results/piv/final_package/package/tables/confirmatory/b_positions_and_distance.csv), [glu_bridge_t7.csv](../../results/piv/final_package/package/tables/confirmatory/glu_bridge_t7.csv).
- **Figure principali (M1–M8):** [../../results/piv/final_package/package/figures/main/](../../results/piv/final_package/package/figures/main/) — panoramica, contrasti, matrice di trasferimento, posizioni B, forest delle sensibilità, regioni termiche/isoterme, campi rappresentativi a scala comune, best vs last + ponte GLU.
- **Curve di training:** [atlante 01](../../results/piv/final_package/package/figures/atlas/01_training_curves/), dati [train_epoch_curves.csv.gz](../../results/piv/final_package/package/tables/exploratory/train_epoch_curves.csv.gz), [val_eval_curves.csv.gz](../../results/piv/final_package/package/tables/exploratory/val_eval_curves.csv.gz), [training_curves_summary.csv](../../results/piv/final_package/package/tables/exploratory/training_curves_summary.csv).
- **Mappe e casi:** [atlante 04 (mappe spaziali, variabilità inter-seed)](../../results/piv/final_package/package/figures/atlas/04_spatial_maps_and_seed_var/), [atlante 06 (casi studio)](../../results/piv/final_package/package/figures/atlas/06_case_studies/); altre sezioni: 02 distribuzioni/appaiati, 03 per condizione/regione, 05 trasferimento/copertura, 07 calcolo/stato. Tutte in [../../results/piv/final_package/package/figures/atlas/](../../results/piv/final_package/package/figures/atlas/).
- **Provenienza e checksum:** [provenance.json](../../results/piv/final_package/package/provenance.json), [package_manifest.json](../../results/piv/final_package/package/package_manifest.json), [COMPLETE.json](../../results/piv/final_package/package/COMPLETE.json), [SHA256SUMS](../../results/piv/final_package/SHA256SUMS) (file effettivamente pubblicati).

## 4. Fonti, SHA e conversioni

| Elemento | Valore |
|---|---|
| Codice di training/valutazione | `1b3012da4cfc464d2b48284edd25ca3e7a941cb7` (64 checkpoint); T1-s0/1/2 `best`/`last` (6) allenati con `b2749c3`, valutati con `1b3012d`. Il `provenance.json` dichiara `working_tree_clean: false` per il codice di post-processing (nessuna diff disponibile qui) |
| Specifica osservazioni v1.1 | [spec/piv_observation_spec_v1_1.yaml](../../results/piv/final_package/spec/piv_observation_spec_v1_1.yaml), sha256 `607510895c24a324…2d842d2` (verificato) |
| Statistiche di normalizzazione | [spec/train_norm_stats_month2_fit.json](../../results/piv/final_package/spec/train_norm_stats_month2_fit.json), sha256 `678263fb4cb2598350…ac0e` (verificato) |
| Manifest campagna | [ledger/piv_manifest.json](../../results/piv/final_package/ledger/piv_manifest.json), sha256 `4fe4191342399a2a0065e5dbd38c91f4d0b46a743fc4f0c1979b5ed3418d7f1c` (verificato sul cluster) |
| Pacchetto cluster | `/home/bontempi/official_thesis_piv_package/`; manifest interno: 68 file, 67 sha256 verificati; l'unico non coincidente è `slurm/postproc-30791495.out` (log del job che ha scritto il manifest, cresciuto di righe dopo l'hash: effetto atteso) |
| **M00 usato per il ponte T7** | [m00_reference/mission00_glu_baseline_absolute_per_model.csv](../../results/piv/final_package/m00_reference/mission00_glu_baseline_absolute_per_model.csv) (copia di `_ledger/`, riferimento del manifest `mission00_baseline_csv`; confronto in `glu_bridge_t7.csv`, colonne `m00_glu_orig_rmse_*`) |

**Conversione (unica):** `tables/confirmatory/per_condition.csv.gz` originale (51 MB, 169 050 righe × 88 colonne) è troppo grande per Git. Pubblicato [per_condition_light.csv.gz](../../results/piv/final_package/package/tables/confirmatory/per_condition_light.csv.gz): stesse 169 050 righe, 15 colonne (`run_id, checkpoint_kind, eval_config, role, replica, condition, rmse_K, mae_K, bias_K, centered_rmse_K, high_rmse_K, high_iou, jet_rmse_K, peak_abs_error_K, iso1800_sym_dist_mm`), numeri a 5 cifre significative. L'originale resta sul cluster. I link interni di `INDEX.md` a `per_condition.csv.gz` puntano quindi a un file assente.

## 5. Fase 3: checkpoint esistenti (Mese 2) valutati con la stessa pipeline

[results/piv/final_package/phase3_existing_checkpoints/](../../results/piv/final_package/phase3_existing_checkpoints/) — sorgente cluster `/home/bontempi/official_thesis_piv_phase3/`. 12 modelli esistenti (`S7-C149-*`: U-Net/GLU, on/off, seed 0–2; `O-C149-on/off-s0`), solo checkpoint `best`, 234 unità ciascuno, gate di replica vs riferimento S7 superato in tutti i casi (|Δ| massimo 0,0028 K), eval SHA `993e8fe` o `1b3012d` per modello. Per modello: `COMPLETE.json`, `gate.json`, `gate_replay_E0.json`, `provenance.json` (epoca e sha del checkpoint), `setting_costs.csv`, `fields_manifest.json`. **Aggregato aggiunto per il confronto:** [phase3_macro_by_unit.csv](../../results/piv/final_package/phase3_existing_checkpoints/phase3_macro_by_unit.csv) = media sui frame, per modello/config/ruolo/replica, di `rmse_K, mae_K, bias, centered_rmse, high_rmse, high_iou, jet_rmse, peak_abs_error` dai CSV per-frame originali (colonna `mean_mean_signed_error_K` = bias). È una media semplice per frame calcolata in sola lettura; **non** sostituisce le macro del pacchetto e non è stata riconciliata con esse. Log Slurm in `slurm/`.

## 6. Disponibile e mancante

**Consultabile dalla sola repository:** tutte le tabelle e figure del pacchetto (eccetto l'originale `per_condition`), stato/provenienza di 35 run e 70 checkpoint, specifica, manifest, M00, ledger, esiti Fase 3.

**Solo sul cluster (non nel repository):** checkpoint (70 + 12), dataset e immagini PIV, CSV per-frame (`official_thesis_piv_eval/`, `official_thesis_piv_phase3/`, ~15 GB + 4 GB), campi `.npz`/mappe spaziali, `per_condition.csv.gz` completo, log di training completi, curve per run (`curves.csv.gz`, aggregate in `train_epoch_curves.csv.gz`). Non sono disponibili neanche i singoli frame né le diff del codice di post-processing non committato. Il codice dei due SHA è nel repository (`git show 1b3012d`, `993e8fe`, `b2749c3`).

**Verificabile dalla sola repository:** coerenza interna di tabelle/figure e provenienza. **Non verificabile:** ricalcolo delle metriche dai campi, ispezione dei checkpoint, esame per-frame.
