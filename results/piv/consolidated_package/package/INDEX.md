# Missione 02 (PIV virtuale) — Indice del pacchetto di post-processing

- **Stato del pacchetto:** `COMPLETO (pacchetto confermativo)`
- **Manifest:** `/orcd/home/002/bontempi/official_thesis_piv_package_consolidated/piv_manifest_consolidated.json` (sha256 `bee844ca6959aa06...`)
- **Specifica osservazioni:** `configs/observations/piv_observation_spec_v1_1.yaml` (sha256 `607510895c24a324a230e3f96a739daf6507f30c531693ffbc7bb2f0a2d842d2`)
- **Ruoli autorizzati:** `seen_train_eval, val_eval` (TEST rifiutato di default)
- **Run totali / richiesti:** `35` / `35`
- **Stati training:** plateau=34, budget_exhausted=1, incomplete=0, failed=0, missing=0

> **Nota metodologica (roadmap §7.3):** le repliche di rumore (0, 1, 2) non sono campioni indipendenti; l'unità di replica statistica è il seed di training. I run `budget_exhausted` (1200 epoche senza plateau) sono artefatti validi inclusi con marcatore vuoto, **mai** dichiarati convergenti. I risultati su VAL123 sono di sviluppo (VAL è usata per la selezione).

## 1. Stato dei run e provenienza

- [STATUS_REPORT.md](STATUS_REPORT.md) — stato separato di mancanti, falliti, incompleti e `budget_exhausted`
- [run_status_audit.csv](run_status_audit.csv)
- [run_status_summary.json](run_status_summary.json)
- [provenance.json](provenance.json)
- [package_manifest.json](package_manifest.json)

## 2. Analisi CONFERMATIVE (previste da `roadmap_tecnica_piv.md` e `decisione_R1.md`)

### 2.1 Tabelle confermative

- [`tables/confirmatory/b_positions_and_distance.csv`](tables/confirmatory/b_positions_and_distance.csv)
- [`tables/confirmatory/cell_seed_summary.csv`](tables/confirmatory/cell_seed_summary.csv)
- [`tables/confirmatory/confirmatory_contrasts.csv`](tables/confirmatory/confirmatory_contrasts.csv)
- [`tables/confirmatory/glu_bridge_t7.csv`](tables/confirmatory/glu_bridge_t7.csv)
- [`tables/confirmatory/glu_bridge_t7_e0_per_seed.csv`](tables/confirmatory/glu_bridge_t7_e0_per_seed.csv)
- [`tables/confirmatory/hierarchical_bootstrap_val.csv`](tables/confirmatory/hierarchical_bootstrap_val.csv)
- [`tables/confirmatory/macro_by_replica.csv.gz`](tables/confirmatory/macro_by_replica.csv.gz)
- [`tables/confirmatory/per_condition_compact.csv.gz`](tables/confirmatory/per_condition_compact.csv.gz) *(versione compatta a piena precisione float64 con 20 colonne decisive incluse `iso2100_sym_dist_mm`, `iso2100_p95_dist_mm`, `p95_abs_error_K`, `abs_bias_K`; il file completo a 88 colonne `per_condition.csv.gz`, 51 MB, resta archiviato sul cluster in `/home/bontempi/official_thesis_piv_package_consolidated/tables/confirmatory/per_condition.csv.gz`)*
- [`tables/confirmatory/per_run_scenario.csv`](tables/confirmatory/per_run_scenario.csv)
- [`tables/confirmatory/r4_decision_indicators.json`](tables/confirmatory/r4_decision_indicators.json)
- [`tables/confirmatory/rej_node_metrics.csv`](tables/confirmatory/rej_node_metrics.csv)
- [`tables/confirmatory/sensitivity_summary.csv`](tables/confirmatory/sensitivity_summary.csv)
- [`tables/confirmatory/t1_s0_sensitivity.csv`](tables/confirmatory/t1_s0_sensitivity.csv)
- [`tables/confirmatory/transfer_matrix_best.csv`](tables/confirmatory/transfer_matrix_best.csv)
- [`tables/confirmatory/transfer_matrix_last.csv`](tables/confirmatory/transfer_matrix_last.csv)

### 2.2 Figure principali (curate)

- [`figures/main/figM1_campaign_overview_best.png`](figures/main/figM1_campaign_overview_best.png)
- [`figures/main/figM2_confirmatory_contrasts.png`](figures/main/figM2_confirmatory_contrasts.png)
- [`figures/main/figM3_transfer_matrix_best.png`](figures/main/figM3_transfer_matrix_best.png)
- [`figures/main/figM4_b_positions_and_distance.png`](figures/main/figM4_b_positions_and_distance.png)
- [`figures/main/figM5_sensitivities_forest.png`](figures/main/figM5_sensitivities_forest.png)
- [`figures/main/figM6_thermal_regions_and_isotherms.png`](figures/main/figM6_thermal_regions_and_isotherms.png)
- [`figures/main/figM7_representative_fields_common_scale.png`](figures/main/figM7_representative_fields_common_scale.png)
- [`figures/main/figM8_best_vs_last_and_glu_bridge.png`](figures/main/figM8_best_vs_last_and_glu_bridge.png)

## 3. Analisi ESPLORATIVE — Atlante diagnostico

### 3.1 Tabelle diagnostiche e accounting

- [`tables/exploratory/compute_accounting_by_run.csv`](tables/exploratory/compute_accounting_by_run.csv)
- [`tables/exploratory/compute_accounting_jobs.csv`](tables/exploratory/compute_accounting_jobs.csv)
- [`tables/exploratory/compute_accounting_phases.csv`](tables/exploratory/compute_accounting_phases.csv)
- [`tables/exploratory/condition_vs_vref.csv`](tables/exploratory/condition_vs_vref.csv)
- [`tables/exploratory/eval_costs_by_config.csv`](tables/exploratory/eval_costs_by_config.csv)
- [`tables/exploratory/frame_error_quantiles.csv`](tables/exploratory/frame_error_quantiles.csv)
- [`tables/exploratory/paired_frame_deltas.csv.gz`](tables/exploratory/paired_frame_deltas.csv.gz)
- [`tables/exploratory/selected_cases.json`](tables/exploratory/selected_cases.json)
- [`tables/exploratory/train_epoch_curves.csv.gz`](tables/exploratory/train_epoch_curves.csv.gz)
- [`tables/exploratory/training_curves_summary.csv`](tables/exploratory/training_curves_summary.csv)
- [`tables/exploratory/val_eval_curves.csv.gz`](tables/exploratory/val_eval_curves.csv.gz)

### 3.2 Sezioni dell'atlante diagnostico

#### `01_training_curves`
- [`figures/atlas/01_training_curves/atlas_curves_lr_and_best_epoch.png`](figures/atlas/01_training_curves/atlas_curves_lr_and_best_epoch.png)
- [`figures/atlas/01_training_curves/atlas_curves_train_loss.png`](figures/atlas/01_training_curves/atlas_curves_train_loss.png)
- [`figures/atlas/01_training_curves/atlas_curves_val_rmse_by_group.png`](figures/atlas/01_training_curves/atlas_curves_val_rmse_by_group.png)

#### `02_distributions_and_paired`
- [`figures/atlas/02_distributions_and_paired/atlas_frame_error_distributions.png`](figures/atlas/02_distributions_and_paired/atlas_frame_error_distributions.png)
- [`figures/atlas/02_distributions_and_paired/atlas_paired_frame_scatter_piv_vs_ideal.png`](figures/atlas/02_distributions_and_paired/atlas_paired_frame_scatter_piv_vs_ideal.png)
- [`figures/atlas/02_distributions_and_paired/atlas_paired_frame_scatter_unet_vs_glu.png`](figures/atlas/02_distributions_and_paired/atlas_paired_frame_scatter_unet_vs_glu.png)

#### `03_by_condition_and_region`
- [`figures/atlas/03_by_condition_and_region/atlas_region_and_bias_breakdown.png`](figures/atlas/03_by_condition_and_region/atlas_region_and_bias_breakdown.png)
- [`figures/atlas/03_by_condition_and_region/atlas_rmse_by_condition_seen_vs_vref.png`](figures/atlas/03_by_condition_and_region/atlas_rmse_by_condition_seen_vs_vref.png)
- [`figures/atlas/03_by_condition_and_region/atlas_rmse_by_condition_val.png`](figures/atlas/03_by_condition_and_region/atlas_rmse_by_condition_val.png)

#### `04_spatial_maps_and_seed_var`
- [`figures/atlas/04_spatial_maps_and_seed_var/atlas_spatial_interseed_variability.png`](figures/atlas/04_spatial_maps_and_seed_var/atlas_spatial_interseed_variability.png)
- [`figures/atlas/04_spatial_maps_and_seed_var/atlas_spatial_mean_error_maps.png`](figures/atlas/04_spatial_maps_and_seed_var/atlas_spatial_mean_error_maps.png)
- [`figures/atlas/04_spatial_maps_and_seed_var/atlas_spatial_rmse_maps.png`](figures/atlas/04_spatial_maps_and_seed_var/atlas_spatial_rmse_maps.png)

#### `05_transfer_and_coverage`
- [`figures/atlas/05_transfer_and_coverage/atlas_coverage_distance_profiles.png`](figures/atlas/05_transfer_and_coverage/atlas_coverage_distance_profiles.png)
- [`figures/atlas/05_transfer_and_coverage/atlas_rej_flag_vs_sub_nodes.png`](figures/atlas/05_transfer_and_coverage/atlas_rej_flag_vs_sub_nodes.png)
- [`figures/atlas/05_transfer_and_coverage/atlas_transfer_matrix_hot_iou.png`](figures/atlas/05_transfer_and_coverage/atlas_transfer_matrix_hot_iou.png)
- [`figures/atlas/05_transfer_and_coverage/atlas_transfer_matrix_isotherm2100.png`](figures/atlas/05_transfer_and_coverage/atlas_transfer_matrix_isotherm2100.png)
- [`figures/atlas/05_transfer_and_coverage/atlas_transfer_matrix_last.png`](figures/atlas/05_transfer_and_coverage/atlas_transfer_matrix_last.png)

#### `06_case_studies`
- [`figures/atlas/06_case_studies/atlas_rep_val_eval_0NH3_1.05_f1000.png`](figures/atlas/06_case_studies/atlas_rep_val_eval_0NH3_1.05_f1000.png)
- [`figures/atlas/06_case_studies/atlas_rep_val_eval_0NH3_1.05_f400.png`](figures/atlas/06_case_studies/atlas_rep_val_eval_0NH3_1.05_f400.png)
- [`figures/atlas/06_case_studies/atlas_rep_val_eval_20NH3_1.1_f1000.png`](figures/atlas/06_case_studies/atlas_rep_val_eval_20NH3_1.1_f1000.png)
- [`figures/atlas/06_case_studies/atlas_rep_val_eval_20NH3_1.1_f400.png`](figures/atlas/06_case_studies/atlas_rep_val_eval_20NH3_1.1_f400.png)
- [`figures/atlas/06_case_studies/atlas_rep_val_eval_40NH3_0.9_f1000.png`](figures/atlas/06_case_studies/atlas_rep_val_eval_40NH3_0.9_f1000.png)
- [`figures/atlas/06_case_studies/atlas_rep_val_eval_40NH3_0.9_f400.png`](figures/atlas/06_case_studies/atlas_rep_val_eval_40NH3_0.9_f400.png)

#### `07_compute_and_status`
- [`figures/atlas/07_compute_and_status/atlas_compute_gpu_hours_and_preemptions.png`](figures/atlas/07_compute_and_status/atlas_compute_gpu_hours_and_preemptions.png)
- [`figures/atlas/07_compute_and_status/atlas_eval_walltime_by_config.png`](figures/atlas/07_compute_and_status/atlas_eval_walltime_by_config.png)
- [`figures/atlas/07_compute_and_status/atlas_run_status_matrix.png`](figures/atlas/07_compute_and_status/atlas_run_status_matrix.png)

