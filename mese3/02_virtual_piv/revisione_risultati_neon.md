# Revisione indipendente dei risultati — Missione 02 (PIV virtuale)

- **Revisore:** Neon (revisione indipendente, senza lettura di altri pareri)
- **Commit esaminato:** `18ad338ea9f3a2930d83af3e5946da63aa9b0ab5`
- **Branch di revisione:** `mission02/results-review-neon`
- **Data:** 4 dicembre 2026
- **Perimetro verificato:** documentazione di missione ([consegna_risultati.md](consegna_risultati.md), [roadmap_tecnica_piv.md](roadmap_tecnica_piv.md), [decisione_R1.md](decisione_R1.md), [decisione_R2.md](decisione_R2.md), [sintesi_evidenze_modello_piv.md](sintesi_evidenze_modello_piv.md)), specifica congelata ([piv_observation_spec_v1_1.yaml](../../results/piv/final_package/spec/piv_observation_spec_v1_1.yaml)), 35 configurazioni YAML di campagna, codice di osservazione/valutazione/aggregazione, checksum, manifest, ledger, `summary.json`/`run_identity.json` dei 35 run, tabelle confermative ed esplorative, output di Fase 3 e ispezione visiva diretta delle figure principali (`figM1`–`figM8`) e dell'atlante diagnostico (`01`–`07`). **Nessun accesso a TEST; nessuna modifica agli artefatti originali; nessun training o inferenza eseguiti.**

---

## Parte 0 — Sintesi in italiano semplice per Enrico

### Che cosa abbiamo fatto

Nella Missione 02 abbiamo sostituito il vecchio schema artificiale del 5 % di velocità puntuali in punti casuali con osservazioni costruite sul modello di una PIV sperimentale (ispirata al combustore GTMC del DLR): griglia regolare di vettori, media spaziale dovuta alla finestra di interrogazione, errore casuale spazialmente correlato con ampiezza legata alla velocità di ciascuna condizione, ed esclusione della fascia di bordo. Abbiamo studiato due sistemi: **PIV-A** (pieno campo, circa il 95,4 % dei nodi della slice) e **PIV-B** (campo ridotto 30 × 30 mm vicino all'ingresso, circa l'11,1 % dei nodi), affiancati dai rispettivi controlli ideali sugli stessi identici nodi (**IDEAL-A** e **IDEAL-B-in**).

Abbiamo poi:
1. valutato i 12 checkpoint originali del Mese 2 (allenati sul 5 % casuale) su queste nuove osservazioni (**Fase 3**);
2. allenato da zero **35 nuovi modelli** (20 U-Net su 5 seed, 12 GLU su 3 seed, più 3 GLU «ponte» T7 sul vecchio 5 % casuale per controllare l'effetto del batching), valutando sia il checkpoint `best` sia il `last` su 35 configurazioni principali e di sensibilità (in tutto 70 checkpoint) su `val_eval` (3 condizioni non viste, usate però per selezionare `best`) e `seen_train_eval` (20 condizioni viste, frame futuri).

### Che cosa è emerso

1. **Con una PIV a pieno campo (PIV-A) la temperatura istantanea si ricostruisce bene, molto meglio del vecchio 5 % casuale.** Su VAL (`best`), U-Net raggiunge **26,43 ± 0,70 K** di RMSE macro (contro 39,73 K del vecchio 5 % casuale e 24,40 K del controllo ideale IDEAL-A); GLU raggiunge **36,15 ± 0,99 K** (contro 42,73 K del 5 % casuale e 36,65 K di IDEAL-A).
2. **Su questa LES ricampionata, il filtro spaziale PIV pesa quasi zero (+0,04/+0,14 K) e il rumore PIV correlato pesa poco (+0,5/+0,9 K); ciò che domina davvero è la perdita di campo di vista (da A a B).** Ridurre il campo alla finestra 30 × 30 mm all'ingresso fa salire l'errore di **+16,1 K** per U-Net (da 24,4 a 40,5 K su IDEAL; 42,6 K su PIV-B) e di **+11,7 K** per GLU (da 36,7 a 48,4 K su IDEAL; 47,1 K su PIV-B). Nonostante veda solo l'11 % dell'area in una scatola fissa, una rete allenata su PIV-B ricostruisce ancora la temperatura quasi al livello del vecchio 5 % sparso sull'intera slice — ma **solo** perché la grande regione lontana a valle (> 20 mm) è gas combusto caldo e quasi uniforme, facilmente prevedibile da `(NH₃, φ)`, mentre l'errore esplode (81–99 K) subito fuori dai bordi della finestra dove passano i rami freddi del getto.
3. **Il risultato negativo/inatteso più importante è la fragilità estrema alla geometria della maschera.** Tutte le perturbazioni fisiche *a maschera fissa* (rumore indipendente vs correlato, code pesanti, filtro top-hat, σ ±50 %, persino il 10 % di rigetti sostituiti con media 3×3 o 5×5) spostano la RMSE di **meno di 0,4 K**. Al contrario, qualunque cambiamento di *quali nodi* sono osservati (10 % di rigetti espliciti `flag`, fascia di bordo più stretta `SENS-EDGE`, finestra ruotata `SENS-SWAP-B`, spostamento della finestra a `B-down`/`B-off`, o trasferimento `A↔B`) fa crollare le prestazioni di **+10 fino a +380 K**. Le reti allenate su una maschera fissa memorizzano esattamente quella geometria.
4. **U-Net batte nettamente GLU in RMSE globale (−9,7 K su PIV-A, −4,6 K su PIV-B) e sui getti freddi (−43 K), ma non su tutto.** Sulla singola condizione magra `40NH3_0.9`, U-Net ha un bias globale negativo forte (−19,8 K su PIV-A, −32,2 K su PIV-B) che spinge il gas combusto sotto i 2100 K, facendo crollare la IoU della zona calda (0,76 su PIV-A, 0,32 su PIV-B) e peggiorando la distanza dell'isoterma 2100 K rispetto a GLU. Inoltre, su VAL, la U-Net allenata su `IDEAL-A` batte di 1,06 K quella allenata su `PIV-A` anche quando valutata su `PIV-A`: l'analisi per condizione mostra che questo dipende soprattutto da quello stesso bias medio su `40NH3_0.9` (−19,8 vs −17,2 K), non da una peggiore ricostruzione spaziale.
5. **Il ponte di batching GLU (T7) funziona, ma la tabella e la figura del pacchetto sono sbagliate.** Dai `summary.json` originali si verifica che GLU microbatch 1 / accumulo 8 su 5 % casuale (`43,20 ± 3,97 K` VAL) è coerente con GLU batch 8 della Missione 00 (`42,73 ± 1,08 K` VAL). Il pacchetto però non ha valutato T7 su `E0` e quindi `glu_bridge_t7.csv` e `figM8` (destra) confrontano mele con pere (T7 su PIV-A/B contro M00 su E0).

### Giudizio sintetico su risultati e affidabilità

**I numeri principali della campagna (celle T1–T6, contrasti confermativi, sensibilità a maschera fissa, trasferimento e Fase 3 sui 12 modelli sparsi) sono solidi, coerenti e utilizzabili come risultati di sviluppo su VAL.** La catena di aggregazione numerica del pacchetto è matematicamente esatta (ricalcolata fino alla precisione macchina) e i 35 run hanno configurazioni coerenti e identiche inizializzazioni per seed tra celle.

**Tuttavia il pacchetto NON è pronto così com'è per entrare tal quale in tesi o in un articolo**, per cinque motivi precisi:
1. **VAL123 contiene solo 3 condizioni** (senza alcuna fiamma `80NH3`, che sono le più difficili in `seen220` con 51–73 K) ed è già stata usata per selezionare `best` (deriva `last − best` fino a +2,4 K): serve l'apertura controllata e preregistrata di **TEST** prima di affermazioni finali.
2. **Tre difetti concreti del pacchetto di post-processing vanno corretti**: (a) `glu_bridge_t7.csv` e `figM8` destra mancano della valutazione di T7 su `E0`; (b) le tabelle di accounting Slurm sono vuote e `Atlante 07b` mostra solo l'ultimo tentativo Slurm invece delle GPU-h totali (618,0 GPU-h reali dal file `sacct` grezzo); (c) alcune figure chiave (`figM2`, `figM5`, `Atlante 05e`) comprimono gli effetti fisici o mescolano U-Net e GLU senza dirlo.
3. **Mancano U4 e U6 (U-Net dense del Mese 2) dalla Fase 3**, pur previste in `roadmap_tecnica_piv.md` §4.1.
4. **Il post-processing è stato eseguito con `working_tree_clean: false`** senza diff pubblicata (anche se i ricalcoli dalle tabelle coincidono con il codice nel repository).
5. **I limiti fisici sono reali e non aggirabili**: l'effetto quasi nullo del filtro vale su questa LES già liscia (non su una fiamma reale), i rigetti in fiamma non sono calibrati, l'orientamento 2C resta *probabile* e non c'è alcuna validazione sperimentale della temperatura.

---

## Parte 1 — Audit di affidabilità, tracciabilità e coerenza interna

In questa sezione separo esplicitamente **Fatti** (verificati direttamente su file, hash e ricalcoli) da **Interpretazioni** (valutazione dell'impatto sull'affidabilità).

### 1.1 Verifiche eseguite su checksum, configurazioni, codice e run

**Fatti verificati:**

1. **Integrità dei file pubblicati ([SHA256SUMS](../../results/piv/final_package/SHA256SUMS) e [package_manifest.json](../../results/piv/final_package/package/package_manifest.json)):**
   - Tutti i 313 checksum di `results/piv/final_package/SHA256SUMS` passano (`OK` al 100 %).
   - La specifica [piv_observation_spec_v1_1.yaml](../../results/piv/final_package/spec/piv_observation_spec_v1_1.yaml) coincide bit a bit con `configs/observations/piv_observation_spec_v1_1.yaml` (sha256 `607510895c24a324a230e3f96a739daf6507f30c531693ffbc7bb2f0a2d842d2`).
   - Contro `package_manifest.json` (68 file sul cluster): 66/68 coincidono; 1 file è assente intenzionalmente (`tables/confirmatory/per_condition.csv.gz`, sostituito da [per_condition_light.csv.gz](../../results/piv/final_package/package/tables/confirmatory/per_condition_light.csv.gz), generando 1 link rotto in [INDEX.md](../../results/piv/final_package/package/INDEX.md)); 1 file differisce (`slurm/postproc-30791495.out`, 505 byte, sha256 `75f417828f` vs `ad27ed0186`), compatibile con la riga finale `POSTPROC_COMPLETE` scritta dal job dopo il calcolo del manifest. Nessun link rotto in [consegna_risultati.md](consegna_risultati.md) né in [STATUS_REPORT.md](../../results/piv/final_package/package/STATUS_REPORT.md).
2. **Coerenza delle 35 configurazioni YAML (`configs/experiments/piv_campaign/*.yaml`) e dei 35 `run_identity.json` / `summary.json`:**
   - Tutte e 35 le configurazioni hanno lo stesso sha256 registrato in `runs/*/run_identity.json` (0 discrepanze).
   - Ricetta S7 uniforme su tutti i 35 run: `batch_size=8`, `lr=1e-3`, `weight_decay=1e-4`, `grad_clip_norm=1.0`, `n_epochs=1000` (estendibile a 1200), `fp32`, `allow_tf32=false`, `amp=false`, `p_conditioning=true`, `pool_id=C149`, `presentations_per_scientific_epoch=760`, `stats_sha256=678263fb...`. Tutti i 15 run GLU usano `microbatch_size=1` (accumulo a 8); tutti i 20 run U-Net usano `microbatch_size=None` (batch 8 diretto).
   - **Appaiamento dei seed verificato tramite hash dei pesi iniziali:** `init_state_dict_sha256` è identico tra tutte le celle per lo stesso `(family, seed)` (es. U-Net s0 = `18c51863f8` in T1, T2, T3, T4; GLU s0 = `c00c16f6cf` in T5-ideal, T5-piv, T6-ideal, T6-piv, T7). I confronti appaiati per seed sono quindi realmente appaiati a parità di inizializzazione.
   - Coerenza completa (0 errori su 70 righe) tra [run_status_audit.csv](../../results/piv/final_package/package/run_status_audit.csv), [provenance.json](../../results/piv/final_package/package/provenance.json) e `runs/*/summary.json` per `epochs_completed`, `best_val_epoch` e stato (`34 plateau`, `1 budget_exhausted`: `PIV-T1-unet-s0`, con `last = best` a epoca 1200).
3. **Diff degli SHA di codice (`1b3012d`, `b2749c3`, `993e8fe`):**
   - `git diff 1b3012d..b2749c3` (usato per l'estensione di T1-s0/s1/s2) modifica **solo** script operativi Slurm di estensione (`scripts/engaging/piv_extend.sbatch`, `s7_plan.py`, `s7_run_task.sh`, `src/combustion_recon/training/s7_launch.py`, `tests/test_s7_launch_plan.py`) più file di profiling/registro; nessuna riga di codice di modello, osservazione o training loop cambia.
   - `git diff 993e8fe..1b3012d` (usato in parte della Fase 3) tocca **solo** `piv_launch_after_phase3.sbatch` e `piv_submit_campaign.sh`; il codice di valutazione è identico.
   - **Criticità residua confermata:** `provenance.json` riporta `git_sha: 1b3012d` con `working_tree_clean: false` per il post-processing, senza diff pubblicata (in `postproc-30791495.err` il traceback di un `PerformanceWarning` mostra `piv_aggregate.py:157`, coerente con il codice committato sul branch ma non dimostrabile bit a bit sul cluster).
4. **Ricalcolo indipendente dell'intera gerarchia di aggregazione:**
   - `per_condition_light.csv.gz` (169 050 righe) → `macro_by_replica.csv.gz` (14 700 righe): 14 700/14 700 chiavi corrispondenti, **0 discrepanze NaN**. Differenze massime assolute: `rmse_K` `0,00472 K` (p99 `0,00350 K`), `mae_K` `0,00457 K`, `bias_K` `0,00408 K`, `high_iou` `4,90×10⁻⁶`, `jet_rmse_K` `0,0434 K` (sui grandi errori fuori diagonale ~300–600 K), `iso1800_sym_dist_mm` `4,93×10⁻⁴ mm` — interamente spiegabili dall'arrotondamento a 5 cifre significative di `per_condition_light`.
   - `macro_by_replica.csv.gz` → [per_run_scenario.csv](../../results/piv/final_package/package/tables/confirmatory/per_run_scenario.csv) (4 900 righe): `max_abs_diff = 2,27×10⁻¹³` (precisione macchina float64).
   - `per_run_scenario.csv` → [cell_seed_summary.csv](../../results/piv/final_package/package/tables/confirmatory/cell_seed_summary.csv) (1 260 righe): `max_abs_diff = 5,68×10⁻¹⁴` su medie, `3,38×10⁻¹⁴` su deviazioni standard, `0` su min/max.
   - `per_run_scenario.csv` → [confirmatory_contrasts.csv](../../results/piv/final_package/package/tables/confirmatory/confirmatory_contrasts.csv) (96 righe): `max_abs_diff = 5,68×10⁻¹⁴`.
   - `cell_seed_summary.csv` → [r4_decision_indicators.json](../../results/piv/final_package/package/tables/confirmatory/r4_decision_indicators.json): corrispondenza esatta su tutti gli indicatori (`D_REJ`, `D_kern_train_T10`, `D_mix`).

### 1.2 Problemi ulteriori scoperti dalla revisione (oltre alle attenzioni note)

| # | Problema rilevato | Evidenza precisa | Impatto scientifico / operativo |
|---|---|---|---|
| **N1** | **Il ponte GLU T7 non è stato valutato su `E0` nel pacchetto; `glu_bridge_t7.csv` e `figM8` (destra) confrontano configurazioni incompatibili** | In [per_run_scenario.csv](../../results/piv/final_package/package/tables/confirmatory/per_run_scenario.csv) i 35 `eval_config` non includono `E0` (5 % siti storici). In `piv_aggregate.py` (§`compute_glu_bridge_table`, righe 686–698), il riferimento Missione 00 `m00_glu_orig` (valutato su `R0 = E0`, 42,73 K VAL / 50,07 K seen) viene sottratto a **tutte** le 35 configurazioni PIV di T7 (`IDEAL-A` 45,09 K, `PIV-A` 45,39 K, fino a `PIV-B-down` 279,35 K). In [figM8_best_vs_last_and_glu_bridge.png](../../results/piv/final_package/package/figures/main/figM8_best_vs_last_and_glu_bridge.png) il pannello destro traccia tutte le 70 righe con etichette sovrapposte e illeggibili. | **Alto per il pacchetto/tesi**, ma **recuperabile per la scienza**: i `runs/PIV-T7-glu-s{0,1,2}/summary.json` (selezione su `E0`) e il confronto incrociato con Fase 3 su `IDEAL-A`/`PIV-A` chiudono comunque il controllo di batching (§2.6). |
| **N2** | **Riconciliazione di `phase3_macro_by_unit.csv` verificata numericamente (risolve il dubbio noto)** | Su `E0`, per tutti i 12 modelli × 3 repliche × 2 ruoli (72 unità), lo scarto fra [phase3_macro_by_unit.csv](../../results/piv/final_package/phase3_existing_checkpoints/phase3_macro_by_unit.csv) (`mean_rmse_K`, media semplice sui frame) e `gate_replay_E0.json` (`r0_macro_rmse_K`, macro uniforme per condizione) è al massimo **`4,99×10⁻⁵ K`** su `seen_train_eval` e **`4,84×10⁻⁵ K`** su `val_eval` (puro arrotondamento alla 4ª cifra decimale). Motivo: entrambi i ruoli sono perfettamente bilanciati (`20 × 11 = 220` frame in `seen`; `3 × 41 = 123` frame in `val`), e nei casi diagonali `n_omega_high_empty = 0`. | **Positivo:** rende `phase3_macro_by_unit.csv` **matematicamente comparabile** alla macro della campagna su tutte le metriche prive di NaN (RMSE, MAE, bias, cRMSE, jet, picco; e su `high_rmse`/`high_iou` dove non vi siano frame vuoti). |
| **N3** | **Assenza di `U4` e `U6` (U-Net dense del Mese 2) nella Fase 3** | La [roadmap_tecnica_piv.md](roadmap_tecnica_piv.md) (§4.1–4.2, §7.2) prevedeva esplicitamente la valutazione di `U4` (`p_on`) e `U6` (`p_off`) su `E3`, `E4*`, `E5*` come ancoraggio al Mese 2. In [phase3_existing_checkpoints/](../../results/piv/final_package/phase3_existing_checkpoints/) sono presenti solo i 12 modelli sparsi al 5 % (`O-C149-*`, `S7-C149-*`). | **Medio:** manca il ponte diretto con la U-Net densa del Mese 2 priva di canale di maschera (`IDEAL-full` di T1 dà 24,28 K VAL / 31,78 K seen, ma senza il riferimento U4 nella stessa pipeline). |
| **N4** | **Accounting Slurm rotto nel manifest e `Atlante 07b` fuorviante** | [piv_manifest.json](../../results/piv/final_package/ledger/piv_manifest.json) non contiene la chiave `slurm_accounting` (`None`). Di conseguenza `piv_accounting.py` produce [compute_accounting_jobs.csv](../../results/piv/final_package/package/tables/exploratory/compute_accounting_jobs.csv) e [compute_accounting_phases.csv](../../results/piv/final_package/package/tables/exploratory/compute_accounting_phases.csv) vuoti (1 byte), lascia vuote le colonne `sacct_*` in [compute_accounting_by_run.csv](../../results/piv/final_package/package/tables/exploratory/compute_accounting_by_run.csv), e [atlas_compute_gpu_hours_and_preemptions.png](../../results/piv/final_package/package/figures/atlas/07_compute_and_status/atlas_compute_gpu_hours_and_preemptions.png) ripiega su `summary.json["elapsed_s"]`, che misura **solo l'ultimo tentativo Slurm** (es. `PIV-T6-piv-glu-s1` appare ~0 h, `T1-unet-s0/s1/s2` ~0,2 h, mentre `T5-ideal-glu-s1` 38 h). Parsando direttamente il file grezzo [sacct_2026-11-28_2026-12-03.psv](../../results/piv/final_package/package/accounting_raw/sacct_2026-11-28_2026-12-03.psv) (255 record job di primo livello) si ricostruiscono **617,99 GPU-h totali** e **43 preemption** (`piv_train_normal`: 283,47 GPU-h; `piv_train_preempt`: 238,31 GPU-h; migrazione `T5-ideal-glu-s0`: 36,33 GPU-h; valutazioni/estensioni/Fase 3: ~60 GPU-h). | **Operativo (non invalida la scienza):** va rigenerato l'accounting prima di citare costi computazionali in tesi. |
| **N5** | **Difetti grafici in figure principali e dell'atlante rilevati con ispezione visiva** | (a) [figM2](../../results/piv/final_package/package/figures/main/figM2_confirmatory_contrasts.png) e [figM5](../../results/piv/final_package/package/figures/main/figM5_sensitivities_forest.png): scala x lineare fino a `+400/+440 K` (dominata da C8–C11 e da `SENS-EDGE/SWAP-B-in` GLU), che schiaccia tutti gli effetti fisici principali (`−3,7`…`+16 K`) rendendo illeggibile la banda `±1 std` e sovrapponendo i segni «−» ai marcatori rossi in `figM2`; (b) [figM3](../../results/piv/final_package/package/figures/main/figM3_transfer_matrix_best.png): testo scuro su sfondo viola scuro (celle > 400 K poco leggibili); (c) [atlas_rej_flag_vs_sub_nodes.png](../../results/piv/final_package/package/figures/atlas/05_transfer_and_coverage/atlas_rej_flag_vs_sub_nodes.png): **media insieme U-Net e GLU in un'unica barra (~31,4 K)** senza separare le famiglie né dichiararlo nel titolo; (d) [atlas_paired_frame_scatter_unet_vs_glu.png](../../results/piv/final_package/package/figures/atlas/02_distributions_and_paired/atlas_paired_frame_scatter_unet_vs_glu.png): sovrapposizione titolo/sottotitoli; (e) [atlas_region_and_bias_breakdown.png](../../results/piv/final_package/package/figures/atlas/03_by_condition_and_region/atlas_region_and_bias_breakdown.png): etichetta y «`|Bias| medio firmato`» imprecisa (è `abs_bias_K`, media del valore assoluto del bias per frame). | **Medio per la comunicazione:** le tabelle numeriche sottostanti sono corrette, ma `figM2`, `figM5`, `figM8` (destra), `Atlante 05e` e `Atlante 07b` vanno rifatte prima di ogni pubblicazione. |

### 1.3 Verifica d'impatto di `PIV-T1-unet-s0` (`budget_exhausted`)

**Fatti:** In [atlas_curves_val_rmse_by_group.png](../../results/piv/final_package/package/figures/atlas/01_training_curves/atlas_curves_val_rmse_by_group.png), la curva VAL di `PIV-T1-unet-s0` (tratteggiata) è sostanzialmente piatta da epoca ~400 a epoca 1200 attorno a `25,6 K` (miglioramento microscopico `25,585 → 25,568 K` a epoca 1200, con `lr = 10⁻⁵`, `early_stop_bad_evals = 8`). È il peggior seed di T1 su VAL (`25,57 K`, pari a `s4 = 25,58 K`, contro `s1 = 23,02`, `s2 = 23,39`, `s3 = 24,43 K`). Ricalcolando tutti i contrasti di T1 su VAL (`best`) **escludendo `s0`** (n = 4):
- T1 su IDEAL-A: `24,40 ± 1,19 K` (5 seed) → `24,11 ± 1,15 K` (4 seed, Δ = −0,29 K).
- `C1` (PIV-A − IDEAL-A): `+2,04 ± 1,24 K` → `+2,27 ± 1,29 K` (resta `> ctrlSD`).
- `C2` (T2 su PIV-A − T1 su PIV-A): `+1,06 ± 1,16 K` (`> ctrlSD = False`, soglia `1,10 K`) → **`+1,25 ± 1,24 K` (`> ctrlSD = True`)**.
- `C3` (solo filtro): `+0,04` → `+0,05 K`; `C4` (solo rumore): `+0,93` → `+0,97 K`; `C5` (copertura B − A): `+16,13` → `+15,58 K`.

**Interpretazione:** `PIV-T1-unet-s0` non distorce né sovrastima alcun vantaggio di IDEAL-A; al contrario, escluderlo rafforza leggermente il divario tra T1 e T2 su VAL. Resta corretto etichettarlo come `budget_exhausted` e non convergente.

### 1.4 Classificazione finale dell'affidabilità

| Livello | Elementi | Motivazione sintetica |
|---|---|---|
| **Utilizzabili (come risultati di sviluppo su VAL123 e diagnostica su seen220)** | Aggregazioni `macro_by_replica`, `per_run_scenario`, `cell_seed_summary`, `confirmatory_contrasts`, `sensitivity_summary`, `b_positions_and_distance`, `rej_node_metrics`, `transfer_matrix_*`, `condition_vs_vref`, `frame_error_quantiles`, `paired_frame_deltas`; risultati T1–T6 su VAL e seen; confronto Fase 3 sui 12 modelli sparsi (`phase3_macro_by_unit.csv`, riconciliato su E0 entro `5×10⁻⁵ K`); verdetto ponte T7 recuperato da `summary.json` + Fase 3 (`IDEAL-A`/`PIV-A`). | Ricalcolati indipendentemente a precisione macchina; 35/35 configurazioni e hash di inizializzazione coerenti; diff `1b3012d..b2749c3` e `993e8fe..1b3012d` puramente operativi; `SHA256SUMS` 100 % verificati. |
| **Utilizzabili con cautela** | (1) Confronti su `val_eval` (`best` vs `last`, bias su `40NH3_0.9`, ordinamento T1 vs T2 su PIV-A e U-Net vs GLU su `high_iou`/`iso2100`); (2) indicatori automatici [r4_decision_indicators.json](../../results/piv/final_package/package/tables/confirmatory/r4_decision_indicators.json) (`D_REJ`, `D_mix`, `D_kern_train`); (3) sensibilità che cambiano la maschera (`SENS-EDGE`, `SENS-SWAP`, `SENS-W1.9`, `SENS-REJ-*-flag`); (4) `hierarchical_bootstrap_val.csv`; (5) figure `figM2`, `figM3`, `figM5`. | (1) VAL ha solo 3 condizioni (nessuna `80NH3`) ed è usata per la selezione; (2) `D_REJ` scatta solo su `*-flag` per OOD globale di maschera, non su `*-sub`; (3) misurano fragilità a maschera fissa, non sensibilità fisica dopo ri-training; (4) `n_seeds = 3/5` e 3 condizioni fisse (bootstrap solo descrittivo); (5) problemi di scala/leggibilità. |
| **Non ancora sostenuti o non verificabili dal repository** | (1) Qualunque conclusione su generalizzazione finale (**TEST mai aperto**); (2) [glu_bridge_t7.csv](../../results/piv/final_package/package/tables/confirmatory/glu_bridge_t7.csv) colonne `t7_minus_m00_orig_K` e [figM8](../../results/piv/final_package/package/figures/main/figM8_best_vs_last_and_glu_bridge.png) pannello destro; (3) [compute_accounting_jobs.csv](../../results/piv/final_package/package/tables/exploratory/compute_accounting_jobs.csv), [compute_accounting_phases.csv](../../results/piv/final_package/package/tables/exploratory/compute_accounting_phases.csv) e [atlas_compute_gpu_hours_and_preemptions.png](../../results/piv/final_package/package/figures/atlas/07_compute_and_status/atlas_compute_gpu_hours_and_preemptions.png); (4) [atlas_rej_flag_vs_sub_nodes.png](../../results/piv/final_package/package/figures/atlas/05_transfer_and_coverage/atlas_rej_flag_vs_sub_nodes.png) (mescola U-Net e GLU); (5) confronto con `U4`/`U6` dense del Mese 2 (assenti); (6) ricalcolo metriche dai campi `.npz`, ispezione pesi dei checkpoint, CSV per-frame completi e diff esatta del post-processing (`working_tree_clean=false`, tutto solo sul cluster); (7) trasferibilità fisica dell'effetto del filtro a una fiamma reale e validazione sperimentale della temperatura. | Omissioni/bug verificati nei file del pacchetto, oppure artefatti fisicamente non presenti nel repository, oppure limiti intrinseci dello studio su LES. |

---

## Parte 2 — Analisi scientifica dei risultati

### 2.1 Ricostruzione di T nei casi PIV-A e PIV-B e confronto con i controlli ideali

**Fatti** (da [cell_seed_summary.csv](../../results/piv/final_package/package/tables/confirmatory/cell_seed_summary.csv), [confirmatory_contrasts.csv](../../results/piv/final_package/package/tables/confirmatory/confirmatory_contrasts.csv), [hierarchical_bootstrap_val.csv](../../results/piv/final_package/package/tables/confirmatory/hierarchical_bootstrap_val.csv), [figM1](../../results/piv/final_package/package/figures/main/figM1_campaign_overview_best.png) e [figM2](../../results/piv/final_package/package/figures/main/figM2_confirmatory_contrasts.png)):

#### Tabella A — Prestazioni principali (`best` e `last`) su VAL123 (3 condizioni) e seen220 (20 condizioni)

| Famiglia | Training → Eval | VAL `best` RMSE (K) `[min, max]` | VAL Boot95 (K) | VAL `last` (K) | VAL MAE / Bias / cRMSE (K) | `seen220` `best` (K) | `seen220` `last` (K) |
|---|---|---:|---:|---:|---:|---:|---:|
| U-Net (n=5) | `IDEAL-A → IDEAL-A` | **24,40 ± 1,19** `[23,02; 25,58]` | `[23,30; 25,40]` | 24,77 ± 1,29 | 15,06 / −4,11 / 21,26 | 29,86 ± 0,59 | 30,10 ± 0,48 |
| U-Net (n=5) | `IDEAL-A → FILT-A` | 24,44 ± 1,19 `[23,06; 25,64]` | `[23,24; 25,73]` | 24,81 ± 1,29 | 15,07 / −4,10 / 21,30 | 29,88 ± 0,59 | 30,11 ± 0,49 |
| U-Net (n=5) | `IDEAL-A → PIV-A` | 25,37 ± 1,10 `[24,08; 26,52]` | `[24,23; 26,38]` | 25,74 ± 1,23 | 15,46 / −4,21 / 22,38 | 31,69 ± 0,59 | 31,99 ± 0,48 |
| U-Net (n=5) | **`PIV-A → PIV-A`** | **26,43 ± 0,70** `[25,61; 27,48]` | `[25,47; 27,38]` | 27,15 ± 0,77 | 16,38 / −4,95 / 22,66 | **31,20 ± 0,73** | 31,44 ± 0,05 |
| U-Net (n=5) | `IDEAL-B → IDEAL-B-in` | **40,52 ± 1,88** `[39,28; 43,86]` | `[38,75; 42,76]` | 41,86 ± 1,81 | 23,32 / −6,51 / 35,46 | 55,92 ± 0,93 | 55,23 ± 0,34 |
| U-Net (n=5) | `IDEAL-B → PIV-B-in` | 41,25 ± 1,80 `[40,00; 44,42]` | `[39,47; 43,31]` | 42,73 ± 1,78 | 23,62 / −6,65 / 36,25 | 57,21 ± 0,92 | 56,91 ± 0,45 |
| U-Net (n=5) | **`PIV-B → PIV-B-in`** | **42,56 ± 2,20** `[40,74; 46,01]` | `[40,36; 44,74]` | 44,96 ± 1,81 | 24,44 / −8,14 / 36,52 | **57,39 ± 1,33** | 55,80 ± 0,22 |
| GLU (n=3) | `IDEAL-A → IDEAL-A` | **36,65 ± 2,80** `[33,83; 39,43]` | `[33,87; 40,03]` | 37,51 ± 2,80 | 17,58 / +1,94 / 35,42 | 42,81 ± 3,08 | 42,56 ± 3,27 |
| GLU (n=3) | `IDEAL-A → FILT-A` | 36,79 ± 2,84 `[33,92; 39,59]` | `[34,30; 39,63]` | 37,64 ± 2,83 | 17,62 / +1,96 / 35,55 | 42,87 ± 3,03 | 42,62 ± 3,23 |
| GLU (n=3) | `IDEAL-A → PIV-A` | 37,28 ± 2,78 `[34,43; 39,98]` | `[34,44; 40,06]` | 38,17 ± 2,75 | 17,79 / +2,13 / 36,05 | 43,58 ± 3,10 | 43,48 ± 3,32 |
| GLU (n=3) | **`PIV-A → PIV-A`** | **36,15 ± 0,99** `[35,15; 37,13]` | `[34,35; 37,86]` | 37,51 ± 1,23 | 17,66 / +0,25 / 34,84 | **42,26 ± 1,98** | 41,37 ± 2,44 |
| GLU (n=3) | `IDEAL-B → IDEAL-B-in` | **48,38 ± 0,18** `[48,19; 48,52]` | `[46,21; 50,28]` | 50,26 ± 1,04 | 25,46 / +2,46 / 45,69 | 66,06 ± 1,44 | 67,41 ± 1,01 |
| GLU (n=3) | `IDEAL-B → PIV-B-in` | 49,11 ± 0,30 `[48,93; 49,45]` | `[47,03; 51,11]` | 51,11 ± 1,27 | 25,60 / +2,93 / 46,52 | 67,02 ± 1,25 | 68,80 ± 0,89 |
| GLU (n=3) | **`PIV-B → PIV-B-in`** | **47,11 ± 1,57** `[45,82; 48,86]` | `[44,80; 49,30]` | 48,95 ± 3,49 | 23,09 / +2,54 / 45,71 | **67,60 ± 5,15** | 64,51 ± 0,80 |

#### Tabella B — Contrasti confermativi appaiati per seed (`best`, da `confirmatory_contrasts.csv`)

| ID | Contrasto | U-Net VAL Δ (K) (`>SD`) | GLU VAL Δ (K) (`>SD`) | U-Net seen Δ (K) (`>SD`) | GLU seen Δ (K) (`>SD`) |
|---|---|---:|---:|---:|---:|
| `C1` | Perdita PIV-A (`T2/PIV-A − T1/IDEAL-A`) | **+2,04 ± 1,24** (`Sì`) | −0,51 ± 1,81 (`No`) | **+1,34 ± 0,71** (`Sì`) | −0,55 ± 1,10 (`No`) |
| `C2` | Training coerente PIV-A (`T2/PIV-A − T1/PIV-A`) | +1,06 ± 1,16 (`No`*) | −1,13 ± 1,79 (`No`) | −0,49 ± 0,72 (`No`) | −1,32 ± 1,12 (`No`) |
| `C3` | Solo filtro su `IDEAL-A` (`FILT-A − IDEAL-A`) | +0,04 ± 0,02 (`No`) | +0,14 ± 0,04 (`No`) | +0,02 ± 0,01 (`No`) | +0,05 ± 0,06 (`No`) |
| `C4` | Solo rumore su `IDEAL-A` (`PIV-A − FILT-A`) | +0,93 ± 0,10 (`No`) | +0,49 ± 0,09 (`No`) | **+1,81 ± 0,04** (`Sì`) | +0,71 ± 0,09 (`No`) |
| `C5` | Perdita da sola copertura (`IDEAL-B − IDEAL-A`) | **+16,13 ± 1,44** (`Sì`) | **+11,73 ± 2,77** (`Sì`) | **+26,06 ± 1,08** (`Sì`) | **+23,25 ± 3,58** (`Sì`) |
| `C6` | Perdita PIV-B (`T4/PIV-B − T3/IDEAL-B`) | **+2,03 ± 0,87** (`Sì`) | **−1,27 ± 1,58** (`Sì`) | **+1,48 ± 1,63** (`Sì`) | **+1,53 ± 3,99** (`Sì`) |
| `C7` | Training coerente PIV-B (`T4/PIV-B − T3/PIV-B`) | +1,31 ± 0,78 (`No`) | **−2,00 ± 1,68** (`Sì`) | +0,19 ± 1,62 (`No`) | +0,58 ± 4,03 (`No`) |
| `C8` | Trasferimento posizione `B-down − B-in` | **+315,30 ± 19,28** (`Sì`) | **+293,07 ± 8,17** (`Sì`) | **+318,37 ± 13,86** (`Sì`) | **+290,51 ± 13,41** (`Sì`) |
| `C9` | Trasferimento posizione `B-off − B-in` | **+233,90 ± 8,78** (`Sì`) | **+230,94 ± 11,26** (`Sì`) | **+234,90 ± 9,51** (`Sì`) | **+229,70 ± 21,11** (`Sì`) |
| `C10` | Trasferimento `A → B-in` | **+141,44 ± 8,10** (`Sì`) | **+363,77 ± 29,68** (`Sì`) | **+146,69 ± 7,59** (`Sì`) | **+335,80 ± 22,01** (`Sì`) |
| `C11` | Trasferimento `B → A` | **+118,44 ± 17,72** (`Sì`) | **+281,72 ± 47,41** (`Sì`) | **+137,74 ± 10,51** (`Sì`) | **+304,75 ± 59,97** (`Sì`) |
| `C12` | Fascia di bordo A (`IDEAL-A − IDEAL-full`) | +0,12 ± 0,30 (`No`) | −3,65 ± 2,53 (`No`) | **−1,92 ± 0,16** (`Sì`) | −4,66 ± 2,71 (`No`) |

*\*Nota: su `C2` U-Net VAL, escludendo `T1-unet-s0` (`budget_exhausted`) il contrasto sale a `+1,25 ± 1,24 K` (`> ctrlSD = True`), e su `last` vale `+1,42 ± 0,74 K` (`> ctrlSD = True`).*

**Interpretazioni:**
1. **Gerarchia netta degli effetti di misura (su questa LES):**
   - **Filtro spaziale (C3):** essenzialmente nullo (`+0,04 K` U-Net, `+0,14 K` GLU su VAL; `+0,02/+0,05 K` su seen). Coerente con F1.2/R2: la LES esportata è già liscia alla scala di 1,3 mm.
   - **Errore correlato PIV (C4):** modesto e molto riproducibile tra seed (`+0,93 ± 0,10 K` U-Net VAL, `+1,81 ± 0,04 K` U-Net seen; `+0,49 ± 0,09 K` GLU VAL, `+0,71 ± 0,09 K` GLU seen).
   - **Perdita complessiva PIV vs IDEAL a parità di campo (C1 e C6):** piccola ma reale per U-Net (`+2,04 K` [+8,5 %] in A e `+2,03 K` [+5,0 %] in B su VAL; `+1,34/+1,48 K` su seen; PIV-A peggiore di IDEAL-A sull'87,8 % dei 123 frame VAL in `paired_frame_deltas.csv.gz`). Per GLU è entro la dispersione tra seed o leggermente negativa su VAL (`−0,51 K` in A, `−1,27 K` in B), dove il rumore in training sembra ridurre leggermente la varianza tra seed in A (`2,80 → 0,99 K`).
   - **Riduzione del campo di vista A → B-in (C5):** è **di gran lunga il fattore fisico dominante** (`+16,13 K` [+66 %] U-Net VAL / `+26,06 K` [+87 %] seen; `+11,73 K` [+33 %] GLU VAL / `+23,25 K` [+55 %] seen), circa 8–18 volte più grande dell'effetto di filtro+rumore.
2. **Perché in U-Net il training coerente su PIV (`C2` e `C7`) NON batte il controllo `IDEAL` su VAL?**
   - **Fatto:** su VAL (`best`), T1 (`IDEAL-A`) valutato su `PIV-A` ottiene `25,37 K` contro `26,43 K` di T2 (`PIV-A`), e T3 (`IDEAL-B`) su `PIV-B-in` ottiene `41,25 K` contro `42,56 K` di T4 (`PIV-B`, 5/5 seed con Δ > 0). Invece su `seen220`, T2 batte T1 su `PIV-A` (`31,20` vs `31,69 K`, Δ = −0,49 K) e su `40NH3_0.9` T2 ha persino **cRMSE leggermente migliore** di T1 (`14,18` vs `14,42 K`), ma un bias globale più negativo (`−19,82` vs `−17,19 K`) che fa salire la RMSE di `+2,03 K` solo su quella condizione (§2.3).
   - **Ipotesi:** T2 converge e si ferma molto prima di T1 (`best_epoch` 200–410 vs 280–1200) e il rumore PIV in training modifica leggermente l'interpolazione del condizionamento parametrico `(NH₃, φ)` sulle sole 3 condizioni VAL (soprattutto `40NH3_0.9`), generando un offset globale ~2 K che maschera il lieve vantaggio di robustezza spaziale osservato su `seen220` (`−0,49 K`). Con soli 3 casi VAL non è possibile concludere che «allenare su IDEAL sia meglio che allenare su PIV».
3. **Dipendenza dalle condizioni operative (`condition_vs_vref.csv`, [Atlante 03b](../../results/piv/final_package/package/figures/atlas/03_by_condition_and_region/atlas_rmse_by_condition_seen_vs_vref.png)):**
   - Su `seen220`, l'errore varia di **un fattore ~10× tra condizioni**: da `6,81 K` (`0NH3_1.0`) a `73,49 K` (`80NH3_1.15`) per U-Net PIV-A (e `10,66` → `89,29 K` per GLU PIV-A).
   - La RMSE assoluta **non** è guidata da `v_ref` / `σ_u` (`r = −0,244`): le fiamme più difficili sono quelle ad **alto NH₃ e ricche** (`80NH3_1.15/1.2/1.05/0.9`: 51–73 K, pur avendo `σ_u` bassi `0,46–0,57 m/s`), mentre `0NH3_0.85` ha il massimo `σ_u = 0,88 m/s` ma RMSE solo `20,90 K`.
   - Lo scarto differenziale `Δ(PIV-A − IDEAL-A)` ha invece una correlazione positiva moderata con `v_ref` (`r = +0,340`), toccando i picchi su `0NH3_1.25` (`+4,27 K`, `σ_u = 0,76 m/s`), `0NH3_1.2` (`+3,07 K`, `σ_u = 0,78 m/s`) e `80NH3_1.15` (`+4,30 K`).
   - **Nota cruciale di split:** `val_eval` **non contiene alcuna condizione `80NH3`**, motivo principale per cui la RMSE macro su VAL (`26,4 K`) è più bassa di quella su `seen220` (`31,2 K`).

### 2.2 U-Net vs GLU, dispersione fra seed, stabilità `best` vs `last`

**Fatti:**
- **Divario globale e code per frame** ([frame_error_quantiles.csv](../../results/piv/final_package/package/tables/exploratory/frame_error_quantiles.csv), [Atlante 02a](../../results/piv/final_package/package/figures/atlas/02_distributions_and_paired/atlas_frame_error_distributions.png), [Atlante 02c](../../results/piv/final_package/package/figures/atlas/02_distributions_and_paired/atlas_paired_frame_scatter_unet_vs_glu.png)):
  - Su `PIV-A` VAL, U-Net batte GLU in media di **−9,71 K** (mediana per frame `−10,23 K`, p95 frame `40,15` vs `62,86 K`, p99 `45,68` vs `76,90 K`, IQR `6,94` vs `20,20 K`). Su `seen220` il divario è **−11,06 K** (`31,20` vs `42,26 K`).
  - Su `PIV-B` VAL, il divario si riduce a **−4,55 K** (mediana `−7,41 K`, p95 `60,80` vs `77,57 K`), ma torna ampio su `seen220` (**−10,21 K**: `57,39` vs `67,60 K` `best`; `55,80` vs `64,51 K` `last`).
  - Su `paired_frame_deltas.csv.gz` VAL, U-Net vince sul **69,9 %** dei frame in PIV-A e sul **65,9 %** in PIV-B; perde quasi esclusivamente sul cluster `40NH3_0.9` (ben visibile in `Atlante 02c` sopra la diagonale).
- **Dispersione tra seed vs varianza tra repliche di rumore:**
  - La dispersione tra le 3 repliche di rumore di uno stesso seed è minuscola (`rmse_K_replica_std` = `0,016–0,161 K`, circa 10–30 volte inferiore alla deviazione standard tra seed `0,70–2,80 K` su VAL e fino a `5,15 K` in `GLU PIV-B seen`). Ciò conferma la regola della roadmap: le repliche di rumore non sono campioni indipendenti; conta il seed di training.
  - Con soli `n = 3` seed per GLU, la stima della dispersione è molto rumorosa: `GLU IDEAL-B` ha `sd = 0,18 K` su VAL (tutti e 3 i seed tra 48,19 e 48,52 K), mentre `GLU IDEAL-A` ha `sd = 2,80 K` (`33,83–39,43 K`) e `GLU PIV-B` su `seen220` ha `sd = 5,15 K` per colpa di `s2` (`best_epoch = 150`, `seen = 73,54 K`, poi sceso a `64,51 K` al `last`!).
  - Anche in U-Net `B`, `s0` converge su un plateau ~3–4 K peggiore di `s1–s4` (`IDEAL-B`: `s0 = 43,86` vs `s1–s4 = 39,28–39,92 K`; `PIV-B`: `s0 = 46,01` vs `40,74–43,33 K`).
- **Stabilità `best` vs `last`** ([figM8](../../results/piv/final_package/package/figures/main/figM8_best_vs_last_and_glu_bridge.png) sinistra, [Atlante 01b](../../results/piv/final_package/package/figures/atlas/01_training_curves/atlas_curves_val_rmse_by_group.png)):
  - Su VAL, `last` è leggermente peggiore di `best` in tutte le 8 celle (`+0,37` a `+2,40 K`), coerentemente con un lieve ottimismo da selezione su 3 condizioni.
  - Su `seen220`, `last` è invece **migliore** di `best` in 6 celle su 8 (soprattutto in B: U-Net PIV-B `57,39 ± 1,33 → 55,80 ± 0,22 K`; GLU PIV-B `67,60 ± 5,15 → 64,51 ± 0,80 K`), con crollo della dispersione tra seed.
- **Costo computazionale** (`results/piv/campaign/profiling/*/profile.json` e [Atlante 07c](../../results/piv/final_package/package/figures/atlas/07_compute_and_status/atlas_eval_walltime_by_config.png)):
  - Su PIV-A (15 624 token), GLU richiede **21,7× più tempo di training** (989 s vs 45,5 s per 3 epoche su L40S) e **25,7× più VRAM** (14,58 GB vs 0,57 GB) rispetto a U-Net, ottenendo però ~10 K di RMSE globale in più.

**Interpretazione architetturale:** In `configs/models/glu_minimal.yaml`, GLU comprime tutti i 15 624 token in ingresso in **64 token latenti** di dimensione 32 (`All_dim=32`) e decodifica ogni pixel usando solo i **`top_k = 16` sensori più vicini**. Questo collo di bottiglia spiega sia la perdita di dettaglio fine nei getti freddi (`Atlante 06 20NH3_1.1_f400`, dove GLU PIV-A manca il lobo freddo inferiore quasi come U-Net PIV-B) sia l'elevata variabilità locale fra seed lungo il fronte di fiamma (`Atlante 04c`).

### 2.3 Regioni termiche, isoterme e ricostruzione fuori dal campo osservato

**Fatti** (da [per_condition_light.csv.gz](../../results/piv/final_package/package/tables/confirmatory/per_condition_light.csv.gz), [b_positions_and_distance.csv](../../results/piv/final_package/package/tables/confirmatory/b_positions_and_distance.csv), [figM4](../../results/piv/final_package/package/figures/main/figM4_b_positions_and_distance.png), [figM6](../../results/piv/final_package/package/figures/main/figM6_thermal_regions_and_isotherms.png), [figM7](../../results/piv/final_package/package/figures/main/figM7_representative_fields_common_scale.png), [Atlante 03a](../../results/piv/final_package/package/figures/atlas/03_by_condition_and_region/atlas_rmse_by_condition_val.png), [Atlante 04a/b/c](../../results/piv/final_package/package/figures/atlas/04_spatial_maps_and_seed_var/atlas_spatial_mean_error_maps.png) e [Atlante 06](../../results/piv/final_package/package/figures/atlas/06_case_studies/atlas_rep_val_eval_40NH3_0.9_f400.png)):

#### Tabella C — Scomposizione per singola condizione VAL123 (`best`, diagonale)

| Condizione VAL | Modello (`train→eval`) | RMSE (K) | Bias (K) | cRMSE (K) | `T≥2100` RMSE (K) | `T≥2100` IoU | `T<1800` Jet RMSE (K) | Iso 1800 K (mm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `0NH3_1.05` | U-Net `PIV-A` / `PIV-B` | 30,80 / 41,91 | −0,07 / −1,27 | 30,65 / 41,51 | 14,50 / 21,54 | **0,988 / 0,983** | **114,3 / 149,1** | **0,31 / 0,45** |
| `0NH3_1.05` | GLU `PIV-A` / `PIV-B` | 44,97 / 55,04 | −2,69 / −2,03 | 44,63 / 54,73 | 18,99 / 25,76 | 0,985 / 0,978 | 163,9 / 181,5 | 0,51 / 0,65 |
| `20NH3_1.1` | U-Net `PIV-A` / `PIV-B` | 23,84 / 44,96 | +5,06 / +9,03 | 23,15 / 43,89 | 11,45 / 14,31 | **0,991 / 0,984** | **68,8 / 145,7** | **0,19 / 0,39** |
| `20NH3_1.1` | GLU `PIV-A` / `PIV-B` | 41,83 / 53,83 | +11,30 / +15,77 | 40,00 / 51,08 | 15,06 / 20,33 | 0,987 / 0,977 | 132,5 / 169,5 | 0,34 / 0,47 |
| **`40NH3_0.9`** | **U-Net `PIV-A` / `PIV-B`** | **24,66 / 40,80** | **−19,82 / −32,18** | **14,18 / 24,16** | **22,94 / 36,44** | **0,763 / 0,324** | **33,6 / 61,4** | **0,13 / 0,27** |
| **`40NH3_0.9`** | **GLU `PIV-A` / `PIV-B`** | **21,64 / 32,46** | **−7,87 / −6,13** | **19,88 / 31,33** | **14,53 / 18,27** | **0,924 / 0,889** | **49,0 / 79,0** | **0,17 / 0,31** |

1. **Regioni termiche e isoterme — il paradosso apparente di `figM6` spiegato:**
   - A livello macro VAL (`figM6`), U-Net domina nettamente i getti freddi (`T < 1800 K`: `72,3` vs `115,1 K` in PIV-A; `118,7` vs `143,3 K` in PIV-B), l'isoterma `1800 K` (`0,21` vs `0,34 mm` in PIV-A — sub-cella rispetto al passo `0,58 × 0,76 mm`!) e l'errore sul picco (`38,7` vs `41,1 K` in PIV-A; `40,4` vs `59,9 K` in PIV-B).
   - Al contrario, **su VAL macro GLU batte U-Net su `high_iou` (`T ≥ 2100 K`: `0,965` vs `0,914` in PIV-A; `0,948` vs `0,763` in PIV-B) e sull'isoterma `2100 K` (`1,12` vs `1,74 mm` in PIV-A; `1,54` vs `3,08 mm` in PIV-B)** — mentre su `seen220` U-Net torna davanti anche lì (`high_iou` `0,814` vs `0,785`, `iso2100` `1,74` vs `2,04 mm`).
   - **Spiegazione verificata (Tabella C e `Atlante 06 40NH3_0.9_f400`):** su `0NH3_1.05` e `20NH3_1.1`, U-Net batte GLU su *ogni* metrica, inclusa `high_iou` (`0,988–0,991`). L'inversione macro VAL nasce **interamente** su `40NH3_0.9`, una fiamma magra con ammoniaca il cui gas combusto siede appena sopra i 2100 K: qui U-Net ricostruisce il pattern spaziale molto meglio di GLU (`cRMSE` `14,18` vs `19,88 K` in PIV-A; `24,16` vs `31,33 K` in PIV-B), ma commette un **bias medio uniforme negativo** (`−19,8 K` in PIV-A, `−32,2 K` in PIV-B, ben visibile come velo azzurro omogeneo nel pannello centrale di `Atlante 06 40NH3_0.9_f400`) che spinge vaste zone del combusto sotto la soglia fissa di 2100 K, facendo crollare `high_iou` a `0,324` in PIV-B!
2. **Dentro vs fuori dal campo osservato in PIV-B (`b_positions_and_distance.csv`, `figM4`, `figM7`, `Atlante 04a/b`):**
   - Su `PIV-B-in` (VAL `best`), il profilo dell'errore in funzione della distanza euclidea dal vettore valido più vicino è **fortemente non monotono**:
     - U-Net PIV-B: `0 mm` (dentro) **41,76 K** → `(0, 2]` **66,53 K** → **`(2, 5]` 81,12 K (picco)** → `(5, 10]` **66,86 K** → `(10, 20]` **45,09 K** → **`> 20 mm` 20,99 K** (`in_field = 45,70 K`, `out_field = 41,30 K`!).
     - GLU PIV-B: `0 mm` **55,12 K** → `(0, 2]` **93,96 K** → **`(2, 5]` 99,19 K (picco)** → `(5, 10]` **79,47 K** → `(10, 20]` **46,10 K** → **`> 20 mm` 16,62 K** (`in_field = 61,62 K`, `out_field = 43,51 K`).
   - **Interpretazione fisica (confermata da `figM7` e `Atlante 04b`):** la regione `> 20 mm` (i due terzi a valle della slice) è gas combusto quasi isotermo la cui temperatura dipende quasi solo da `(NH₃, φ)`, non dalla velocità istantanea locale. Al contrario, la corona a `2–10 mm` attorno ai lati superiore e inferiore di `B-in` interseca le **estremità dei due rami freddi del fronte di fiamma a V**: appena i getti escono dal rettangolo `B-in`, le reti perdono l'ancoraggio cinematico e l'errore raddoppia fino a ~80–100 K.
   - In `Atlante 04a`, inoltre, `GLU IDEAL-B` e `GLU PIV-B` esibiscono vistose **striature radiali** che si irradiano fuori dal bordo della finestra `B-in`: è la firma diretta del decoder `top_k = 16`, costretto a campionare i 16 token lungo il perimetro rettangolare di `B-in` per tutti i pixel esterni.
   - **Posizioni di valutazione non viste (`B-down` e `B-off`):** collasso completo per entrambe le famiglie (`B-down`: U-Net **357,9 K**, GLU **340,2 K**; `B-off`: U-Net **276,5 K**, GLU **278,0 K**, con picco di `560 K` nella fascia `10–20 mm` dove risiede il ramo opposto del getto ora invisibile). Una rete allenata su `B-in` non trasferisce affatto a una diversa collocazione della camera PIV.

### 2.4 Analisi delle sensibilità: dicotomia netta fra fisica della misura e geometria della maschera

**Fatti** (da [sensitivity_summary.csv](../../results/piv/final_package/package/tables/confirmatory/sensitivity_summary.csv), [rej_node_metrics.csv](../../results/piv/final_package/package/tables/confirmatory/rej_node_metrics.csv), `per_run_scenario.csv` e `piv_observations.py`):

Tutte le 15 sensibilità su `PIV-A` e le 7 su `PIV-B-in` si dividono in **due classi nettamente separate** a seconda che la maschera binaria dei nodi osservati resti identica al training oppure cambi:

#### Tabella D — Sensibilità su modelli PIV-A e PIV-B (VAL123 `best`, Δ = SENS − PIV principale)

| Classe | Configurazione | Nodi validi / osservati | U-Net Δ (K) | GLU Δ (K) | Interpretazione |
|---|---|---:|---:|---:|---|
| **A — Maschera invariata** | `SENS-TAIL-A` (code pesanti ν=7) | 15 624 (identica) | −0,00 ± 0,00 | +0,00 ± 0,00 | Impatto nullo |
| (9 sensibilità fisiche) | `SENS-RHO0-A` (**obbligatoria R2**, ρ=0) | 15 624 (identica) | **−0,22 ± 0,02** | **−0,17 ± 0,01** | Rumore correlato leggermente più duro dell'i.i.d. (~0,2 K VAL; ~0,4–0,5 K seen) |
| | `SENS-SIGLO-A` (σ_px = 0,06) | 15 624 (identica) | −0,18 ± 0,02 | −0,17 ± 0,04 | Lieve miglioramento coerente |
| | `SENS-SIGHI-A` (σ_px = 0,15) | 15 624 (identica) | +0,37 ± 0,03 | +0,38 ± 0,08 | Lieve peggioramento (< 1,4 %) |
| | `SENS-TH-A` (top-hat tarato, gate `T10`) | 15 624 (identica) | **+0,16 ± 0,01** | +0,14 ± 0,02 | Ben sotto `sd(T2) = 0,70 K` → `T10` non motivato |
| | `SENS-REJ-iso-sub-A` (10 %, 3×3) | 15 624 (`Mv=1`) | +0,05 ± 0,00 | +0,04 ± 0,00 | Sostituzione 3×3 quasi trasparente |
| | `SENS-REJ-clu-sub-A` (10 %, 3×3) | 15 624 (`Mv=1`) | +0,06 ± 0,01 | +0,08 ± 0,01 | Anche in cluster, 3×3 quasi trasparente |
| | `SENS-REJ-iso-sub5-A` (10 %, 5×5) | 15 624 (`Mv=1`) | +0,12 ± 0,01 | +0,10 ± 0,01 | 5×5 leggermente più liscia di 3×3, ancora < 0,2 K |
| | `SENS-REJ-clu-sub5-A` (10 %, 5×5) | 15 624 (`Mv=1`) | +0,17 ± 0,02 | +0,14 ± 0,02 | Ben sotto `sd(T2) = 0,70 K` |
| **A — Maschera variata** | `SENS-W1.0-A` (margine 1×1) | 15 876 (+252 bordo) | −0,32 ± 0,14 | −0,11 ± 0,06 | Piccola aggiunta bordo (+0,28/+0,15 K su seen) |
| (6 sensibilità geometriche) | `SENS-SWAP-A` (margine 1×2 vs 2×1) | 15 624 (bordo ruotato) | +1,94 ± 0,46 | +4,32 ± 0,73 | Shift di 1 riga/colonna sul perimetro |
| | `SENS-W1.9-A` (margine 2×2) | 15 376 (−248 bordo) | +2,56 ± 0,58 | +4,35 ± 0,78 | Rimozione di 1 colonna per lato |
| | `SENS-REJ-iso-flag-A` (10 % buchi `Mv=0`) | 14 062 (−1 562 interni) | **+6,55 ± 0,55** | +1,22 ± 0,14 | Buchi espliciti mai visti in training |
| | `SENS-REJ-clu-flag-A` (10 % cluster `Mv=0`) | 14 062 (−1 562 interni) | **+10,03 ± 0,55** | +2,33 ± 0,25 | Effetto globale OOD di maschera (vedi sotto) |
| | `SENS-EDGE-A` (margine 4σ_r) | 14 640 (−984 bordo) | **+14,87 ± 2,78** | **+13,61 ± 3,37** | Cornice esclusa più spessa, mai vista in training |
| **B-in — Maschera invariata** | `TAIL`, `SIGLO`, `RHO0`, `TH`, `SIGHI` | 1 824 (`48 × 38`) | da −0,24 a +0,36 | da −0,18 a +0,32 | Tutte entro ±0,4 K (< 1 %) |
| **B-in — Maschera variata** | `SENS-EDGE-B-in` (margine 4σ_r) | 1 496 (−328 bordo) | **+32,16 ± 6,09** | **+341,88 ± 86,69** | Crollo OOD; catastrofico su GLU `top_k=16` |
| | `SENS-SWAP-B-in` (finestra `38 × 48`) | 1 824 (ruotata!) | **+96,10 ± 6,32** | **+378,94 ± 25,19** | Scambio passi cambia il rettangolo 30×30 mm |

**Due interpretazioni decisive che emergono dai numeri sopra:**
1. **`SENS-REJ` (`flag` vs `sub`): la lettura di `r4_decision_indicators.json` richiede grande cautela.**
   - In [rej_node_metrics.csv](../../results/piv/final_package/package/tables/confirmatory/rej_node_metrics.csv), su U-Net PIV-A (`SENS-REJ-clu-flag-A`), la RMSE sale da `26,43 K` a **`36,31 K` persino sui nodi validi NON rigettati** (quasi uguale ai `39,81 K` sui nodi rigettati!), accompagnata da un salto di bias da `−4,9 K` a `−9,6 K`. In `SENS-REJ-clu-sub-A` (stessi buchi riempiti con media 3×3, `Mv=1`), invece, sia i nodi sostituiti (`26,48 K`) sia quelli non rigettati (`26,62 K`) restano identici al riferimento (`26,43 K`)!
   - **Significato:** il danno `+10,03 K` di `SENS-REJ-clu-flag-A` su U-Net (che fa scattare `D_REJ = true`) **non** è perdita locale di informazione fisica sulle velocità — è un **artefatto OOD del canale di maschera `Mv`** su una rete che in training non ha mai visto uno zero interno! Una rete allenata su dati completi tollera benissimo dati PIV «rilasciati» con sostituzione 3×3/5×5 (almeno su questa LES liscia), ma crolla se le si passano mancanti espliciti `Mv = 0` senza averla esposta a buchi in training. GLU, che rimuove i token mancanti senza canale `Mv` convolutivo, soffre 4–5× meno su `*-flag` (`+1,22/+2,33 K` vs `+6,55/+10,03 K`).
2. **`SENS-SWAP-B-in` e `SENS-EDGE-B-in` NON vanno letti come «sensibilità fisica all'orientamento»:**
   - In `piv_observations.py` (righe 208–225 e 367–372), lo scambio dei passi `0,581 ↔ 0,758 mm` cambia il rettangolo 30 × 30 mm di `B-in` da `52 × 40` (validi `48 × 38`) a `40 × 52` (validi `38 × 48`). Valutare un modello allenato sul rettangolo `48 × 38` fisso sopra un rettangolo `38 × 48` (o ridotto a 1 496 nodi in `SENS-EDGE-B-in`) misura la **fragilità alla maschera fissa** — resa estrema in GLU (`+342/+379 K`) dal decoder `top_k = 16` ancorato al bordo fisso della finestra — **non** quanto cambierebbe la ricostruzione se il modello venisse riallenato sotto la convenzione scambiata.

### 2.5 Confronto con i checkpoint esistenti (Fase 3) e con la Missione 00

**Fatti** (da [phase3_macro_by_unit.csv](../../results/piv/final_package/phase3_existing_checkpoints/phase3_macro_by_unit.csv), [mission00_glu_baseline_absolute_per_model.csv](../../results/piv/final_package/m00_reference/mission00_glu_baseline_absolute_per_model.csv) e §1.2 N2):

#### Tabella E — Fase 3 (12 checkpoint del Mese 2 allenati sul 5 % casuale, `best`, media ± sd su 3 seed) vs nuovi modelli T1–T6

| Valutazione | U-Net 5 % `p_on` (Fase 3) | U-Net 5 % `p_off` (Fase 3) | GLU 5 % `p_on` (Fase 3) | GLU 5 % `p_off` (Fase 3) | Nuovi T1–T6 `p_on` (VAL `best`) |
|---|---:|---:|---:|---:|---|
| `E0` (5 % casuale, replay) | **39,73 ± 2,19** (seen 42,32) | 40,59 ± 0,88 | **42,73 ± 1,08** (seen 50,07) | 44,49 ± 0,73 | T7 `summary.json`: **43,20 ± 3,97** (seen 48,57) |
| `E0v` (5 % ∩ nodi validi A) | 39,78 ± 2,15 | 40,86 ± 0,83 | 42,91 ± 1,16 | 44,61 ± 0,62 | — |
| `E1` (solo filtro su `E0v`) | 39,79 ± 2,16 (Δ +0,01) | 40,80 ± 0,87 | 42,88 ± 1,16 (Δ −0,03) | 44,69 ± 0,61 | — |
| `E2` (filtro + errore PIV su `E0v`) | 39,92 ± 2,06 (Δ +0,13) | 41,28 ± 0,85 | 43,21 ± 1,21 (Δ +0,33) | 44,78 ± 0,60 | Confronto M00 `N1`: U-Net 39,89 / GLU 42,91 |
| `IDEAL-full` (100 % nodi) | 59,69 ± 6,40 (seen 92,58) | 83,97 ± 9,28 | **45,24 ± 0,97** (seen 53,76) | 46,02 ± 0,33 | T1 U-Net 24,28 / T5 GLU 40,31 |
| `IDEAL-A` (95,4 % nodi) | 59,53 ± 6,33 (seen 93,01) | 99,60 ± 12,46 | **45,18 ± 0,85** (seen 53,89) | 46,05 ± 0,24 | T1 U-Net **24,40** / T5 GLU **36,65** |
| `PIV-A` (95,4 %, filtro+errore) | 59,57 ± 6,33 (seen 92,91) | 99,25 ± 12,31 | **45,50 ± 0,80** (seen 54,38) | 46,16 ± 0,26 | T2 U-Net **26,43** / T5 GLU **36,15** |
| `PIV-B-in` (11,1 %, finestra) | 133,01 ± 3,34 (seen 162,8) | 159,15 ± 19,11 | 149,16 ± 25,63 (seen 202,8) | 220,58 ± 80,14 | T4 U-Net **42,56** / T6 GLU **47,11** |

**Interpretazioni chiave dal confronto Fase 3 ↔ Missione 00 ↔ Campagna T1–T7:**
1. **Ponte diretto con la Missione 00 a layout fisso (`E0 → E1 → E2`):** sui vecchi 819 siti casuali, il filtro PIV (`E1 − E0v`) ha effetto nullo (`+0,01` / `−0,03 K`) e l'errore PIV correlato (`E2 − E1`) causa appena `+0,13 K` (U-Net `p_on`) e `+0,33 K` (GLU `p_on`) su VAL (`+0,36/+0,59 K` su seen) — dello stesso ordine del rumore `N1` (0,5 m/s i.i.d.) della Missione 00 (`+0,16/+0,18 K` VAL, `+0,30/+0,26 K` seen) e molto più piccolo di `N2` (1,5 m/s: `+1,33/+2,94 K` VAL). L'ampiezza PIV derivata dal progetto di Δt (`σ_u` medio ~0,6 m/s) ricade quindi nella fascia «lieve» della Missione 00.
2. **Salto di densità zero-shot (`E0 → IDEAL-A / PIV-A`) — inversione clamorosa tra architetture:**
   - **U-Net 5 % crolla** quando riceve un campo denso (`39,73 → 59,57 K` VAL, `42,32 → 92,91 K` seen; `p_off` fino a `99,6 K` VAL!). La prova schiacciante che si tratti di OOD della densità di maschera `Mv` è che rimuovere il 10 % dei vettori (`SENS-REJ-iso-flag-A`) **migliora** la U-Net 5 % da `59,57` a `56,21 K` (e `p_off` da `99,25` a `80,49 K`)!
   - **GLU 5 % regge quasi indenne un salto di 19× nel numero di token** (819 → 15 624 token: appena `+2,5 K` VAL, `42,73 → 45,18 K`, e `+3,8 K` seen)! È un contrasto rivelatore: il GLU allenato con **posizioni casuali variabili** generalizza benissimo alla densità (e persino su `PIV-B-in` fa `136–149 K`, molto meglio del GLU allenato su `PIV-A` fisso che fa **`411 K`** in `figM3`!), mentre il GLU allenato su una **maschera fissa** (`T5`, `T6`) perde quella generalizzazione geometrica e crolla al minimo cambio di bordo!
3. **Valore del training da zero sulla nuova osservazione PIV:**
   - Su `PIV-A`, riallenare da zero porta U-Net da `59,57 → 26,43 K` (**−33,1 K** rispetto al test zero-shot, e **−13,3 K** rispetto al vecchio 5 % casuale!), e GLU da `45,50 → 36,15 K` (**−9,4 K** rispetto allo zero-shot, **−6,6 K** rispetto al 5 % casuale).
   - Su `PIV-B-in`, riallenare porta U-Net da `133,0 → 42,56 K` (−90,5 K) e GLU da `149,2 → 47,11 K` (−102,1 K).
4. **Chiusura del ponte di batching GLU (T7 vs Missione 00):**
   - Nonostante l'omissione di `E0` in `glu_bridge_t7.csv` (§1.2 N1), disponiamo di **due controlli indipendenti e concordanti**:
     1. **Su `E0` (5 % casuale):** da `runs/PIV-T7-glu-s{0,1,2}/summary.json` (selezione su `E0`, 3 repliche), T7 (microbatch 1 / accumulo 8) ottiene **`43,20 ± 3,97 K` VAL** (`39,21 / 47,16 / 43,22 K`) e **`48,57 ± 2,62 K` seen**, contro **`42,73 ± 1,08 K` VAL** e **`50,07 ± 1,70 K` seen** di M00 GLU originale (batch 8): scarto `+0,47 K` VAL / `−1,50 K` seen, ampiamente entro la dispersione tra seed.
     2. **Su `IDEAL-A` / `PIV-A` / `IDEAL-full` (valutazione comune a T7 e Fase 3):** T7 ottiene `45,09 / 45,39 / 45,23 K` VAL (e `51,22 / 51,72 / 51,10 K` seen), praticamente sovrapposto a Fase 3 M00 GLU `p_on` (`45,18 / 45,50 / 45,24 K` VAL; `53,89 / 54,38 / 53,76 K` seen).
   - **Conclusione sul confondente di batching:** microbatch 1 con accumulo a 8 **non introduce alcuno spostamento sistematico apprezzabile** rispetto a batch 8 (si nota solo una varianza tra seed più alta in T7 su 3 seed: `3,97` vs `1,08 K`).

---

## Parte 3 — Giudizio critico, limiti e verifiche indispensabili

### 3.1 I risultati più importanti (inclusi quelli negativi o inattesi)

1. **La copertura (campo di vista) domina nettamente la qualità metrologica dei vettori su questa LES.** Passare da pieno campo (A) a finestra ad alto rateo 30 × 30 mm (B-in) costa `+16,1 K` (U-Net) / `+11,7 K` (GLU) su VAL (`+26,1 / +23,3 K` su seen), contro soli `~0–2 K` per filtro + rumore correlato PIV-A.
2. **La fragilità strutturale ai cambi di maschera/geometria è il rischio operativo numero uno per l'uso pratico su PIV reale (risultato negativo decisivo).** Le reti allenate su una maschera fissa sono quasi insensibili a perturbazioni dei valori di velocità a maschera costante (`< 0,4 K`), ma crollano catastroficamente (`+10` fino a `+380 K`) se compaiono buchi espliciti `Mv=0`, se il bordo utile si assottiglia (`SENS-EDGE`) o se la finestra si sposta (`B-down`, `B-off`, `A↔B`). Per una PIV sperimentale — dove maschere da riflessi, rigetti o finestre ottiche cambiano da campagna a campagna — il training a maschera fissa è un punto di rottura.
3. **La sostituzione interpolata dei rigetti (`sub` 3×3 e 5×5) danneggia molto meno dei buchi espliciti (`flag`) su reti allenate su campi completi (`+0,05–0,17 K` vs `+6,6–10,0 K` su U-Net),** ma solo perché mantiene `Mv = 1` in distribuzione e il campo LES è liscio; su una fiamma reale con gradienti non risolti il compromesso potrebbe cambiare.
4. **U-Net è nettamente superiore a GLU in precisione spaziale e costo computazionale (~22× più veloce, −10 K RMSE globale, −43 K sui getti freddi), ma soffre di un forte bias scalare negativo sulla condizione magra `40NH3_0.9` (−20/−32 K)** che ne degrada pesantemente `high_iou` e l'isoterma `2100 K` su VAL.
5. **Il training coerente su PIV non dà vantaggi chiari su VAL rispetto al controllo ideale** (anzi in U-Net è leggermente peggiore di `+1,06/+1,31 K` per bias su `40NH3_0.9`, mentre in GLU migliora lievemente di `−1,13/−2,00 K` riducendo la varianza tra seed in A).
6. **Il ponte di batching GLU (T7) chiude il confondente della Missione 00** (verificato via `summary.json` su E0 e via Fase 3 su `IDEAL-A`/`PIV-A`), pur evidenziando un difetto nel post-processing del pacchetto.

### 3.2 Conclusioni sostenibili vs interpretazioni eccessive

| Conclusioni **sostenibili** (allo stato attuale, sviluppo su VAL123 + seen220) | Interpretazioni **eccessive** (da evitare) |
|---|---|
| Su questa LES ricampionata, osservazioni di classe PIV-A (pieno campo) consentono una ricostruzione di T molto migliore del vecchio 5 % casuale (`26,4` vs `39,7 K` U-Net; `36,1` vs `42,7 K` GLU su VAL), con una penalità contenuta rispetto ai valori ideali sugli stessi nodi (`+2,0 K` U-Net, entro dispersione per GLU). | «La risposta spaziale PIV (filtro della finestra di interrogazione) è trascurabile in una fiamma reale.» *(Falso: questa LES è già liscia a 2–3 mm e il filtro rimuove in parte artefatti di ricampionamento, come stabilito in R2 §2.)* |
| La riduzione del campo di vista (PIV-B-in, 11,1 % area) è la sorgente dominante di errore (+16/+12 K VAL, +26/+23 K seen), con picco locale (81–99 K) nella corona a 2–10 mm fuori dalla finestra lungo i getti freddi; l'errore basso oltre 20 mm (~17–21 K) riflette il gas combusto quasi uniforme, non una capacità magica di estrapolare la fiamma. | «Con una PIV ad alto rateo 30 × 30 mm le reti ricostruiscono l'intero combustore anche a > 20 mm di distanza.» *(Fuorviante: a > 20 mm il campo è quasi piatto e guidato da `(NH₃, φ)`; dove passa la fiamma fuori finestra l'errore raggiunge 80–100 K.)* |
| Le perturbazioni metrologiche a maschera invariata (correlazione dell'errore `SENS-RHO0`, code pesanti `SENS-TAIL`, forma del kernel `SENS-TH`, ampiezza `σ_px ∈ [0,06; 0,15]`, rigetti sostituiti al 10 %) cambiano la RMSE di meno di 0,4 K. | «I rigetti PIV in fiamma non contano» oppure «`SENS-SWAP` dimostra che l'incertezza sull'orientamento costa +96/+379 K». *(Entrambe false: i rigetti al 10 % non sono calibrati in fiamma, e `+96/+379 K` su `SENS-SWAP-B-in` è un effetto di maschera OOD `48×38 → 38×48`, non fisica.)* |
| Le reti allenate su una singola maschera fissa sono estremamente fragili a qualunque cambio di maschera o posizione della finestra (`flag`, `SENS-EDGE`, `B-down`, `B-off`, `A↔B`), e U-Net 5 % è fragile al salto di densità (`+20/+50 K`), mentre GLU 5 % tollera il salto di densità (`+2,5/+3,8 K`). | «U-Net batte GLU su tutte le metriche fisiche» oppure «Allenare U-Net su IDEAL è preferibile ad allenarla su PIV». *(La prima ignora `high_iou` e `iso2100` su `40NH3_0.9`; la seconda si basa su un bias medio su 1 sola delle 3 condizioni VAL.)* |
| I risultati sono di sviluppo su VAL123 (usata per la selezione e priva di `80NH3`) su temperatura LES numerica. | «Abbiamo validato sperimentalmente la ricostruzione della temperatura da PIV.» *(Falso: nessuna misura sperimentale di T; TEST ancora chiuso.)* |

### 3.3 L'obiettivo della missione è soddisfatto? Entro quali limiti?

**Sì, entro il perimetro realistico fissato da R1/R2 — ma con una lezione non prevista sul training a maschera fissa.**
Il modello di osservazione v1.1 (griglia regolare, MHG tarato per asse, rumore correlato scalato su `v_ref,c`, campi A e B-in coerenti con GTMC, sensibilità obbligatoria `SENS-RHO0` e `SENS-TAIL`/`sub5`) è ben fondato, verificato e molto più rappresentativo della PIV reale rispetto al 5 % casuale della Missione 00. La campagna risponde chiaramente alle domande principali su A vs B, ideale vs PIV, U-Net vs GLU e sensibilità metrologiche.

I **limiti strutturali** da dichiarare senza attenuazioni sono sei:
1. **Risoluzione della LES esportata:** il campo è già liscio alla scala di 1–2 mm, quindi l'effetto del filtro è solo un limite inferiore non trasferibile a una fiamma reale.
2. **Nessuna validazione sperimentale di T** e assenza di fenomeni non rappresentabili su una slice 2D (spessore del foglio laser ~1 mm, rifrazione/striature, luminosità di fiamma, perdita di coppie fuori piano).
3. **Orientamento 2C `(vi, vj)` e passi `righe↔x` solo *probabili*** (in attesa di conferma dagli autori RealPDEBench) e geometria storica delle coordinate in ingresso alle reti non modificata (decisione R1 §3).
4. **Rigetti in fiamma swirl non calibrati** (il 10 % di `SENS-REJ` è uno scenario esplorativo, non una frequenza misurata) e nessun effetto dipendente da densità/T nel generatore.
5. **Solo 3 condizioni in VAL123** (nessuna `80NH3`, e forte peso del bias su `40NH3_0.9`) usate anche per la selezione del checkpoint `best`.
6. **Training a maschera rigorosamente fissa:** rende tutte le sensibilità che alterano i nodi osservati dominate dall'OOD geometrico della maschera, impedendo di leggere il puro effetto fisico di `SENS-EDGE`, `SENS-SWAP-B` e `SENS-REJ-flag` senza un training multi-maschera / con dropout di maschera.

### 3.4 Verifiche residue indispensabili (e raccomandazioni R4) prima di tesi/articolo

Tutte le attività seguenti sono **proposte e motivate**, non eseguite in questa revisione:

1. **Correzioni obbligatorie del pacchetto (CPU / rapida inferenza, prima di R4/tesi):**
   - **Chiudere `glu_bridge_t7.csv` e `figM8` (destra):** valutare i 3 checkpoint `best`/`last` di `T7` anche su `E0` (o almeno riportare la riga `E0` da `summary.json` / una valutazione `E0` esplicita e confrontare `T7` su `IDEAL-A`/`PIV-A` con i corrispondenti valori di Fase 3 invece che con M00 `R0`).
   - **Riparare l'accounting computazionale:** collegare `sacct_2026-11-28_2026-12-03.psv` in `piv_manifest.json` (con la mappa job→run) e rigenerare `compute_accounting_*.csv` e `Atlante 07b` in modo da riportare le reali **~618 GPU-h** e le **43 preemption** anziché `summary.json["elapsed_s"]`.
   - **Ripulire il post-processing in un commit pulito (`working_tree_clean: true`):** rigenerare il pacchetto da un commit tracciato senza diff non committate, fissare il link rotto in `INDEX.md`, separare le scale in `figM2` e `figM5` (due pannelli: effetti fisici `±20 K` vs OOD geometrico `0–420 K`), migliorare il contrasto di `figM3`, separare U-Net e GLU in `Atlante 05e`, correggere il titolo di `Atlante 02c` e l'etichetta di `Atlante 03c`.
   - **Valutare `U4` e `U6` (U-Net dense del Mese 2) nella Fase 3** su `E3`, `E4*`, `E5*` (oppure registrare esplicitamente la loro esclusione come deviazione da `roadmap_tecnica_piv.md` §4.1).
2. **Decisioni R4 sui gruppi condizionati (`T8`, `T9`, `T10`):**
   - **`T10` (training con top-hat): NO.** `SENS-TH-A` sposta T2 di `+0,16 K` contro `sd(T2) = 0,70 K` (`D_kern_train = false`) e il filtro pesa quasi zero su questa LES.
   - **`T8` (rigetti) e `T9` (multi-configurazione / posizioni B): NON eseguirli alla cieca sull'indicatore automatico, ma valutare un unico esperimento mirato di *mask-robustness* (U-Net, 5 seed).** Gli indicatori `D_REJ = true` (solo su `*-flag`) e `D_mix = true` (trasferimento A↔B 141–364 K e B-down/off 230–315 K) mostrano la **stessa causa radice**: overfitting alla maschera statica. Se si vuole affermare che il metodo è applicabile a PIV reale con maschere/finestre variabili, un training U-Net con maschere campionate (es. A + finestre B in posizioni casuali + dropout di buchi/bordi) è molto più informativo di T8 e T9 separati; in alternativa, se il budget non lo consente, dichiarare esplicitamente in tesi che i modelli T1–T6 valgono **solo a maschera fissa coincidente col training** e che i rigetti vanno gestiti tramite sostituzione locale (`sub`) a monte della rete.
3. **Analisi diagnostica del bias di U-Net su `40NH3_0.9`:** prima di aprire TEST, verificare se il bias medio negativo (`−20/−32 K`) di U-Net su `40NH3_0.9` è legato alla densità della griglia `(NH₃, φ)` in TRAIN (interpolazione parametrica con concatenazione di canali, rispetto all'embedding additivo di GLU), in modo da saperlo interpretare correttamente quando si vedranno le condizioni di TEST.
4. **Preregistrazione e apertura unica di TEST (R5):** prima di usare qualsiasi numero come risultato finale di tesi o articolo, congelare la preregistrazione (celle, contrasti primari `C1–C7`, metriche fisiche inclusi `cRMSE`, `bias`, `high_iou`, `iso1800/2100` e profili di distanza per B, più `SENS-RHO0` obbligatoria) ed eseguire l'unica apertura autorizzata di **TEST** (calcolando `v_ref,c` solo sulle velocità di TEST come da R1 §6).
5. **Follow-up esterno non bloccante:** inoltrare (o registrare l'esito della) domanda agli autori di RealPDEBench sull'orientamento `(vi, vj, vk)` e sul ricampionamento della griglia 128 × 128 (R1 §2 e §10).
