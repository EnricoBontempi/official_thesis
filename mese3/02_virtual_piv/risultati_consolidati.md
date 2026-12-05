# Missione 02 «PIV virtuale» — Risultati consolidati

- **Branch di consolidamento:** `mission02/results-consolidation`
- **Commit codice pulito usato per la rigenerazione:** `fbe7a1b8acb26605d266e7162ed33010e751e134` (`working_tree_clean = true`, zero file sporchi)
- **Snapshot originale preservato (invariato):** `18ad338ea9f3a2930d83af3e5946da63aa9b0ab5` ([results/piv/final_package/](../../results/piv/final_package/))
- **Pacchetto consolidato:** [results/piv/consolidated_package/](../../results/piv/consolidated_package/) ([INDEX.md](../../results/piv/consolidated_package/package/INDEX.md), [SHA256SUMS](../../results/piv/consolidated_package/SHA256SUMS))
- **Revisioni indipendenti integrate:** Sol (`128a5af`, `revisione_risultati_SOL.md`) e Neon (`267894d`, `revisione_risultati_neon.md`)
- **Data:** 4 dicembre 2026 · **Ruoli autorizzati:** `seen_train_eval`, `val_eval` (**TEST non acceduto**; nessun nuovo training; nessuna modifica a pesi, architetture o modello di osservazione v1.1).

---

## Parte 1 — Sintesi leggibile per Enrico

### 1.1 Che cosa abbiamo misurato

Nella Missione 02 ricostruiamo il campo istantaneo di temperatura $T$ di una slice 2D LES (`RealPDEBench`, griglia $128 \times 128$) a partire dalle velocità osservate $(v_i, v_j)$ e dai parametri globali $(\mathrm{NH}_3, \phi)$, usando **U-Net** e **GLU**. Al posto del vecchio campionamento artificiale al 5 % casuale della Missione 00, abbiamo introdotto un **modello di osservazione virtuale motivato dalla PIV sperimentale** ([specifica congelata v1.1](../../configs/observations/piv_observation_spec_v1_1.yaml), `sha256: 60751089...`): griglia regolare, risposta spaziale MHG (finestra di interrogazione), errore casuale spazialmente correlato con ampiezza $\sigma_u \propto v_{\mathrm{ref},c}$, ed esclusione della fascia di bordo.

Abbiamo confrontato due sistemi (ispirati al combustore GTMC):
- **PIV-A** (pieno campo, $W = 1,3\text{ mm}$, $15\,624/16\,384 = 95,4\,\%$ dei nodi) e il suo controllo ideale sugli stessi identici nodi (**IDEAL-A**);
- **PIV-B** (`B-in`, finestra $30 \times 30\text{ mm}$ vicino all'ingresso, $W = 1,5\text{ mm}$, $1\,824/16\,384 = 11,1\,\%$ dei nodi validi) e il suo controllo ideale sugli stessi nodi (**IDEAL-B-in**).

La campagna comprende:
1. **35 training da zero** (20 U-Net su 5 seed in `T1–T4`, 12 GLU su 3 seed in `T5–T6`, più 3 GLU «ponte» `T7` sul 5 % casuale storico per verificare l'accumulo di gradiente `microbatch=1 / accum=8`), con **70 checkpoint `best`/`last`** valutati su 35 configurazioni principali e di sensibilità (più la nuova valutazione omogenea di `T7` su `E0`);
2. **Fase 3 sui checkpoint esistenti del Mese 2**: i 12 modelli sparsi al 5 % (`O-C149-*`, `S7-C149-*`) e, ora completate, le **2 U-Net dense senza canale di maschera** (`U4` `p_on` e `U6` `p_off`, valutate su `E3`, `E4*`, `E5*`).

> **Qualificazione d'uso (obbligatoria):** tutti i risultati su `val_eval` (`VAL123`, 3 condizioni, priva di fiamme `80NH3`) sono **risultati di sviluppo** perché `VAL123` è stata usata per selezione `best`, scheduler e decisioni. `seen_train_eval` (`seen220`, 20 condizioni TRAIN in frame futuri) verifica l'estrapolazione temporale sulle condizioni viste. **TEST non è stato aperto** e la temperatura di riferimento è LES numerica: questo studio è una **ricostruzione di temperatura LES da velocità degradate con un operatore virtuale motivato dalla PIV**, non una validazione sperimentale della temperatura.

---

### 1.2 Risultati principali

Salvo diversa indicazione, «$\pm$» indica la **deviazione standard campionaria fra training seed** (`ddof=1`, dopo aver mediato le 3 repliche di rumore per ciascun seed). L'estimatore è la media delle RMSE per frame, prima per condizione e poi uniformemente fra condizioni. `PIV-T1-unet-s0` (`budget_exhausted` a 1200 epoche, non dichiarato convergente) è mantenuto nel risultato principale; l'esclusione compare solo come sensibilità dichiarata.

#### Accuratezza diagonale (`best` e `last`) — [figM1](../../results/piv/consolidated_package/package/figures/main/figM1_campaign_overview_best.png), [figM8](../../results/piv/consolidated_package/package/figures/main/figM8_best_vs_last_and_glu_bridge.png)

| Famiglia | Training $\to$ Eval | VAL `best` RMSE (K) `[min; max]` | VAL `last` (K) | `seen220` `best` (K) | `seen220` `last` (K) |
|---|---|---:|---:|---:|---:|
| U-Net (n=5) | `IDEAL-A -> IDEAL-A` | **24,40 ± 1,19** `[23,02; 25,58]` | 24,77 ± 1,29 | 29,86 ± 0,59 | 30,10 ± 0,48 |
| U-Net (n=5) | **`PIV-A -> PIV-A`** | **26,43 ± 0,70** `[25,61; 27,48]` | 27,15 ± 0,77 | **31,20 ± 0,73** | 31,44 ± 0,05 |
| U-Net (n=5) | `IDEAL-B -> IDEAL-B-in` | **40,52 ± 1,88** `[39,28; 43,86]` | 41,86 ± 1,81 | 55,92 ± 0,93 | 55,23 ± 0,34 |
| U-Net (n=5) | **`PIV-B -> PIV-B-in`** | **42,56 ± 2,20** `[40,74; 46,01]` | 44,96 ± 1,81 | **57,39 ± 1,33** | 55,80 ± 0,22 |
| GLU (n=3) | `IDEAL-A -> IDEAL-A` | **36,65 ± 2,80** `[33,83; 39,43]` | 37,51 ± 2,80 | 42,81 ± 3,08 | 42,56 ± 3,27 |
| GLU (n=3) | **`PIV-A -> PIV-A`** | **36,15 ± 0,99** `[35,15; 37,13]` | 37,51 ± 1,23 | **42,26 ± 1,98** | 41,37 ± 2,44 |
| GLU (n=3) | `IDEAL-B -> IDEAL-B-in` | **48,38 ± 0,18** `[48,19; 48,52]` | 50,26 ± 1,04 | 66,06 ± 1,44 | 67,41 ± 1,01 |
| GLU (n=3) | **`PIV-B -> PIV-B-in`** | **47,11 ± 1,57** `[45,82; 48,86]` | 48,95 ± 3,49 | **67,60 ± 5,15** | 64,51 ± 0,80 |

1. **Con PIV-A a pieno campo la ricostruzione migliora nettamente rispetto al vecchio 5 % casuale** (`26,43` vs `39,73 K` per U-Net; `36,15` vs `42,73 K` per GLU su VAL `best`), e U-Net mantiene un vantaggio globale di **−9,71 K su PIV-A** e **−4,55 K su PIV-B** su VAL (`−11,06` e `−10,21 K` su `seen220`), con costi computazionali di un ordine di grandezza inferiori (~1,4 GPU-h per run U-Net A contro ~82–90 GPU-h per GLU A).
2. **La copertura (campo di vista) domina nettamente la qualità metrologica dei vettori su questa LES** ([figM2](../../results/piv/consolidated_package/package/figures/main/figM2_confirmatory_contrasts.png), [confirmatory_contrasts.csv](../../results/piv/consolidated_package/package/tables/confirmatory/confirmatory_contrasts.csv)):
   - **Solo filtro spaziale (`C3`)**: quasi nullo (`+0,04 ± 0,02 K` U-Net, `+0,14 ± 0,04 K` GLU su VAL; `+0,02 / +0,05 K` su seen), confermato in modo indipendente anche dalla U-Net densa del Mese 2 `U4` (`E4* − E3 = +0,05 K` VAL). *Limite fisico:* questa LES esportata è già liscia alla scala di 1–2 mm, quindi il valore non è trasferibile a una fiamma reale meglio risolta.
   - **Solo rumore correlato PIV (`C4`)**: modesto e riproducibile (`+0,93 ± 0,10 K` U-Net VAL / `+1,81 ± 0,04 K` seen; `+0,49 ± 0,09 K` GLU VAL / `+0,71 ± 0,09 K` seen; `U4` `E5* − E4* = +0,80 K` VAL / `+1,42 K` seen).
   - **Perdita complessiva PIV vs IDEAL a parità di campo (`C1`, `C6`)**: `+2,04 ± 1,24 K` in A e `+2,03 ± 0,87 K` in B per U-Net su VAL (positiva per 5/5 seed); per GLU è entro la dispersione o leggermente negativa su VAL (`−0,51 ± 1,81 K` in A, `−1,27 ± 1,58 K` in B), ma instabile su `last` e su `seen220` (`+1,53 K` in B).
   - **Riduzione del campo di vista `A -> B-in` (`C5`)**: **+16,13 ± 1,44 K** (U-Net VAL; `+26,06 K` seen) e **+11,73 ± 2,77 K** (GLU VAL; `+23,25 K` seen) — circa 8–18 volte più grande di filtro + rumore.
   - **Sensibilità `T1-unet-s0` (`budget_exhausted`)** ([t1_s0_sensitivity.csv](../../results/piv/consolidated_package/package/tables/confirmatory/t1_s0_sensitivity.csv)): escludere `s0` (`n=4`) porta T1 `IDEAL-A` da `24,40` a `24,11 K`, `C1` da `+2,04` a `+2,27 K` e `C2` da `+1,06` a `+1,25 K` (nessuna conclusione cambia segno).
   - **Training coerente su PIV (`C2`, `C7`)**: in U-Net su VAL il modello allenato su `IDEAL` valutato su `PIV` fa leggermente meglio di quello allenato su `PIV` (`+1,06 K` in A, `+1,31 K` in B), soprattutto per un bias negativo più forte su `40NH3_0.9`, mentre su `seen220` in A `T2` batte `T1` di `−0,49 K`. Non è quindi dimostrato un vantaggio universale né dell'uno né dell'altro su sole 3 condizioni VAL.
3. **Nessun vincitore unico su tutte le regioni e condizioni** ([figM6](../../results/piv/consolidated_package/package/figures/main/figM6_thermal_regions_and_isotherms.png), [figM7](../../results/piv/consolidated_package/package/figures/main/figM7_representative_fields_common_scale.png), [Atlante 03a](../../results/piv/consolidated_package/package/figures/atlas/03_by_condition_and_region/atlas_rmse_by_condition_val.png)):
   - Nei **getti freddi (`T < 1800 K`)** gli errori sono ~3× la media globale e U-Net domina nettamente (`72,3` vs `115,1 K` in PIV-A; `118,7` vs `143,3 K` in PIV-B; isoterma 1800 K `0,21` vs `0,34 mm`).
   - Sulla **zona calda (`T >= 2100 K`)** in VAL macro, GLU supera U-Net su `high_iou` (`0,965` vs `0,914` in PIV-A; `0,948` vs `0,763` in PIV-B) e distanza dell'isoterma 2100 K (`1,12` vs `1,74 mm` in A; `1,54` vs `3,08 mm` in B). L'analisi per condizione ([condition_vs_vref.csv](../../results/piv/consolidated_package/package/tables/exploratory/condition_vs_vref.csv)) mostra che questo nasce **interamente** su `40NH3_0.9`: qui U-Net ha pattern spaziale migliore (`cRMSE` `14,18` vs `19,88 K` in A) ma un **bias medio negativo di `−19,8 K` (A) / `−32,2 K` (B)** che porta il gas combusto sotto la soglia fissa di 2100 K (`high_iou = 0,763 / 0,324`). Su `0NH3_1.05`, `20NH3_1.1` e sulla media `seen220`, U-Net resta davanti anche su `high_iou` (`0,814` vs `0,785`) e `iso2100` (`1,74` vs `2,04 mm`).
   - Su `seen220`, l'errore varia di ~10× fra condizioni (`6,81 K` su `0NH3_1.0` fino a `73,49 K` U-Net / `89,29 K` GLU su `80NH3_1.15/1.2`, assenti da VAL123).
4. **Dentro vs fuori dal campo in PIV-B** ([figM4](../../results/piv/consolidated_package/package/figures/main/figM4_b_positions_and_distance.png)): l'errore in funzione della distanza euclidea dal vettore valido più vicino è **non monotono**: parte da `41,8 / 55,1 K` (U-Net / GLU a `0 mm`), raddoppia a **`81,1 / 99,2 K` nella corona `(2, 5] mm`** subito fuori dalla finestra (dove escono i rami freddi del getto), e scende a **`21,0 / 16,6 K` oltre `20 mm`** (56,4 % della slice), dove il gas combusto è quasi isotermo e guidato da $(\mathrm{NH}_3, \phi)$. L'accuratezza globale di `PIV-B` non implica quindi capacità di estrapolare il fronte di fiamma a grande distanza.
5. **Il risultato negativo decisivo: dicotomia fra metrologia a maschera fissa e fragilità geometrica** ([figM3](../../results/piv/consolidated_package/package/figures/main/figM3_transfer_matrix_best.png), [figM5](../../results/piv/consolidated_package/package/figures/main/figM5_sensitivities_forest.png), [Atlante 05e](../../results/piv/consolidated_package/package/figures/atlas/05_transfer_and_coverage/atlas_rej_flag_vs_sub_nodes.png)):
   - **A maschera invariata**, tutte le 9 sensibilità fisiche (`SENS-TAIL`, `SENS-RHO0`, `SIGLO`, `SIGHI`, `SENS-TH`, `SENS-REJ-*-sub` 3×3 e 5×5) spostano la RMSE di **meno di `0,4 K`** (`< 1,4 %`), entro la dispersione fra seed di `T2` (`±0,70 K`).
   - **Al cambio di maschera o posizione**, le reti crollano: `SENS-REJ-clu-flag-A` (`+10,03 K` U-Net, `+2,33 K` GLU — danneggiando persino i nodi validi non rigettati di U-Net da `26,4` a `36,3 K`), `SENS-EDGE-A` (`+14,9 / +13,6 K`), `SENS-EDGE-B-in` (`+32,2 K` U-Net, **`+341,9 K` GLU**), `SENS-SWAP-B-in` (`+96,1 K` U-Net, **`+378,9 K` GLU**), e trasferimenti `A↔B` / `B-down` / `B-off` (`+118` fino a `+364 K`). I controlli sul cluster (§2.2) escludono un bug di pipeline e confermano un fallimento reale fuori distribuzione dei modelli allenati su una singola maschera statica.
6. **Ponte di batching GLU (`T7`) finalmente chiuso in modo omogeneo su `E0`** ([figM8](../../results/piv/consolidated_package/package/figures/main/figM8_best_vs_last_and_glu_bridge.png) destra, [glu_bridge_t7_e0_per_seed.csv](../../results/piv/consolidated_package/package/tables/confirmatory/glu_bridge_t7_e0_per_seed.csv)):
   - Tutti e 6 i checkpoint `best`/`last` di `T7` sono stati valutati su `E0` con protocollo identico a Missione 00 / Fase 3 (tutti i 6 gate di replay VAL passano entro `0,0011 K`):
     - **VAL `E0` (`best`)**: T7 (`mb=1, accum=8`) **`43,20 ± 3,97 K`** (`s0=39,22`, `s1=47,16`, `s2=43,22`) vs M00 (`batch=8`) **`42,73 ± 1,08 K`** (`s0=43,15`, `s1=41,50`, `s2=43,54`) — media `Δ = +0,47 K` (per seed: `−3,93`, `+5,66`, `−0,32 K`). Su `last`: `44,46 ± 3,58 K`.
     - **`seen220` `E0` (`best`)**: T7 **`48,34 ± 2,86 K`** vs M00 **`50,07 ± 1,70 K`** — media `Δ = −1,72 K` (per seed: `−4,06`, `+1,98`, `−3,08 K`). Su `last`: `47,00 ± 3,52 K`.
     - Controllo incrociato su `IDEAL-A / PIV-A / IDEAL-full` (stessa osservazione, vs Fase 3 M00 GLU `p_on` `best`, VAL): `45,09 vs 45,18`, `45,39 vs 45,50`, `45,23 vs 45,24 K`.
   - **Conclusione sostenuta:** non emerge alcun degrado medio sistematico dovuto a `microbatch=1 / accum=8`; tuttavia la dispersione fra i 3 seed T7 su VAL (`3,97 K`) è nettamente superiore a quella di M00 (`1,08 K`) e i delta per seed hanno segno opposto, quindi il campione `n=3` **non dimostra equivalenza statistica**.
7. **Fase 3 completata con `U4` e `U6` (U-Net dense del Mese 2)** ([u4_u6_phase3_summary.csv](../../results/piv/consolidated_package/u4_u6_phase3/u4_u6_phase3_summary.csv)):
   - `U4` (`p_on`, seed 0, replay `E3` esatto a `0,0000 K`): `E3 = 26,93 K`, `E4* = 26,98 K` (`+0,05 K`), `E5* = 27,79 K` (`+0,80 K` vs `E4*`) su VAL (`37,68 / 37,69 / 39,11 K` su `seen220`). Rispetto a `U4` (allenata sul cache Mese 2), `T1` (`IDEAL-full = 24,28 K` VAL / `31,78 K` seen, cache `C149` + ricetta `S7`) guadagna ~2,6 K VAL / ~5,9 K seen.
   - `U6` (`p_off`, seed 0, replay `E3` esatto a `0,0000 K`): `E3 = 39,67 K`, `E4* = 39,79 K` (`+0,12 K`), `E5* = 41,13 K` (`+1,34 K` vs `E4*`) su VAL (`51,03 / 51,16 / 52,72 K` su `seen220`).
   - *Dichiarazione sui bordi:* `E4*` ed `E5*` applicano il filtro MHG ($W=1,3\text{ mm}$) troncato e rinormalizzato su tutti i $16\,384$ nodi senza esclusione della fascia di bordo, perché `U4`/`U6` non hanno canale di maschera (`roadmap_tecnica_piv.md` §4.2).
8. **Costi computazionali riconciliati da `sacct -D`** ([compute_accounting_phases.csv](../../results/piv/consolidated_package/package/tables/exploratory/compute_accounting_phases.csv), [Atlante 07b](../../results/piv/consolidated_package/package/figures/atlas/07_compute_and_status/atlas_compute_gpu_hours_and_preemptions.png)):
   - Campagna originale Missione 02 (`2026-11-27`–`2026-12-03`, escludendo 29 job `ni_*` di Missione 00 = `5,95 GPU-h`): **`626,43 GPU-h` totali** (`558,11` training incl. migrazione di `T5-ideal-glu-s0` `36,33 h`, `7,50` estensioni `1000->1200`, `48,95` valutazioni Fase 4, `11,15` Fase 3, `0,73` profilazione/smoke F2.7, `0,00 GPU-h / 0,75 CPU-h` orchestrazione/post-processing), con **44 preemption** (`PREEMPTED`) e **55 requeue** pianificati su wall-limit (`REQUEUED`). Lo scarto rispetto alle `617,99 GPU-h` stimate da Neon (`+8,44 GPU-h`) è spiegato al 100 % dai job del 27 novembre (Fase 3 e F2.7) assenti dall'estrazione troncata `2026-11-28..12-03`. I job di consolidamento del 4 dicembre (`31703281` smoke `0,01 h`, `31703459` GPU eval T7+U4/U6 `0,20 h`, `31703462` CPU postproc `0,00 GPU-h`) sono tracciati separatamente.

---

### 1.3 Problemi corretti in questo consolidamento

1. **Provenienza e riproducibilità:** recuperata l'evidenza forense dell'originale (`working_tree_clean=false` dovuto unicamente al file untracked `.git_commit`, zero diff sui sorgenti) e rigenerato l'intero pacchetto consolidato dal commit pulito `fbe7a1b` (`working_tree_clean=true`, `dirty_entries=[]`) in destinazione distinta, lasciando intatto `results/piv/final_package/`.
2. **Ponte T7:** eseguita la valutazione GPU omogenea su `E0` per tutti i 6 checkpoint `best`/`last` di `T7` con gate di replay verificati; corretti `glu_bridge_t7.csv` (mai più sottrazione di `M00 R0` da osservazioni PIV), aggiunto `glu_bridge_t7_e0_per_seed.csv` e rifatto `figM8` destra.
3. **Dispersioni per condizione e completezza metriche:** corretto `condition_vs_vref.csv` (media delle repliche prima della std fra training seed, risolvendo l'errore `0,866×`/`0,926×`), aggiunta `per_condition_compact.csv.gz` a piena precisione float64 con `iso2100_sym_dist_mm`, `iso2100_p95_dist_mm`, `iso1800_p95_dist_mm`, `p95_abs_error_K`, `abs_bias_K` e conteggi validi/vuoti/pieni, e aggiunta `t1_s0_sensitivity.csv`.
4. **Figure principali e atlante:** separate le scale metrologiche vs OOD in `figM2` e `figM5`; corretto il contrasto cromatico invertito in `figM3` e `Atlante 05`; separati U-Net e GLU in `Atlante 05e`; eliminata la sovrapposizione titoli in `Atlante 02c`; chiarite semantica di `abs_bias_K` (`Atlante 03c`), `p95_abs_error_K`, distanze fra isoterme (`figM6`), mappe di variabilità RMSE (`Atlante 04c`) e saturazioni cromatiche (`p98`/`p99`); rimosso il link rotto in `INDEX.md`.
5. **Accounting Slurm:** ricostruito da `sacct -D` completo (`2026-11-27..12-04`) con mappatura completa job/array→run inclusa la migrazione, eliminando i CSV da 1 byte e il fallback fuorviante su `summary.json["elapsed_s"]` in `Atlante 07b`.
6. **Audit sui dati originali del cluster e chiusura U4/U6:** verificati sul cluster 70/70 gate, 12/12 checkpoint su disco, 12/12 `obs_hash` U-Net/GLU, 11/11 ricalcoli metriche da `.npz`, diagnostica + riproduzione GPU esatta di GLU `SENS-EDGE/SWAP`, e completate le valutazioni `U4`/`U6` su `E3`/`E4*`/`E5*`.

---

### 1.4 Conclusioni sostenute e questioni aperte

**Conclusioni sostenute (sviluppo su `VAL123` + `seen220`, temperatura LES):**
- Su questa LES, una PIV virtuale a pieno campo (`PIV-A`) permette una ricostruzione accurata di $T$, molto superiore al 5 % casuale storico e vicina al controllo ideale sugli stessi nodi (`+2,0 K` U-Net, entro dispersione GLU).
- La **perdita di copertura (`A -> B-in`) domina** rispetto al filtro spaziale (quasi nullo su questa LES già liscia) e al rumore correlato PIV (~0,5–1,8 K).
- Le reti allenate su una singola maschera statica sono robuste a perturbazioni metrologiche a maschera invariata (`< 0,4 K`) ma **estremamente fragili a qualunque cambio di maschera o posizione della finestra** (`+6,6` fino a `+379 K`), confermato come fallimento OOD reale del modello e non bug di pipeline.
- U-Net batte nettamente GLU in RMSE globale, getti freddi e costo computazionale (~20–60× più economica), ma presenta un forte bias scalare negativo su `40NH3_0.9` che degrada `high_iou` e `iso2100` su VAL.

**Questioni aperte (da discutere prima di qualunque decisione su nuovi training o apertura di TEST):**
- Tutti i numeri su condizioni non viste poggiano sulle sole **3 condizioni di `VAL123`** (senza `80NH3`) usate per la selezione; la generalizzazione confermativa resta aperta finché `TEST` rimane chiuso.
- Restano aperti i meccanismi causali (mantenuti come **ipotesi**, non dimostrati): (a) perché U-Net sviluppi il bias negativo su `40NH3_0.9`; (b) quale quota dell'errore basso oltre `20 mm` in `PIV-B` dipenda dal prior $(\mathrm{NH}_3, \phi)$ rispetto alle velocità istantanee; (c) il ruolo relativo di overfitting alla maschera statica vs decoder `top_k=16` nel collasso GLU su `SENS-EDGE-B-in` / `SENS-SWAP-B-in`.
- Restano aperti i limiti fisici dichiarati in R1/R2: risoluzione LES già liscia, conferma dagli autori RealPDEBench su orientamento `(vi, vj, vk)`, rigetti non calibrati in fiamma, e assenza di validazione sperimentale di $T$.

---

## Parte 2 — Appendice tecnica

### 2.1 Tabella dei rilievi Sol / Neon: esito, evidenza e intervento

| ID / Tema | Fonte | Esito verifica | Evidenza diretta | Intervento eseguito |
|---|---|---|---|---|
| `working_tree_clean=false` senza diff | Sol §2.3, Neon §1.1 | **Spiegato e risolto** | In `official_thesis_piv_run` su Engaging: `HEAD = 1b3012d`, `git diff HEAD = 0 byte`, unico file untracked `?? .git_commit` (41 byte, 27 nov 2026), whitelisted da `piv_postprocess.sbatch` ma non da `_git_info()`. | Archiviata prova forense ([original_postproc_repo_forensics.txt](../../results/piv/consolidated_package/provenance_audit/original_postproc_repo_forensics.txt)); rigenerato pacchetto consolidato da commit pulito `fbe7a1b` con `working_tree_clean=true`. |
| Ponte T7 (`glu_bridge_t7.csv` e `figM8` destra) | Sol §2.4 P1 / §8.3, Neon §1.2 N1 | **Confermato e riparato** | `compute_glu_bridge_table` sottraeva M00 `R0` (`E0`) alle 35 configurazioni PIV di T7; `76_piv_eval.py` saltava il replay per `HIST-5PCT`. | Valutati su GPU tutti i 6 checkpoint `best`/`last` di T7 su `E0` (`79_piv_t7_e0_eval.py`, 6/6 replay `<=0,0011 K`); riscritto `glu_bridge_t7.csv`, aggiunto `glu_bridge_t7_e0_per_seed.csv`, rifatto `figM8` destra; mantenuta conclusione cauta (no equivalenza statistica su `n=3`). |
| Std per condizione mescola seed e repliche | Sol §2.4 P2 | **Confermato e riparato** | `compute_exploratory_tables` calcolava `std` direttamente sulle righe seed × replica (`GLU IDEAL-A 0NH3_1.05`: `3,9647` invece di `4,5781 K`). | Corretto `piv_aggregate.py`: media repliche per seed prima di media/std fra seed; aggiornati `condition_vs_vref.csv` e `Atlante 03a`. |
| Accounting Slurm vuoto / `Atlante 07b` su `elapsed_s` | Sol §2.4 P3, Neon §1.2 N4 | **Confermato e riparato** | `piv_manifest.json` non aveva `slurm_accounting`; `sacct_2026-11-28..12-03` ometteva il 27 nov (`+8,44 GPU-h`). | Esportato `sacct -D` completo (`2026-11-27..12-04`), filtrato su `piv_*` (esclusi 29 job `ni_*` = `5,95 h`), mappati 100 % dei job/array incl. migrazione (`626,43 GPU-h`, 44 preemption, 55 requeue); rifatto `Atlante 07b` senza fallback su `elapsed_s`. |
| Scale compresse in `figM2` e `figM5` | Sol §7, Neon §1.2 N5a | **Confermato e riparato** | Effetti `< 1–16 K` schiacciati da OOD `300–440 K` su asse lineare unico. | Divisi `figM2` (`C1–C7, C12` vs `C8–C11`) e `figM5` (maschera invariata vs maschera variata) in due pannelli affiancati con tutti i dati preservati. |
| Contrasto testo illeggibile in `figM3` e `Atlante 05` | Neon §1.2 N5b | **Confermato e riparato** | Condizione colore testo invertita rispetto a colormap `viridis_r` / `cividis_r`. | Invertita la soglia colore per le colormap `*_r` (testo bianco su celle scure, nero su celle chiare). |
| `Atlante 05e` media U-Net e GLU insieme | Sol §2.4 P3, Neon §1.2 N5c | **Confermato e riparato** | `piv_plots_atlas.py` mediava le due famiglie in un'unica barra. | Separati U-Net e GLU in due pannelli affiancati (`1 × 2`) con asse y condiviso. |
| Sovrapposizione titoli `Atlante 02c`, etichette `03c`/`04c`/`M6`/`M7` | Sol §2.4/5.4/6.1, Neon §1.2 N5d-e | **Confermato e riparato** | Titolo `02c` sovrapposto; `03c` scriveva `|Bias| medio firmato`; saturazioni p98/p99 non dichiarate su colorbar. | Corretti layout `02c`, etichetta `abs_bias_K` in `03c`, chiariti `std delle mappe RMSE` in `04c`, `p95`/`peak`/bordi binari in `M6`, saturazioni `p98`/`p99` in `M7`/`04`/`06`. |
| Link rotto `per_condition.csv.gz` in `INDEX.md` e metriche assenti dal light (`iso2100`) | Sol §2.3/11.4, Neon §1.1 | **Confermato e riparato** | `INDEX.md` linkava `per_condition.csv.gz` (51 MB, non committato); `per_condition_light` ometteva `iso2100`, `p95_abs_error_K`, `abs_bias_K`. | Pubblicata `per_condition_compact.csv.gz` (18 MB, piena precisione float64, 20 colonne incluse `iso2100_*`, `p95_abs_error_K`, `abs_bias_K`) + `condition_vs_vref.csv` arricchita con conteggi validi/vuoti/pieni; `INDEX.md` verificato a `0` link rotti (`65/65`). |
| `U4` e `U6` (U-Net dense Mese 2) assenti dalla Fase 3 | Sol §8.2, Neon §1.2 N3 | **Confermato e completato** | Checkpoint `best.pt` reperiti su Engaging con SHA256 e cache `seen`/`val` bit-identici a `C149`. | Valutati `U4` e `U6` su `E3`, `E4*`, `E5*` (`80_piv_u4_u6_phase3_eval.py`, replay `E3` a `0,0000 K`), con dichiarazione esplicita del diverso trattamento dei bordi. |
| Riconciliazione `phase3_macro_by_unit.csv` | Sol §8.1, Neon §1.2 N2 | **Confermata con distinzione** | Disegno bilanciato (`20×11=220` seen, `3×41=123` VAL); scarto vs `M00 R0` su `E0` `<= 4,34e-5 K` su RMSE/MAE/bias/cRMSE. | Confermata esattezza per metriche globali finite; distinta esplicitamente la non-equivalenza automatica per metriche regionali/isoterme con frame vuoti o `NaN` in OOD. |
| Audit sui dati originali sul cluster & diagnostica GLU `EDGE`/`SWAP` | Sol §7/11.4, Neon §1.4 | **Eseguito (nessun bug di pipeline)** | Audit mirato su campione + riproduzione GPU (`1,22e-4 K`, `obs_hash` bit-identico). | Confermata integrità della catena (§2.2); meccanismo interno (overfitting maschera vs `top_k=16`) mantenuto come ipotesi. |
| `PIV-T1-unet-s0` (`budget_exhausted`) | Sol §3.1, Neon §1.3 | **Mantenuto + sensibilità** | Mantenuto nei risultati principali; sensibilità `n=4` pubblicata in `t1_s0_sensitivity.csv`. | Nessun cambio di segno sui contrasti (`C1`: `+2,04 -> +2,27 K`; `C2`: `+1,06 -> +1,25 K`). |

*(Nota su disaccordi/sfumature fra revisori: sulla chiusura del ponte T7, Neon riteneva il confondente già chiuso da `summary.json` + Fase 3 mentre Sol richiedeva una valutazione omogenea su `E0` e cautela sulla dispersione fra 3 seed; in base alle evidenze abbiamo eseguito la valutazione omogenea su `E0` e adottato la formulazione cauta che non dichiara equivalenza statistica su `n=3`. Sui meccanismi di `SENS-EDGE`/`SENS-SWAP`, il controllo su cluster esclude bug di pipeline ma non isola causalmente il peso di overfitting alla maschera rispetto a `top_k=16`, che restano quindi ipotesi.)*

---

### 2.2 Verifiche eseguite sui dati originali del cluster e materiali mancanti

Tutti gli output dell'audit sono archiviati in [provenance_audit/targeted_cluster_audit.json](../../results/piv/consolidated_package/provenance_audit/targeted_cluster_audit.json) e [gpu_smoke_and_glu_repro.txt](../../results/piv/consolidated_package/provenance_audit/gpu_smoke_and_glu_repro.txt):

1. **Scansione di tutti i 70 `gate_replay.json` / `SAME_AS_BEST.json` della campagna originale:**
   - **63/70 passati** (`max_abs_delta_K = 7,12×10⁻⁶ K`); **1/70 `same_as_best`** (`PIV-T1-unet-s0/last`, epoca 1200); **6/70 marcati `applicable=false`** (`PIV-T7-glu-s0/s1/s2` `best`/`last`), ora **tutti e 6 chiusi** dai nuovi `gate_replay_E0.json` (scarto massimo `1,08×10⁻³ K` su VAL `E0`); **0 falliti, 0 mancanti**.
2. **Verifica fisica su disco dei checkpoint (campione 12/12):**
   - `PIV-T1-unet-s0`, `PIV-T2-unet-s0`, `PIV-T4-unet-s0`, `PIV-T5-piv-glu-s0`, `PIV-T6-piv-glu-s0`, `PIV-T7-glu-s0` (`best` e `last`): corrispondenza **100 %** su SHA256 del file `.pt`, `epoch`, `state_dict` SHA256 e `run_identity`.
3. **Identità di frame, condizioni e osservazioni fra U-Net e GLU (12/12 coppie):**
   - `PIV-T2-unet-s0` vs `PIV-T5-piv-glu-s0` (`PIV-A`, `IDEAL-A`, `SENS-EDGE-A`) e `PIV-T4-unet-s0` vs `PIV-T6-piv-glu-s0` (`PIV-B-in`, `SENS-EDGE-B-in`, `SENS-SWAP-B-in`), su `val_eval` (123 frame) e `seen_train_eval` (220 frame): corrispondenza **esatta 100 %** su `sim_id`, `frame_index`, `condition`, `obs_hash`, `observed_mask_hash`, `valid_mask_hash`.
4. **Ricalcolo indipendente delle metriche dai campi salvati `fields_selected_best.npz` (11/11 casi):**
   - Inclusi caso A (`PIV-T2-unet-s0`, `PIV-T5-piv-glu-s0`), caso B (`PIV-T4-unet-s0`, `PIV-T6-piv-glu-s0`), condizione `40NH3_0.9`, condizione difficile `80NH3_1.2` (`seen_train_eval`), e casi catastrofici GLU `SENS-EDGE-B-in` / `SENS-SWAP-B-in`: tutte le metriche (`rmse`, `mae`, `bias`, `crmse`, `high_rmse`, `high_iou`, `jet_rmse`, `peak`, `p95`, `iso1800`, `iso2100`) coincidono con i CSV per-frame entro `~10⁻⁷–10⁻⁴ K` (precisione float32 di archiviazione `.npz`) e `0,0 mm` sulle isoterme (a parità di `steps_mm`).
5. **Conteggi validi/vuoti/pieni per metriche regionali e isoterme:**
   - Su tutto il campione ispezionato (`PIV-A`, `PIV-B-in`, `PIV-B-down`, `SENS-EDGE-*`, `SENS-SWAP-*`), per `PIV-T2/T4/T5/T6-s0` `omega_high_empty = 0` e `iso1800/2100_valid = 123/123` (VAL) e `220/220` (seen) tranne i noti casi OOD con isoterme non valide (es. GLU `PIV-A -> PIV-B-down`, ora tracciati in `condition_vs_vref.csv` tramite `mean_n_omega_high_empty`, `mean_n_iso1800_valid`, `mean_n_iso2100_valid`, `*_pred_empty`, `*_pred_full`).
6. **Diagnostica del collasso GLU `SENS-EDGE-B-in` e `SENS-SWAP-B-in` (`PIV-T6-piv-glu-s0` `best`, `0NH3_1.05` f400):**
   - Riproduzione GPU (`node3006`, `31703281`) dei campi salvati in `.npz`: `max_abs_diff = 1,22×10⁻⁴ K` su tutti e tre i casi (`PIV-B-in`, `SENS-EDGE-B-in`, `SENS-SWAP-B-in`) e `obs_hash` bit-identico al CSV originale (`74f23b1e...` su `SENS-SWAP-B-in`).
   - Coordinate, maschere e velocità normalizzate dei token sono tutte finite e nei range fisici attesi (nessun `NaN`, nessuna trasposizione o bug di indicizzazione).
   - In `SENS-EDGE-B-in` (`1 496` token, 2 righe/colonne di bordo rimosse), l'errore **dentro** i nodi osservati resta completamente normale (`rmse_obs = 56,06 K`, `bias = −2,83 K`, meglio dei `64,46 K` di `PIV-B-in`), mentre l'errore **fuori** dalla finestra esplode a **`329,20 K`** (`bias = −105,78 K`). In `SENS-SWAP-B-in` (rettangolo ruotato `38×48`), l'errore sale sia dentro (`294,54 K`) sia fuori (`465,44 K`). Questo **esclude un bug di pipeline** e conferma un fallimento OOD reale del modello allenato su geometria fissa.
7. **Materiali non presenti nel repository Git (archiviati sul cluster):** checkpoint `.pt` (70 + 12 + 2), dataset `C149`, CSV per-frame grezzi (~19 GB), campi `.npz` e `per_condition.csv.gz` integrale a 88 colonne (51 MB, sostituito nel repo da `per_condition_compact.csv.gz` a 20 colonne a piena precisione).

---

### 2.3 Provenienza e riproduzione

- **Codice:** commit `fbe7a1b8acb26605d266e7162ed33010e751e134` su `mission02/results-consolidation`, eseguito in checkout pulito `/orcd/home/002/bontempi/projects/official_thesis_piv_consolidation` (`working_tree_clean = true`, `dirty_entries = []`, vedi [provenance.json](../../results/piv/consolidated_package/package/provenance.json)).
- **Input congelati (invariati):** specifica `configs/observations/piv_observation_spec_v1_1.yaml` (`sha256: 607510895c24a324a230e3f96a739daf6507f30c531693ffbc7bb2f0a2d842d2`), statistiche `data/manifests/train_norm_stats_month2_fit.json` (`sha256: 678263fb4cb2598350b8fd69a71ce4843f747aa61c19556cf7f0f9c5c3ceac0e`), valutazioni valide riusate in sola lettura da `/home/bontempi/official_thesis_piv_eval/`.
- **Job di consolidamento (2026-12-04, separati dalle `626,43 GPU-h` della campagna originale):**
  - `31703281` (`piv_cons_smoke_gpu`, L40S, `00:00:23`, `0:0`): smoke T7 `E0` + `U4` + riproduzione GPU `SENS-EDGE/SWAP`.
  - `31703459` (`piv_cons_eval_gpu`, L40S, `00:12:11`, `0:0`, `0,20 GPU-h`): valutazione completa 6 checkpoint T7 su `E0` + `U4`/`U6` su `E3`/`E4*`/`E5*` → `/home/bontempi/official_thesis_piv_eval_consolidation/`.
  - `31703462` (`piv_cons_postproc`, 8 CPU, `00:04:47`, `0:0`): rigenerazione completa → `/home/bontempi/official_thesis_piv_package_consolidated/`.
- **Integrità pubblicata:** [SHA256SUMS](../../results/piv/consolidated_package/SHA256SUMS) verifica `195/195` file `OK`; [INDEX.md](../../results/piv/consolidated_package/package/INDEX.md) verifica `65/65` link validi (`0` rotti).

---

### 2.4 Differenze fra pacchetto originale (`final_package`) e consolidato (`consolidated_package`)

| Artefatto | Differenza numerica / strutturale | Spiegazione |
|---|---|---|
| `per_run_scenario`, `cell_seed_summary`, `confirmatory_contrasts`, `sensitivity_summary`, `b_positions_and_distance`, `rej_node_metrics`, `transfer_matrix_best/last` | **`max_num_diff = 0,000e+00`** (8/8 tabelle bit-identiche) | Conferma la piena riproducibilità delle aggregazioni principali dal commit pulito `fbe7a1b`. |
| `glu_bridge_t7.csv` (+ nuovo `glu_bridge_t7_e0_per_seed.csv`) | Aggiunte righe `E0` (`best`/`last`, VAL/seen) abbinate a `M00 R0`; righe PIV abbinate solo a Fase 3 M00 GLU sulla stessa config; rimosse sottrazioni incompatibili | Risolve il confronto mele-con-pere del vecchio `glu_bridge_t7.csv` (P1/N1). |
| `condition_vs_vref.csv` | Medie invariate (`0,0000 K`); `rmse_std_K` ricalcolate fra seed dopo media delle repliche (es. `GLU IDEAL-A 0NH3_1.05`: `3,9647 -> 4,5781 K`; `U-Net PIV-B 40NH3_0.9`: `6,5410 -> 7,0645 K`); aggiunte colonne full-precision `iso2100`, `p95`, `abs_bias` e conteggi validi/vuoti/pieni | Risolve il mescolamento seed × replica (P2) e integra le metriche mancanti dal light. |
| `per_condition_compact.csv.gz` | Sostituisce `per_condition_light.csv.gz` (5 cifre, 15 col) con 20 colonne a piena precisione float64 inclusi `iso2100_sym_dist_mm`, `iso2100_p95_dist_mm`, `p95_abs_error_K`, `abs_bias_K` | Consente ricalcoli esatti per condizione anche su `iso2100` senza eccedere i limiti Git. |
| `t1_s0_sensitivity.csv` | Nuova tabella confermativa | Esplicita la sensibilità `n=5` vs `n=4` (escluso `T1-unet-s0` `budget_exhausted`). |
| `compute_accounting_{jobs,phases,by_run}.csv` | Da vuoti (`1 byte`) / `NaN` a `282` record job, `6` fasi (`626,43 GPU-h`, 44 preemption, 55 requeue) e `35/35` run riconciliati | Ripara l'omissione di `slurm_accounting` nel manifest originale (N4/P3). |
| `u4_u6_phase3/u4_u6_phase3_summary.csv` | Nuovo ancoraggio Fase 3 per `U4`/`U6` su `E3`/`E4*`/`E5*` | Completa la roadmap §4.1–4.2 (N3). |
| `figM2`, `figM3`, `figM5`, `figM8`, `Atlante 02c/03a/03c/04/05/06/07b` | Rigenerate con scale separate, contrasto corretto, famiglie separate in `05e`, ponte `E0` in `M8`, accounting `sacct -D` in `07b`, etichette e saturazioni esplicite | Risolve tutti i difetti grafici e semantici rilevati da Sol e Neon. |
