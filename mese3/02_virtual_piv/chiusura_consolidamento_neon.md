# Rapporto di chiusura — Verifica del consolidamento Missione 02 (Neon)

- **Revisore:** Neon
- **Branch consolidato esaminato:** `mission02/results-consolidation` @ `974e33bff04fc009dc7bc589bad36f2666ffa2de`
- **Branch di chiusura:** `mission02/consolidation-closure-neon` (nessuna modifica a `final_package/` né a `consolidated_package/`)
- **Data:** 4 dicembre 2026
- **Scope:** verifica mirata delle correzioni richieste (punti 1–6); nessun nuovo scouting, nessuna nuova campagna, nessun training/inferenza/accesso a TEST.

---

## 1. Esito sintetico sui 6 punti di verifica

| # | Controllo | Esito | Evidenza diretta verificata |
|---|---|---|---|
| **1** | **T7 su `E0` omogeneo, tabella e figura** | **Verificato** | Tutti i 6 checkpoint (`best`/`last`, seed 0–2) valutati su `E0`: replay VAL entro `0,0011 K` (`seen` replica 0 entro `0,00042 K`; media 3 repliche `48,34 ± 2,86 K`). In [glu_bridge_t7.csv](../../results/piv/consolidated_package/package/tables/confirmatory/glu_bridge_t7.csv) nessuna riga non-`E0` sottrae più `M00 R0` (le righe PIV confrontano solo con Fase 3 M00 GLU sulla stessa config). [glu_bridge_t7_e0_per_seed.csv](../../results/piv/consolidated_package/package/tables/confirmatory/glu_bridge_t7_e0_per_seed.csv) e [figM8](../../results/piv/consolidated_package/package/figures/main/figM8_best_vs_last_and_glu_bridge.png) destra sono corretti e leggibili. La cautela su `n=3` (no equivalenza statistica) è esplicita (righe 68, 111, 124). |
| **2** | **Std per condizione dopo media repliche per seed** | **Verificato** | Ricalcolate indipendentemente tutte le `14 490 / 14 490` righe di [condition_vs_vref.csv](../../results/piv/consolidated_package/package/tables/exploratory/condition_vs_vref.csv) da [per_condition_compact.csv.gz](../../results/piv/consolidated_package/package/tables/confirmatory/per_condition_compact.csv.gz) (media delle 3 repliche per seed prima di media e `std ddof=1` fra seed): `max_mean_diff = 1,14×10⁻¹³`, `max_std_diff = 4,26×10⁻¹⁴`. |
| **3** | **Accounting riconciliato (migrazione + consolidamento)** | **Verificato (con nota minore)** | [compute_accounting_phases.csv](../../results/piv/consolidated_package/package/tables/exploratory/compute_accounting_phases.csv) (6 fasi, `626,43 GPU-h`, 44 preemption, 55 requeue), [compute_accounting_jobs.csv](../../results/piv/consolidated_package/package/tables/exploratory/compute_accounting_jobs.csv) (282 record, 0 job `ni_*`, 0 job di consolidamento mescolati) e [compute_accounting_by_run.csv](../../results/piv/consolidated_package/package/tables/exploratory/compute_accounting_by_run.csv) (35/35 run popolati, `0 NaN`, inclusa migrazione `31217896_0` = `36,33 GPU-h` su `PIV-T5-ideal-glu-s0` per un totale di `82,88 GPU-h`). *Nota minore:* i 3 job di consolidamento del 4 dicembre (`0,21 GPU-h`) sono tenuti separati e documentati nel testo/log Slurm, ma non compaiono nel file grezzo `sacct_2026-11-27_2026-12-04.psv` (esportato prima della loro chiusura). |
| **4** | **Figure corrette nei punti segnalati** | **Verificato** | Ispezione visiva completata su `figM2`, `figM3`, `figM5`, `figM8` e `Atlante 02c/03c/05e/07b`: scale separate in `figM2` e `figM5`; contrasto testo corretto e saturazione `p2–p98` dichiarata in `figM3`; ponte `E0` pulito in `figM8` destra; U-Net e GLU separati in `Atlante 05e`; accounting `sacct -D` impilato in `Atlante 07b`; titolo `02c` ed etichetta `abs_bias_K` in `03c` corretti. *(Solo dettagli cosmetici trascurabili: lieve tocco del segno «−» sui marker rossi in `figM2` sinistra e legenda vicina al seed superiore di `VAL last` in `figM8` destra.)* |
| **5** | **Provenienza pulita, controlli cluster, tabelle invariate** | **Verificato** | [provenance.json](../../results/piv/consolidated_package/package/provenance.json): `working_tree_clean = true`, `dirty_entries = []`, `git_sha = fbe7a1b8...`; `SHA256SUMS`: `195/195 OK`; `INDEX.md`: `65/65` link validi; `risultati_consolidati.md`: `29/29` link validi. Snapshot `results/piv/final_package/` 100 % invariato (`git diff` vuoto). Tutte le 9 tabelle confermative principali + `r4_decision_indicators.json` sono **bit-identiche** (`max_num_diff = 0,000e+00`, `str_diff = 0`). Audit forense (`?? .git_commit`), controlli sul cluster (`targeted_cluster_audit.json`, `gpu_smoke_and_glu_repro.txt`) e chiusura `U4`/`U6` (`u4_u6_phase3_summary.csv`, replay `E3` a `0,0000 K`) sono tutti archiviati e coerenti. |
| **6** | **Affermazioni più forti delle evidenze** | **Parzialmente incompleto (solo formulazioni)** | Restano **3 formulazioni da moderare** in [risultati_consolidati.md](risultati_consolidati.md) (nessuna cambia i numeri; dettagli al §2). |

---

## 2. Separazione: problemi che cambiano i numeri vs formulazioni da moderare

### 2.1 Problemi che cambiano i numeri
**Nessuno.** Tutti i numeri confermativi ed esplorativi ricalcolati coincidono a precisione macchina, e tutte le correzioni numeriche richieste (`T7 E0`, `condition_vs_vref.csv`, `compute_accounting_*`, `U4`/`U6`) sono chiuse e coerenti.

### 2.2 Formulazioni da moderare in `risultati_consolidati.md` (rettifiche testuali indispensabili)

1. **Overclaim sull'esclusione di bug e sulla conferma causale di `SENS-EDGE`/`SENS-SWAP` (righe 62, 94, 121, 124, 145):**
   - *Testo attuale:* «escludono un bug di pipeline e confermano un fallimento reale fuori distribuzione» / «Eseguito (nessun bug di pipeline)».
   - *Rettifica necessaria:* riprodurre su GPU il campo salvato in `.npz` (`1,22×10⁻⁴ K`), verificare finitezza/range di coordinate e velocità normalizzate e ricalcolare le metriche dai `.npz` **esclude corruzione I/O, non-determinismo, mismatch di `obs_hash` e bug nel calcolo delle metriche**, ma **non esclude ogni possibile bug interno al forward del modello** né dimostra il meccanismo causale (già opportunamente tenuto come ipotesi a riga 99). Sostituire «escludono un bug di pipeline» con «non mostrano anomalie di I/O, input, `obs_hash` o metriche e sono coerenti con un comportamento OOD del modello (meccanismo causale non dimostrato)».
2. **Attribuzione dell'accuratezza fuori campo (`> 20 mm`) a $(\mathrm{NH}_3, \phi)$ come fatto (riga 59 vs riga 99):**
   - *Testo attuale (riga 59):* «dove il gas combusto è quasi isotermo **e guidato da $(\mathrm{NH}_3, \phi)$**».
   - *Rettifica necessaria:* riga 99 dichiara correttamente che la quota attribuibile al prior $(\mathrm{NH}_3, \phi)$ rispetto alle velocità istantanee **non è dimostrata** senza un controllo dedicato (es. `p_off` su `PIV-B`). Moderare riga 59 in «dove il gas combusto è quasi isotermo (ipotesi da verificare con controllo dedicato: contributo del prior $(\mathrm{NH}_3, \phi)$ vs informazione dalle velocità)».
3. **Distinzione fra `IDEAL-B − IDEAL-A` (`C5`) e `PIV-B − PIV-A` (riga 52):**
   - *Testo attuale (riga 52):* «Riduzione del campo di vista `A -> B-in` (`C5`): `+16,13 ± 1,44 K` (U-Net VAL; `+26,06 K` seen) e `+11,73 ± 2,77 K` (GLU VAL; `+23,25 K` seen)».
   - *Rettifica necessaria:* esplicitare che `C5` è il contrasto fra controlli ideali **`IDEAL-B-in − IDEAL-A`**, affiancando il corrispondente delta fra osservazioni PIV **`PIV-B-in − PIV-A`** (`+16,13 K` U-Net VAL / `+26,19 K` seen; `+10,96 K` GLU VAL / `+25,34 K` seen), così da non sovrapporre i due confronti.
4. **Rifinitura minore su `T7` (riga 63):** sostituire «finalmente chiuso» con «valutato in modo omogeneo su `E0`», in piena coerenza con la già corretta avvertenza di riga 68 («non dimostra equivalenza statistica su `n=3`»).

---

## 3. Verdetto di chiusura

- **Correzioni numeriche, di provenienza, di accounting e grafiche:** **tutte verificate e chiuse.**
- **Rettifiche residue indispensabili:** solo le **3 moderazioni testuali** in `risultati_consolidati.md` elencate al §2.2 (nessun ricalcolo né rigenerazione di tabelle/figure necessari).
- **Pacchetto utilizzabile per discutere i risultati:** **SÌ** — `results/piv/consolidated_package/` è numericamente solido, tracciabile e pronto come base per discutere i risultati di sviluppo su `VAL123` + `seen220` (applicando le 3 moderazioni di linguaggio sopra prima di citare il testo in tesi o articoli, e mantenendo `TEST` chiuso fino a preregistrazione dedicata).
