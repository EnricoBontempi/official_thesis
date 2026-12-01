# Missione 03 — Analisi di DMF-Gen sul problema 02 (report progressivo)

**Stato del documento:** Fase 1 della [roadmap 03](roadmap03dmfgen.md) — *ricostruzione del problema 02 e dei training*. Consegnata il 1 dicembre 2026, **in attesa di discussione** con Enrico.
**Branch:** `mission03/dmfgen-analysis`, creato da `plan/month3-missions` @ `a4539caf783964e8ac50fc98fbc584609d33f339`.
**Perimetro:** solo lettura di documenti, configurazioni e codice. Nessun training, inferenza, job, accesso al cluster o modifica di codice, configurazioni, risultati o checkpoint. Nessuna valutazione di DMF-Gen: questo report descrive il problema su cui DMF-Gen verrà valutato nelle fasi successive.
**Modello usato per la consegna:** dichiarato nel messaggio di consegna della chat della missione 03.

**Sezioni previste del report progressivo** (le successive saranno aggiunte qui, senza report concorrenti):

| Parte | Contenuto | Stato |
|---|---|---|
| Fase 1 | Problema 02, contratto dei dati, operatore PIV, training, protocollo, stato delle evidenze | **Questa consegna** |
| Fase 2 | Matematica e codice di DMF-Gen, U-Net e GLU; giudizio preliminare | Non avviata |
| Fase 3 | Giudizio con i risultati 02 conclusi e verificati | Non avviata |

Etichette di stato usate in tutto il documento: **proposto** (scritto in un piano, non implementato), **deciso** (registrato in un documento di decisione), **implementato** (codice/configurazione presenti nel branch letto), **sottomesso** (job inviato secondo un documento operativo), **concluso** (documento operativo che ne registra la fine), **verificato** (risultato controllato e pubblicato in un pacchetto). Nessun risultato scientifico della campagna 02 è pubblicato nei branch letti: quindi in questo documento **nessuna voce della campagna è "verificata"**.

---

# PARTE 1 — Per Enrico

## 1.1 Il problema in una pagina

**Che cosa ricostruiamo.** Il campo istantaneo di temperatura T (128×128 nodi, in K) di una slice della LES di combustione swirl NH₃/CH₄ di RealPDEBench, a partire dalle sole velocità nel piano (vi, vj) osservate sulla stessa slice nello stesso istante, più i due parametri operativi NH₃ e φ. Nessuna temperatura entra in ingresso. Le architetture sono quelle già usate nella tesi: U-Net sparsa a 7 canali e GLU adattato a token.

**Perché passiamo alla PIV virtuale.** Fino al Mese 2 le reti ricevevano 819 velocità **esatte** in punti **casuali** (5 %). Nessun esperimento produce un dato del genere. La missione 00 aveva aggiunto rumore indipendente e lacune a dischi a quello stesso layout casuale: scenari sintetici utili, ma non legati a un apparato. Su indicazione di Linzheng (diario, 25 novembre), la missione 02 sostituisce queste osservazioni con quelle che restituirebbe **una PIV planare documentata**: la stereo-PIV del combustore modello GTMC del DLR (Stöhr et al. 2012), usata come *classe di misura*, non come riproduzione del nostro combustore.

**Come cambia l'osservazione.** Una PIV restituisce:
- un vettore su una griglia regolare, non in punti sparsi: qui un vettore per ogni nodo LES dentro il campo di vista;
- una **media pesata** della velocità su una finestra di circa 1,3–1,5 mm, non il valore puntuale;
- un **errore casuale correlato** fra vettori vicini, di circa 0,46–0,88 m/s secondo la condizione;
- **nessun vettore** fuori dal campo di vista e nella fascia di bordo dove la finestra esce dal campo.

Due configurazioni principali, entrambe dallo stesso articolo GTMC:
- **A — pieno campo, basso rateo:** tutta la slice (15 624 vettori su 16 384 nodi);
- **B — campo ridotto, alto rateo:** finestra 30×30 mm adiacente al bordo d'ingresso, centrata sull'asse (1 824 vettori, circa il 13 % dell'area). Il resto della slice resta da ricostruire senza velocità.

**Che cosa confrontiamo.** Per ogni configurazione, una rete allenata sulle osservazioni PIV contro una rete allenata, con la stessa ricetta, sulle velocità **ideali negli stessi nodi**. La differenza misura quanto filtro ed errore PIV costano rispetto a un'osservazione esatta con la stessa copertura; il confronto fra A e B misura quanto costa vedere solo una finestra. Le stesse domande si pongono per U-Net (5 seed per cella) e GLU (3 seed per cella).

**Che cosa ci aspettiamo di imparare** (domande, non risultati):
1. Quanta informazione su T si perde passando da velocità esatte a velocità PIV, a parità di nodi.
2. Quanto conta la copertura (A contro B) e come si distribuisce l'errore dentro e fuori dalla finestra osservata.
3. Se allenare sull'osservazione PIV conviene rispetto a usare un modello allenato su dati ideali.
4. Se le conclusioni valgono per entrambe le architetture.
5. Quanto i modelli già esistenti (allenati sul 5 % casuale) reggono il cambio di osservazione, e perché.

**Che cosa gli esperimenti non possono dire.**
- La T di riferimento è numerica: **nessuna validazione sperimentale della T**.
- Le osservazioni rappresentano una classe di PIV documentata con trasferimenti e ipotesi dichiarati, non la PIV del combustore che ha prodotto i dati (geometria ignota).
- La LES è liscia alla scala della finestra e contiene artefatti di ricampionamento: l'effetto del filtro misurato qui **non** stima quello di una PIV reale in fiamma.
- Rigetti e sostituzioni in fiamma non sono quantificati in letteratura: compaiono solo come sensibilità non calibrate.
- VAL (3 condizioni) è già usata per la selezione: i risultati sono **di sviluppo**. TEST non è aperto.

## 1.2 Dove siamo (stato documentato, non stato attuale del cluster)

| Passo | Stato | Fonte |
|---|---|---|
| Step 1 Sciacchitano, scouting dataset e letteratura | Conclusi e rivisti (25–26 novembre) | `roadmap02.md`, branch di scouting |
| Proposta, sintesi delle evidenze, roadmap tecnica | Approvate da Enrico il 27 novembre | `roadmap_tecnica_piv.md` |
| Fase 1 (orientamento, supporto della griglia, v_ref) | Conclusa; R1 chiusa il 27/11 | `decisione_R1.md` |
| Fase 2 (generatore, specifica, qualifica, Neal, Cardiff) | Conclusa; R2 chiusa il 28/11 con specifica v1.1 | `decisione_R2.md`, `fase2_report_R2.md` |
| Profilazione GPU, controllo dell'hash fra macchine | Conclusi secondo il registro | `results/piv/campaign/registry_state.json` |
| Fase 3 (12 checkpoint esistenti sulle osservazioni PIV) | Sottomessa; il lancio automatico della campagna ne presuppone i gate superati; **nessun risultato o rapporto pubblicato** | registro; `piv_launch_after_phase3.sbatch` |
| Campagna dei 35 training (T1–T7) | **Sottomessa e in corso** all'ultimo documento operativo (1 dicembre, 14:10 EST); nessuna valutazione aggregata pubblicata | `ops_update_*.md` |
| Post-processing, pacchetto, report dei risultati | Non eseguiti (catena in attesa all'ultimo documento) | `ops_update_2026-11-28T1700_chain_repair.md` |
| Gruppi condizionati T8–T11, TEST | Non autorizzati | configurazioni, matrice |

L'ultimo documento operativo (28 novembre, 16:58) registrava 19 run concluse per plateau, 3 in estensione e 13 in esecuzione o in coda; il percorso critico erano i 6 GLU sul campo A, stimati in circa 5 giorni di calendario. Il 1 dicembre una sola run (T5-ideal-glu-s0) è stata migrata dalla partizione preemptible alla normale. **Lo stato attuale del cluster non è verificato da questo report.**

## 1.3 Che cosa serve sapere prima di parlare di DMF-Gen

Questi punti non anticipano il giudizio della Fase 2; indicano solo dove il problema 02 tocca le domande della roadmap 03.
- **Il problema ha due regimi.** In A l'osservazione copre quasi tutto il campo, con errore piccolo rispetto alle velocità (circa 1 % del massimo). In B l'87 % della slice non ha velocità. Le ambiguità su T, se esistono, saranno probabilmente diverse nei due casi; la campagna lo misurerà con gli errori dentro e fuori dalla finestra e in funzione della distanza dal vettore più vicino.
- **Il rumore di misura è stocastico e rigenerato a ogni epoca.** Esistono 3 repliche di valutazione dell'errore PIV per frame: questa variabilità di misura è distinta sia da quella fra seed di training sia da un'eventuale variabilità condizionata dei campi generati.
- **Le reti ricevono anche NH₃ e φ** (variante p_on). Un confronto equo con DMF-Gen dovrà decidere se e come fornirgli gli stessi parametri.
- **Il confronto di riferimento è già appaiato:** stessi nodi, stesse realizzazioni del rumore, stessa ricetta per U-Net e GLU. Un candidato generativo dovrebbe inserirsi nello stesso protocollo (split, osservazioni, namespace dei seed, selezione su VAL della stessa osservazione).

---

# PARTE 2 — Dettagli tecnici

## 2.1 Fonti lette

### Branch e commit

| Branch | Commit letto | Rapporto con gli altri | Contenuto rilevante |
|---|---|---|---|
| `plan/month3-missions` | `a4539caf783964e8ac50fc98fbc584609d33f339` | Base di questo branch | `roadmap03dmfgen.md`, `roadmap02.md` (versione 25/11), `docs/RESEARCH_LOG.md`, missione 01 |
| `mission02/piv-execution` | `410f803369300b0f1a6f446fe0ee76b5dddda0dc` (1/12 13:56 EST) | Contiene interamente `piv/experiment-proposal` e `mission02/piv-postprocessing` (verificato con `merge-base --is-ancestor`); non contiene `a4539ca` né i due branch di scouting | **Fonte principale**: documenti di missione, specifica, generatore, training, valutazione, documenti operativi |
| `mission02/piv-postprocessing` | `fdb80f4fb9c7929de200eb6dd926fd0bd05e3787` | Fuso in `piv-execution` (merge `c172431`) | Post-processing, metriche, contrasti, guida |
| `piv/experiment-proposal` | `d4fecb2a50d1bbb4d49abd219ae6c326aba3abe3` | Antenato di `piv-postprocessing` e `piv-execution` | Proposte, sintesi delle evidenze, roadmap tecnica v2 |
| `piv/step2-dataset-scouting` | `ee9948e227f0d9272ae064cc8601c5e5399c28b4` | **Separato**: non fuso in nessuno dei branch sopra; citato per SHA dalla roadmap tecnica; strumenti Cardiff copiati con `git show` | `scouting/step2_datasets.md` (§1 e indice letti) |
| `piv/step2-literature-scouting` | `2cbf5abd5fd44f8cb6f82c0be933f61e7340ddc5` | **Separato**, come sopra | `scouting/step2_literature.md` (§1 e indice letti) |
| `nonideal/specialist-results` | `cb77e6ee8ade2e66ddd229bb1364267f4d0dd9e5` | Missione 00, separato | `docs/nonideal/05_specialist_results.md` (§1.1–1.5) |

Nessun altro branch remoto modifica file PIV o `mese3/02_virtual_piv/` rispetto a `plan/month3-missions` (controllo sui nomi dei file modificati). `main` non condivide una base comune con `plan/month3-missions` e non contiene nulla della missione 02: non è stato usato.

### Percorsi letti (su `mission02/piv-execution` @ `410f803`, salvo indicazione)

- Documenti: `mese3/02_virtual_piv/{README.md, roadmap02.md, proposta_missione02.md, roadmap_tecnica_piv.md, decisione_R1.md, decisione_R2.md, postprocessing_guida_integrazione.md}` per intero; `fase2_report_R2.md` §1 e indice. Non letti per intero: `fase1_report_R1.md`, `orientation_note.md`, `sintesi_evidenze_modello_piv.md`, `proposta_esperimenti_v1.md`, `step1_sciacchitano.md` (contenuto ripreso tramite le decisioni R1/R2 e la roadmap tecnica).
- Specifica: `configs/observations/piv_observation_spec_v1_1.yaml` (configurazioni, geometria, normalizzazione, v_ref, errore, letti con un parser YAML).
- Codice: `src/combustion_recon/data/piv_observations.py` (intero); `src/combustion_recon/training/piv_training.py` (intero); diff di `scripts/16_train_sparse_scientific.py` e `training/sparse_scientific_loop.py` rispetto a `plan/month3-missions`; `training/sparse_view.py` (input U-Net e token GLU); `training/trainer.py::mse_loss`; `scripts/76_piv_eval.py`, `scripts/77_piv_write_manifest.py`, `scripts/78_piv_phase3_eval.py` (intestazione), `evaluation/piv_phase3.py`, `evaluation/piv_aggregate.py` (gerarchia, contrasti, indicatori R4, ponte T7), `evaluation/piv_eval.py` (intestazione), `evaluation/piv_manifest.py` (tassonomia celle).
- Campagna: `configs/experiments/piv_campaign_matrix.json` (= `results/piv/campaign/piv_campaign_matrix.json`, identici), configurazioni `configs/experiments/piv_campaign/PIV-*.yaml` (confronto per differenze), `configs/experiments/month2_s7_c149_eval_matrix.json`, `configs/splits/splits_interp_extrap.yaml`.
- Operativi: `results/piv/campaign/{registry_state.json, ops_update_2026-11-28T1645.md, ops_update_2026-11-28T1700_chain_repair.md, ops_update_2026-12-01T1410_ideal_s0_migration.md, profiling/*/profile.json}`; `scripts/engaging/{piv_launch_after_phase3.sbatch, piv_eval_run.sbatch}`.
- Da `plan/month3-missions`: `docs/RESEARCH_LOG.md` (voci 24–27 novembre), `mese3/01_observation_state_matrix/data_inventory.md` (schede B-001, B-004).

**Non letti:** risultati per frame o aggregati sul cluster, ledger, checkpoint, `curves.csv.gz`; il paper DMF-Gen e il suo codice (Fase 2); i documenti della missione 04.

## 2.2 Obiettivo scientifico e confini

- **Domanda della missione 02** (`roadmap02.md`, `roadmap_tecnica_piv.md` §1): come le osservazioni di velocità motivate da una PIV documentata influenzano la ricostruzione istantanea di T con U-Net e GLU. Il compito, gli split e il target sono quelli del Mese 2; **cambiano solo le osservazioni** (roadmap tecnica, "Problema invariato").
- **Scenario di riferimento:** GTMC DLR, stereo-PIV, sistemi a 5 Hz (pieno campo) e 5 kHz (30×30 mm) dello stesso articolo (STO12 §§2.3.2–2.3.3). Il GTMC brucia CH₄/aria a 10–35 kW: rappresentiamo una *classe* di misura.
- **Esclusi per decisione:** tracciante a olio (velocità solo nel gas freddo), maschere dipendenti da T, terza componente vk (SENS-OOP disattivata a R1), dataset sperimentali come dati di training (Neal e Cardiff servono solo a qualificare il modello di misura), nuove architetture, DMF-Gen e fusione termica.
- **Conclusioni sostenibili:** effetto di layout, filtro, errore e copertura sulla ricostruzione di una T numerica, con modelli allenati per ciascuna osservazione e controlli appaiati; robustezza dei modelli esistenti fuori distribuzione. **Non sostenibili:** validazione sperimentale della T; fedeltà alla PIV del nostro combustore; entità reale di rigetti, luminosità di fiamma, spessore del foglio, errori stereo; trasferibilità dell'effetto del filtro a una fiamma reale (decisione_R2 §2).

## 2.3 Contratto dei dati

| Voce | Contenuto | Fonte / verifica |
|---|---|---|
| Dataset | RealPDEBench combustion, parte numerica LES (STAR-CCM+), 30 condizioni NH₃ ∈ {0, 20, 40, 60, 80} % × φ, 2001 frame per condizione, Δt = 0,25 ms | `data_inventory.md` B-001 |
| Geometria | Griglia 128×128; x ∈ [−36,9; 36,9] mm, y ∈ [62,9; 159,1] mm. **Generatore:** righe ↔ x (passo 0,581 mm, laterale), colonne ↔ y (passo 0,758 mm, assiale), esito *probabile* (R1 §3). **Reti:** convenzione storica invariata (colonne ↔ x) nei canali di coordinate e nei token GLU | spec v1.1 `geometry`; `piv_observations.py` (`coords_hist` e `phys_coords` separati) |
| Canali osservati | vi, vj (in piano, *probabile*); vk esclusa; T mai in ingresso | R1 §2; firma di `observe` senza T |
| Target | T LES su tutti i 16 384 nodi, in K, normalizzata con z-score fit-only (media ≈ 2039,5 K, σ ≈ 331,7 K su 760 frame) | `data_inventory.md` B-004; `train_norm_stats_month2_fit.json` sha256 `678263fb…` |
| Split | Condizioni intere: 20 TRAIN, 3 VAL (`0NH3_1.05`, `20NH3_1.1`, `40NH3_0.9`), 3 TEST interp, 4 TEST extrap | `configs/splits/splits_interp_extrap.yaml` |
| Frame di training | Pool C149: 2980 frame (20 condizioni × 149, indici 0–1480 ogni 10); 760 presentazioni per epoca; con batch effettivo 8, 95 update per epoca | matrice `shared_inputs`; configurazioni `presentations_per_scientific_epoch: 760` |
| Frame di valutazione | `seen_train_eval`: 220 frame delle condizioni TRAIN, indici 1600–2000 (blocco temporale successivo); `val_eval`: 123 frame (41 per condizione VAL) | `data_inventory.md` B-004; matrice `cache_counts` |
| Normalizzazione delle velocità | Statistiche fit-only congelate, applicate **dopo** gli operatori di misura (passo 7 dell'ordine) | spec `normalization.applied`; generatore |
| Parametri operativi | NH₃ e φ normalizzati, sempre forniti (solo p_on nella campagna); U-Net: due canali costanti; GLU: vettore `p_norm` | `validate_piv_block` rifiuta p_off; `build_sparse_unet_input`; loop GLU |
| Informazione **non** fornita | T, vk, tempo/frame adiacenti, identità della configurazione, σ_u o v_ref della condizione, flag di bordo, ruolo dei vettori (sostituito/misurato nelle varianti `sub`) | lettura del codice dei dataset e del pacchetto |
| Pacchetto U-Net | 7 canali: vi, vj (normalizzate, zero nei nodi non osservati), Mv (1 sui nodi osservati), x_scaled, y_scaled, NH₃, φ | `sparse_view.py::build_sparse_unet_input` |
| Pacchetto GLU | Token = (coordinate storiche, vi/vj normalizzate, indice del sito) per ogni nodo osservato; query su tutti i 16 384 nodi; `p_norm` | `to_glu_tokens`; `sparse_scientific_loop.py` |
| Identità fra famiglie | Stesso `CanonicalSparseObservation` (stessi nodi, valori, hash) per U-Net e GLU | generatore; test e qualifica R2 |

## 2.4 Modello di osservazione PIV

### Operatore

Per una configurazione c, una condizione s, un frame f e una replica (o epoca) r, il generatore (`PivObservationGenerator.observe`) applica:

1. **Velocità LES** u = (vi, vj) in m/s, ricostruita dalla cache con le statistiche congelate.
2. **Risposta spaziale** nel rettangolo del campo R: ũ = M_r · u_R · M_cᵀ, con M_r, M_c matrici per asse costruite dai pesi discreti del kernel; ogni riga è troncata ai nodi di R e **rinormalizzata a somma 1** (kernel troncato al bordo del campo). Per `response: ideal` ũ = u.
3. **Vettori validi:** nodi per cui la finestra [±W/2]² sta interamente in R (margine di 2 nodi lungo le righe e 1 lungo le colonne per W = 1,3 e 1,5 mm); `IDEAL-full` usa tutti i nodi.
4. **Errore:** e = σ_u,c · z, con σ_u,c = σ_px · v_ref,c / d_max e z campo standardizzato: rumore bianco N(0,1) su una griglia estesa di 16 nodi per lato, correlato per asse con il kernel di rumore g (`correlate1d`), diviso per √(Σg_r² Σg_c²). Componenti indipendenti. Per `indep` z è bianco; per `corr_t` (SENS-TAIL) z → F_t⁻¹(Φ(z); ν = 7)/√(ν/(ν−2)).
5. **Rigetti** (solo SENS-REJ): 10 % dei vettori validi, isolati (permutazione) o a cluster (soglia sul quantile di un secondo campo correlato).
6. **Sostituzione** (solo livello `sub`): media iterativa dei vicini noti 3×3 (o 5×5 in `sub5`); i vettori sostituiti restano marcati come osservati.
7. **Normalizzazione** congelata.
8. **Pacchetto** U-Net/GLU (§2.3).

Ogni estrazione casuale ha chiave `(namespace piv_observation_v1, seed del ruolo, flusso, componente, sim_id, frame, replica|epoca)` con `zlib.crc32`; **né la famiglia né il seed del modello** entrano nella chiave. Seed dei ruoli: train 20261210, selection 20261211, eval 20261212, distinti dai namespace storici e della missione 00. I ruoli `test*` sono rifiutati e v_ref non esiste per le condizioni TEST.

### Kernel

- **Risposta (MHG di Wieneke, WIE17):** F(s) = (1 − b s²/σ²) exp(−s²/2σ²) / ((1 − b) σ √(2π)), b = 0,35, separabile, troncata a 4σ, pesi integrati per cella (campo costante a tratti), σ **tarato per asse** perché la lunghezza discreta L_sr,disc = Δ/Σw² valga 0,93 W entro l'1 %. Valori indicativi per W = 1,3 mm: σ_r ≈ 0,545 mm (righe), 0,531 mm (colonne); supporto ±4 nodi lungo le righe e ±3 lungo le colonne.
- **Rumore:** stessa forma MHG, L_sr,disc tarata a 1,2 W (σ_n ≈ 0,731 / 0,702 mm per W = 1,3). Autocorrelazione attesa (continuo) ρ(0,5 W) ≈ 0,68, ρ(W) ≈ 0,15.
- **Top-hat (SENS-TH):** larghezza tarata perché L_sr,disc = W (single-pass).

### Parametri e loro natura

| Parametro | Valore | Categoria | Fonte e motivazione |
|---|---|---|---|
| W (A / B) | 1,3 / 1,5 mm, overlap 50 % | Documentato | STO12 §2.3.2–2.3.3; OBE15 |
| Passo dei vettori | Nodo LES (0,581 × 0,758 mm) invece di ≈ W/2 | Approssimazione dichiarata | Passo dedotto ≈ 0,65 / 0,75 mm |
| Forma e lunghezza della risposta | MHG, L_sr = 0,93 W | Trasferimento | WIE17 (DaVis multi-pass, immagini sintetiche) |
| σ_px, d_max | 0,10 px (sensibilità 0,06 e 0,15), 6 px | Trasferimento / inferenza | "±0,1 px" di STO12 **non** letto come σ; 0,06 px misurato e 0,146 px sintetico (WIE17); d_max da 80 m/s a 6 µs |
| v_ref,c | p99,9 di \|u_planare\| su 201 frame (0:2001:10) dell'intero record della condizione, solo velocità; TRAIN 27,5–52,9 m/s, VAL 27,7–38,5 m/s | Regola di trasferimento (R1 §6) | Δt scelto per la condizione; σ_u medio ≈ 0,59 m/s (0,46–0,88) |
| Correlazione dell'errore | MHG, L_sr = 1,2 W; SENS-RHO0 obbligatoria | Trasferimento; Neal non la conferma al primo ritardo con un processamento diverso | WIE17 §2.5, §4.3; decisione_R2 §3 |
| Distribuzione | Gaussiana; SENS-TAIL ν = 7 | Ipotesi; sensibilità non calibrata | decisione_R2 §4 |
| Bias, slip | Esclusi | Scelta dichiarata | STO12, OBE15 |
| Campo B | 52 righe × 40 colonne; B-in (righe 38–89, colonne 88–127) per training e valutazione; B-down e B-off solo valutazione | Evidenza ("above the nozzle") più orientamento *probabile* | R1 §7 |
| Rigetti | Solo sensibilità, 10 %, iso/clu, flag/sub (3×3, 5×5) | Scenario non calibrato | BAU15 (microPIV H₂, "<10 %"); XML Cardiff per l'area 5×5 |

### Configurazioni della specifica v1.1 (35)

Principali e controlli: `PIV-A`, `IDEAL-A`, `FILT-A`; `PIV-B-{in,down,off}`, `IDEAL-B-{in,down,off}`, `FILT-B-{in,down,off}`; `IDEAL-full`. Sensibilità su A: `SENS-TH`, `SENS-SWAP`, `SENS-EDGE`, `SENS-SIGLO`, `SENS-SIGHI`, `SENS-RHO0`, `SENS-TAIL`, `SENS-W1.0`, `SENS-W1.9`, `SENS-REJ-{iso,clu}-{flag,sub}`, `SENS-REJ-{iso,clu}-sub5`. Su B-in: `SENS-TH`, `SENS-SWAP`, `SENS-EDGE`, `SENS-SIGLO`, `SENS-SIGHI`, `SENS-RHO0`, `SENS-TAIL`. La Fase 3 aggiunge le pseudo-configurazioni E0, E0v, E1, E2 sui siti storici al 5 % (`piv_phase3.py`), senza nuovi parametri.

Specifica v1: sha256 `9f24afc9…3d47`; v1.1 (usata dalla campagna): sha256 `607510895c24a324a230e3f96a739daf6507f30c531693ffbc7bb2f0a2d842d2`. La qualifica R2 riporta σ realizzata/attesa 0,997–1,005, autocorrelazione entro 0,004 dall'analitica, filtro in A di 0,14 m/s RMS (0,31–0,33 m/s ad alto gradiente), osservato − ideale 0,62 m/s RMS in A (`fase2_report_R2.md` §1.3; non ricontrollato su file in questa consegna).

### Differenze rispetto allo studio delle degradazioni (missione 00)

| Aspetto | Missione 00 | Missione 02 |
|---|---|---|
| Layout | 819 siti casuali (5 %), nuovi a ogni epoca | Nodi validi del campo: 15 624 (A) o 1 824 (B) |
| Valore | Puntuale esatto | Media pesata su W |
| Errore | i.i.d. 0,5 / 1,5 m/s, livelli di scenario | Correlato (L ≈ 1,2 W), σ dal progetto di Δt per condizione |
| Lacune | Dischi fino al 25 % dell'area | Fuori dal campo e fascia di bordo; rigetti solo come sensibilità |
| Sostituzione | Mai | Sensibilità `sub` |
| Selezione | VAL pulita | VAL della stessa osservazione |
| Batching GLU | Originali batch 8, specialisti microbatch 1 | Microbatch 1 con accumulo a 8 in tutte le celle; ponte T7 |
| Training | 30 specialisti a regime singolo | Celle PIV e controlli ideali sugli stessi nodi |

## 2.5 Training

### Matrice autorizzata e sottomessa (35 run)

| Gruppo | Cella (`train_cell`) | Osservazione di training | Famiglia | Seed | Run | Motivazione (roadmap tecnica §7.2) |
|---|---|---|---|---|---|---|
| T1 | IDEAL-A | Valori ideali sui nodi validi di PIV-A | U-Net | 0–4 | 5 | Controllo di T2, stessa ricetta e stessi nodi |
| T2 | PIV-A | PIV-A | U-Net | 0–4 | 5 | Cuore della missione |
| T3 | IDEAL-B | Valori ideali sui nodi di PIV-B-in | U-Net | 0–4 | 5 | Controllo di T4; con T1 separa la copertura |
| T4 | PIV-B | PIV-B-in | U-Net | 0–4 | 5 | PIV ad alto rateo |
| T5 | IDEAL-A / PIV-A | Come T1 / T2 | GLU | 0–2 + 0–2 | 6 | Seconda architettura |
| T6 | IDEAL-B / PIV-B | Come T3 / T4 | GLU | 0–2 + 0–2 | 6 | Seconda architettura, ≈ 1 824 token |
| T7 | BRIDGE-5pct-IDEAL | 5 % casuale ideale (`HIST-5PCT`) | GLU | 0–2 | 3 | Separa ricetta (batching) e osservazione; ponte con la 00 |

Fonte: `piv_campaign_matrix.json` (schema `piv_campaign_matrix_v1`, 35 voci, conteggi verificati). Ogni configurazione registra `decision.by: Enrico`, data 2026-11-28, "decisione_R2 + autonomy mandate; T8–T11 not authorised". **T8–T11** (rigetti, più configurazioni, top-hat o solo filtro, layout ridotto) restano condizionati a R4 e non implementati come run.

Le configurazioni differiscono solo per famiglia, modello, microbatch, seed/shuffle_seed/init, cella, gruppo e osservazione (confronto con `diff` di T2-s0, T2-s3, T3-s0, T5-piv-s0, T7-s0).

### Ricetta comune (ricetta S7)

- AdamW, lr 1e-3, weight decay 1e-4, clip 1,0, fp32 senza TF32, batch effettivo 8 (GLU: microbatch 1 con accumulo), warm-up 950 update, poi ReduceLROnPlateau (fattore 0,5, pazienza 5 valutazioni, soglia relativa 1e-3, lr minimo 1e-5) sulla RMSE macro di VAL.
- Inizializzazione da zero per seed; nessun warm start.
- **Loss:** MSE sulla T normalizzata su **tutti** i 16 384 nodi (`trainer.mse_loss`), anche fuori dalla finestra in B.
- **Rumore in training:** nuova realizzazione dell'errore per (frame, epoca) nel namespace `train`; i nodi sono fissi per configurazione.
- **Valutazione durante il training:** ogni 10 epoche su `train_fit`, `seen_train_eval` e `val_eval`.
- **Selezione:** `best` = primo minimo assoluto della media sulle 3 repliche della RMSE macro per condizione su VAL, nella **stessa osservazione** e nel namespace `selection`; si conservano `last` e il miglior checkpoint su seen (diagnostico).
- **Arresto:** early stop dopo almeno 200 epoche, pazienza 15 valutazioni (150 epoche), miglioramento relativo 1e-3; budget 1000 epoche più un'unica continuazione fino a 1200 (`budget_exhausted`, incluso ma mai dichiarato convergente).
- **Continuazioni e preemption:** ripresa solo dal proprio `last.pt` a confine di epoca; tentativi falliti prima della prima epoca ripartono dal seed e restano registrati (`fresh_restart_no_checkpoint`). Correzioni operative del 28/11 (estensioni v2, guardie prima della valutazione) e migrazione del 1/12 non cambiano parametri scientifici secondo i documenti operativi; il codice di training dichiarato è `1b3012da4cfc464d2b48284edd25ca3e7a941cb7`.

### Costi

Profilazione F2.7 (L40S, 3 epoche): U-Net su PIV-A ≈ 15 s/epoca nello smoke, picco 0,57 GB; GLU su A ≈ 319 s/epoca, picco 14,6 GB; GLU su B-in ≈ 21 s/epoca, 1,3 GB. In esecuzione (ops 28/11): U-Net 3–5 s/epoca, GLU su A 285–305 s/epoca (≈ 75–85 GPU-h per 1000 epoche), GLU su B 20–25 s/epoca, GLU T7 ≈ 33 s/epoca. Stima della roadmap per il necessario: 180–850 GPU-h; la missione 00 era costata 210,1 GPU-h. Il costo misurato del GLU su A sta sotto la soglia D-GLU (≤ 90 GPU-h per usare tutti i nodi); nessun documento registra esplicitamente la chiusura di D-GLU (§2.8).

## 2.6 Valutazione e confronti

### Fase 3 — checkpoint esistenti (`scripts/78_piv_phase3_eval.py`)

- **Modelli:** i 12 originali al 5 % della matrice S7-C149 (U-Net seed 0 `O-C149-*`, seed 1–2 `S7-C149-unet-*`; GLU seed 0–2; p_on e p_off), checkpoint `best`.
- **Gate:** E0 (valori ideali sui siti storici attraverso il nuovo generatore) deve riprodurre la macro di riferimento S7/00 entro 0,05 K su seen e VAL × 3 repliche.
- **Osservazioni obbligatorie:** E0, E0v, E1, E2, IDEAL-full (E3), IDEAL-A (E3a), FILT-A (E4), PIV-A (E5), IDEAL-B-*, FILT-B-*, PIV-B-* (E6–E7), SENS-RHO0 su A e B-in; poi le altre sensibilità.
- **Contrasti** (stessi nodi e realizzazioni dove si isola un effetto): E1 − E0v filtro a layout storico (ponte con la 00), E2 − E1 errore a layout storico, E3 − E0 cambio di layout, E4 − E3a filtro denso, E5 − E4 errore denso, E6 − E3a copertura, E7 − E6 misura nel campo ridotto.
- **Lettura:** i modelli al 5 % sono fuori distribuzione su E3–E7; questi test misurano robustezza, non l'informazione contenuta nella PIV.

### Fase 4 — campagna (`scripts/76_piv_eval.py`, `evaluation/piv_aggregate.py`)

- **Checkpoint:** `best` e `last` di ogni run (`last` non rivalutato se identico a `best`); gate di replay della metrica di selezione entro 0,05 K.
- **Ruoli:** `seen_train_eval` e `val_eval`; 3 repliche nel namespace `eval`; TEST rifiutato.
- **Osservazioni:** tier 1 (PIV/IDEAL/FILT su A e sulle tre posizioni B, IDEAL-full, SENS-RHO0) più tutte le altre configurazioni della specifica.
- **Metriche (K, campo 128×128):** RMSE, MAE, bias, RMSE centrata; zona calda (T ≥ 2100 K) RMSE e IoU; getti (T < 1800 K) RMSE; errore di picco e p95; distanza simmetrica fra isoterme a 1800 e 2100 K in mm; RMSE dentro e fuori dal campo; errore per classi di distanza dal vettore valido più vicino (0; (0,2]; (2,5]; (5,10]; (10,20]; > 20 mm); errore nei nodi rigettati o sostituiti.
- **Aggregazione:** frame → condizione → media uniforme sulle condizioni (macro per replica) → media sulle repliche → riepilogo fra seed (media, std, min, max). Le repliche non sono indipendenti; bootstrap gerarchico solo descrittivo; nessun test di significatività.
- **Regola di lettura:** una differenza fra celle minore della std fra seed del controllo non si interpreta come ordinamento.

**Contrasti confermativi** (`compute_confirmatory_contrasts`, appaiati per famiglia, seed, checkpoint e ruolo):

| ID | Confronto | Domanda |
|---|---|---|
| C1 | T2 su PIV-A − T1 su IDEAL-A | Perdita d'informazione di PIV-A con modelli allenati per ciascuna osservazione |
| C2 | T2 su PIV-A − T1 su PIV-A | Valore del training coerente con la misura |
| C3 | T1 su FILT-A − T1 su IDEAL-A | Solo filtro, sul modello ideale |
| C4 | T1 su PIV-A − T1 su FILT-A | Solo errore, sul modello ideale |
| C5 | T3 su IDEAL-B-in − T1 su IDEAL-A | Perdita da sola copertura |
| C6 | T4 su PIV-B-in − T3 su IDEAL-B-in | Perdita d'informazione di PIV-B |
| C7 | T4 su PIV-B-in − T3 su PIV-B-in | Training coerente in B |
| C8, C9 | Modelli PIV-B su B-down / B-off − su B-in | Trasferimento di posizione |
| C10, C11 | Trasferimento A→B e B→A | Costo di un operatore diverso |
| C12 | IDEAL-A − IDEAL-full sui modelli IDEAL-A | Effetto della fascia di bordo |

Indicatori R4 (descrittivi, decisione di Enrico): D-REJ (T2 su SENS-REJ contro std fra seed di T2), D-mix (costi di trasferimento), D-kern-train (T2 su SENS-TH). Ponte T7 contro i GLU originali della 00 su R0.

### Fissato e ancora proposto

- **Fissato:** specifica v1.1 e hash; matrice T1–T7; ricetta; selezione; metriche, classi di distanza e definizioni diagnostiche (R1 §8); regole di aggregazione; contrasti C1–C12; divieto di TEST.
- **Proposto, non deciso:** T8–T11 (regole R4); preregistrazione e apertura di TEST (R5); domanda agli autori su orientamento e componenti.

## 2.7 Stato delle evidenze

| Elemento | Proposto | Deciso | Implementato | Sottomesso | Concluso | Verificato |
|---|---|---|---|---|---|---|
| Modello di osservazione v1.1 | ✓ | ✓ (R1, R2) | ✓ | — | Qualifica CPU conclusa | Qualifica R2 accettata in `decisione_R2.md` |
| Profilazione F2.7 | ✓ | ✓ | ✓ | ✓ | ✓ (registro) | `profile.json` presenti |
| Controllo hash fra macchine | ✓ | ✓ | ✓ | ✓ | ✓ PASS (registro) | Solo registro letto |
| Fase 3 (12 modelli) | ✓ | ✓ | ✓ | ✓ | Gate necessari al lancio (inferenza dal codice del launcher) | **No:** nessun rapporto né tabella nella repository; R3 non documentata |
| Dense U4/U6, E4*/E5* | ✓ | ✓ (roadmap) | **Non trovato** nel codice letto | — | — | — |
| Training T1–T7 (35) | ✓ | ✓ (configurazioni) | ✓ | ✓ | Parziale al 28/11 (19 plateau) | **No** |
| Valutazioni T1–T7 | ✓ | ✓ | ✓ | ✓ (catena) | 5–7 su 35 al 28/11 | **No** |
| Audit, post-processing, pacchetto | ✓ | ✓ | ✓ | ✓ (in attesa) | No | No |
| T8–T11, TEST | ✓ | No | No | No | No | No |

**Risultati mancanti:** tutte le tabelle della Fase 3 e della campagna (contrasti C1–C12, matrici di trasferimento, sensibilità, posizioni B, profili di distanza, ponte T7, costi da `sacct`), le curve di training e il rapporto finale della missione 02. Il documento operativo del 28/11 contiene valori diagnostici di "best VAL" durante il training: non sono risultati e non sono usati qui.

## 2.8 Discrepanze e lacune

1. **Documenti di missione non aggiornati.** `roadmap02.md` (identica su `plan` e su `piv-execution`) indica ancora "Step 2 da avviare" e nessuna casella oltre lo step 1; il README sul branch di esecuzione si ferma alla chiusura di R2. La sequenza effettiva (roadmap tecnica, R1, R2, Fase 3, campagna) è registrata solo nei documenti tecnici e operativi. Lo step 3 della roadmap 02 (verifica dei fenomeni sui dataset) è stato sostituito di fatto da sintesi delle evidenze e verifiche F2.4–F2.5, senza una nota esplicita in `roadmap02.md`.
2. **Diario canonico.** `docs/RESEARCH_LOG.md` su `plan/month3-missions` non contiene voci della missione 02 dopo il 26 novembre; `piv-execution` non lo modifica. Approvazione della roadmap tecnica, R1, R2 e lancio della campagna non sono registrati nel diario.
3. **R3 non documentata.** La roadmap tecnica prevede R3 (Enrico) dopo Fase 3 e F2.7 per confermare la matrice e chiudere D-GLU. Il launcher sottomette la campagna automaticamente se i 12 gate di Fase 3 passano; le configurazioni citano un "autonomy mandate" del 28/11. Nella repository non c'è un documento R3 né la chiusura scritta di D-GLU. I costi misurati sono compatibili con la regola D-GLU, ma la decisione non è registrata.
4. **U-Net dense del Mese 2 assenti dalla Fase 3.** La roadmap (§4.1–4.2) include U4 e U6 su E3 e sulle diagnostiche E4*/E5*. `78_piv_phase3_eval.py` usa la matrice S7-C149 (12 sparse) e nel codice letto non compaiono U4/U6 né E4*/E5* (sono solo nominati in `piv_manifest.py`). L'ancoraggio al Mese 2 (26,9 K con velocità densa, un seed) resta affidato alla valutazione dei modelli T1 su IDEAL-full.
5. **Ponte T7 da verificare.** `76_piv_eval.py` valuta T7 sulle configurazioni della specifica (PIV, IDEAL, FILT, sensibilità), non sulla sua osservazione al 5 % storico (E0 esiste solo nel generatore di Fase 3). `compute_glu_bridge_table` unisce T7 ai GLU originali della 00 per **ruolo** e su `cell = R0`, senza filtrare l'`eval_config` di T7. Da lettura statica, la colonna `t7_minus_m00_orig_K` del pacchetto potrebbe confrontare T7 su osservazioni PIV con gli originali sul 5 % pulito. Il confronto omogeneo è disponibile nel training (metrica di selezione su VAL al 5 % storico in `eval_history.json`). Il riferimento M00 è stato aggiunto al manifest sul cluster il 28/11, mentre `77_piv_write_manifest.py` lo rimuove.
6. **Campi ereditati nelle configurazioni.** Le configurazioni PIV conservano `site_fraction: 0.05`, `train_mask_seed`, `eval_mask_seed` e `selection.coverage: 0.05` della ricetta storica, mentre per T1–T6 l'osservazione è sostituita da `PivDataset` e la selezione usa il namespace `selection` della stessa osservazione. Non ho verificato a runtime che questi campi siano ignorati; il blocco `piv_campaign` dichiara la selezione corretta. Anche `wall_time_cap_hours: 23` differisce dal limite interno di 5,4 h descritto nei documenti operativi (impostato dai launcher).
7. **Scouting non fusi.** I due rapporti di step 2 sono solo sui loro branch; il branch di esecuzione li usa per SHA. Non è un errore, ma chi legge solo `piv-execution` non li trova.
8. **Diversi SHA del codice operativo.** Training con codice `1b3012d`; snapshot operativi `b2749c3`, `f75d586`, `277e388` (solo launcher, planner e test secondo i documenti); i job T1 di adozione scrivono `b2749c3` in `run_identity.json`, coperto da un override nel manifest. La coerenza è dichiarata nei documenti operativi, non ricontrollata qui.
9. **Orientamento e coordinate.** vi trasversale e vj assiale, righe ↔ x: *probabile*, non confermato; incoerenza di segno di vj non risolta (R1 §2). Le reti usano coordinate nella convenzione storica opposta a quella del generatore: è voluto e dichiarato, ma rilevante per qualunque nuovo modello che usi coordinate fisiche.
10. **v_ref sull'intero record.** σ_u per condizione usa le velocità di tutto il record, anche delle condizioni VAL (mai T). È una scelta dichiarata (R1 §6); per TEST richiederà un calcolo all'apertura.

## 2.9 Che cosa non ho verificato

- Stato attuale di job, training, valutazioni e catena sul cluster (nessun accesso; ultimo documento: 1/12 14:10 EST, run migrata ancora in attesa).
- Esito della Fase 3 e dei gate: dedotto dal codice del launcher e dal fatto che i training risultano sottomessi, non letto in un file di risultati.
- Correttezza numerica della specifica e del generatore: non ho eseguito test né ricalcolato statistiche; i valori di qualifica vengono da `fase2_report_R2.md` e `decisione_R2.md`.
- Contenuto integrale di `fase1_report_R1.md`, `orientation_note.md`, `sintesi_evidenze_modello_piv.md`, `proposta_esperimenti_v1.md`, `step1_sciacchitano.md` e dei rapporti di scouting (letti §1 e indici).
- Comportamento a runtime dei campi ereditati (§2.8 punto 6) e del ponte T7 (punto 5).
- Le fonti primarie (STO12, WIE17, Neal, Cardiff): citate tramite i documenti di missione.
- Coerenza fra documenti della missione 02 e roadmap 04 per l'eredità della configurazione PIV (fuori dal perimetro della Fase 1).
