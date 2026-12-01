# Missione 03 — Analisi di DMF-Gen sul problema 02 (report progressivo)

**Stato del documento:** Fase 1 della [roadmap 03](roadmap03dmfgen.md) (*ricostruzione del problema 02 e dei training*, Parti 1–2) consegnata il 1 dicembre 2026. **Fase 2** (*matematica, codice e giudizio preliminare*, Parti 3–4 e registro delle correzioni) **consegnata il 1 dicembre 2026, in attesa di discussione** con Enrico. Fase 3 non avviata.
**Branch:** `mission03/dmfgen-analysis`, creato da `plan/month3-missions` @ `a4539caf783964e8ac50fc98fbc584609d33f339`; la Fase 2 prosegue sullo stesso branch dalla consegna della Fase 1 (`552b71d1c4a5398ca8c2a896146c346b7185aaef`).
**Perimetro:** solo lettura di documenti, configurazioni e codice. Nessun training, inferenza, job, accesso al cluster o modifica di codice, configurazioni, risultati o checkpoint. La Fase 1 non valuta DMF-Gen; la Fase 2 lo analizza solo per lettura statica (paper e codice pubblico), senza eseguirlo.
**Modello usato per le consegne:** dichiarato nei messaggi di consegna della chat della missione 03.

**Sezioni del report progressivo** (nessun report concorrente):

| Parte | Contenuto | Stato |
|---|---|---|
| Fase 1 (Parti 1–2) | Problema 02, contratto dei dati, operatore PIV, training, protocollo, stato delle evidenze | Consegnata; correzioni tracciate nel [registro](#registro-delle-correzioni-alla-fase-1) |
| Fase 2 (Parti 3–4) | Matematica e codice di DMF-Gen, U-Net e GLU; problema 02 formalizzato; giudizio preliminare | **Consegnata, in attesa di discussione** |
| Fase 3 | Giudizio con i risultati 02 conclusi e verificati | Non avviata |

### Registro delle correzioni alla Fase 1

Le correzioni sono marcate nel testo con **[Correzione Fase 2, Cn]**; il testo originale resta leggibile.

| ID | Punto | Problema | Correzione verificata |
|---|---|---|---|
| C1 | §2.1, nota sotto la tabella dei branch | Affermava che `main` non condivide una base comune con `plan/month3-missions` | `main` @ `adabacc22a9d07193e06d7dcbd5952f4e3c785b3` è **antenato** di `plan/month3-missions` @ `a4539ca` e di `mission02/piv-execution` @ `410f803` (`git merge-base --is-ancestor`, esito positivo per entrambi; `git merge-base main plan` = `adabacc`). Correzione già segnalata dal coordinatore e qui ricontrollata. Causa probabile: clone superficiale. Il clone di questa sessione era *shallow* (`git rev-parse --is-shallow-repository` = `true`) e lo stesso controllo falliva finché non è stato eseguito `git fetch --unshallow` |
| C2 | §2.3, riga «Pacchetto GLU» | «Indice del sito» elencato fra i componenti del token | L'indice del sito **non è un input numerico**: serve solo a ordinare i sensori e a rompere i pareggi del top-k (`glu_reconstructor.py::_sort_sensors_by_site`, `topk_distance_then_site_index`). Il token contiene le coordinate fisiche mappate in q isotropo e vi/vj normalizzate; p entra additivamente (§4.2) |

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

Nessun altro branch remoto modifica file PIV o `mese3/02_virtual_piv/` rispetto a `plan/month3-missions` (controllo sui nomi dei file modificati). ~~`main` non condivide una base comune con `plan/month3-missions`~~ **[Correzione Fase 2, C1]** `main` @ `adabacc` è antenato di `plan/month3-missions` @ `a4539ca` e di `mission02/piv-execution` @ `410f803`. Non contiene nulla della missione 02 e non è stato usato.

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
| Pacchetto GLU | Token = (coordinate storiche, vi/vj normalizzate, indice del sito) per ogni nodo osservato; query su tutti i 16 384 nodi; `p_norm`. **[Correzione Fase 2, C2]** L'indice del sito serve solo per ordinamento e pareggi del top-k, non è un input numerico | `to_glu_tokens`; `sparse_scientific_loop.py` |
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

---

# PARTE 3 — Fase 2 per Enrico: che cosa fa DMF-Gen e che cosa potrebbe darci

Questa parte spiega il metodo dal concetto alle equazioni. I riferimenti al codice e le verifiche sono nella Parte 4. Le affermazioni sono di tre tipi, sempre distinti:

- **verificato nel codice**: letto nel sorgente indicato;
- **dichiarato nel paper**: riportato dal PDF senza poterlo verificare;
- **derivazione**: un ragionamento matematico, con le ipotesi dichiarate.

## 3.1 Conclusione preliminare in una pagina

1. **DMF-Gen non è un modello estraneo alla tesi.** Nel codice pubblico è un encoder deterministico delle misure, parente stretto del nostro GLU (stessi autori e stesso ciclo sensori → latenti → sensori), al quale si aggiunge un piccolo trasporto generativo valutato punto per punto. Le differenze con il GLU della tesi sono di scala e di dettaglio (token scalari con etichetta di canale, larghezza 256 contro 32, nucleo gaussiano con peso appreso), più lo stato generato e il tempo di generazione.
2. **Sulla stima puntuale non c'è un vantaggio garantito.** Sotto errore quadratico la stima migliore è la media condizionata E[T | misure], che U-Net e GLU già cercano. Un campione generato ha in media un errore *maggiore* della media. Un miglioramento di RMSE verrebbe dall'encoder, dal training o dal numero di passi, non dal fatto di generare. Per attribuirlo serve un controllo deterministico con lo stesso backbone, che il paper non riporta.
3. **Sull'incertezza c'è un ruolo plausibile solo dove le misure lasciano davvero indeterminato T**: soprattutto il campo B fuori dalla finestra. In A, con 15 624 vettori ed errore di circa l'1 %, il contributo generativo è probabilmente piccolo.
4. **Tre proprietà del codice pubblico limitano l'interpretazione della dispersione** (§3.4):
   - la velocità generativa in un punto dipende solo dal valore corrente in quel punto. La *forma spaziale* della variabilità fra campioni è quindi ereditata dal campo casuale di partenza, non appresa dai dati;
   - con i 2 passi di Euler dei config pubblici la dispersione è fortemente compressa rispetto a quella che il modello dovrebbe rappresentare;
   - il clamp delle misure sovrascrive solo i punti misurati e non si propaga ai vicini.
5. **Nella S7 l'errore dei nostri modelli è dominato dalla generalizzazione fra condizioni.** VAL vale circa 40–45 K, contro circa 14 K di fit sul TRAIN per la U-Net (`last`) e 26,9 K con velocità densa esatta (un seed). Una dispersione appresa sulle condizioni di training rischia di non vedere questo errore. È un'ipotesi da controllare con i risultati 02 (§4.7).
6. **Il codice pubblico non è pronto per il nostro protocollo.** Mancano:
   - misure filtrate e rumorose (il codice usa valori esatti e li impone con il clamp);
   - osservazioni di canali che non vengono generati (T da sole velocità);
   - parametri globali NH₃/φ;
   - split per condizione e selezione su VAL;
   - un CRPS.
   In A i token scalari sarebbero 31 248, fra 30 e 120 volte quelli del paper.

**Giudizio preliminare:** DMF-Gen *non* è un candidato naturale per abbassare l'RMSE nel campo A. Potrebbe essere interessante come strumento di incertezza nel campo B, a tre condizioni da verificare nella Fase 3:
- l'errore fuori dalla finestra è grande e strutturato;
- non è dominato da bias di livello o dal salto fra condizioni;
- le incertezze deterministiche già ottenibili dai risultati 02 (dispersione fra seed e fra repliche del rumore, errore per classe di distanza) non bastano già allo scopo.

Il giudizio resta inconcludente finché questi punti non sono verificati.

## 3.2 Che cosa fanno davvero le nostre reti

**U-Net sparsa (T1–T4).** Riceve un'immagine 128×128 a 7 canali:
- vi e vj normalizzate, poste a zero dove non c'è un vettore;
- la maschera Mv, uguale a 1 dove c'è un vettore;
- due canali di coordinate x e y in [−1, 1];
- due canali costanti con NH₃ e φ normalizzati.

Quattro livelli di convoluzioni e pooling comprimono l'immagine fino a 8×8; quattro livelli di upsampling con skip la riportano a 128×128. Una convoluzione 1×1 produce **un solo campo T** normalizzato. Il training minimizza l'errore quadratico medio su **tutti** i 16 384 nodi, anche dove non ci sono velocità. Data un'osservazione, la rete restituisce sempre lo stesso campo e nessuna incertezza.

**GLU adattato (T5–T7).** Non vede un'immagine ma un elenco di vettori: per ogni vettore misurato, un token con posizione e vi, vj. NH₃ e φ sono sommati a ogni token. Il funzionamento:
1. 64 latenti più un token CLS «leggono» tutti i token con l'attenzione;
2. i token rileggono i latenti, così ogni misura locale riceve contesto globale;
3. per ogni nodo della griglia si prende la media pesata dei 16 token più vicini (peso exp(−d/σ)), la si fonde con il CLS e se ne ricava T.

Anche qui l'uscita è un campo solo. Il GLU originale del laboratorio ha una testa di varianza per punto e una selezione adattiva dei sensori; nella tesi sono **disattivate**.

**Che cosa imparano entrambe.** Con l'errore quadratico, la miglior risposta possibile è la *media* dei campi T compatibili con le misure.

*Esempio.* Le misure sono compatibili con un fronte di fiamma 2 mm più a sinistra oppure 2 mm più a destra, con pari probabilità. La rete ottima disegna un fronte **sfumato** nel mezzo: nessuno dei due stati reali, ma il miglior compromesso in RMSE. Non è un difetto della rete: è ciò che la loss chiede.

## 3.3 DMF-Gen passo per passo

**Passo 0 — Che cosa vuole imparare.** Non «il» campo T, ma la *legge* dei campi compatibili con le misure:

$$\nu_{\mathcal Y} = \mathrm{Law}(U_1 \mid \mathcal Y).$$

- $U_1$ è il campo fisico vero (per noi T, eventualmente con le velocità).
- $\mathcal Y$ è l'insieme delle misure: per ciascuna, posizione $\xi_m$, etichetta del canale $c_m$ e valore $y_m$.

Nel paper $y_m = U_{1,c_m}(\xi_m) + \varepsilon_m$: ogni misura è il valore del campo generato in un punto più un errore. Nell'esempio del fronte, la risposta giusta non è il fronte sfumato ma «metà dei campioni a sinistra, metà a destra».

**Passo 1 — Il campo casuale di partenza.** Si estrae un campo casuale liscio $U_0$: una somma di 256 onde coseno con ampiezze gaussiane casuali, frequenze e fasi fissate una volta per tutte.

$$U_{0,c}(x) = \sqrt{2/J}\,\sum_{j=1}^{J} a_{cj}\cos(\omega_j^\top x + b_j),\qquad a_{cj}\sim\mathcal N(0,1).$$

Le frequenze hanno scala $1/\ell$, con $\ell = 0{,}15$ nelle coordinate normalizzate del dominio. $U_0$ è quindi un «paesaggio» casuale con colline larghe circa il 15 % del dominio:
- due punti vicini hanno valori simili;
- due punti lontani sono quasi indipendenti.

Ogni nuova estrazione dà un paesaggio diverso. Ogni canale ha i propri coefficienti.

**Passo 2 — Il training: una linea retta fra rumore e verità.** Si prende un campo vero $U_1$ con le sue misure, un paesaggio $U_0$ e un istante $\tau$ uniforme in [0, 1], e si forma la miscela

$$X_\tau = (1-\tau)\,U_0 + \tau\,U_1 .$$

Per $\tau = 0$ è puro rumore; per $\tau = 1$ è la verità. Alla rete si chiede, in ogni punto di query $x_n$: «vedendo la miscela in questo punto, l'istante $\tau$ e le misure, di quanto devo spostarmi per arrivare alla verità?». La risposta corretta è lo spostamento rettilineo $U_1 - U_0$, e la loss è

$$\mathcal L = \mathbb E\Big[\tfrac{1}{NC}\sum_n \big\| v_\theta(\tau, X_\tau(x_n), x_n;\mathcal Y) - (U_1(x_n) - U_0(x_n))\big\|^2\Big].$$

**Passo 3 — Perché questa loss quadratica non è una regressione di T.**
- L'obiettivo $U_1 - U_0$ contiene il rumore $U_0$, che la rete non conosce: vede solo la miscela. La rete ottima predice quindi la **media condizionata dello spostamento**, $v^\star(\tau,u) = \mathbb E[U_1 - U_0 \mid X_\tau = u, \mathcal Y]$, diversa per ogni $\tau$ e per ogni valore corrente $u$.
- La loss non va a zero nemmeno con una rete perfetta. Il suo valore non è un errore su T in kelvin e non si confronta con l'RMSE delle nostre reti.
- Per $\tau = 0$ la miscela è puro rumore, indipendente da $U_1$, e l'ottimo è $v^\star(0,u) = \mathbb E[U_1\mid\mathcal Y] - u$. Dentro il training generativo c'è dunque *anche* il problema di regressione della U-Net (trovare la media condizionata), mescolato agli altri istanti.
- Il «campo di velocità» $v$ è una velocità **nel tempo di generazione** $\tau$: non è il tempo fisico della fiamma, né la velocità del gas vi, vj. Il nome coincide, il significato no.

**Passo 4 — Come entrano le misure.** Le misure non vengono disegnate su una griglia: ognuna diventa un token $s_m = \phi_s([\gamma_s(\xi_m), y_m, e(c_m)])$, cioè posizione codificata, valore ed etichetta del canale. Poi:
1. 128 *latenti globali* leggono i token con l'attenzione, li rielaborano in 4 blocchi e li rileggono più volte;
2. i token rileggono i latenti e diventano *token arricchiti* $\tilde s_m$, ancorati alla propria posizione;
3. per ogni punto di query $x_n$ si usano due vie (eq. 4–5 del paper):
   - **locale**: media pesata dei 32 token arricchiti più vicini, con pesi $\mathrm{softmax}(-\|x_n-\xi_m\|^2/2\sigma^2 + b_\theta(\tilde s_m))$;
   - **globale**: una lettura dei latenti che dipende dalla coordinata di query.

Latenti e token arricchiti sono **riassunti delle misure**, calcolati una volta per osservazione. **Non sono lo stato generato**, che resta il campo fisico valutato nei punti di query.

**Passo 5 — Generare: integrare la velocità.** Si parte da un paesaggio $U_0$ e lo si sposta a piccoli passi:

$$U_{\tau+\Delta\tau} = U_\tau + \Delta\tau\; v_\theta(\tau, U_\tau;\mathcal Y)\quad(\text{Euler}).$$

Dopo l'ultimo passo ($\tau = 1$) si ha un campo ricostruito. Con un altro $U_0$ si ottiene un'altra ricostruzione: l'insieme dei campioni è l'*ensemble*. I config pubblici usano **2 passi** di Euler e **1 campione** per la valutazione standard. Il paper usa 64 campioni per l'analisi di incertezza ma non dichiara il numero di passi.

**Passo 6 — Imporre le misure (clamp).** Nella modalità predefinita del codice (`default_hard`), dopo ogni passo il valore misurato viene copiato nel punto misurato, per il canale misurato. È un'imposizione «esatta»: presuppone che la misura sia il valore puntuale del campo generato.

## 3.4 Tre proprietà che emergono dal codice e cambiano la lettura

**(a) La velocità è calcolata punto per punto.** *Verificato nel codice:* il token di query contiene solo coordinata, valore corrente *nel punto* e $\tau$. La via locale e quella globale dipendono solo dalle misure e dalla coordinata. Ne segue una *derivazione*: ogni punto evolve da solo, e i punti «comunicano» solo attraverso le misure (uguali per tutti) e il paesaggio iniziale comune. Con rete ottima e integrazione esatta, per un canale:
- in ogni punto la distribuzione dei campioni può essere quella giusta;
- il modo in cui i campioni variano *insieme nello spazio* è quello del paesaggio di partenza, deformato punto per punto.

Se un campione sposta il fronte a sinistra in un punto, lo sposta anche nei punti vicini solo perché il paesaggio iniziale era alto in tutta la zona (correlazione su circa il 15 % del dominio), non perché il modello abbia imparato la geometria coerente dello spostamento. È coerente con l'ablazione del paper: con un rumore di partenza indipendente punto per punto (IID) l'errore medio cambia poco, ma i campioni acquistano energia spuria ad alta frequenza.

**(b) Pochi passi comprimono la dispersione.** *Derivazione su un caso giocattolo:* in un punto $U_1\mid\mathcal Y \sim \mathcal N(m, s^2)$, con $U_0\sim\mathcal N(0,1)$ e velocità ottimale.
- Con 1 passo di Euler il risultato è esattamente $m$: la media, senza alcuna dispersione.
- Con 2 passi si ottiene $m + \frac{s^2}{1+s^2}U_0$, invece del corretto $m + s\,U_0$.

Le colonne in K usano σ_T ≈ 331,7 K, la normalizzazione della campagna.

| s (normalizzato) | ≈ K | 2 passi | 4 passi | 8 passi | 32 passi | esatto |
|---|---|---|---|---|---|---|
| 0,05 | 17 | 0,0025 (0,8 K) | 0,007 | 0,016 | 0,038 | 0,05 |
| 0,1 | 33 | 0,0099 (3,3 K) | 0,028 | 0,054 | 0,087 | 0,1 |
| 0,3 | 100 | 0,083 | 0,18 | 0,24 | 0,28 | 0,3 |
| 1,0 | 332 | 0,50 | 0,72 | 0,85 | 0,96 | 1,0 |

Le colonne oltre i 2 passi vengono da un calcolo numerico della formula sul caso giocattolo, non dal modello né dai nostri dati.

Conseguenze:
- con pochi passi un campione è vicino alla media condizionata: **buono per l'RMSE, cattivo per l'incertezza**;
- dove l'incertezza è piccola rispetto alla scala di normalizzazione (il nostro caso: decine di kelvin su σ_T ≈ 332 K), 2 passi la sottostimano di un ordine di grandezza;
- l'ordinamento «più dispersione ↔ più errore» può sopravvivere, perché la compressione è monotona; la calibrazione no.

La rete reale non è ottima e non è gaussiana, ma la tendenza è generale: il numero di passi è un parametro decisivo per qualunque uso dell'incertezza.

**(c) Il clamp non si propaga.** *Conseguenza di (a), verificata nel codice:* copiare il valore misurato in un punto cambia solo quel punto. I vicini non lo vedono, perché la loro velocità non dipende dal valore in quel punto. In una generazione congiunta velocità + T, però, il clamp della velocità in un nodo entra nell'evoluzione di T **nello stesso nodo**. Con misure filtrate e rumorose (§3.5) questo può iniettare rumore in T.

## 3.5 Il nostro problema visto con questi occhi

**Non c'è un H(T).** Nel paper le misure sono valori puntuali del campo generato. Da noi:
- le misure sono velocità **filtrate** su una finestra di circa 1,3–1,5 mm, con **errore correlato**, solo nei nodi validi del campo di vista;
- il target T non è mai misurato.

Il legame fra misure e T è solo statistico, attraverso la fisica della LES:

$$\pi(T\mid y,p) = \int \pi(T\mid u,p)\;\pi(u\mid y,p)\,du .$$

Due strati di ambiguità:
1. quanto le misure determinano la velocità vera $u$: filtro, rumore, zone non viste;
2. quanto la velocità nel piano determina T. Anche con velocità densa esatta la U-Net del Mese 2 fa 26,9 K su VAL (un seed): **non** prova un limite irriducibile, ma indica che il secondo strato non è trascurabile *per quel modello*.

**Campo A (quasi tutto visto).** Il primo strato è sottile: scale sotto la finestra e circa 0,6 m/s di errore. L'eventuale ambiguità su T viene soprattutto dal secondo strato e dalla generalizzazione fra condizioni. Un generatore qui avrebbe poco da rappresentare, e con pochi passi tornerebbe a fare una regressione.

**Campo B (finestra di 30×30 mm, 13 % dell'area).** Fuori dalla finestra la velocità non è vista: il primo strato è largo e cresce con la distanza. È il caso in cui «più campi T plausibili» è un'idea sensata, per esempio sulla posizione e la forma della zona calda lontano dall'ugello.

**Due varianti da non scegliere per abitudine.**

| | **Solo T, condizionata a PIV e p** | **Velocità e T congiunte** |
|---|---|---|
| Che cosa si genera | T (1 canale) | vi, vj, T (3 canali) |
| Supervisione | Solo T, come U-Net e GLU: confronto a parità di informazione | Anche i campi di velocità completi (disponibili nella LES): supervisione **aggiuntiva** da dichiarare |
| Vicinanza al codice pubblico | Minore: le misure sono di canali non generati; serve separare il vocabolario dei canali osservati da quello dei generati. Clamp impossibile (non serve) | Maggiore: è lo schema del paper (osservo alcuni canali, genero tutti) |
| Rischi | Nessuna ricostruzione della velocità fuori finestra | Loss divisa fra canali (T pesa 1/3 se non si ripesa); clamp incoerente con filtro e rumore; capacità spesa sulla velocità |
| Possibile valore aggiunto | Confronto pulito con le reti esistenti | In B, campi di velocità plausibili fuori finestra, coerenti con T nello stesso nodo; forse utile per la 04 (non analizzata qui) |

Una terza strada (rete deterministica per la stima più modello generativo del solo residuo) separerebbe accuratezza e incertezza per costruzione. Non è nel paper e qui è solo segnalata.

**Misure filtrate e rumorose.** Imporre il valore PIV come valore puntuale esatto (clamp) è **incoerente** con il nostro operatore: la PIV è $K u + \varepsilon$, non $u(\xi)$. Le alternative:
- **nessun clamp** (`none`): il condizionamento appreso, allenato con lo stesso operatore e rumore nuovo a ogni epoca come le nostre reti, impara implicitamente filtro e rumore. È l'opzione più coerente con la nostra campagna;
- **guida con verosimiglianza esplicita** (solo nella variante congiunta): penalizzare $\|y - S(K\hat u)\|^2_{\Sigma^{-1}}$ con il nostro operatore. Richiede codice nuovo, è la «guida a runtime» che il paper evita e rischia di contare due volte l'informazione già appresa.

## 3.6 Dove potrebbe aiutare, dove probabilmente no, che cosa manca

**Potrebbe aiutare**
- B fuori finestra, se lì l'errore delle reti è grande e *strutturato* (zone calde sfumate o spostate) e se serve sapere *dove* la ricostruzione è inaffidabile.
- Come mappa di affidabilità: il paper riporta una correlazione di Spearman 0,654 fra dispersione ed errore, su un altro dataset e un'altra fiamma.

**Probabilmente non serve**
- Per abbassare l'RMSE in A: l'ottimo è la media e le reti già la cercano. Eventuali guadagni andrebbero attribuiti all'encoder, con un controllo deterministico.
- Se l'errore è dominato da bias di livello per condizione o dal salto TRAIN → VAL, che una dispersione appresa sul TRAIN non rappresenta.
- Se una stima d'incertezza deterministica economica basta già: errore empirico per classe di distanza, dispersione fra i 5 seed U-Net, testa di varianza del GLU originale.

**Manca per decidere**
- I risultati 02 (§4.7).
- Il costo misurato su A e B (§4.6).
- Una definizione della validazione dell'incertezza: con una sola verità per osservazione, solo 3 condizioni VAL già usate per la selezione e frame correlati nel tempo.

---

# PARTE 4 — Fase 2: dettagli tecnici

## 4.1 Fonti lette e commit

| Fonte | Revisione letta | Uso |
|---|---|---|
| Paper DMF-Gen | arXiv:2610.34709**v1** (26 ottobre 2026), 17 pagine, sha256 `cb99d9da…fd2c8d`, scaricato da arxiv.org. **La copia allegata da Enrico non era disponibile nell'ambiente di lavoro**: ho usato la v1 pubblica; eventuali differenze con l'allegato non sono verificate | Formulazione, risultati dichiarati |
| Codice DMF-Gen | `cosmos2w/DMF-Gen` @ `2ce2403b2971609737b0ae586d1bc609b47b9e90` (26 ottobre 2026, HEAD del branch predefinito, clone superficiale di sola lettura) | `models/gl_rbf.py`, `gl_rbf_cq.py` (intestazione e percorso di query), `pointcloud_ffm.py`, `priors.py`, `observation.py`, `data/{contracts,combustion,io}.py`, `cli/{train,evaluate,common}.py` (parti rilevanti), `configs/combustion_cond_{t,tu1}.yaml`, README |
| Tesi: codice eseguito nei training 02 | `mission02/piv-execution` @ `410f803` (HEAD); codice di training dichiarato `1b3012d` | Vedi sotto |
| GLU di riferimento del laboratorio | Copia vendorizzata `external/GLU_Reconstruction/` sul branch di esecuzione | `src/models.py` (encoder, decoder, `_topk_aggregate`), `train.py` (NLL eteroschedastica), config stage 0/1 |
| Risultati di contesto | `plan/month3-missions` @ `a4539ca`: `docs/month2/10_s7_c149_model_comparison.md`; `mission/dense-unet` @ `73581be`: `docs/month2/03_dense_velocity_diagnostic.md` | Ordini di grandezza degli errori S7 e del caso denso (non risultati 02) |

**Codice eseguito e aggiornamenti successivi.** Fra `1b3012d` (codice di training dichiarato dai documenti operativi) e `410f803` cambiano in `src/` soltanto due file:
- `training/piv_chain_guard.py` (nuovo);
- `training/s7_launch.py`.

In `scripts/` e `configs/` cambiano solo launcher e guardie (`scripts/engaging/*`). I file scientifici letti sono **identici** nelle due revisioni: `models/unet.py`, `models/glu_reconstructor.py`, `training/{sparse_view,sparse_scientific_loop,piv_training,trainer}.py`, `data/piv_observations.py`, configurazioni dei modelli e della campagna. Ultimo commit su ciascuno: `97b2ad7`, `3566ea1`, `e09a003`, `70a1df2`, `eba588a`, tutti antenati di `1b3012d`. Dal 1 dicembre nessun branch remoto è più recente di quelli letti nella Fase 1, salvo questo.

**Non letti:** il paper GLU (arXiv:2603.26023; uso solo il codice vendorizzato come riferimento del «GLU originale»); Zhang & Scott, *Functional rectified flow*; i dataset e i checkpoint DMF-Gen (dataset di combustione non pubblico, «su richiesta»); i risultati 02 (non pubblicati); i documenti della missione 04.

## 4.2 Le nostre reti: implementazioni effettive

Tutti i riferimenti sono a `mission02/piv-execution` @ `410f803` (= `1b3012d` per questi file).

| Aspetto | U-Net sparsa (T1–T4) | GLU adattato (T5–T7) |
|---|---|---|
| Osservazioni | Griglia 128×128: vi, vj normalizzate nei nodi osservati, **0** altrove; nessuna interpolazione (`sparse_view.py::build_sparse_unet_input`, r. 84) | Token per nodo osservato: q isotropo $q = 2(r-c)/L$, con $L$ = estensione massima del dominio, più vi, vj normalizzate (`glu_reconstructor.py::phys_to_isotropic_q`, r. 49; `forward`, r. 638) |
| Maschere | Canale Mv binario co-locato | Nessuna maschera: l'insieme dei token è l'osservazione; N omogeneo nel batch, niente padding (`forward` rifiuta `padding_mask`) |
| Coordinate | x_scaled, y_scaled in [−1, 1] **per asse** (`dense_cache.py`, r. 243); convenzione storica colonne ↔ x | Fisiche → q isotropo (rapporto d'aspetto conservato), codifica di Fourier 256 frequenze nell'encoder e 64 nel decoder |
| NH₃, φ | Due canali costanti | `p_proj(p)` **sommato** a ogni token (`ThesisDomainAdaptiveEncoder`, r. 207–281) |
| Encoder | DoubleConv 3×3 + GroupNorm + SiLU, 4 MaxPool, 32 → 256 canali, bottleneck 8×8 | 64 latenti + CLS (dim. 32, 4 teste): cross-attention latenti ← token, mixer latente, poi token ← latenti (ritorno), stack di 4 strati upstream |
| Fusione globale/locale | Implicita nelle convoluzioni (campo ricettivo teorico ~ dominio al bottleneck) e negli skip | Per query: top-16 token per distanza (pareggi per indice del sito), pesi $\propto e^{-d/\sigma}$ con σ = 0,05 in q fisso (≈ 2,4 mm), aggregazione densa scatter+einsum (`_topk_aggregate` upstream, r. 1732–1759), più coordinate della query, poi fusione gated con il CLS (`SpatiallyAwareCLSFusion`) |
| Decoder | Upsampling bilineare + skip, conv 1×1 lineare (init std 1e-3) | Proiezione lineare per query su tutti i 16 384 nodi, a blocchi di 512 |
| Target e normalizzazione | T z-score fit-only (media ≈ 2039,5 K, σ ≈ 331,7 K) | Identico |
| Loss | `trainer.mse_loss` = media di $(\hat T - T)^2$ su B×128×128 (`sparse_scientific_loop.py`, r. 740) | Identica; microbatch 1 con accumulo a 8, pesata per campione (r. 758) |
| Osservazioni in training | `PivDataset.__getitem__` (`piv_training.py`, r. 100): operatore v1.1, nuova realizzazione dell'errore per (frame, epoca) | Stesso pacchetto, stessi nodi e valori |
| Inferenza | Una forward | Una forward (decodifica a blocchi) |
| Incertezza presente | **Nessuna** nel modello. Solo variabilità esterna fra seed (5) e fra repliche del rumore (3) nel protocollo | **Nessuna**: `CalRecVar: false`, `per_sensor_sigma: false`, φ uniforme (`glu_minimal.yaml`) |

**Tre GLU da non confondere.**
1. **GLU della tesi** (sopra): deterministico, a frame singolo, con p additivo e tie-break deterministico.
2. **GLU di riferimento** (`external/GLU_Reconstruction`, rappresentativo del paper arXiv:2603.26023, non letto): testa di log-varianza per punto addestrata con NLL gaussiana eteroschedastica (`train.py::heteroscedastic_nll`, r. 286), selezione adattiva dei sensori φ, σ per sensore e decoder temporale (stage 1). La sua «U» è un'incertezza **gaussiana marginale per punto**, non campioni di campi.
3. **Backbone di DMF-Gen** (GL-RBF ENH, §4.3): eredita il ciclo sensori → latenti → sensori e l'aggregazione locale top-K pesata dalla distanza (il paper cita GLU, rif. [39], come origine). Le differenze:
   - token **scalari** con embedding del canale;
   - larghezza 256 con 128 latenti, 4 blocchi e rilettura dei sensori prima dei blocchi 2–4;
   - nucleo **gaussiano** $e^{-d^2/2\sigma^2}$ con σ appreso, più un bias d'importanza appreso per sensore;
   - lettura dei latenti per coordinata di query e uno «scaffold» FiLM globale;
   - soprattutto, l'input di query $(x_n, u_\tau(x_n), \tau)$, che lo rende un campo di velocità generativo.

**Una proprietà comune a GLU e DMF-Gen** (osservazione dal codice): i pesi locali sono normalizzati con softmax sui K vicini. Una query lontana da tutti i sensori riceve comunque una media dei K più vicini, senza un segnale esplicito di «distanza dalle misure» nel termine locale (il GLU upstream calcola statistiche di distanza solo per la testa di varianza, qui spenta). Nel campo B la rete deve ricavare la distanza dalla finestra da coordinate e latenti. La U-Net la ricava dal canale Mv e dalle convoluzioni. Non è un difetto accertato; è un punto da guardare nei profili d'errore per distanza.

## 4.3 DMF-Gen: formulazione e codice

### Formulazione (paper, eq. 1–8)

- **Misure e query:** $\mathcal Y = \{(\xi_m, c_m, y_m)\}$ con $y_m = U_{1,c_m}(\xi_m) + \varepsilon_m$; query $X = \{x_n\}$.
- **Target:** $\nu_{\mathcal Y} = \mathrm{Law}(U_1\mid\mathcal Y)$.
- **Trasporto:** $dU_\tau/d\tau = V_\theta(\tau, U_\tau;\mathcal Y)$, con $U_0\sim\mathcal N(0, C_{0,\Omega})$, approssimato con random Fourier features (eq. 7).
- **Training:** con $U_0$ e $\tau$ indipendenti, $X_\tau = (1-\tau)U_0 + \tau U_1$, regressione di $U_1 - U_0$ (eq. 6). L'ottimo è $V^\star(\tau,u;\mathcal Y) = \mathbb E[U_1 - U_0\mid X_\tau = u, \mathcal Y]$ (eq. 8). Il legame fra $V^\star$ e le marginali dell'interpolazione è demandato alla teoria del rectified flow funzionale [35] «sotto le sue ipotesi di rettificabilità».

### Decomposizione della loss (derivazione)

Per qualunque $v_\theta$:

$$\mathbb E\|v_\theta - (U_1-U_0)\|^2 = \mathbb E\|v_\theta - V^\star\|^2 + \mathbb E\|(U_1-U_0) - V^\star\|^2 .$$

Il secondo termine è irriducibile e dipende da $\tau$. Perciò:
1. la loss non misura l'errore su T;
2. la selezione del checkpoint per loss di flusso, come nel trainer pubblico, non coincide con la selezione per RMSE;
3. per $\tau = 0$, $V^\star = \mathbb E[U_1\mid\mathcal Y] - u$: la regressione della media condizionata è un sotto-problema del training.

### Parametrizzazione effettiva (codice @ `2ce2403`)

| Elemento | Codice | Nota |
|---|---|---|
| Sensori | `_build_sensor_tokens` (r. 342): MLP di [Fourier(ξ) con 32 bande, $y$, embedding(c)] → 256 | Un token per **scalare**: due componenti di velocità = due token |
| Latenti | `_encode_latents` (r. 371): 128 latenti; input cross-attn + 4 self-attn, rilettura dei sensori prima dei blocchi 2–4 | `nn.MultiheadAttention`; KV non messe in cache nel percorso `legacy_mha` |
| Sensori arricchiti | `_refine_sensor_tokens` (r. 472), poi proiezione a 128 | Ciclo sensori → globale → sensori |
| Query | `point_encoder([γ(x_n), u_τ(x_n), τ])` (r. 181, 1102, 1180) | **Solo il valore nel punto** |
| Locale | `_aggregate_chunk` (r. 788): top-32 per distanza², logit $-d^2/2\sigma^2$ + bias d'importanza × scala appresa (init 0,01; r. 849); σ appreso (init 0,05) | KNN con `torch.cdist` Q×M (backend torch) o KeOps |
| Globale | media dei latenti + scala × lettura per coordinata (`query_readout_type: coord`, r. 511) | Indipendente da $u_\tau$ e $\tau$ |
| Uscita | MLP su [punto, globale, locale] + `coarse_scale × FiLM(globale)` (r. 1139) | Lo scaffold non è descritto nel paper |
| Prior | `RFFGaussianPrior`: $\omega\sim\mathcal N(0, I/\ell^2)$, $\ell = 0{,}15$, $J = 256$, buffer fissi | Coordinate normalizzate **per asse** in [0, 1] (`io.normalize_coordinates`) |
| Loss | `training_loss` (r. 94): `F.mse_loss(pred, x1 - x0)` | Media su query e canali, come eq. 6 |
| Campionamento | `sample` (r. 399): Euler (o Heun), `default_hard` copia le misure dopo ogni passo e alla fine (r. 541, 551) | Config: `steps: 2`, `draws: 1`, `solver: euler` |
| Contesto riutilizzabile | `prepare_condition_context` (r. 908) e `prepare_query_context` (r. 967, livello `static_features`): via locale e lettura globale calcolate **una volta per chiamata di `sample`** | Per passo restano solo i due MLP; `sample_model` però ricalcola tutto **a ogni campione** (`common.py`, r. 511) |

### Conseguenza della parametrizzazione puntuale (derivazione)

Con una velocità che vede $(x_n, u_\tau(x_n), \tau, \mathcal Y)$ ma non il resto del campo, l'ottimo raggiungibile è

$$\bar V(\tau, u; x_n, \mathcal Y) = \mathbb E[U_1(x_n) - U_0(x_n)\mid X_\tau(x_n) = u, \mathcal Y],$$

cioè il rectified flow della **coppia scalare** $(U_0(x_n), U_1(x_n))$ in ogni punto. Ne segue:

- **Marginali.** Il flusso di rettificazione conserva le marginali dell'interpolazione: con ottimo e integrazione esatta, in ogni punto la legge del campione è la marginale $\mathrm{Law}(U_1(x_n)\mid\mathcal Y)$.
- **Un canale.** Un'ODE scalare non incrocia traiettorie, quindi la mappa è monotona: $U_1(x) = F^{-1}_{x,\mathcal Y}\big(\Phi(U_0(x)/\sigma_0(x))\big)$. La dipendenza **spaziale** fra punti è la *copula gaussiana* del prior RFF (correlazione ≈ $e^{-|\Delta x|^2/2\ell^2}$ in coordinate normalizzate), non quella di $\mathrm{Law}(U_1\mid\mathcal Y)$.
- **Più canali** (generazione congiunta). Il flusso per punto è C-dimensionale e può apprendere la dipendenza **fra canali nello stesso punto**; la dipendenza fra punti resta veicolata solo da $U_0$.

La garanzia teorica richiamata dal paper, su un $V$ che dipende dall'intero stato, si applica dunque al codice solo marginalmente. È una mia derivazione da lettura statica, non una verifica numerica. Rete non ottima e pochi passi la rendono approssimata, non falsa.

Per i nostri dati, $\ell = 0{,}15$ nelle coordinate normalizzate per asse corrisponde a circa 11 mm in x (73,8 mm di estensione) e 14 mm in y (96,2 mm): è la scala imposta alla coerenza spaziale dei campioni.

### Passi di integrazione (derivazione)

Nel caso gaussiano scalare $U_1\mid\mathcal Y\sim\mathcal N(m,s^2)$, $U_0\sim\mathcal N(0,1)$:

$$\bar V(\tau,u) = m + (u-\tau m)\,\frac{\tau s^2-(1-\tau)}{(1-\tau)^2+\tau^2 s^2}.$$

Euler a 1 passo dà $m$; a 2 passi $m + \frac{s^2}{1+s^2}U_0$; il flusso esatto dà $m + sU_0$. Tabella in §3.4(b), con valori a 4, 8 e 32 passi ottenuti integrando numericamente questa formula (calcolo giocattolo in Python, senza modello né dati).

Errore quadratico atteso rispetto alla verità, con $\hat s$ la dispersione del modello:
- un campione: $\mathrm{Var}(T\mid\mathcal Y) + \hat s^2$;
- media di K campioni: $\mathrm{Var}(T\mid\mathcal Y) + \hat s^2/K$;

più in entrambi i casi l'errore della media del modello. Con pochi passi, $\hat s \ll s$ e un singolo campione è quasi la media: questo può favorire l'RMSE a 1 campione dei config pubblici.

### Paper e codice pubblico: differenze ed elementi non verificabili

| Aspetto | Paper | Codice pubblico @ `2ce2403` |
|---|---|---|
| Errore di misura | $y_m = U_1(\xi_m) + \varepsilon_m$ | **ε = 0**: valori osservati = target normalizzati esatti (`contracts.py`, r. 542) |
| Canali osservati | Sottoinsieme dei campi generati | Idem: `observed_channels` ⊂ `field_names`; nessun canale osservato non generato |
| Parametri globali | Non previsti | Assenti |
| Imposizione delle misure | «Senza guida a runtime»; il clamp non è descritto | `default_hard` predefinito; modalità `endpoint`/`endpoint_smooth` disponibili |
| Locale/globale | Eq. 4–5 | Coerente, più lo scaffold FiLM (`topk_rbf_glres`) e le scale apprese con init 0,01 |
| Passi e campioni | Non dichiarati per CRPS e dispersione (64 campioni) | Config: 2 passi Euler, 1 campione; default di `sample`: 8 passi |
| CRPS e dispersione–errore | Fig. 5 | **Non implementati**: `evaluate.py` calcola solo media e std dei campioni (r. 185, 191) |
| Split | 1000 stati di test | Permutazione casuale dei **frame** di un'unica simulazione, 90/10 (`combustion.py`, r. 98) |
| Selezione | Non dichiarata | `best.pt` per loss di flusso sullo **split di test** (`train.py`, r. 463, 637) |
| Ricetta di training | Non dichiarata | 10 000 epoche, batch 128, 4096 query per campione, AdamW 1e-4, coseno per update; nota nel config: *«the original run used additional task-specific sampling … not an exact checkpoint replay»* |
| Sensori di valutazione | Non pubblicati | *«not the paper manifest»* (`evaluate.py`, r. 276) |
| Tempi | 112 ms/update, 7,9 GiB, 16,7 ms di inferenza (hardware non indicato nel testo letto) | Non riproducibili senza dati e checkpoint |

Non sono verificabili: dataset e checkpoint di combustione, numero di frame, numero di passi negli ensemble, manifest dei sensori, hardware dei tempi. Il paper non riporta un'ablazione «stesso backbone GL-RBF addestrato in regressione diretta». Le sue ablazioni (senza ritorno ai sensori, senza condizionamento locale, solo locale, prior IID) non isolano il contributo dell'obiettivo generativo dall'encoder.

## 4.4 Il problema 02 formalizzato

Per condizione $s$ (parametri $p_s$ = NH₃, φ normalizzati), frame $f$, configurazione $c$ e replica o epoca $r$:

$$y = S_{V_c}\Big[\,M^{(c)}_r\,u_{R_c}\,M^{(c)\top}_c \;+\; \sigma_{u,c}(s)\,z_r\Big],\qquad z_r = \frac{(g_r * g_c * w)}{\sqrt{\sum g_r^2\sum g_c^2}},\ w\ \text{bianco}.$$

- $u = (v_i, v_j)$ sono le velocità LES su 128×128.
- $M^{(c)}$ sono le matrici per asse del nucleo MHG, troncate al rettangolo $R_c$ e rinormalizzate riga per riga (`piv_observations.py::axis_matrix`, `_response`).
- $S_{V_c}$ restringe ai nodi validi: $|V_A| = 15\,624$, $|V_{B\text{-in}}| = 1\,824$.
- Il rumore è indipendente fra componenti; $\sigma_{u,c}(s) = \sigma_{px}\,v_{ref,s}/d_{max}$.
- IDEAL: $y = S_{V_c}u$. FILT: senza rumore.
- Seguono la normalizzazione congelata e il pacchetto della rete.

Alle reti **non** arrivano $\sigma_{u,c}$, $v_{ref}$, l'identità della configurazione né la posizione del campo, se non tramite le posizioni dei nodi.

Target: $T$ su tutti i 16 384 nodi. Non esiste un operatore $H(T)$: il legame è

$$\pi(T\mid y,p) = \int \pi(T\mid u, p)\,\pi(u\mid y, p)\,du,$$

stimato implicitamente dalle coppie LES (u, T) di 20 condizioni TRAIN, 2980 frame del pool C149. Per qualunque predittore $f$:

$$\mathbb E\|f - T\|^2 = \mathbb E\|f - m\|^2 + \mathbb E\,\mathrm{Var}(T\mid y,p),\qquad m = \mathbb E[T\mid y,p].$$

Gli errori delle reti misurano la somma dei due termini sul nostro protocollo. Non separano la parte irriducibile da quella dovuta a dati, capacità o generalizzazione.

### Campo A e campo B

- **A.** $\pi(u\mid y,p)$ è stretta: filtro con L_sr ≈ 0,93 W ≈ 1,2 mm, errore 0,46–0,88 m/s, perdita della sola fascia di bordo. La varianza condizionata di T, se c'è, viene da $\pi(T\mid u,p)$ (piano 2D di una LES 3D, nessun frame adiacente) e dall'errore di generalizzazione.
- **B.** Nell'87 % dell'area $\pi(u\mid y,p)$ è determinata solo dalla correlazione con la finestra e dal prior della condizione: la varianza condizionata dovrebbe crescere con la distanza. Le classi di distanza della campagna (0; (0,2]; (2,5]; (5,10]; (10,20]; > 20 mm) sono lo strumento naturale per vederlo.

### Varianti generative (dettaglio di §3.5)

| | Solo T | Velocità e T congiunte |
|---|---|---|
| Stato $U_1$ | $T$ (C = 1) | $(v_i, v_j, T)$ (C = 3); oppure $(Kv_i, Kv_j, T)$ con velocità filtrata |
| Misure come token | Canali «vi», «vj» non generati | Canali generati |
| Modifiche al codice | `field_embed` sul vocabolario dei canali osservati; adattatore dei dati; consistenza `none`; parametri p | Adattatore; pesi per canale nella loss; consistenza `none` o guida con verosimiglianza; parametri p |
| Supervisione | Come U-Net/GLU | Più le velocità complete (da dichiarare) |
| Effetto del clamp | Non applicabile | Incoerente con $K$ e $\varepsilon$; in A riguarderebbe circa il 95 % dei nodi; agisce su T nello stesso nodo |
| Costo per query | MLP con uscita 1 | MLP con uscita 3 (trascurabile); token invariati |

Per entrambe servono:
- condizionamento su p, fra due scelte: additivo ai token come nel GLU della tesi, oppure token «globali» dedicati. La scelta incide sulla confrontabilità;
- adattatore per lo split per condizione, il pool C149 e le 760 presentazioni per epoca;
- selezione su VAL della stessa osservazione e namespace dei semi della specifica.

Le coordinate devono seguire la convenzione delle reti (colonne ↔ x). La normalizzazione per asse di DMF-Gen rende σ e $\ell$ anisotropi in millimetri; il GLU della tesi usa invece q isotropo.

**Coerenza con misure rumorose.** Nel training di DMF-Gen con il nostro generatore il condizionamento vedrebbe le stesse coppie (y, T) delle nostre reti, con rumore rinnovato a ogni epoca. La legge appresa è quindi, al più, $\pi(T\mid y,p)$ *per questo operatore*: il clamp non è necessario ed è sbagliato. Una guida esplicita $\nabla\|y - S_{V}K\hat u\|^2_{\Sigma^{-1}}$ è possibile solo nella variante congiunta. Richiede l'operatore in PyTorch: le matrici separabili sono semplici; Σ andrebbe costruita dal nucleo di rumore. Deve inoltre evitare di contare due volte l'informazione già condizionata.

## 4.5 Vantaggi plausibili e limiti

### A. Accuratezza della stima puntuale

- **Teoria.** L'ottimo quadratico è $m$ per tutti i metodi. Un campione esatto ha errore $\mathrm{Var} + \hat s^2$; la media di K campioni tende a $m$.
- **Fonti possibili di un miglioramento**, nessuna intrinsecamente generativa:
  1. encoder più largo e via locale top-K;
  2. lettura globale per query;
  3. regolarizzazione indotta dall'obiettivo rumoroso e dal campionamento di query;
  4. pochi passi, che riportano verso $m$.
- **Controllo necessario** per attribuirle: stesso backbone in regressione diretta di T (senza $u_\tau$, $\tau$), stesse osservazioni e stessa selezione.
- **Rischi.** Budget di update molto maggiore nel config pubblico (10 000 epoche, batch 128) rispetto alla nostra ricetta (≤ 1200 epoche × 95 update); sensibilità a passi e solver; selezione su metrica diversa dall'RMSE.

### B. Distribuzione generata e incertezza

Quattro variabilità da tenere separate:

| Variabilità | Che cosa è | Chi la stima |
|---|---|---|
| Residua condizionata, $\mathrm{Var}(T\mid y,p)$ | Stati compatibili con le **stesse** misure | Dispersione fra campioni DMF-Gen, se il modello è calibrato e i passi sufficienti |
| Nuove realizzazioni del rumore | Sensibilità della stima a ε a stato fisso: $\mathrm{Var}_\varepsilon\,\hat m(y(u,\varepsilon))$ | Già misurabile per U-Net e GLU con le 3 repliche `eval` della 02 |
| Fra seed di training | Incertezza epistemica dell'addestramento | 5 seed U-Net e 3 GLU per cella nella 02; un singolo DMF-Gen non la rappresenta |
| Limiti del modello e OOD | Errore su condizioni nuove (VAL, TEST extrap) | Nessuno dei metodi garantisce che cresca; va misurata |

**Validazione.**
- **Una sola verità per osservazione:** la calibrazione condizionale non è osservabile frame per frame. Si possono verificare solo proprietà aggregate: PIT o copertura marginale per nodo, aggregate per classe di distanza, dentro e fuori dalla finestra, per condizione.
- **Dimensione spaziale:** servono score multivariati (energy score, variogram score) o la copertura di funzionali di campo (area della zona calda, posizione delle isoterme 1800/2100 K). Per (a) di §4.3, la struttura spaziale dei campioni è la parte più a rischio.
- **Correlazione fra frame:** il pool C149 ha passo 2,5 ms; VAL ha 41 frame per condizione e solo 3 condizioni. Gli intervalli richiedono bootstrap a blocchi o per condizione.
- **VAL già usata per selezionare:** non è conferma indipendente; TEST non è aperto.
- **Varianza, CRPS e correlazione dispersione–errore non dimostrano la calibrazione.** Il CRPS di un predittore deterministico è il MAE: un CRPS migliore può venire solo dalla media. Va confrontato con baseline d'incertezza economiche:
  - errore empirico per classe di distanza;
  - dispersione fra seed;
  - testa eteroschedastica del GLU originale.

  Con ensemble finiti va usato lo stimatore corretto per K finito.
- **Rischio specifico per la nostra campagna:** S7 mostra circa 14 K di fit sul TRAIN (U-Net `last`) contro 40–45 K su VAL. Un modello che ricostruisce bene le condizioni di training impara una dispersione piccola e tenderebbe a essere sotto-disperso proprio dove l'errore è grande.
- **Gli errori delle reti esistenti non provano un limite informativo irriducibile:** possono dipendere da dati, capacità, training o generalizzazione.

### C. Costo e compatibilità dei dati

Vedi §4.6. In sintesi:
- nessuna compatibilità diretta del codice pubblico con operatore, parametri, split e selezione;
- costo dominato dal numero di token, alto in A.

## 4.6 Plausibilità tecnica sui nostri dati (lettura statica)

| Grandezza | DMF-Gen, config di combustione pubblici | Nostro A | Nostro B-in |
|---|---|---|---|
| Punti di query per campo | 40 300 | 16 384 | 16 384 |
| Osservazioni scalari | 256 / 512 / 1024 in valutazione; 192–384 per canale in training | **31 248** (2 × 15 624) | **3 648** (2 × 1 824) |
| Layout | Casuale per campione e per epoca | Fisso per configurazione | Fisso |
| Rumore e filtro | Nessuno | Correlato + MHG | Idem |
| Frame | Una simulazione, split casuale 90/10 sui frame (≈ 10⁴ frame se i 1000 stati di test sono il 10 %: inferenza non verificata) | 2980 frame, 20 condizioni; VAL 3 condizioni × 41 frame; split per condizione | Idem |
| Ricetta | Batch 128, 4096 query, 10 000 epoche | Batch 8, 16 384 nodi, ≤ 1200 epoche, plateau su VAL | Idem |

### Punti di costo e memoria

Valori statici da misurare, senza tempi.

1. **Encoder.** Ogni lettura costa $O(L\,M\,d)$ per l'attenzione e $O(M\,d^2)$ per le proiezioni K/V. Le letture sono 4 (input più 3 riletture), più il ritorno sensori ← latenti, che costa $O(M L d)$ più un feed-forward su M token. Con L = 128, d = 256 e 8 teste, i pesi di attenzione materializzati valgono circa $8 \cdot 128 \cdot M$ float per operazione: in A circa 128 MB per campione e per operazione in fp32, ripetuti per 5 operazioni e conservati per il backward. Batch 128 è escluso su una GPU; batch 8 va profilato. In B tutto si riduce di circa 8,6×.
2. **KNN.** `torch.cdist` Q×M, a blocchi di 2048 query: in A 2048 × 31 248 ≈ 64 M distanze per campione e per blocco. Il layout è fisso per configurazione, quindi la geometria top-K è **la stessa per tutti i frame** e potrebbe essere calcolata una volta. Il codice ha una cache persistente per la ricostruzione (`cache/geometry.py`); il percorso di training la ricalcola.
3. **Via locale.** Gather $O(Q\,K\,c)$ con K = 32. Il nostro GLU invece costruisce una matrice densa (Q, S) e fa un einsum $O(Q\,S\,D)$ (`_topk_aggregate`, r. 1745–1747): in A circa 16 384 × 15 624 × 32 ≈ 8·10⁹ MAC per frame per la sola aggregazione. È una plausibile parte del costo del GLU su A (≈ 300 s/epoca in esercizio): inferenza da lettura, non misurata.
4. **Per passo del solver.** Con il livello `static_features` solo i due MLP (point encoder e testa, larghezza 256) su 16 384 punti dipendono da $u_\tau$ e $\tau$.
5. **Per campione e per ensemble.** Costo di un campione: $C_{cond} + C_{query} + n_{steps}\cdot C_{MLP}$ con Euler; Heun raddoppia $C_{MLP}$. Le *valutazioni della rete* sono $n_{steps}$ per campione, ma solo la prima include contesto e geometria.
   - Codice pubblico: $K\,(C_{cond} + C_{query}) + K\,n_{steps}\,C_{MLP}$, perché `sample_model` ricalcola il contesto a ogni campione.
   - Con riuso del contesto fra campioni (modifica semplice: il contesto non dipende da $U_0$): $C_{cond} + C_{query} + K\,n_{steps}\,C_{MLP}$.
   - Aumentare i passi per non comprimere la dispersione (§3.4b) costa quindi relativamente poco. Va misurato.
6. **Training.** 4096 query casuali per campione danno una stima non distorta della loss di flusso a costo ridotto. Lo stesso trucco non è usato nelle nostre reti, che calcolano la loss su tutti i nodi.

**Requisiti del dataset per apprendere una distribuzione.**
- C'è una sola T per ogni campo di velocità. La variabilità condizionata va appresa *fra* frame simili, ma i 2980 frame sono fortemente correlati entro condizione e le condizioni sono solo 20.
- Il rumore rinnovato a ogni epoca varia y a T fissa: insegna l'invarianza al rumore, non la variabilità di T.
- Un modello largo può memorizzare i frame di training. La dispersione appresa collasserebbe sul TRAIN e non sarebbe informativa su VAL.

**Compatibilità con il protocollo.** Servono:
- un nuovo adattatore dati (split per condizione, pool C149, generatore PIV con namespace);
- il condizionamento su p;
- la selezione su VAL, con la metrica da fissare prima: RMSE della media di K campioni, di 1 campione o CRPS. Ogni valutazione costerebbe K×;
- `best`/`last` e la catena di continuazione;
- metriche probabilistiche che il codice pubblico non ha.

La normalizzazione z-score fit-only è compatibile.

**Da misurare in futuro** (nessun benchmark eseguito):
- tempo e memoria per update su A e B con batch 8;
- latenza di contesto, query e passo;
- costo dell'ensemble in funzione di K e dei passi;
- effetto dei passi sulla dispersione dei campioni reali.

## 4.7 Evidenze dalla 02 che renderebbero DMF-Gen più o meno interessante

Le voci da H1 a H4 sono le più discriminanti.

| # | Ipotesi | Ragione | Che cosa cercare nei risultati 02 | Che cosa non potranno dimostrare | Domanda per un eventuale confronto futuro |
|---|---|---|---|---|---|
| H1 | In B l'errore fuori dalla finestra è grande e cresce con la distanza | $\pi(u\mid y)$ si allarga fuori dalla finestra | RMSE dentro/fuori, profili per classe di distanza, C5–C7 per U-Net e GLU, B-down/B-off | Che l'errore sia irriducibile (può essere capacità o dati) | La dispersione dei campioni segue l'errore per distanza ed è calibrata? |
| H2 | In A la perdita PIV contro ideale è piccola | Filtro ≈ 1,2 mm e circa 1 % di errore | C1–C4 rispetto alla std fra seed del controllo; C12 | Che non esista ambiguità T \| u | Se C1 ≈ 0, A non motiva DMF-Gen; resterebbe solo un confronto di accuratezza tra architetture |
| H3 | L'errore VAL è dominato dalla generalizzazione fra condizioni | S7: TRAIN ≈ 14 K, VAL ≈ 40–45 K | `seen_train_eval` contro `val_eval` per cella; VAL per condizione; bias contro RMSE centrata | La causa (dati, capacità, fisica) | Una dispersione appresa sul TRAIN copre l'errore VAL? Probabile sotto-dispersione |
| H4 | Le incertezze deterministiche gratuite sono già informative | 5 seed, 3 repliche e metriche per distanza esistono già | Correlazione fra dispersione fra seed (o repliche) ed errore per frame e per nodo; errore per classe di distanza come modello empirico | Calibrazione completa | DMF-Gen batte queste baseline in CRPS ed energy score a parità di media? |
| H5 | Le reti sfumano le strutture calde in B | Regressione quadratica → media di stati | IoU della zona calda, distanza delle isoterme, getti; mappe dei campi fuori finestra | Che campioni nitidi sarebbero corretti | I campioni riproducono le statistiche delle isoterme senza peggiorare la media? |
| H6 | GLU e U-Net divergono in B | Il backbone DMF-Gen è di tipo GLU | T6 contro T4 per classe di distanza; costi `sacct` | Le prestazioni di DMF-Gen (capacità diversa) | L'encoder tipo GLU è adatto alle query lontane dai sensori? |
| H7 | Il trasferimento fra operatori costa molto | DMF-Gen è pensato per insiemi di sensori variabili | C8–C11 e matrici di trasferimento | Il vantaggio è della variabilità dei layout in training, non della generazione | Un modello allenato su più layout riduce i costi di trasferimento? È ortogonale alla generazione |

Se H1, H3 (sfavorevole) e H4 indicano che le baseline deterministiche già spiegano l'errore, oppure che l'errore è soprattutto un salto fra condizioni, DMF-Gen diventa poco interessante per la 02. Lo diventa di più se H1 e H5 sono marcate, H3 non domina e H4 mostra baseline deboli.

## 4.8 Discrepanze della Fase 1 rilette per la Fase 2

**Documentali** (non incidono sul ragionamento):
- 1: roadmap e README 02 non aggiornati;
- 2: diario;
- 7: scouting non fusi;
- 8: SHA operativi;
- C1 (genealogia, corretta);
- nuovo: il README della missione 03 riporta ancora «nessuna fase avviata».

**Possibili problemi scientifici**, non trattati come bug accertati:
- **3 — R3 e gate di Fase 3 non documentati.** Non deduco che i gate siano passati; la Fase 2 non usa risultati di Fase 3.
- **4 — U-Net dense assenti dalla Fase 3.** Per H2 l'ancora «velocità esatta densa» resta il Mese 2 (26,9 K, un seed) o T1 su IDEAL-full.
- **5 — Ponte T7.** Non usato qui.
- **6 — Campi ereditati.** *Verifica statica aggiuntiva:* `16_train_sparse_scientific.py` (r. 374–407) usa `PivDataset` sia in training (`obs_role: train`) sia per selezione e diagnostica (`obs_role: selection`). `PivDataset.__getitem__` sostituisce l'osservazione con quella del generatore PIV, quindi `site_fraction` e i mask seed ereditati non entrano nel pacchetto. Non verificato a runtime.
- **9 — Orientamento.** Rilevante per qualunque adattatore DMF-Gen con coordinate fisiche.
- **10 — v_ref sull'intero record.** Rilevante solo per TEST.

## 4.9 Limiti delle verifiche

- Tutto è statico: nessuna esecuzione di DMF-Gen, nessun test, nessun profilo. Le stime di costo sono scaling e ordini di grandezza.
- Il calcolo dei passi è un caso giocattolo gaussiano con velocità ottimale, non il comportamento della rete reale.
- La proprietà della copula (§4.3) presuppone ottimo e integrazione esatta. È una derivazione dall'architettura letta, non verificata numericamente.
- Il PDF usato è la v1 di arXiv, non la copia allegata da Enrico (non disponibile nell'ambiente).
- Il paper GLU e la teoria del rectified flow funzionale non sono stati letti. Il «GLU originale» è rappresentato dal codice vendorizzato.
- Le cifre S7 e Mese 2 sono riprese dai report verificati dei rispettivi branch, non ricalcolate; servono solo come ordini di grandezza.
- Stato del cluster e risultati 02: non accessibili e non dedotti.
