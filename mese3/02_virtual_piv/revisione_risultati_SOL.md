# Missione 02 «PIV virtuale» — revisione indipendente dei risultati

**Revisore:** Sol · **Data:** 4 dicembre 2026.  
**Snapshot esaminato:** `18ad338ea9f3a2930d83af3e5946da63aa9b0ab5`.  
**Branch di consegna:** `mission02/results-review-sol`, creato da quello snapshot, senza merge. Nessun report dell'altro revisore è stato consultato.

## Per Enrico

Abbiamo sostituito i pochi punti casuali con due osservazioni di velocità costruite per assomigliare di più a una PIV: quasi tutta la slice, oppure una finestra di circa 30 × 30 mm vicino all'ingresso. I vettori sono filtrati e hanno un errore spazialmente correlato. Abbiamo allenato entrambe le reti anche sui corrispondenti dati ideali, per distinguere l'effetto della misura da quello della copertura.

**La ricostruzione funziona bene in media quando la rete riceve la stessa configurazione per cui è stata allenata.** Su VAL, U-Net passa da circa **26 K di RMSE a pieno campo a 43 K con la finestra ridotta**; GLU da **36 a 47 K**. Il costo aggiuntivo di filtro e rumore è piccolo rispetto al costo della copertura. Ma gli errori nei getti freddi sono molto più grandi della media, e alcune condizioni con molta ammoniaca sono difficili anche fra quelle già viste nel training. GLU perde sulla RMSE globale, ma conserva meglio la regione sopra 2100 K in una delle tre condizioni VAL: scegliere il modello guardando un solo numero sarebbe sbagliato.

**Il risultato negativo più importante è la fragilità rispetto alla geometria delle osservazioni.** Spostare la finestra o passare da A a B senza riallenare porta a centinaia di kelvin d'errore. Anche una rimozione più severa dei vettori di bordo può essere disastrosa, soprattutto per GLU. Avere più vettori disponibili non garantisce che una rete allenata con un altro layout li sappia usare.

**Mi fido dei principali confronti interni come risultati di sviluppo, con riserve precise; non li considero ancora una validazione definitiva.** Le aggregazioni numeriche tornano. Ho però trovato un errore sostanziale nel confronto T7 con la missione 00: la tabella confronta osservazioni diverse e quindi non isola il batching. Inoltre le barre di dispersione per condizione mescolano seed e repliche di rumore. Questi problemi non cancellano i risultati A/B, ma vanno risolti prima di usare quelle specifiche figure o affermazioni nella tesi. Restano da chiudere la provenienza del post-processing e le verifiche sui dati completi del cluster. TEST non è stato aperto e questa PIV virtuale non valida sperimentalmente la temperatura.

## 1. Perimetro e significato dei numeri

Ho letto consegna, roadmap tecnica, decisioni R1/R2, sintesi delle evidenze, specifica v1.1, configurazioni delle 35 run, implementazioni di generazione, training, valutazione, aggregazione e figure pertinenti. Ho letto le tabelle pubblicate ed esaminato visivamente M1–M8 e le diagnostiche di curve, distribuzioni, condizioni, mappe, casi studio, copertura e costi. La bibliografia è valutata attraverso la documentazione tecnica consegnata: non dichiaro una nuova validazione indipendente dei dataset Neal/Cardiff o una rilettura integrale di tutte le fonti primarie.

Ho eseguito soltanto calcoli sulle tabelle e controlli statici/documentali. **Nessun training, inferenza, lettura di TEST o modifica agli artefatti originali.** Non ho verificato checkpoint, campi `.npz`, dataset, log completi o CSV per-frame rimasti sul cluster. I checksum dei checkpoint sono metadati dichiarati, non hash di file che io abbia aperto.

Nel seguito:

- **Fatto:** contenuto verificato nel codice, nei metadati pubblicati, nelle tabelle o nelle figure; una figura può essere verificata visivamente senza poterne ricalcolare i pixel.
- **Interpretazione:** lettura scientifica sostenuta da quei confronti.
- **Ipotesi:** possibile meccanismo che questi esperimenti non identificano.

Salvo indicazione diversa, uso `best`, `val_eval`, media delle tre repliche prima della media fra seed. «±» indica **deviazione standard campionaria fra training**, non errore standard né intervallo di confidenza. I risultati sono su **VAL di sviluppo**, già utilizzata per selezione, scheduler e decisioni. `seen_train_eval` è una verifica temporale sulle condizioni TRAIN, non un insieme di nuove condizioni.

L'estimatore pubblicato è la **media delle RMSE dei singoli frame**, prima per condizione, poi uniformemente fra condizioni e infine fra repliche/seed. Non è la radice dell'MSE di tutti i pixel e frame riuniti. Anche regioni, bias e distanze sono medie delle rispettive metriche per frame. Non ricostruisco una RMSE aggregata sommando i quadrati di medie di altre colonne.

## 2. Audit: cosa torna e cosa resta aperto

### 2.1 Campagna e identità

**Fatti verificati.** [Audit dei checkpoint](../../results/piv/final_package/package/run_status_audit.csv), [identità e summary delle run](../../results/piv/final_package/runs/), [configurazioni](../../configs/experiments/piv_campaign/) e [manifest congelato](../../results/piv/final_package/ledger/piv_manifest.json) sono coerenti con:

| Elemento | Riscontro nello snapshot |
|---|---:|
| Training | 35: 20 U-Net, 12 GLU A/B, 3 GLU T7 |
| Checkpoint logici | 70, `best` e `last` |
| Valutazioni distinte dichiarate | 69 `complete`; un `last` alias di `best` |
| Arresto | 34 `plateau`, 1 `budget_exhausted` |
| Configurazioni di valutazione della campagna | 35, per entrambi i ruoli e tre repliche |
| Righe macro per replica | 14 700 = 70 × 35 × 2 × 3 |
| Righe per run/scenario | 4 900 |
| Righe per condizione ridotte | 169 050 = 70 × 35 × 3 × (20 + 3) |
| Frame dichiarati per unità | seen: 220, 20 condizioni; VAL: 123, 3 condizioni |
| Righe della sintesi fra seed | 1 260 |

Non ho trovato chiavi duplicate in `per_condition_light`, `macro_by_replica` o `per_run_scenario`. Gli hash dei YAML delle 35 run corrispondono a quelli in `run_identity.json`; epoche finali e `best` corrispondono ai summary. Specifica, statistiche e hash di inizializzazione sono coerenti fra celle. Per ogni famiglia e indice di seed c'è un solo hash iniziale: l'appaiamento dei contrasti entro famiglia ha quindi una base documentata.

La specifica pubblicata ha SHA256 `607510895c24a324a230e3f96a739daf6507f30c531693ffbc7bb2f0a2d842d2`; le statistiche `678263fb4cb2598350b8fd69a71ce4843f747aa61c19556cf7f0f9c5c3ceac0e`. Li ho ricalcolati. Il manifest di campagna ha SHA256 `4fe4191342399a2a0065e5dbd38c91f4d0b46a743fc4f0c1979b5ed3418d7f1c`.

Il confronto dei commit `1b3012d` → `b2749c3` mostra modifiche operative di lancio/continuazione e documentazione, non a generatore, reti, loss o metriche. Il confronto `1b3012d` → snapshot consegnato non introduce differenze nei sorgenti scientifici esaminati. Ciò qualifica la differenza di SHA di T1-s0/1/2, senza dimostrare da solo l'esattezza di ogni ripresa sul cluster.

**Limite sui gate.** `gate_all_pass=true` nell'audit non equivale a 70 replay scientifici indipendenti: in [76_piv_eval.py](../../scripts/76_piv_eval.py), il ramo `HIST-5PCT` di T7 salta esplicitamente il replay e lo marca non applicabile; T1-s0/last riusa `best`. Per gli altri checkpoint il gate è dichiarato dall'audit, ma i singoli `gate_replay.json` della campagna non sono pubblicati qui. I gate E0 della Fase 3 sono invece consultabili (§8).

### 2.2 Ricalcolo della gerarchia e dei contrasti

Ho ricalcolato con raggruppamenti indipendenti sulle tabelle pubblicate, senza usare le funzioni di aggregazione del progetto:

| Controllo | Esito |
|---|---|
| `per_condition_light` → macro, 9 metriche disponibili | Tutti gli scarti entro il limite dovuto all'arrotondamento a 5 cifre significative, usando gli stessi valori non-NaN |
| Macro → 4 900 scenari per run | Scarto massimo circa `4,55e-13` |
| Scenari → 1 260 sintesi, media/std/min/max | Scarto massimo circa `2,28e-13` |
| Tutti i 96 contrasti, comprese differenze appaiate, std ed estremi | Scarto massimo circa `1,14e-13` |
| Tutte le 792 differenze delle sensibilità | Scarto massimo circa `1,14e-13` |
| Matrici di trasferimento `best` e `last` | Scarto massimo inferiore a `1,71e-13` |

Gli scarti massimi assoluti fra macro ricalcolate dal file ridotto e macro a precisione piena sono 0,004724 K per RMSE, 0,043356 K per RMSE dei getti, `4,90e-6` per IoU e 0,0004933 mm per isoterma 1800 K. I massimi includono scenari fuori distribuzione: la precisione non giustifica quelle cifre decimali nel racconto scientifico. Non sono incoerenze del calcolo.

**Interpretazione:** le conclusioni principali non sono prodotte da una media sbagliata fra condizioni, repliche o seed. Questo è un controllo di consistenza a valle; non certifica le metriche originarie dai campi.

### 2.3 Integrità e riproducibilità

Ho verificato **tutti i 313 file elencati in [SHA256SUMS](../../results/piv/final_package/SHA256SUMS)**: nessuna discrepanza. Il manifest interno del pacchetto elenca 68 file: 67 sono pubblicati nel percorso previsto; 66 corrispondono al suo hash e il solo `slurm/postproc-30791495.out` differisce. Il file completo `per_condition.csv.gz` è sostituito dalla versione light, come dichiarato. La crescita del log dopo il manifest è plausibile e non coinvolge un file numerico: non la tratto come prova di corruzione dei risultati.

Resta più seria la voce `working_tree_clean=false` in [provenance.json](../../results/piv/final_package/package/provenance.json), con SHA `1b3012d` e senza diff. I numeri ricalcolati compensano in parte questa lacuna per le aggregazioni disponibili; **non ricostruiscono il codice effettivamente eseguito** per metriche, bootstrap, selezione dei campi e figure. Serve uno snapshot esatto o una rigenerazione documentata da un albero pulito prima della pubblicazione definitiva.

Ho controllato i collegamenti relativi della guida di consegna e dell'INDEX contro l'albero Git dello snapshot: nella prima non risultano destinazioni mancanti; nell'INDEX manca `tables/confirmatory/per_condition.csv.gz`, coerentemente con la sostituzione dichiarata. Il report usa i percorsi effettivamente pubblicati.

### 2.4 Problemi aggiuntivi trovati

**P1 — Il ponte T7 pubblicato non isola il batching.** [glu_bridge_t7.csv](../../results/piv/final_package/package/tables/confirmatory/glu_bridge_t7.csv) unisce ogni scenario T7 al riferimento M00 `R0` soltanto per `role`. In `compute_glu_bridge_table`, [piv_aggregate.py, funzione da riga 663](../../src/combustion_recon/evaluation/piv_aggregate.py#L663), non c'è un abbinamento sull'osservazione. Le 35 configurazioni della campagna non includono E0/HIST-5PCT. Quindi T7 su PIV-B viene sottratto alla baseline M00 sul 5% casuale ideale. La colonna `t7_minus_m00_orig_K` somma cambio di misura/layout ed eventuale cambio di ricetta. La metà destra di M8 ripete questo confronto e ha inoltre etichette illeggibili. **Da non usare come controllo causale del batching.** Il §8 distingue cosa è comunque recuperabile.

**P2 — La std per condizione mescola seed e repliche.** In `compute_exploratory_tables`, [piv_aggregate.py](../../src/combustion_recon/evaluation/piv_aggregate.py#L881), `rmse_std_K` di [condition_vs_vref.csv](../../results/piv/final_package/package/tables/exploratory/condition_vs_vref.csv) è calcolata direttamente sulle righe seed × replica di `per_condition`, senza mediare prima le repliche. L'atlante `atlas_rmse_by_condition_val.png` usa questa dispersione. Le medie sono corrette, le barre non sono la std fra training. Esempi ricalcolati da `per_condition_light`, nell'ordine **pubblicata → fra seed dopo media delle repliche**:

- GLU IDEAL-A, `0NH3_1.05`: **3,9647 → circa 4,5777 K**;
- GLU PIV-B, `0NH3_1.05`: **3,7889 → circa 4,3667 K**;
- U-Net PIV-B, `40NH3_0.9`: **6,5410 → circa 7,0644 K**.

Per i controlli ideali, con tre repliche identiche, il rapporto esatto è `sqrt(3(n−1)/(3n−1))`: circa 0,866 per n=3 e 0,926 per n=5. Non è un errore nelle std delle tabelle principali `cell_seed_summary` e dei contrasti, che mediano correttamente prima le repliche.

**P2 — Sensibilità geometriche non interpretabili come solo variazione del filtro.** `field_rect()` nel [generatore](../../src/combustion_recon/data/piv_observations.py#L209) ricalcola il rettangolo B quando si scambiano i passi: il campo passa da 52 × 40 a 40 × 52 nodi, oltre a cambiare filtro e margini. Anche SENS-W può cambiare i nodi validi; EDGE li cambia esplicitamente. Sono test congiunti di operatore e layout, non una derivata rispetto alla sola larghezza o metrica fisica. Nessun controllo con input appaiati sull'intersezione è pubblicato per separarli. SENS-SWAP non scambia vi con vk: **non risolve l'incertezza su quale componente sia fuori piano**.

**P3 — Altre figure/tabelle da qualificare.** L'atlante `atlas_rej_flag_vs_sub_nodes.png` media U-Net e GLU senza distinguerle: il codice prende la media per `eval_config` su entrambe le famiglie. Le barre sono coerenti con questa media, ma nascondono proprio il diverso danno dei rigetti. `atlas_spatial_interseed_variability.png` mostra la std fra seed delle mappe di RMSE, non la std delle temperature predette: quest'ultima compare invece nei casi studio. I limiti cromatici delle mappe sono percentili e saturano gli estremi; non sono massimi fisici.

Le curve di training pubblicate hanno 30 076 righe contro 30 110 epoche dichiarate: per ciascuna delle 34 run in plateau manca soltanto l'ultima epoca nella curva della loss, mentre è presente nella curva VAL. Nessuna epoca duplicata; tutti i 30 076 punti dichiarano 95 update. Il ramo di arresto nel trainer salva `last` e termina prima della normale riscrittura finale della curva: una spiegazione coerente col codice, non un segnale di 34 training mancanti. Tutti i minimi delle curve VAL corrispondono esattamente a epoca e valore `best` dei summary.

**P3 — Accounting non consegnato come tabella utilizzabile.** I CSV jobs/phases hanno un solo byte; `sacct_gpu_h` è NaN per tutte le 35 run. Il manifest non contiene il blocco `slurm_accounting` letto da `collect_compute_accounting`, anche se il file sacct grezzo è presente. La figura dei costi usa esplicitamente ore da `summary.json`, che per run riprese possono coprire soltanto parte dell'esecuzione. Non ricavo costo totale della missione, GPU-h o rapporti di efficienza da quei numeri. Le durate di valutazione sono end-to-end, non latenza della sola rete.

## 3. Accuratezza sulle osservazioni per cui si è allenati

Fonti: [per_run_scenario.csv](../../results/piv/final_package/package/tables/confirmatory/per_run_scenario.csv), [cell_seed_summary.csv](../../results/piv/final_package/package/tables/confirmatory/cell_seed_summary.csv), M1 e M8. B significa sempre B-in in questa sezione.

| Cella | U-Net VAL, K | GLU VAL, K | U-Net seen, K | GLU seen, K |
|---|---:|---:|---:|---:|
| IDEAL-A | 24,399 ± 1,193 | 36,654 ± 2,800 | 29,857 ± 0,587 | 42,813 ± 3,078 |
| PIV-A | **26,434 ± 0,704** | **36,146 ± 0,989** | **31,201 ± 0,735** | **42,262 ± 1,976** |
| IDEAL-B-in | 40,524 ± 1,885 | 48,383 ± 0,175 | 55,919 ± 0,935 | 66,063 ± 1,436 |
| PIV-B-in | **42,559 ± 2,200** | **47,108 ± 1,572** | **57,394 ± 1,334** | **67,596 ± 5,152** |

**Fatto:** U-Net ha una RMSE globale inferiore in tutte le quattro medie di cella, sia VAL sia seen. Il margine PIV è 9,711 K su A e 4,550 K su B su VAL. Il vantaggio medio non significa superiorità su ogni frame, condizione o regione (§5).

**Interpretazione:** A consente una ricostruzione globale accurata su questa LES; B conserva capacità utile di ricostruzione, ma con una perdita sensibile. Non esiste però qui una tolleranza applicativa che consenta di chiamare 26 o 43 K «sufficienti» per ogni scopo fisico. Le medie globali vanno accompagnate dalle regioni fredde, dai contorni e dalle condizioni peggiori.

### 3.1 Tutti i seed, senza scegliere il migliore

| Famiglia/cella | RMSE VAL per seed, s0 → s4 oppure s0 → s2, K |
|---|---|
| U-Net IDEAL-A | 25,568; 23,020; 23,390; 24,433; 25,583 |
| U-Net PIV-A | 26,663; 26,363; 25,611; 27,483; 26,049 |
| U-Net IDEAL-B | 43,863; 39,277; 39,640; 39,920; 39,921 |
| U-Net PIV-B | 46,010; 40,782; 40,745; 43,331; 41,927 |
| GLU IDEAL-A | 36,707; 39,427; 33,827 |
| GLU PIV-A | 36,162; 37,127; 35,148 |
| GLU IDEAL-B | 48,187; 48,524; 48,438 |
| GLU PIV-B | 46,647; 45,818; 48,860 |

Il seed s0 di U-Net B è peggiore già nel controllo ideale: non si può attribuire tutto lo scarto PIV-B al rumore. GLU IDEAL-B ha una std macro insolitamente piccola, 0,175 K, ma le std corrette sulle singole condizioni sono circa 1,97–3,79 K: la macro nasconde compensazioni. Superare 0,175 K non è una prova forte di significatività o di miglioramento fisico.

T1-s0 arriva al budget con il proprio minimo a epoca 1200. Lo mantengo nel risultato principale, senza dichiararlo convergente. La differenza PIV-A − IDEAL-A di U-Net è positiva per **tutti e cinque** i seed: 1,096; 3,344; 2,221; 3,050; 0,467 K. Escludendo s0 soltanto come controllo di robustezza descrittivo, la media diventa **2,270 K**, non cambia segno. Non c'è motivo di eliminare la run per migliorare il confronto.

### 3.2 Curve e checkpoint finali

L'atlante 01 mostra un rapido calo iniziale della loss, seguito da progressi più lenti; GLU presenta oscillazioni VAL più marcate nella prima parte. Le U-Net B trovano i minimi circa fra epoca 120 e 220, poi proseguono per centinaia di epoche con la regola di plateau. GLU PIV-B-s2 ha `best` a epoca 150, molto prima delle altre due (370, 560), e la maggiore risalita finale. «Plateau» descrive quindi una regola operativa di arresto, non una soluzione ottimale certificata.

| Cella | U-Net `last`, media K | Δ `last−best`, K | GLU `last`, media K | Δ `last−best`, K |
|---|---:|---:|---:|---:|
| IDEAL-A | 24,770 | +0,371 | 37,510 | +0,856 |
| PIV-A | 27,154 | +0,720 | 37,510 | +1,365 |
| IDEAL-B | 41,856 | +1,332 | 50,262 | +1,879 |
| PIV-B | 44,958 | +2,400 | 48,949 | +1,841 |

Le conclusioni principali di accuratezza A/B e del vantaggio globale U-Net resistono a `last`; i piccoli vantaggi GLU della PIV sugli ideali sono molto meno stabili: su A le medie `last` sono praticamente uguali. La differenza massima individuale `last−best` su PIV-B è circa 3,534 K per U-Net e 4,103 K per GLU. Le std fra tre repliche della RMSE diagonale PIV su VAL sono circa 0,016–0,161 K, ben inferiori alla variabilità fra training: non valgono come nove o quindici training indipendenti.

## 4. Cosa aggiungono filtro, errore e perdita di copertura

Fonti: [96 contrasti](../../results/piv/final_package/package/tables/confirmatory/confirmatory_contrasts.csv), M2 e matrice M3. Le differenze riportate sotto sono state ricalcolate per seed e poi mediate.

| Contrasto su VAL | U-Net Δ medio ± std, K | GLU Δ medio ± std, K |
|---|---:|---:|
| C1: PIV-A propria − IDEAL-A propria | +2,035 ± 1,237 | −0,508 ± 1,811 |
| C3: filtro soltanto sul modello IDEAL-A | +0,044 ± 0,017 | +0,137 ± 0,041 |
| C4: aggiunta del rumore al filtrato sul modello IDEAL-A | +0,928 ± 0,100 | +0,489 ± 0,091 |
| C2: modello PIV-A − modello IDEAL-A, entrambi valutati su PIV-A | +1,064 ± 1,158 | −1,135 ± 1,791 |
| C5: IDEAL-B propria − IDEAL-A propria | **+16,125 ± 1,444** | **+11,729 ± 2,765** |
| C6: PIV-B propria − IDEAL-B propria | +2,035 ± 0,874 | −1,275 ± 1,581 |
| C7: modello PIV-B − modello IDEAL-B, entrambi su PIV-B-in | +1,308 ± 0,783 | −2,004 ± 1,684 |

**Interpretazioni sostenute.**

1. Sulla griglia esportata, il solo filtro MHG modifica poco la ricostruzione del modello ideale. Il rumore principale ha un effetto maggiore, ma ancora piccolo rispetto alla copertura.
2. La perdita passando da pieno campo alla finestra ridotta è già forte con velocità esatte. Il delta complessivo A → B con osservazioni PIV è circa **16,125 K per U-Net e 10,963 K per GLU**. La copertura è quindi la componente dominante in questi confronti.
3. Il training coerente con il rumore **non produce un vantaggio globale dimostrato per U-Net**: il modello ideale valutato direttamente sulla PIV fa mediamente meglio di quello allenato sulla PIV, su A e su B. Non va nascosto perché contrario all'aspettativa. L'effetto è piccolo e incorpora ottimizzazione/selezione; non prova che il rumore sia utile da ignorare in generale.
4. Per GLU ci sono piccoli miglioramenti medi nelle celle PIV, ma su A i delta appaiati cambiano segno; anche su B un seed PIV è peggiore del corrispondente ideale. Un rumore che regolarizza l'apprendimento è un'**ipotesi**, non un meccanismo dimostrato.

**Interpretazione eccessiva da evitare:** C1/C6 si chiamano «perdita d'informazione» nei file, ma misurano differenze di errore fra reti allenate e selezionate. Non stimano l'informazione fisica intrinseca o l'errore minimo possibile. Una differenza negativa non significa che contaminare i vettori abbia creato informazione sulla temperatura.

R1/R2 documentano una LES liscia alle scale della finestra e possibili artefatti di ricampionamento. Il piccolo costo del filtro è compatibile con questo contenuto già limitato: **non si trasferisce a una fiamma reale meglio risolta** e non dimostra che la risposta spaziale PIV sia trascurabile sperimentalmente.

## 5. Condizioni, regioni termiche e isoterme

### 5.1 Le tre condizioni VAL raccontano storie diverse

Medie su seed/repliche da `condition_vs_vref.csv`, ricontrollate con `per_condition_light`. Le std corrette sono discusse al §2.4; qui riporto le medie, non le barre originali.

| Condizione | U-Net IDEAL-A | U-Net PIV-A | GLU IDEAL-A | GLU PIV-A | U-Net IDEAL-B | U-Net PIV-B | GLU IDEAL-B | GLU PIV-B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0NH3_1.05 | 29,655 | 30,799 | 46,238 | 44,967 | 40,342 | 41,908 | 52,813 | 55,037 |
| 20NH3_1.1 | 21,845 | 23,845 | 42,704 | 41,826 | 44,250 | 44,964 | 57,667 | 53,830 |
| 40NH3_0.9 | 21,696 | 24,658 | 21,019 | 21,643 | 36,980 | 40,804 | 34,668 | 32,457 |

Tutti i valori sono RMSE in K. Il vantaggio globale U-Net è costruito soprattutto dalle prime due condizioni; GLU è migliore nella terza, in particolare su B. Qui la std fra seed di U-Net PIV-B sale a circa **7,06 K**, molto più della std macro di 2,20 K. Anche la maggiore robustezza media di GLU al passaggio ideale → PIV non è uniforme: su B peggiora di circa 2,22 K in 0NH3, mentre migliora nelle altre due condizioni.

Il bias globale vicino a zero può essere una cancellazione: GLU PIV-A ha bias macro **+0,246 K**, ma per condizione −2,686; +11,295; −7,871 K. U-Net PIV-B ha −1,273; +9,028; **−32,184 K**. Non è una semplice traslazione uniforme correggibile con un unico offset.

### 5.2 Le condizioni TRAIN nel futuro non sono tutte facili

La VAL più bassa della media seen non dimostra che la generalizzazione a nuove condizioni sia più facile: i due insiemi contengono condizioni diverse. L'atlante `atlas_rmse_by_condition_seen_vs_vref.png` e la tabella per condizione mostrano un'eterogeneità molto forte:

| seen, condizione | U-Net PIV-A | GLU PIV-A | U-Net PIV-B | GLU PIV-B |
|---|---:|---:|---:|---:|
| 0NH3_1 | 6,81 | 10,66 | 11,57 | 19,70 |
| 0NH3_0.85 | 20,90 | 28,42 | 34,86 | 55,86 |
| 80NH3_1.15 | **73,49** | **88,15** | **137,03** | **148,44** |
| 80NH3_1.2 | **70,28** | **89,29** | **130,79** | **147,59** |

Le condizioni 80NH3 hanno v_ref relativamente bassa, circa 27–28 m/s, mentre 0NH3_0.85 ha 52,88 m/s. Non emerge una semplice legge «più velocità → più rumore → più RMSE». Contenuto termico e dipendenza fra velocità e T contano; questi dati non identificano da soli quale meccanismo renda difficili le condizioni ricche di ammoniaca. La buona media VAL non copre l'intero spazio di condizioni.

### 5.3 Zona calda e getti freddi: nessun vincitore unico

Fonti: M6 e colonne delle tabelle principali. Le regioni sono definite sulla **T vera**: calda `T≥2100 K`, getti freddi `T<1800 K`. Non sono la regione JET definita dalla velocità né una misura diretta del rilascio termico.

| Cella/famiglia | RMSE calda, K | IoU calda | RMSE fredda, K | Errore sul massimo T, K | Distanza 1800 K, mm | Distanza 2100 K, mm |
|---|---:|---:|---:|---:|---:|---:|
| U-Net IDEAL-A | 15,49 | 0,9404 | 65,88 | 30,43 | 0,190 | 1,340 |
| U-Net PIV-A | 16,30 | 0,9143 | **72,26** | 38,67 | **0,209** | 1,735 |
| GLU IDEAL-A | 16,36 | 0,9724 | 115,90 | 42,42 | 0,357 | 0,931 |
| GLU PIV-A | 16,19 | **0,9652** | 115,13 | 41,14 | 0,340 | **1,119** |
| U-Net IDEAL-B | 23,01 | 0,7973 | 112,60 | 47,03 | 0,343 | 2,913 |
| U-Net PIV-B | 24,10 | 0,7634 | **118,72** | **40,36** | **0,374** | 3,080 |
| GLU IDEAL-B | 23,62 | 0,9259 | 145,51 | 65,35 | 0,474 | 1,767 |
| GLU PIV-B | **21,45** | **0,9481** | 143,31 | 59,88 | 0,479 | **1,536** |

**Fatti e interpretazione.** Negli scenari PIV gli errori nei getti sono circa 2,7–3,2 volte la RMSE globale: i valori globali non bastano a descrivere la qualità vicino all'iniezione. U-Net ricostruisce meglio la regione fredda e l'isoterma 1800 K; GLU descrive meglio la maschera calda e la distanza a 2100 K sulla macro VAL. L'errore sul massimo è la differenza assoluta fra i massimi dei due campi, non l'errore nella posizione del picco.

Anche la MAE impedisce una graduatoria semplicistica: su PIV-A è **16,38 K U-Net / 17,66 K GLU**, ma su PIV-B **24,44 / 23,09 K**. GLU B può quindi avere un errore assoluto medio minore pur con una RMSE maggiore, coerentemente con errori più concentrati e severi in alcune regioni. Non tutti i pixel contribuiscono allo stesso modo all'ordinamento quadratico.

Il vantaggio di IoU GLU è però **soprattutto un risultato della condizione 40NH3_0.9**. Da `per_condition_light`, per U-Net/GLU PIV-A l'IoU vale:

- 0NH3: **0,9883 / 0,9847**;
- 20NH3: **0,9913 / 0,9871**;
- 40NH3: **0,7634 / 0,9237**.

Su B i valori sono rispettivamente **0,9826/0,9779**, **0,9841/0,9771**, **0,3236/0,8893**. Quindi «GLU ricostruisce meglio la zona calda» richiede la qualificazione *sulla macro VAL e soprattutto nella terza condizione*. La sottostima diffusa di U-Net in quest'ultima è coerente con la perdita della maschera oltre soglia; attribuirla esattamente al valore della temperatura di fondo richiederebbe i campi completi.

L'IoU media seen, al contrario, è circa **0,8138/0,7846 su A** e **0,7801/0,7134 su B**, U-Net/GLU. Il vantaggio GLU sulla maschera calda non è universale neppure rispetto al ruolo di valutazione.

### 5.4 Come leggere le isoterme e i bias

La distanza è quella simmetrica media fra bordi binari delle maschere sogliate, calcolata con distance transform e passi anisotropi. Non è una ricostruzione subpixel del fronte di fiamma né una metrica della connettività. Una media di 0,209 mm può essere inferiore al passo della griglia (0,581/0,758 mm) perché molti pixel di bordo coincidono: **non dimostra una risoluzione fisica di due decimi di millimetro**.

Sulle diagonali principali tutti i 123 frame VAL e i 220 seen risultano validi per entrambe le isoterme, senza maschere calde vuote: il vantaggio GLU sopra non è spiegato da un'esclusione dei frame peggiori. Fuori distribuzione, invece, i conteggi diventano importanti: GLU PIV-A su B-down ha soltanto **83/123** isoterme 1800 K valide in media fra seed/repliche. La distanza non definita viene esclusa; non va interpretata come errore nullo. I flag di maschera piena esistono nel codice per-frame ma non hanno contatori dedicati nelle macro: completare la tabella dei casi non validi aiuterebbe a spiegare queste esclusioni.

I p95 delle distanze forniscono un quadro meno rassicurante della sola media: su PIV-A U-Net/GLU sono circa **0,814/1,281 mm a 1800 K** e **7,681/5,010 mm a 2100 K**; su B **1,497/1,739 mm** e **14,795/6,048 mm**. Sono medie dei p95 per frame, non p95 globale. La dispersione della distanza 2100 K fra seed è anch'essa rilevante: U-Net A **1,735 ± 0,740 mm**, GLU A **1,119 ± 0,596 mm**.

Attenzione semantica: `p95_abs_error_K` è `|P95(T_pred)−P95(T_true)|`, come mostra [temperature_level_errors](../../src/combustion_recon/evaluation/metrics.py#L169); **non** è il 95° percentile dell'errore assoluto locale. Analogamente la piccola media del bias firmato non sostituisce la media del suo valore assoluto: su PIV-A quest'ultima è **9,13 K U-Net e 7,84 K GLU**, contro bias firmati −4,95 e +0,25 K.

## 6. Figure, errori locali e ricostruzione fuori dal campo

### 6.1 Cosa mostrano davvero i campi

**M7**, `0NH3_1.05`, frame 400, è un confronto di **seed 0, replica 0**: U-Net PIV-A 22,3 K e GLU PIV-A 36,6 K circa. I campi di temperatura sembrano entrambi molto simili al vero sulla scala 225–2416 K, ma le mappe d'errore rivelano differenze localizzate attorno ai getti. I limiti dell'errore sono ±136 K, con saturazione: non equivalgono al massimo errore del frame.

Nell'**atlante 06** i campi sono invece medie fra seed, con `μ(RMSE)` e `RMSE(μ)` entrambe indicate; la seconda è l'errore di un ensemble, non quello del training tipico. Esempi letti direttamente dalle figure:

- `20NH3_1.1`, frame 400: U-Net PIV-A **20,0 K**, PIV-B **52,5 K** come media degli errori individuali; GLU **44,5** e **60,0 K**. Il danno B è visibile ai bordi dei getti e oltre la finestra.
- `20NH3_1.1`, frame 1000: GLU PIV-B ha `μ(RMSE)` **42,1 K**, ma `RMSE(μ)` **38,2 K**. La variabilità locale fra seed è maggiore sui getti; la media spaziale della std è circa **13,8 K**.
- `40NH3_0.9`, frame 400: GLU PIV-A **18,2 K** contro U-Net **22,5 K**. Su B **30,8** contro **39,7 K**. È un controesempio concreto a una vittoria uniforme U-Net.
- `0NH3_1.05`, frame 1000: GLU PIV-A **41,0 K**, peggio del proprio controllo ideale **34,3 K**, anche se la media su tutta VAL migliora leggermente. U-Net è rispettivamente **28,6** e **29,0 K**. Il segno su un frame non va scambiato con il contrasto di cella.

Ho controllato anche le altre due schede rappresentative, completando le tre condizioni × due frame. Le mappe medie dell'atlante 04 mostrano errori sistematici di segno opposto sulle due sponde dei getti e una sottostima più diffusa della U-Net in B. Il GLU presenta strutture più granulari e, in B, tracce oblique fuori dalla finestra. **Ipotesi:** il decoder locale e l'estrapolazione dai token contribuiscono a questa struttura; le figure non consentono di attribuirla a un preciso bug o meccanismo neurale.

Le distribuzioni confermano che il comportamento non è uniforme. Nella tabella [frame_error_quantiles.csv](../../results/piv/final_package/package/tables/exploratory/frame_error_quantiles.csv), che riunisce seed × frame dopo media delle repliche, il p95 della RMSE è **40,15/62,86 K** su A e **60,80/77,57 K** su B, U-Net/GLU. Il p99 GLU B sale a **91,67 K**. I boxplot dell'atlante 02 usano invece medie fra seed per frame: non sono gli stessi quantili. Nessuna delle due distribuzioni costituisce una popolazione di training indipendenti.

Dal CSV appaiato l'U-Net ha errore inferiore al GLU in **86/123 frame su A e 81/123 su B**, usando la media fra seed per ogni frame. È una descrizione utile della non uniformità, non un test con 123 repliche indipendenti. I diagrammi appaiati mostrano inoltre che le difficoltà dei due modelli non si allineano perfettamente.

### 6.2 Dentro/fuori dal campo e distanza: un risultato controintuitivo

Fonti: [b_positions_and_distance.csv](../../results/piv/final_package/package/tables/confirmatory/b_positions_and_distance.csv), M4.

B-in contiene il **12,695%** dei nodi nel rettangolo geometrico, ma i vettori validi sono **1 824/16 384 = 11,133%**. Non confondere il rettangolo con la maschera dei vettori effettivi. A ne osserva **15 624 = 95,361%**.

| Training PIV-B, valutazione B-in | RMSE intero campo | Dentro rettangolo | Fuori rettangolo |
|---|---:|---:|---:|
| U-Net | 42,559 K | 45,700 K | **41,298 K** |
| GLU | 47,108 K | 61,623 K | **43,505 K** |

**Fatto:** fuori dal campo la media è persino più bassa che dentro. Non è prova di una migliore capacità fisica a distanza: la regione osservata contiene strutture più difficili e il lontano campo è più facile nella distribuzione di queste LES.

| Distanza dal vettore valido più vicino | Nodi | U-Net B-in, K | GLU B-in, K |
|---|---:|---:|---:|
| 0 | 1 824 | 41,76 | 55,12 |
| (0, 2] mm | 388 | 66,53 | 93,96 |
| (2, 5] mm | 646 | **81,12** | **99,19** |
| (5, 10] mm | 1 292 | 66,86 | 79,47 |
| (10, 20] mm | 2 988 | 45,09 | 46,10 |
| >20 mm | 9 246 | **20,99** | **16,62** |

Oltre 20 mm c'è circa il **56,4% della slice**: la buona ricostruzione lì può pesare molto nella media globale. L'errore non cresce monotonicamente con la distanza. È una relazione confusa con la posizione fisica e il contenuto termico; non consente di inferire un raggio universale d'influenza delle osservazioni.

**Interpretazione:** la rete sfrutta regolarità apprese fra condizioni, geometria e campo istantaneo. **Non dimostrato:** quanta parte dell'accuratezza esterna sia informazione istantanea trasportata dalle velocità, quanta un prior condizionato da NH3/φ. Mancano qui un confronto quantitativo omogeneo con il campo medio condizionato o un controllo equivalente. Questa è una limitazione dell'interpretazione dell'osservabilità, non una ragione per ridefinire il compito o scartare B.

### 6.3 Trasferimento: il maggiore fallimento pratico

| Modello allenato | Osservazione ricevuta | U-Net, RMSE K | GLU, RMSE K |
|---|---|---:|---:|
| PIV-A | A, propria | 26,43 | 36,15 |
| PIV-A | B-in | **184,00** | **410,88** |
| PIV-B | A | **144,87** | **317,87** |
| PIV-B | B-in, propria | 42,56 | 47,11 |
| PIV-B | B-down | **357,85** | **340,18** |
| PIV-B | B-off | **276,46** | **278,04** |

Gli scarti sono enormi rispetto alla dispersione fra seed e rimangono tali con `last` e con velocità ideali nelle posizioni spostate. Il caso B-off non fallisce soltanto lontano dai sensori: la RMSE **dentro** il suo rettangolo è circa **417 K U-Net e 442 K GLU**. Non è quindi sufficiente aggiungere misure vicine a un punto perché una rete allenata altrove le interpreti bene.

**Conclusione sostenuta:** i modelli imparano la distribuzione di una specifica geometria d'osservazione e non sono utilizzabili, nello stato attuale, come ricostruttori universali rispetto al campo di vista. **Conclusione non sostenuta:** B-down sarebbe intrinsecamente un esperimento peggiore di B-in, oppure T non sarebbe ricostruibile da quelle velocità. Non sono stati allenati qui i controlli nelle nuove posizioni: è un test fuori distribuzione, non un limite d'informazione del sensore.

## 7. Sensibilità: quali incertezze contano

Le cifre sono ΔRMSE su VAL dei modelli PIV rispetto alla propria osservazione principale, da [sensitivity_summary.csv](../../results/piv/final_package/package/tables/confirmatory/sensitivity_summary.csv), ricalcolate per seed. M5 rende visibili soprattutto le variazioni geometriche; la sua scala comprime molto gli effetti sotto 1 K.

| Variazione | U-Net A | GLU A | U-Net B-in | GLU B-in |
|---|---:|---:|---:|---:|
| Rumore indipendente, RHO0 | −0,221 | −0,173 | −0,239 | −0,182 |
| σ_px = 0,06 | −0,175 | −0,173 | −0,200 | −0,150 |
| σ_px = 0,15 | +0,365 | +0,377 | +0,364 | +0,322 |
| Code Student t, ν=7, stessa σ | −0,001 | ~0,000 | ~0,000 | −0,006 |
| Top-hat tarato | +0,163 | +0,142 | +0,273 | +0,250 |
| EDGE, soli supporti interamente interni | **+14,873** | **+13,612** | **+32,162** | **+341,883** |
| SWAP, passi scambiati | **+1,938** | **+4,316** | **+96,100** | **+378,938** |
| W=1,0 mm | −0,321 | −0,109 | — | — |
| W=1,9 mm | +2,565 | +4,354 | — | — |

**Interpretazione:** nell'intervallo esplorato, cambiare ampiezza, correlazione o code del rumore ha un effetto globale molto piccolo. RHO0 è leggermente più facile del rumore correlato. Queste reti possono mediare parte degli errori in un'osservazione molto ridondante, ma il meccanismo non è identificato. L'assenza di effetto macro delle code non esclude errori locali rari; non è una validazione della gaussianità.

I casi EDGE e SWAP sono invece essenziali per giudicare la robustezza. Per GLU B, EDGE porta la media da **47,11 a 388,99 K** con incremento per seed **252,89–426,07 K**: non è un singolo seed anomalo. La copertura scende dall'11,13% al **9,13%** della slice, una perdita relativamente contenuta di token ma in una fascia informativamente importante. In SWAP i token restano percentualmente uguali ma cambia la geometria del campo; la media arriva a **426,05 K**.

**Ipotesi concorrenti da tenere aperte:** dipendenza dai vettori prossimi al getto, scarsità di supporto locale per il decoder GLU lontano dai token, sensibilità al layout fisso, oppure un problema d'implementazione esposto dall'estrapolazione. I numeri pubblicati dimostrano il fallimento del sistema valutato; non ne isolano la causa. Un controllo mirato di coerenza geometrica è indispensabile prima di attribuire queste centinaia di kelvin a una proprietà generale di GLU o della PIV. Né SWAP né W costituiscono da soli una variazione pura del filtro (§2.4).

### 7.1 Rigetti al 10% e sostituzione

| Scenario A | U-Net ΔRMSE K | GLU ΔRMSE K |
|---|---:|---:|
| Isolati, mancanti espliciti | **+6,555** | +1,225 |
| Cluster, mancanti espliciti | **+10,025** | +2,327 |
| Isolati, sostituzione 3×3 | +0,046 | +0,038 |
| Cluster, sostituzione 3×3 | +0,061 | +0,080 |
| Isolati, sostituzione 5×5 | +0,120 | +0,104 |
| Cluster, sostituzione 5×5 | +0,168 | +0,144 |

Il rigetto esplicito a cluster danneggia maggiormente U-Net: la sua RMSE sale a 36,46 K, quasi la baseline GLU A di 36,15 K. Le RMSE nei nodi rigettati sono **39,81 K U-Net / 43,19 K GLU**, ma anche i nodi validi superstiti peggiorano, a **36,31/38,35 K**: l'effetto non è confinato ai buchi.

Nel caso cluster sostituito 3×3, la RMSE di T nei nodi sostituiti è **26,48/36,35 K**, vicina al resto dei nodi validi **26,62/36,73 K**. La sostituzione mantiene il layout completo e, su questi campi lisci, evita quasi tutto il danno globale. Questa osservazione è utile e negativa rispetto all'idea che la sola presenza di un flag sia sempre sufficiente a rendere robusta una rete.

**Non segue** che convenga occultare gli invalidi in una PIV reale o che interpolare il 10% sia innocuo in fiamma. I rigetti sono scenari non calibrati, senza legame con T, gradienti di densità o difficoltà reale della misura; il filtro e il ricampionamento della LES rendono l'interpolazione particolarmente favorevole. Le reti in prova non sono allenate con quei buchi. È un confronto fra pipeline fissate, non una gara fra pratiche sperimentali ottimali.

### 7.2 Lettura delle soglie R4

Ho verificato i valori degli indicatori: con std T2 di **0,704 K**, rigetti espliciti e trasferimenti superano nettamente la soglia; top-hat **+0,163 K** e sostituzioni non la superano. È corretto usare questi numeri per motivare una discussione su T8/T9 e per non dare priorità a T10 top-hat.

La soglia non è un test statistico e non autorizza automaticamente un training. Il risultato EDGE/SWAP è troppo rilevante per essere ignorato solo perché non figura fra le tre etichette R4. Prima di campagne aggiuntive ampie, la priorità scientifica è spiegare e documentare questi fallimenti geometrici e chiudere il ponte T7.

## 8. Fase 3, missione 00 e ponte di ricetta

### 8.1 Riconciliazione parziale, esplicita, della macro Fase 3

[phase3_macro_by_unit.csv](../../results/piv/final_package/phase3_existing_checkpoints/phase3_macro_by_unit.csv) contiene **2 808 righe = 12 modelli × 39 configurazioni × 2 ruoli × 3 repliche**, tutte con 220 frame seen o 123 VAL. I 12 [gate E0](../../results/piv/final_package/phase3_existing_checkpoints/) pubblicati passano; il massimo scarto dichiarato rispetto al riferimento S7 è **0,002790 K**. Questo valida il replay su E0 entro tolleranza, non le nuove osservazioni né la fisica della PIV.

La media per frame non è automaticamente la macro per condizione. Qui però il disegno è bilanciato: 20 condizioni seen × 11 frame e 3 condizioni VAL × 41 frame, e le due pipeline leggono gli stessi ruoli completi della cache C149. Per metriche globali finite, con gli stessi frame per condizione:

`mean_c(mean_f m_cf) = mean_all_frames(m)`.

**Controllo numerico aggiuntivo:** ho mediato E0 sulle tre repliche per ciascuno dei 12 modelli e dei due ruoli e l'ho confrontato con [M00 R0 per modello](../../results/piv/final_package/m00_reference/mission00_glu_baseline_absolute_per_model.csv). Sui 24 abbinamenti, gli scarti massimi sono:

- RMSE: **0,00004343 K**;
- MAE: **0,00002648 K**;
- bias: **0,00001858 K**;
- RMSE centrata: **0,00003553 K**.

Questo riconcilia l'ancoraggio **E0 e il significato dell'estimatore globale**, entro l'arrotondamento del CSV aggiunto. Non posso dimostrare da quel CSV che ogni nuovo scenario abbia esattamente gli stessi identificativi di frame: restano necessarie le verifiche dei file originali. Per metriche regionali con NaN, il numero di frame validi può cambiare per condizione e l'uguaglianza non vale automaticamente; non estendo questa riconciliazione a getti, IoU o isoterme fuori distribuzione.

### 8.2 Cosa si può dire dei checkpoint precedenti

Con le cautele sopra, il seguente confronto è descrittivo delle RMSE globali. Per U-Net p_on i tre modelli sono O-C149-on-s0 e S7-C149-unet-on-s1/s2; per GLU p_on S7-C149-glu-on-s0/s1/s2.

| Osservazione VAL sui vecchi checkpoint | U-Net p_on, media K | GLU p_on, media K |
|---|---:|---:|
| E0: 5% storico ideale | 39,726 | 42,730 |
| E0v: stessi siti, esclusi quelli non validi A | 39,781 | 42,913 |
| E1: filtrato sui siti E0v | 39,790 | 42,879 |
| E2: filtrato + errore sui siti E0v | 39,916 | 43,208 |
| IDEAL-A, quasi denso | **59,531** | 45,185 |
| PIV-A | **59,573** | 45,502 |
| IDEAL-B-in | 132,566 | 148,849 |
| PIV-B-in | 133,013 | 149,164 |

La sola rimozione dei siti storici di bordo ha un effetto piccolo; filtro ed errore sui medesimi siti sono anch'essi piccoli. Il cambio di layout può invece peggiorare drasticamente una U-Net, persino offrendo molte più velocità esatte. È un risultato di **shift della distribuzione d'ingresso**. GLU originale regge meglio il passaggio al quasi denso, ma fallisce anch'esso sulla copertura ridotta.

I modelli riallenati sulle rispettive osservazioni PIV arrivano a **26,434/36,146 K su A** e **42,559/47,108 K su B**, U-Net/GLU, molto meglio dei vecchi checkpoint sulla stessa nuova osservazione. Questa è evidenza a favore dell'adattamento al **layout e operatore complessivi**, non contraddice il mancato vantaggio di U-Net PIV rispetto al nuovo controllo IDEAL sugli stessi nodi (§4). Sono confronti diversi.

I confronti p_off restano disponibili per modello nel CSV; non li mescolo alle medie p_on della campagna. Due ancoraggi previsti dalla roadmap §4.1, U4/U6 **dense senza maschera**, non compaiono fra i 12 modelli pubblicati. O-C149-on/off-s0 sono le baseline sparse del gruppo storico, non un sostituto dimostrato di U4/U6. L'ancoraggio specifico alle vecchie U-Net dense resta quindi non documentato in questa consegna.

### 8.3 Cosa resta del ponte T7

Il confronto pubblicato di `glu_bridge_t7.csv` e M8 destra è invalido **come isolamento del batching**, non come elenco delle prestazioni T7 su ciascuna nuova osservazione.

Un indizio corretto si può recuperare dalle [curve di selezione](../../results/piv/final_package/package/tables/exploratory/training_curves_summary.csv): T7 viene allenato e selezionato sul 5% casuale ideale con il percorso storico, quindi i suoi minimi VAL sono:

| Seed | T7 minimo VAL durante training, K | M00 p_on R0, K | Differenza, K |
|---|---:|---:|---:|
| 0 | 39,214 | 43,149 | −3,935 |
| 1 | 47,163 | 41,501 | +5,662 |
| 2 | 43,219 | 43,539 | −0,320 |
| Media ± std | **43,198 ± 3,974** | **42,730 ± 1,082** | +0,469 di media |

**Interpretazione cauta:** non c'è qui evidenza di un grande peggioramento medio dovuto alla nuova ricetta di batching, ma c'è una maggiore dispersione dei tre training T7 e i delta per seed sono molto diversi. Non basta la vicinanza delle medie per dichiarare il confondente chiuso.

Questo confronto usa un valore del training loop contro un valore della valutazione storica; per T7 il nuovo wrapper salta proprio il replay. Prima di una conclusione definitiva serve un'E0 omogenea dei checkpoint T7 con gli stessi siti, frame, normalizzazione e riduzione, o un'esportazione verificabile equivalente se già esistente. **Non l'ho eseguita in questa revisione.** È una verifica residua da proporre, non una ragione per inventare numeri E0 nel pacchetto.

### 8.4 Fino a dove arriva il confronto con missione 00

Sono sostenibili la continuità su E0, i contrasti a siti storici fissi E0v/E1/E2 e la dimostrazione che il layout determina la trasferibilità dei vecchi checkpoint. Non sono omogenei il confronto diretto «RMSE M00 → RMSE M02 = effetto del realismo PIV», né una graduatoria fra specialisti delle due missioni: cambiano nodi (819 casuali contro 15 624 regolari o 1 824 locali), errori, copertura, selezione e, per GLU, batching.

M00 usava rumore indipendente a livelli fissi e lacune sintetiche; M02 usa σ per condizione, errore correlato e finestre motivate dalla misura. Le sensibilità e la Fase 3 spiegano parte delle differenze, ma non rendono equivalenti tutti gli esperimenti. Non quantifico in questa revisione un vantaggio percentuale rispetto agli specialisti M00, assenti come confronto omogeneo in questo pacchetto.

## 9. Il modello di osservazione soddisfa l'obiettivo?

**Giudizio: sì, come esperimento numerico controllato su una classe di osservazioni motivate dalla PIV; con limiti sostanziali nella trasferibilità sperimentale.**

Le scelte sono tracciate e le incertezze principali non sono state tutte nascoste in un unico «rumore PIV». Il codice separa risposta MHG, kernel del rumore, selezione dei vettori e sostituzione; il generatore non riceve T; i namespace di training/selezione/valutazione sono separati; famiglia e seed della rete non entrano nella realizzazione della misura. I controlli ideali usano davvero gli stessi nodi delle rispettive osservazioni principali. Le due famiglie ricevono lo stesso pacchetto fisico per costruzione; l'audit del post-processing dichiara anche il controllo degli hash fra modelli, che io non posso rieseguire senza i per-frame.

Il codice del trainer scala la loss di ogni microbatch per il rapporto fra le sue dimensioni e il batch effettivo e applica clipping/update dopo l'accumulo: la regola implementata è coerente con batch effettivo 8. Questo non garantisce traiettorie di ottimizzazione bit-identiche al batch 8 e non sostituisce T7.

I limiti fisici sono determinanti per il titolo e le conclusioni:

- La «griglia PIV» coincide coi nodi LES anisotropi: è un'approssimazione, non una griglia ottica isotropa esatta. La risposta filtra un campo già ricampionato e non noto alla scala subcella.
- Vi/vj nel piano e l'orientamento degli assi restano **probabili**, non confermati dalla provenienza; le coordinate fornite alle reti conservano la convenzione storica. SWAP esplora alcune conseguenze geometriche, non tutte le incertezze sul piano 2C.
- σ è uniforme nel frame e proporzionale al v_ref della condizione; non rappresenta la qualità locale della PIV in fiamma. v_ref deriva da tutto il record della condizione: è una scelta di calibrazione dichiarata, non una stima ottenuta soltanto dai 760 frame fit. Non è uso di T, ma va dichiarato se si parla di assenza di accesso ai dati di valutazione.
- RHO0/TAIL/REJ sono sensibilità dichiarate, non certificazioni della distribuzione reale degli errori. Rigetti correlati alla zona di reazione, moto fuori piano, rifrazione, luminosità, spessore del foglio e difetti di inseminazione non sono coperti in modo completo.
- B è motivata da un apparato ad alto rateo, ma il compito resta a **frame singolo**. Non è stato dimostrato alcun vantaggio temporale dei kHz.
- Le reti sono condizionate anche da NH3 e φ. La prestazione non va presentata come dipendente dalle sole due mappe di velocità senza contesto.
- Il riferimento T è LES. Non c'è misura sperimentale di T, né una dimostrazione che il mapping appreso si trasferisca a un'altra fiamma o a un altro dataset.

Ne consegue una formulazione difendibile: **«ricostruzione di temperatura LES da velocità degradate con un operatore virtuale motivato dalla PIV»**. «Validazione sperimentale della temperatura da PIV» non è sostenuta.

## 10. Classificazione finale delle evidenze

| Classe | Risultati e condizioni d'uso |
|---|---|
| **Utilizzabili** | Conti della campagna e metadati coerenti; medie/std principali e contrasti da tabelle; accuratezza diagonale di sviluppo; costo dominante della copertura rispetto al piccolo effetto locale di filtro/rumore; fallimento del trasferimento fra layout; differenze fra getti freddi e zona calda; dipendenza dalla condizione. Sono utilizzabili come evidenza interna al dataset e al protocollo dichiarati. |
| **Utilizzabili con cautela** | Piccoli miglioramenti GLU con PIV; mancato vantaggio U-Net del training rumoroso; geometria di isoterme discretizzate; ricostruzione fuori campo; sensibilità EDGE/SWAP/W come cambi congiunti; mappe e campi verificabili soltanto attraverso immagini; bootstrap descrittivo; confronti globali Fase 3 dopo riconciliazione parziale; indizio T7 dalle curve. |
| **Non sostenuti o non ancora verificabili** | Isolamento del batching con `glu_bridge_t7.csv`/M8 destra; barre `condition_vs_vref` come std fra seed; costo totale GPU e sua comparazione con M00; ancoraggi U4/U6; ricalcolo delle metriche dai campi e identità effettiva dei checkpoint; codice esatto del post-processing sporco; prestazioni TEST; causalità dei meccanismi ipotizzati; osservabilità istantanea fuori campo al netto del prior; validazione sperimentale o universalità della graduatoria U-Net/GLU. |

Il bootstrap [hierarchical_bootstrap_val.csv](../../results/piv/final_package/package/tables/confirmatory/hierarchical_bootstrap_val.csv) usa 300 campionamenti di seed e blocchi di 5 frame, dopo media delle repliche. Il codice mantiene **fisse le tre condizioni**, non le ricampiona. Esempi di intervalli descrittivi: U-Net A 25,47–27,38 K, B 40,36–44,74 K; GLU A 34,35–37,86 K, B 44,80–49,30 K. Non sono intervalli sulla popolazione delle fiamme né test appaiati dei contrasti; non correggono l'uso ripetuto di VAL. La dimensione di blocco non è qui giustificata da una stima della decorrelazione.

## 11. Verifiche residue e decisioni proposte, non eseguite

### Indispensabili prima di una versione definitiva in tesi/articolo

1. **Congelare la provenienza del post-processing.** Pubblicare la diff effettiva o uno snapshot completo esatto; poi documentare la riproduzione delle tabelle e delle figure da quello snapshot e dagli input identificati. Recuperare anche i replay della campagna e distinguere gate eseguiti, saltati e riusati. Questo chiude la catena fra codice, checkpoint e risultato, non soltanto la contabilità dei file.
2. **Correggere il ponte T7 prima di usarlo.** Confronto omogeneo su E0, per seed, best/last e ruolo; verificare il replay. Le inferenze eventualmente necessarie richiedono una successiva attività autorizzata: non sono state fatte qui. Se si rinuncia alla verifica, togliere l'affermazione che il batching sia stato isolato.
3. **Correggere le dispersioni per condizione e le figure ambigue.** Mediare repliche per seed prima della std; distinguere U-Net/GLU nel grafico dei rigetti; rifare M8 destra come confronto abbinato; esplicitare clipping delle scale e semantica di p95, contorni e mappe di variabilità. Non serve un nuovo metodo neurale.
4. **Audit mirato sui dati già presenti nel cluster.** Senza accesso a TEST, verificare identità di frame/condizioni e hash delle osservazioni, corrispondenza checkpoint-epoca, ed esempi di ricalcolo delle metriche dai campi: almeno un caso A, un B, una condizione difficile e un caso EDGE/SWAP GLU catastrofico. Serve a distinguere fallimento reale del modello da errore della catena. La verifica dei per-frame regionali/isoterme deve includere conteggi validi, vuoti e pieni. Pubblicare tabelle per condizione a precisione piena o una versione riproducibile che mantenga le metriche decisive mancanti dal light, in particolare l'isoterma 2100 K.
5. **Delimitare tutte le affermazioni.** Una tesi può riportare questi risultati come sviluppo su VAL con i limiti descritti. Un'affermazione di generalizzazione confermativa per articolo richiede prima protocollo congelato e successiva valutazione indipendente autorizzata (TEST o altro insieme): non è necessario aprirlo per scrivere questa revisione e non va usato per scegliere ora i prossimi tentativi.

La conferma dagli autori degli assi e delle componenti è indispensabile **per una corrispondenza fisica non condizionale** con la PIV planare; se resta assente, la tesi può mantenere il risultato virtuale dichiarando esplicitamente l'ipotesi. Il costo totale richiede accounting riconciliato solo se si vogliono fare affermazioni quantitative di costo/efficienza.

### Attività scientifiche utili, da scegliere dopo l'audit

- Dare priorità alla **robustezza al layout e al bordo**, poiché è l'effetto più grande e pratico. I numeri motivano T9 e, per dati con invalidi espliciti, T8; non dimostrano ancora che quei training risolveranno il problema. Prima chiarire EDGE/SWAP, poi scegliere una campagna mirata.
- **Non dare priorità a T10 top-hat** sulla base di questi risultati: il danno è piccolo, mentre i problemi geometrici sono molto maggiori. Nessuna evidenza impone di trasformare ogni sensibilità in un nuovo training.
- Se la tesi vuole sostenere ricostruzione **istantanea fuori campo**, aggiungere successivamente un confronto con un prior condizionato e analisi delle fluttuazioni nelle regioni difficili. Motivazione: oggi il 56,4% dei pixel B è lontano oltre 20 mm e relativamente facile; la media globale può favorire una lettura troppo ottimistica dell'osservabilità.
- Chiarire le condizioni **80NH3** e il bias **40NH3_0.9** prima di una graduatoria unica dei modelli. Una metrica termica/regionale primaria scelta prima della verifica finale sarebbe più informativa di cercare soltanto il minimo globale.

**Giudizio scientifico conclusivo:** la missione ha prodotto un esperimento utile e in larga parte internamente coerente. Il suo messaggio più solido è che, su questa LES, una misura PIV virtuale coerente con il training permette ancora una buona ricostruzione media, mentre **copertura, geometria e distribuzione delle strutture termiche pesano molto più delle modeste variazioni metrologiche esplorate**. La forte dipendenza dal layout e dalle condizioni è un risultato centrale da raccontare, non un dettaglio operativo da nascondere. Il confronto di batching e la piena riproducibilità restano aperti; non è necessario invalidare il resto per riconoscerlo.

## Appendice A — Traccia riproducibile dei ricalcoli principali

Eseguibile dalla radice dello snapshot, solo sui CSV pubblicati. Usa `pandas`/`numpy`; non carica reti, checkpoint o dataset. L'arrotondamento del file light spiega piccoli scarti.

```python
from pathlib import Path
import numpy as np
import pandas as pd

p = Path('results/piv/final_package')
t = p / 'package/tables/confirmatory'
pc = pd.read_csv(t / 'per_condition_light.csv.gz')
ma = pd.read_csv(t / 'macro_by_replica.csv.gz')
r = pd.read_csv(t / 'per_run_scenario.csv')
k = ['run_id', 'checkpoint_kind', 'eval_config', 'role', 'replica']

assert not pc.duplicated(k + ['condition']).any()
assert not ma.duplicated(k).any()
assert not r.duplicated(k[:-1]).any()

# Condizioni uniformi -> macro; poi repliche -> run.
x = pc.groupby(k).rmse_K.mean().reset_index()
j = x.merge(ma[k + ['rmse_K']], on=k, suffixes=('_calc', '_pub'))
print('max light -> macro RMSE:',
      (j.rmse_K_calc - j.rmse_K_pub).abs().max())
x = ma.groupby(k[:-1]).rmse_K.mean().reset_index()
j = x.merge(r[k[:-1] + ['rmse_K']], on=k[:-1],
            suffixes=('_calc', '_pub'))
print('max macro -> run RMSE:',
      (j.rmse_K_calc - j.rmse_K_pub).abs().max())

diag = r[(r.train_config_id == r.eval_config)
         & (r.checkpoint_kind == 'best') & (r.role == 'val_eval')]
print(diag.groupby(['family', 'train_cell']).rmse_K.agg(['mean','std']))

# Tutti i contrasti appaiati: A - B, usando le definizioni del CSV.
c = pd.read_csv(t / 'confirmatory_contrasts.csv')
errors = []
for _, q in c.iterrows():
    z = r[(r.family == q.family) & (r.variant == q.variant)
          & (r.checkpoint_kind == q.checkpoint_kind) & (r.role == q.role)]
    a = z[(z.train_cell == q.cell_A) & (z.eval_config == q.eval_A)]
    b = z[(z.train_cell == q.cell_B) & (z.eval_config == q.eval_B)]
    j = a[['model_seed','rmse_K']].merge(
        b[['model_seed','rmse_K']], on='model_seed', suffixes=('_a','_b'))
    d = j.rmse_K_a - j.rmse_K_b
    errors.append(abs(d.mean() - q.delta_rmse_mean_K))
    errors.append(abs(d.std(ddof=1) - q.delta_rmse_std_K))
print('max contrast error:', max(errors))

# Std per condizione corretta: repliche prima, training dopo.
x = pc[(pc.role == 'val_eval') & (pc.checkpoint_kind == 'best')]
x = x.merge(diag[['run_id','eval_config','family','train_cell','model_seed']],
            on=['run_id','eval_config'])
x = x.groupby(['family','train_cell','condition','model_seed']).rmse_K.mean()
print(x.groupby(['family','train_cell','condition']).agg(['mean','std']))

# Riconciliazione dell'ancora E0 con M00 R0, 24 coppie modello/ruolo.
ph = pd.read_csv(p / 'phase3_existing_checkpoints/phase3_macro_by_unit.csv')
old = pd.read_csv(p / 'm00_reference/mission00_glu_baseline_absolute_per_model.csv')
e0 = ph[ph.eval_config == 'E0'].groupby(['run_id','role']).mean_rmse_K.mean()
j = e0.reset_index().merge(old[old.cell == 'R0'], on=['run_id','role'])
assert len(j) == 24
print('max E0 vs R0:', (j.mean_rmse_K - j.rmse_K).abs().max())
```

Le parti non ricostruibili da questi file — metriche dai campi, osservazioni effettive, replay dei checkpoint, bootstrap dai frame — restano esplicitamente fuori da questa verifica. I riferimenti alle figure indicano immagini esistenti, non nuove inferenze o una rigenerazione del pacchetto.

## Appendice B — Figure usate nei confronti

| Figura | Lettura impiegata nella revisione |
|---|---|
| [M1 — celle e seed](../../results/piv/final_package/package/figures/main/figM1_campaign_overview_best.png) | Accuratezza diagonale e dispersione, senza scegliere il seed migliore |
| [M2 — contrasti](../../results/piv/final_package/package/figures/main/figM2_confirmatory_contrasts.png) | Effetti metrologici piccoli contro costi geometrici grandi; non un test di significatività |
| [M3 — trasferimento best](../../results/piv/final_package/package/figures/main/figM3_transfer_matrix_best.png) | Fallimenti fra A, B e posizioni non viste |
| [M4 — B e distanza](../../results/piv/final_package/package/figures/main/figM4_b_positions_and_distance.png) | Errore fuori campo non monotono e fallimento anche dentro B-off |
| [M5 — sensibilità](../../results/piv/final_package/package/figures/main/figM5_sensitivities_forest.png) | Dominio degli effetti EDGE/SWAP; scala poco leggibile per i piccoli effetti |
| [M6 — regioni e isoterme](../../results/piv/final_package/package/figures/main/figM6_thermal_regions_and_isotherms.png) | Graduatorie diverse per getti, maschera calda e soglia di contorno |
| [M7 — campo, seed 0](../../results/piv/final_package/package/figures/main/figM7_representative_fields_common_scale.png) | Dettagli locali nascosti dalla scala ampia della temperatura |
| [M8 — last e ponte](../../results/piv/final_package/package/figures/main/figM8_best_vs_last_and_glu_bridge.png) | Sinistra utilizzabile; destra non isola il batching |
| [Atlante 01 — curve](../../results/piv/final_package/package/figures/atlas/01_training_curves/) | Minimi, risalite, budget e durata delle traiettorie |
| [Atlante 02 — distribuzioni e appaiati](../../results/piv/final_package/package/figures/atlas/02_distributions_and_paired/) | Variabilità fra frame e ordinamenti non uniformi |
| [Atlante 03 — condizioni e bias](../../results/piv/final_package/package/figures/atlas/03_by_condition_and_region/) | Forte eterogeneità; barre da ricalcolare come std fra training |
| [Atlante 04 — mappe spaziali](../../results/piv/final_package/package/figures/atlas/04_spatial_maps_and_seed_var/) | Localizzazione degli errori e std delle mappe RMSE |
| [Atlante 05 — copertura e rigetti](../../results/piv/final_package/package/figures/atlas/05_transfer_and_coverage/) | Confronti geometrici; il grafico dei nodi rigettati riunisce le famiglie |
| [Atlante 06 — sei casi](../../results/piv/final_package/package/figures/atlas/06_case_studies/) | Tre condizioni × due frame, medie fra seed distinte dall'errore del modello tipico |
| [Atlante 07 — costi/stato](../../results/piv/final_package/package/figures/atlas/07_compute_and_status/) | Costi non riconciliati con sacct; stato operativo distinto dalla correttezza |
