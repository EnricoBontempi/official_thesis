# Missione 04 — Proposta di modello delle osservazioni termiche (Opus)

**Versione:** v2, 28 novembre 2026. Revisione della v1 (commit `d027362`) dopo l'approvazione dell'impostazione da parte di Enrico. Nota di revisione al §R.
**Stato:**

- **famiglia sperimentale approvata**;
- **parametri, generatore e campagna non approvati**;
- nessuna attività esecutiva autorizzata da questo documento.

**Branch effettivo:** `claude/sharp-ritchie-q3bmec`, imposto dall'ambiente cloud. Gli stessi commit sono pubblicati sul branch assegnato `mission04/thermal-proposal-opus`. Base comune: `c2980d3`.
**Perimetro:** revisione documentale. Esclusi:

- generatore;
- analisi dei raw;
- training, inferenza e job;
- accesso al cluster e a TEST;
- matrice, budget e architettura di fusione.

**Etichette:**

| Etichetta | Significato |
|---|---|
| **[D]** | Documentato, con fonte e posizione |
| **[DS]** | Secondo la lettura dell'agente dataset (`cf318f6`); fonte primaria non riletta da me |
| **[DM]** | Secondo la lettura dell'agente modelli (`c2980d3`) |
| **[V]** | Verificato da me (§B.10) |
| **[I]** | Mia inferenza |
| **[M]** | Mancante |

**Stato dei parametri:**

| Sigla | Significato |
|---|---|
| **DOC** | Configurazione documentata in una fonte |
| **ADA** | Adattamento proposto al nostro caso, con motivazione |
| **NQ** | Parametro non qualificato: ipotesi o sensibilità |

---

## R. Nota di revisione (v1 → v2)

**Decisioni approvate** (registrate anche nel riquadro di [roadmap04.md](roadmap04.md)):

| Voce | Decisione |
|---|---|
| Principale | Traversata con termocoppia → profilo medio di condizione |
| Riserva | Statistiche Raman/CARS; nessuno sviluppo parallelo |
| Target | Invariato: T istantanea |
| Beneficio della fusione | Nessuno assunto; il modello di misura non si piega ai risultati delle reti |
| Campagna 04 | Dopo la conclusione e l'analisi della missione 02 |

**Modifiche richieste e dove sono:**

| Punto | Cambiamento | Sezione |
|---|---|---|
| A. Separazione misura–target | Il leave-block-out per frame è **sostituito** da due blocchi temporali fissi con una banda di guardia. Il profilo è fisso per tutte le istantanee del blocco opposto. Il modello diretto principale per la media diventa **quasi-stazionario**, quindi senza inizializzazione né storia | §B.5 |
| B. Coerenza della configurazione | Tabella DOC/ADA/NQ elemento per elemento. "0,3 mm" è **ambiguo** fra filo e giunzione: due letture tenute aperte. Il supporto **non** è dichiarato puntuale | §B.2, §B.4 |
| C. Campo d'impiego e maschere | Il limite di 1900 K è **ritirato**. Tre classi di esclusione: geometriche, pianificate prima della prova, guasti e rigetti durante l'acquisizione. Le ultime sono censure esplicite, calcolate solo sul blocco termico | §B.6 |
| D. PIV-A e PIV-B | La correzione inversa usa **solo** velocità osservate: la media delle osservazioni PIV-A del blocco termico. Il modello diretto usa la LES a 3 componenti. Le due cose sono separate | §B.7 |
| E. Correzioni tecniche | `40NH3_1.2`, ambiente radiativo, confronti fra apparati, stato termico HYLON, τ_eff con ε(T), rumore elettrico e segni dei bias | §B.8, §B.9 e puntuali |

**Ritirato dalla v1:**

- leave-block-out per frame;
- T_j,max = 1900 K come limite;
- "rumore elettrico trascurabile sulla media";
- "T_corr sovrastimato nelle zone di swirl" come segno netto;
- "un campione mancante" per `40NH3_1.2`;
- gli intervalli d'errore di altri apparati come soglie di plausibilità.

---

# PARTE A — Per Enrico

## A.1 Che cosa abbiamo deciso

- **Strumento.** Una **termocoppia nuda in platino-rodio** su un traslatore. Entra da porte in una parete metallica e percorre traversate radiali nel piano della PIV, a 5–6 quote assiali.
- **Campagna.** Separata dalla PIV, alla stessa condizione operativa.
- **Dato.** Per ogni condizione un **profilo di temperature medie del gas, corrette per l'irraggiamento**. Ogni punto ha un'incertezza dichiarata e un'indicazione di stato: misurato, non raggiungibile, sonda fuori campo. Il profilo è un'informazione **aggiuntiva** per ricostruire la T istantanea dalla PIV.
- **Riserva.** Statistiche Raman/CARS, solo se la famiglia termocoppia risultasse insostenibile.

## A.2 Che cosa cambia rispetto alla v1

1. **Il profilo non usa i frame da ricostruire.** Ogni traiettoria di 0,5 s è divisa in **due metà separate da una banda di guardia**.
   - Il profilo misurato in una metà accompagna tutte le istantanee dell'altra.
   - Le istantanee di valutazione dei protocolli attuali (frame 1600–2000) ricevono sempre il profilo della prima metà.
   - Non è una prova sperimentale indipendente: è la stessa simulazione, con lo stesso stato dell'apparato. Lo dichiariamo (§B.5).
2. **La media si calcola senza integrare la storia della sonda.** Per ogni frame si calcola la temperatura di equilibrio della giunzione. Poi si fa la media.
   - Nei casi letti l'inerzia sposta poco la media.
   - Così spariscono il problema della preistoria ignota e quello del transitorio.
   - Che lo scarto con il modello dinamico sia piccolo **anche per la nostra sonda** resta una verifica da fare.
3. **La correzione dello sperimentatore usa solo ciò che lo sperimentatore avrebbe:** la velocità media misurata con la PIV a pieno campo, non la velocità della LES.
4. **Niente limite di temperatura inventato.** Dove la sonda si romperebbe, il dato manca e lo dichiariamo come censura. Il limite numerico però va preso da una fonte pertinente, che non abbiamo ancora.
5. **"0,3 mm" non è un dato chiaro.** Le descrizioni disponibili di Solero 2017 lo attribuiscono ora alla termocoppia, ora al bead. Non posso leggere il testo da questa sessione. Teniamo due letture fino alla verifica.

## A.3 Che cosa resta da verificare prima di implementare

In ordine di importanza:

1. **Sonda**: testo di Solero 2017 (filo o giunzione; correzione usata). Se non verificabile, scegliere una sonda di ripiego documentata.
2. **Limite d'impiego** della sonda: da norma o costruttore. Poi quanta parte della slice resterebbe misurabile, calcolata solo su TRAIN.
3. **Convergenza** del profilo medio su circa 0,24 s per metà: la differenza fra i profili delle due metà è già una misura diretta.
4. **Banda di guardia**: tempo di decorrelazione di T su TRAIN.
5. **Scarto** fra modello quasi-stazionario e dinamico sulla media.
6. **Ambiente radiativo**: quanto cambia l'osservazione al variare delle ipotesi.
7. **Disponibilità della velocità PIV-A** nei punti termici (bordi).

Sono controlli CPU leggeri su pochi nodi, da autorizzare separatamente.

## A.4 Che cosa aspetta la missione 02

- Il generatore PIV-A congelato (spec v1.1). La correzione inversa ne usa le osservazioni.
- La configurazione di velocità della futura campagna: A oppure B-in.
- La lettura dei risultati 02. Serve a decidere che cosa confrontare, **non** a spostare i punti termici.
- Matrice, numero di run, budget e metodi di fusione: dopo la 02, nella chat di coordinamento.

---

# PARTE B — Tecnica

## B.1 Materiale consultato

| Materiale | Commit | Note |
|---|---|---|
| Base comune (`mese3/README.md`, `04_thermal_fusion/*`, `01_.../data_inventory.md`) | `c2980d3` | — |
| Consegna dataset | `cf318f6` (`mission04/step2-thermal-datasets`) | — |
| Missione 02 | `mission02/piv-execution` @ `9aaa87a` | R1 `05414c2`; R2 e roadmap tecnica `82e37e0` |
| Proposta v1 | `d027362` | — |

**Contratto PIV pertinente** (R2 prevale su R1, R1 sulla roadmap):

| Voce | Contenuto |
|---|---|
| Osservazioni | 2C (vi, vj) a singolo frame; nessun accesso a T |
| PIV-A | Pieno campo, W = 1,3 mm, basso rateo; vettori 124 × 126 |
| PIV-B-in | 30 × 30 mm adiacente all'ingresso; righe 38–89, colonne 88–127 |
| Assi | Righe ↔ x laterale (0,581 mm); colonne ↔ y assiale (0,758 mm): *probabile* |
| Frame | Training C149 = indici 0–1480 ogni 10; valutazione seen e VAL negli indici 1600–2000 (inventario 01, B-004) |

## B.2 Configurazione: documentato, adattato, non qualificato

### B.2.1 Tabella degli elementi

| Elemento | Proposta | Stato | Fonte | Compatibilità del trasferimento |
|---|---|---|---|---|
| Famiglia | Traversata TC nel gas, campagna separata, medie corrette | **DOC** | VT, Delft JSC/JHC [DM]; PoliMi [DS]; HYLON in camera [DS] | Pratica convergente in più apparati confinati |
| Lega | Pt/Pt-13 %Rh (tipo R), nuda | **DOC** (PoliMi [DS]) | Solero 2017 | Classe Pt-Rh usata nel gas caldo anche da VT (B) e Delft (S); ε del Pt come per S/B |
| Dimensione | "0,3 mm" | **ambigua** | [DS]: in un punto *«TC tipo R 0,3 mm»*, in un altro *«bead 0,3 mm»*; estratto di motore di ricerca (step 2 modelli): *«bead … 0,3 mm»* | **Due letture (NQ) fino a V1:** L-bead, giunzione di 0,3 mm; L-filo, filo di 0,3 mm con giunzione di circa 1,5–3 volte il filo (rapporti NIST 50/153 µm, Waterloo 50/75–100 µm: TRA solo come ordine) |
| Acquisizione | 500 Hz, 5000 campioni (10 s) per punto; si pubblica la media | **DOC** [DS] | Solero 2017 | Solo la media entra nel dato |
| Correzione inversa | Bilancio stazionario convezione–irraggiamento, h da velocità misurata | **DOC** nella forma (PoliMi [DS]: Morgan 1991 con velocità PIV/LDA; Delft JHC/JSC [DM]) | — | Forma comune ai tre casi |
| Parametri dell'inverso | ε(T) del Pt (Shaddix 1999), T_w,ass, correlazione di Nu, proprietà | **ADA/NQ** | Polinomio ε(T) DOC in Delft JHC e NIST [DM]; ε, T_w e correlazione di PoliMi [M] | ε(T) del Pt è una proprietà del materiale; T_w,ass è ipotesi |
| Supporto meccanico | Canna ceramica su stelo, boccola, traslatore | **DOC** come pratica (Delft JSC: boccola e traslatore; VT: canna ceramica su tubo d'acciaio [DM]) | — | Non entra nella catena numerica. Determina l'intrusività, che non è rappresentabile (§B.9) |
| Accesso | Porte in parete metallica nel piano della PIV | **DOC** (HYLON pareti forate [V paper; DS piastra della TC]; Delft piastra o camera gemella [DM]) / **ADA** al nostro caso | — | Pareti e geometria della LES ignote: l'accesso è un'ipotesi di apparato |
| Layout | Traversate radiali nel piano, 5–6 quote, passo 3–4 mm | **ADA** | Regola tratta da HYLON (6 quote, 6–12 punti su 38 mm) [DS], VT, Delft [DM] | Si trasferisce la **regola** relativa alla struttura del flusso, non le coordinate in mm. Il layout non dipende dai parametri della sonda: nessun mescolamento di grandezze fisiche fra apparati |
| Modello diretto | Bilancio del bead (convezione con Nu Ranz–Marshall, irraggiamento, inerzia) | **DOC** nella forma (NIST TN 2083r1 §2.1.1; FDS; Hubbard 2022 [DM]) | — | Si trasferisce **solo la forma fisica** per un bead nudo a Biot piccolo. Non si trasferiscono τ = 57 ms, 50 µm né altri numeri NIST |
| Ambiente radiativo | T_surr | **NQ** | — | Sensibilità (§B.8.2) |
| Supporto effettivo | Vedi §B.4 | **NQ** | — | Non puntuale |

**Che cosa non si mescola** [I]. Posizioni (HYLON), parametri della sonda (PoliMi) e forma del modello (NIST) agiscono su parti diverse della catena:

- **dove** si misura;
- **che cosa** legge la giunzione;
- **come** lo si corregge.

Nessun numero fisico di un apparato viene sommato a quello di un altro. L'unico numero trasferito fra apparati è il rapporto giunzione/filo nella lettura L-filo, dichiarato NQ.

### B.2.2 Ripiego se V1 fallisce

Se il testo di Solero 2017 resta inaccessibile o contraddice [DS], il ripiego documentato è la **guaina S da 3 mm di Delft JHC**:

- parametri della correzione quasi completi [DM];
- il modello concentrato non è validato per una guaina;
- l'apparato è un jet-in-hot-coflow.

La famiglia non cambia. Cambiano strumento e parametri.

## B.3 Il dato reale

| Proprietà | Proposta | Base |
|---|---|---|
| Grandezza pubblicata | T del gas media, corretta | PoliMi [DS]; Delft [DM]; HYLON TNF [DS] |
| Statistica | Media sul blocco termico. Nessuna rms nel prodotto principale | HYLON: nessuna rms della TC [DS]; rms di PoliMi [M] |
| Formato | Per condizione e per blocco: (x, y, T_corr, u_decl, stato) | — |
| Stato del punto | `misurato` · `non_raggiungibile` (geometria) · `censurato_alto` (guasto o fuori campo, §B.6) · `senza_h` (nessuna velocità PIV-A, §B.7) | — |
| `u_decl` | Attributo dichiarato dalla fonte della sonda; non genera rumore | Un'incertezza dichiarata non è rumore indipendente |
| Rapporto con la PIV | Altra campagna nella realtà; nel nostro modello, blocco temporale distinto (§B.5) | — |

## B.4 Supporto spaziale (non puntuale)

Che il bead (0,3 mm, o più nella lettura L-filo) sia più piccolo della cella (0,58 × 0,76 mm) **non** rende puntuale il supporto effettivo:

1. **Conduzione nei fili.** La lettura è sensibile alla T del gas su una scala *«much larger than the thermocouple bead»* (Shaddix 2017 [DM]). Per una sonda radiale nel piano della PIV il filo giace nel piano: il gradiente lungo il filo è disponibile nella slice [I].
2. **Sonda e stelo.** Perturbano il flusso su scala millimetrica. Delft media su un diametro di sonda; HYLON dichiara ±4 mm per la sua sonda doppia [DS]. **Non rappresentabile** come operatore sulla LES.
3. **Posizionamento.** Ingombro e spostamenti (VT [DM]): valore [M].
4. **Contenuto della LES.** Il campo esportato è liscio su 2–3 mm, con artefatti di ricampionamento (R1 §10, R2 §2). Il valore al nodo non rappresenta quindi le scale sotto i 2–3 mm che una sonda reale vedrebbe.

**Proposta.**

- **Principale (NQ):** valore al nodo più vicino del bilancio quasi-stazionario. Si dichiara che il supporto reale è **più ampio e non qualificato**.
- **Sensibilità:**
  - S-supp-filo: media lungo la direzione radiale su ± l_c, con l_c lunghezza fredda del filo (criterio NIST App. G [DM]; diametro del filo [M]);
  - S-supp-4mm: media su ±4 mm radiali. Valore HYLON, **per un'altra sonda**: solo come scala.
- **Diagnostica:** differenza fra nodo e interpolazione bilineare.

## B.5 Separazione fra misura termica e target (punto A)

### B.5.1 Regola proposta: due blocchi fissi con banda di guardia

Per ogni condizione, sulla traiettoria di 2001 frame:

| Blocco | Indici | Durata | Ruolo |
|---|---|---|---|
| **M1** | 0 – 959 | 240 ms | Profilo **P1** |
| Guardia | 960 – 1039 | 20 ms | Né profilo né target termico |
| **M2** | 1040 – 2000 | 240 ms | Profilo **P2** |

**Associazione:**

- le istantanee da ricostruire in M2 ricevono **P1**;
- quelle in M1 ricevono **P2**;
- quelle nella guardia non entrano negli esperimenti termici.

Il profilo è **fisso** per tutto il gruppo.

**Compatibilità con i protocolli attuali:**

| Ruolo | Frame | Profilo associato | Note |
|---|---|---|---|
| Training C149 | 0–950 / 1040–1480 | P2 / P1 | 8 frame su 149 (960–1030) cadono nella guardia: esclusi dagli esperimenti termici, oppure confini spostati di comune accordo |
| Seen-train eval | 1600–2000 | P1 | — |
| VAL | 1600–2000 | P1 | Indici da confermare in `frames.json` |
| TEST (futuro) | La regola si fissa **prima** dell'apertura | P1 dalla traiettoria TEST, per target in M2 | Calcolato solo all'apertura autorizzata |

**Perché due blocchi e non un blocco unico.** Le istantanee di training coprono 0–1480 e quelle di valutazione 1600–2000. Non resta un intervallo libero abbastanza lungo per misurare il profilo. Con due blocchi incrociati ogni istantanea ha un profilo calcolato su frame **disgiunti** e separati da una guardia.

**Confini (NQ).** 960/1040 sono provvisori.

- La guardia di 20 ms vale circa 3 periodi della frequenza osservata nell'OH\* del benchmark (~140–175 Hz; step 1 §11.2, lettura grafica).
- Si fissa dopo V4 (tempo di decorrelazione di T nei punti termici, su TRAIN).
- I confini restano **uguali per tutte le condizioni** e si scelgono senza guardare i risultati delle reti.

### B.5.2 Perché il modello diretto principale per la media è quasi-stazionario

Integrare l'inerzia della sonda farebbe dipendere la lettura di un blocco dalla storia precedente:

- la prima parte di M1 dipenderebbe dalla preistoria, che **non esiste** nei dati;
- l'inizio di M2 dipenderebbe dalla fine di M1, che contiene istantanee target.

**Principale.** Per ogni frame k del blocco si risolve il bilancio **stazionario** della giunzione:

```
0 = h_k (T_g,k − T_j,k) − ε(T_j,k) σ (T_j,k⁴ − T_surr⁴)
```

Poi si fa la media su k.

**Che cosa trascura.** L'effetto dell'inerzia sulla **media**. Nei casi letti è piccolo: NIST, correzione inerziale della media 0,2 K a fronte di una deviazione standard da 237 a 385 K [DM §2.4], per un filo da 50 µm in un pool fire.

Per la nostra sonda (0,3 mm o più) l'attenuazione delle fluttuazioni è maggiore. Il bias non lineare (T⁴ e h(T)) fra "media delle giunzioni di equilibrio" e "media della giunzione inerziale" **non è noto**. Va quantificato (V5) con il modello dinamico **come diagnostica** su M2 interno di TRAIN, scartando l'inizio del blocco.

Se lo scarto non fosse piccolo rispetto alle altre incertezze dichiarate, il principale andrebbe rivisto. **Non** si inventa una preistoria ripetendo frame.

### B.5.3 Dipendenze residue (da dichiarare)

1. **Stessa simulazione e stesso stato dell'apparato.** In una campagna reale il profilo viene da un'altra prova, con un altro stato termico e un altro hardware. Qui la condizione al contorno è identica. Non è una "prova sperimentale indipendente".
2. **Modi lenti.** Fluttuazioni con scale ≳ 0,25 s legano i due blocchi. Con 0,5 s non sono osservabili: il loro effetto non si può escludere.
3. **Seen-train eval.** Per una condizione di training, P2 contiene i frame 1600–2000, che sono i target della valutazione seen. Il profilo dato alle istantanee di training in M1 contiene quindi, mediata, informazione su quei target. Riguarda solo l'interpretazione della valutazione seen, non VAL né TEST.
4. **Durata.** 240 ms per blocco, contro circa 10 s per punto nella fonte [DS]. Errore di campionamento maggiore, ma misurabile: la differenza P1 − P2 nella stessa condizione è una stima diretta della variabilità fra blocchi (V3).
5. **Simultaneità dei punti.** Nella realtà i punti di una traversata sono acquisiti in momenti diversi. Qui tutti i punti di un blocco coprono lo stesso intervallo: correlazione fra punti maggiore del reale [I].

### B.5.4 Verifiche

| ID | Verifica |
|---|---|
| V3 | Differenza P1 − P2 per punto e condizione; errore standard della media del blocco (bootstrap a blocchi) |
| V4 | Autocorrelazione di T nei punti termici, per fissare la guardia |
| V5 | Scarto fra quasi-stazionario e dinamico sulla media |

Tutto su TRAIN. Nessun uso di TEST.

## B.6 Campo d'impiego ed esclusioni (punto C)

**Il limite di 1900 K della v1 è ritirato.** Non ha una fonte pertinente: era l'ordine delle massime temperature *pubblicate*, non un limite della sonda.

Massime documentate nei casi, **come contesto e non come soglia**:

| Caso | Tipo e misura | Massimo |
|---|---|---|
| VT | Letture, tipo B | Fino a 1600 K |
| Delft | Gas corretto | Per lo più sotto 1800 K |
| HYLON | Gas estrapolato | Fino a 1891 K [DS] |
| PoliMi | — | ~1370 K a 45 mm (fonte secondaria) |

Limiti normativi (IEC 60584, ASTM E230) e del costruttore: **non letti** [M].

**Tre classi di esclusione, distinte per informazione usata:**

| Classe | Criterio | Informazione usata | Quando |
|---|---|---|---|
| **E-G, geometrica preliminare** | Punti fuori dalla slice, nella fascia di bordo, oltre il raggio di accesso dichiarato | Solo geometria | Fissa per tutte le condizioni |
| **E-P, pianificazione prima della prova** | Lo sperimentatore evita zone che si aspetta oltre il limite della sonda | Solo informazioni disponibili **prima** della misura: condizione nominale (NH₃ %, φ), T adiabatica calcolata, campi medi di velocità | **Principale: nessuna esclusione E-P.** La traversata è la stessa per tutte le condizioni, per evitare selezioni guidate dalla T. Una variante con T_ad(φ) nominale è possibile, ma richiede una regola di fonte |
| **E-A, guasti e rigetti durante l'acquisizione** | La giunzione simulata supera il limite d'impiego T_lim: sonda danneggiata o lettura fuori campo | T_j simulata **solo nel blocco termico** (mai nei frame target) | Parametro T_lim **NQ**, da fonte (V2) |

**Statistica che decide E-A** (NQ): media della giunzione nel blocco, oppure frazione del blocco sopra T_lim. La scelta è legata alla fonte del limite (continuo o di breve durata).

**Variante "sonda persa".** Dopo il primo guasto mancano anche i punti successivi della traversata. Solo sensibilità.

**Che cosa trasmette la maschera** [I]. Un punto `censurato_alto` comunica che **nel blocco termico** la giunzione ha superato T_lim. È un'informazione termica **reale**: lo sperimentatore sa dove la sonda si è rotta o è andata fuori scala. Va dichiarata e trattata come censura ("T > soglia"), non come dato mancante neutro.

**Selezioni nascoste da evitare:**

- nessuna maschera derivata dai frame target;
- nessuna scelta di quote o punti in base alla T;
- nessuna maschera ricalcolata per frame.

**Finché T_lim non è qualificato:**

- il principale **non applica E-A**;
- si riporta, per ogni punto, la distribuzione di T_j nel blocco e la frazione di punti che verrebbe censurata a più livelli di riferimento, etichettati NQ (V2).

Se una parte grande della slice risultasse oltre il campo d'impiego, la discussione riguarderà la lega, le condizioni o la riserva Raman/CARS. Non si sposta il limite per conservare punti.

## B.7 Velocità usate dal modello diretto e dall'inverso (punto D)

| Passo | Velocità | Chi la conosce | Motivazione |
|---|---|---|---|
| **Diretto** (che cosa legge la giunzione) | LES, 3 componenti istantanee (vi, vj, vk dal raw) nel nodo, nel blocco termico | Solo il generatore | Fisica della sonda: la giunzione sente il flusso vero, incluso lo swirl fuori piano |
| **Inverso** (che cosa corregge lo sperimentatore) | **Media delle osservazioni PIV-A** (2C, generatore 02 spec v1.1, stesse realizzazioni d'errore) sui frame del **blocco termico**, nel vettore PIV-A più vicino al punto | Sperimentatore | Usa solo dati misurabili; nessuna velocità LES non osservata |

**Perché PIV-A anche quando la ricostruzione usa PIV-B.**

- Il GTMC, che ancora la PIV della 02, documenta nello stesso articolo un sistema a pieno campo a basso rateo e uno a 5 kHz su 30 × 30 mm (STO12, roadmap tecnica 02 §2.2).
- Uno sperimentatore che corregge la termocoppia con la velocità media dispone quindi plausibilmente di un campo medio a pieno campo.
- È un'**ipotesi di apparato (ADA)**, da dichiarare.

**Punti termici fuori dal campo PIV-A** (fascia di bordo: 2 nodi lungo le righe e 1 lungo le colonne, R1 §4). Lo stato del punto è `senza_h`.

- **Principale:** nessuna correzione; il punto non entra nel profilo.
- **Variante:** h dal vettore valido più vicino, con distanza dichiarata.

**Se in futuro si decidesse che l'apparato dispone solo di PIV-B:**

- i punti termici fuori dalla finestra B non avrebbero una velocità locale misurata;
- l'unica alternativa documentata è una velocità **non locale o di un'altra condizione**: Delft JHC usa la PIV non reagente di un'altra condizione [DM];
- andrebbe marcata come tale (`h_nonlocale`).

Non si usa mai la velocità LES nell'inverso.

**Differenze diretto–inverso** (volute: è la pratica):

- velocità media 2C contro istantanea 3C;
- correzione applicata alla lettura media;
- T_w,ass contro T_surr;
- proprietà del gas assunte.

**Il segno netto dell'errore residuo non è stabilito.**

- A parità degli altri termini, un h minore (componente fuori piano assente) aumenta la correzione. Quando la giunzione è più calda dell'ambiente, questo alza T_corr [I].
- Gli altri termini (correlazione, proprietà, non linearità, T_w,ass) possono agire in verso opposto.
- Il segno si osserva solo nelle verifiche (V6), punto per punto.

## B.8 Catena delle trasformazioni (rivista)

### B.8.1 Pseudocodice descrittivo

```
PER condizione c, blocco b ∈ {M1, M2}, punto p (layout §B.11):
  # ---- Diretto (generatore) ----
  per k ∈ b:
     proprietà del gas al nodo da T_g,k e X_k        # 7 specie; N₂ per differenza; O₂, H₂ assunti (NQ)
     Re_k = ρ |u_k|₃C d_b / μ ;  Nu_k = 2 + 0,6 Re^½ Pr^⅓   # Ranz–Marshall, forma NIST/FDS
     h_k = Nu_k λ / d_b
     T_j,k = radice di h_k(T_g,k − T) − ε(T) σ (T⁴ − T_surr⁴) = 0   # quasi-stazionario
  Ť_j(p,b) = media_k T_j,k ;  diagnostica: distribuzione di T_j,k (per E-A e V2)
  # ---- Lettura e acquisizione ----
  bias del giunto freddo: sensibilità; nessun valore per la nostra catena
  # ---- Inverso (sperimentatore) ----
  ū(p,b) = media_k PIV-A_obs,k(p)   (2C, k ∈ b)  → se assente: stato = senza_h
  h̄ = Nu_ass(|ū|) λ_ass / d_b
  T_corr(p,b) = Ť_j + ε(Ť_j) σ (Ť_j⁴ − T_w,ass⁴) / h̄
  stato: misurato | non_raggiungibile | censurato_alto (E-A, se attivato) | senza_h
OSSERVAZIONE per le istantanee del blocco opposto: {(x_p, y_p, T_corr, u_decl, stato)}
```

**Dimensione della sonda d_b.** Due letture fino a V1:

- L-bead: 0,3 mm;
- L-filo: giunzione di circa 0,45–0,9 mm (NQ).

### B.8.2 Ambiente radiativo

T_surr è un **parametro incerto**. Il valore principale **non** è qualificato sperimentalmente: è un punto di riferimento all'interno di un insieme di sensibilità.

| Livello | T_surr | Ordine di riferimento |
|---|---|---|
| R0 | = T_g locale | Hubbard 2022 [DM]: limite senza scambio netto |
| R-rif | 800 K | Pareti interne misurate in apparati swirl a 1 atm: HYLON LIP 670–1003 K [DS]; Cardiff NH₃/H₂ 506–551 K [DS]. Altre fiamme e altri combustori |
| R-basso | 550 K | Cardiff |
| R-alto | 1100 K | Finestre DLR [DM] |

T_w,ass dell'inverso:

- principale, T_w,ass = T_surr: sperimentatore informato;
- sensibilità, T_w,ass fisso a 800 K con T_surr variabile.

**Trascurati:**

- irraggiamento del gas;
- fattori di vista;
- differenza fra finestre e parti metalliche.

**I risultati della futura campagna vanno riportati per tutto l'insieme**, non solo per R-rif.

### B.8.3 τ_eff (solo diagnostica V5 e candidata dinamica)

Si linearizza il bilancio dinamico ρ_b c_b (d_b/6) dT_j/dt = h(T_g − T_j) − σ ε(T_j)(T_j⁴ − T_surr⁴) attorno allo stato corrente.

Con ε dipendente da T:

```
∂/∂T_j [ε(T_j)(T_j⁴ − T_surr⁴)] = 4 ε(T_j) T_j³ + ε'(T_j)(T_j⁴ − T_surr⁴)
τ_eff = ρ_b c_b d_b / { 6 [ h + σ (4 ε T_j³ + ε'(T_j)(T_j⁴ − T_surr⁴)) ] }
```

[I: derivazione mia.] Il polinomio di Shaddix ha ε' > 0 nell'intervallo d'uso, quindi il termine aggiuntivo **riduce** τ_eff quando T_j > T_surr.

Avvertenze:

- τ_eff è **locale e variabile** (h(t), T_j(t));
- vale solo per piccole perturbazioni;
- il decadimento exp(−t/τ) è un'approssimazione del bilancio non lineare.

Nel principale del profilo medio τ_eff non serve (§B.5.2).

### B.8.4 Errori non generati dal modello fisico

| Errore | Trattamento |
|---|---|
| Rumore elettrico, interferenze, deriva, offset del giunto freddo | **Non caratterizzati** nei combustori letti [DM §2.5]. Non li dichiaro trascurabili: una componente casuale non correlata si ridurrebbe nella media, una deriva o un offset no [I]. Bias del giunto freddo documentato solo in VT (−19 / −30 K con riferimento caldo): sensibilità solo per quell'architettura; per un modulo con compensazione interna (Delft, NI-9213) il residuo è [M] |
| Ripetibilità fra campagne | Sensibilità con offset per quota. Scale documentate in apparati diversi: NIST metanolo +36…+62 K fra traverse [DS]; HYLON coppie replicate, mediana 9,5 K [DS]. Solo scala, non parametro |
| Intrusività, hardware modificato, catalisi, deposito | Non rappresentabili (§B.9) |

### B.8.5 Confronti con altri apparati (contestualizzati, non soglie)

L'errore residuo T_corr − media(T_g) prodotto dalla catena si **descrive** accanto agli ordini documentati:

| Caso | Ordine documentato | Contesto |
|---|---|---|
| VT | Errore radiativo stimato 11,1 K a 1600 K | Tipo B, apparato senza liner, nessuna correzione applicata |
| EM2C | ≤ 5 % | Sotto 1200 K, tipo K da 1,5 mm |
| HYLON | ±10 % | Intervallo del metodo di estrapolazione, sonda doppia |
| Step 2 modelli | 30–120 K | Stima COR per un bead da 0,3 mm a 1500–1900 K [DM] |

**Non sono soglie da raggiungere.** Apparati, sonde e definizioni sono diversi. Un esito molto diverso indica di ricontrollare ipotesi e implementazione, **non** di tarare i parametri su questi numeri.

## B.9 Fattibilità con i nostri dati (rivista)

| Punto | Stato | Conseguenza |
|---|---|---|
| Durata 0,5 s, storia ignota | Il principale quasi-stazionario non richiede storia; 240 ms per blocco | Convergenza da misurare (V3); modello dinamico solo come diagnostica (V5) |
| Inizializzazione | Assente nel principale | Nel diagnostico dinamico: inizio del blocco scartato e dichiarato |
| **`40NH3_1.2`** | L'associazione campo–tempo **non è verificata per nessun indice** dello shard. C'è una lacuna in `t` a 1098→1099. Il frame 2000 è identico al 1999 (inventario 01, B-005). Non si sa se i campi dopo 1098 siano traslati né quale frame duplicato corrisponda al campione mancante. La policy attuale rifiuta gli usi multi-frame | **Esclusa** dagli esperimenti termici finché una verifica indipendente dell'associazione (raw HDF5 o autori) non la riabilita. È una condizione di training: la sua esclusione va dichiarata nel futuro disegno |
| Associazione nelle altre traiettorie | Accettata dal loader, non verificata in modo indipendente | Per una media di blocco serve che i frame appartengano al blocco; un errore di pochi campioni sposta i confini, non la media [I]. Va dichiarato (inventario 01 §9) |
| Orientamento | Righe ↔ x laterale, *probabile* | Con SENS-SWAP le traversate diventerebbero assiali: da dichiarare |
| Griglia | Supporto non puntuale (§B.4) | Sensibilità sul supporto |
| Composizione | 7 specie, frazioni negative | Clip e rinormalizzazione dichiarati; effetto su λ da quantificare |
| Pareti e ambiente radiativo | Non identificati | Insieme di sensibilità (§B.8.2) |
| Intrusività, hardware modificato, catalisi, deposito di semina | **Impossibili** con post-processing | Limiti dichiarati: la LES rappresenta lo stato senza sonda |
| Campo d'impiego | Limite non qualificato (§B.6) | V2 |

**Stato termico HYLON.**

- **Evidenza [V, §2.3.1 del paper]:** le sessioni PIV iniziano 30 s dopo l'accensione e durano 30 s. Le finestre si puliscono fra le sessioni.
- **Inferenza [I], non verificata:** durante la PIV le pareti potrebbero non essere all'equilibrio termico raggiunto nelle traversate più lunghe. Il paper non riporta né il tempo di riscaldamento delle pareti né la cronologia delle prove con termocoppia e Raman.
- Per contrasto, EM2C dichiara circa 45 min di attesa [DM].
- Va usata solo come motivo di cautela su "stessa condizione ≠ stesso stato".

## B.10 Registro delle verifiche

| # | Oggetto | Esito |
|---|---|---|
| 1 | Vilespy et al. 2026, HAL (sha256 `0bfa8b90bdad7174f5aa50cb04a7fbc99a382acc703fcb9cc8b53ffd7928598c`) | TC a doppio bead **all'uscita**, metodo RRE (§2.3.2). T della CRZ dal Raman (§3.3; Tab. 2: 945/1110 K all'uscita, 1050/1300 K nella CRZ). Sessioni PIV di 30 s, 30 s dopo l'accensione, finestre pulite (§2.3.1). Pareti: pirometro a due colori (§2.3.3) |
| 2 | Solero 2017 | **Non accessibile**: `re.public.polimi.it` ed `erpublication.org` bloccati; OpenAlex (W3160092730) indica solo il PDF IRIS; CORE dietro un controllo anti-bot. Dimensione, ε, T_w, correlazione e velocità usata restano [DS] o [M] |
| 3 | Descrizioni di "0,3 mm" | [DS] usa sia *«TC tipo R 0,3 mm»* sia *«bead 0,3 mm»*. Step 1 e step 2 modelli: *«bead … 0,3 mm»* da estratti secondari. Ambiguità non risolvibile da qui |
| 4 | Waterloo, README MaCFP (fetch web) | Simultaneità TC–LDA, 125 Hz, 40 000 campioni, filo da 50 µm con bead di 75–100 µm; compensazione con *«several different techniques»*, metodo non dichiarato; stato delle rms non dichiarato; solo statistiche rilasciate |
| 5 | NIST Pool Fires, README MaCFP | TG *«estimated considering radiative loss and thermal inertia»*; 5,2 %; tipo S nudo; nessun τ nel README |
| 6 | Archivio TNF HYLON | **Non accessibile** (`tnfworkshop.org` bloccato): montaggio in camera [DS] |

**Host bloccati:** `re.public.polimi.it`, `erpublication.org`, `tnfworkshop.org`, `web.archive.org`. Non è stata richiesta alcuna modifica della rete.

## B.11 Layout (invariato nella regola, rivisto nella scelta delle quote)

**Piano e direzione.** Traversate radiali nel piano della PIV, lungo le righe, dal lato x > 0 fino a 2–3 punti oltre l'asse (HYLON e VT coprono un semipiano).

**Quote.** 5–6, **uguali per tutte le condizioni**. Si scelgono dai campi medi di **velocità** (osservazioni PIV-A) delle condizioni TRAIN, nel solo blocco M1:

- una vicino al bordo d'ingresso;
- 2–3 dove il profilo medio di velocità cambia rapidamente;
- 1–2 a valle.

Mai da T né dai risultati delle reti.

**Passo e conteggio.**

- Passo radiale di 3–4 mm: regola HYLON, 6–12 punti su 38 mm [DS].
- Circa 55–78 punti prima delle esclusioni.

Il numero si fissa con V7. Non deriva da un numero storico di sensori.

## B.12 Verifiche prima dell'implementazione

| ID | Verifica | Tipo | Esito che cambia la proposta |
|---|---|---|---|
| **V1** | Testo di Solero 2017: dimensione (filo o giunzione), ε, T_w, correlazione di Nu, velocità usata, statistiche pubblicate | Documentale (host bloccato da qui: biblioteca o rete) | Sonda principale o ripiego Delft (§B.2.2) |
| **V2** | Limite d'impiego della sonda (IEC 60584 / ASTM E230 / costruttore); poi distribuzione di T_j nel blocco M1 di TRAIN e frazione di punti censurati | Documentale + CPU su TRAIN | Attivazione di E-A; copertura; eventuale riserva Raman/CARS |
| **V3** | P1 − P2 ed errore standard della media di blocco | CPU su TRAIN | Convergenza dichiarata; durata dei blocchi |
| **V4** | Autocorrelazione di T nei punti termici | CPU su TRAIN | Guardia e confini |
| **V5** | Quasi-stazionario contro dinamico sulla media, per le due letture di d_b | CPU su TRAIN | Conferma o revisione del principale |
| **V6** | Errore residuo dell'inverso per R0, R-rif, R-basso, R-alto e per S-supp | CPU su TRAIN | Descrizione dell'insieme di sensibilità |
| **V7** | Profili medi di velocità PIV-A in M1 su TRAIN per le quote; punti `senza_h` | CPU su TRAIN | Layout definitivo |
| **V8** | Lettura del PDF TNF HYLON §5.7: lega, diametri, motivo della lacuna sull'asse | Documentale | Variante a doppio bead; regola E-G |

V2–V7 richiedono:

- l'accesso ai raw (assenti in questo container);
- il generatore PIV-A della 02 per V7;
- un'autorizzazione separata.

## B.13 Candidata dinamica (riserva tecnica, invariata nella sostanza)

Una sonda fissa registrata durante la PIV resta **non sostenuta**:

- nessuna simultaneità con la PIV documentata in un combustore;
- τ in situ mai misurato;
- semina e foglio laser sulla sonda: solo abstract LDV.

Il minimo approfondimento, se mai servisse:

1. testo integrale di Archer 2005 (UMD) oppure di Heitor 1985 / Ferrão & Heitor 1998;
2. τ_eff e finestra utile su TRAIN;
3. maschera PIV attorno alla sonda, concordata con la 02.

**Non fa parte delle decisioni approvate.**

## B.14 Riepilogo

| Livello | Elementi |
|---|---|
| **Approvato** | Famiglia (traversata TC → profilo medio di condizione); riserva Raman/CARS; target invariato; nessun beneficio assunto; campagna dopo la 02 |
| **Proposto e motivato in questa v2** | Separazione a due blocchi con guardia; diretto quasi-stazionario per la media; inverso con sola velocità PIV-A osservata; tre classi di esclusione con censura esplicita; supporto non puntuale con sensibilità; ambiente radiativo come insieme di sensibilità |
| **Da verificare prima dell'implementazione** | V1–V8 |
| **Rinviato ai risultati della 02** | Generatore PIV-A congelato e realizzazioni condivise; scelta A o B-in per la ricostruzione; disegno della campagna 04 (confronti, matrice, budget, metodi di fusione) |
| **Non rappresentabile** | Intrusività, hardware modificato, catalisi, deposito di semina, stato termico diverso fra le campagne |
