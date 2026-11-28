# Missione 04 — Proposta di modello delle osservazioni termiche (Opus)

**Data:** 28 novembre 2026.
**Stato:** **proposta indipendente da discutere nella chat di coordinamento. Non approvata.** Non ho letto la proposta dell'altro agente.
**Branch effettivo:** `claude/sharp-ritchie-q3bmec`, imposto dall'ambiente cloud e partito dalla base comune `c2980d3fdf66e1f43a54bbf7f12068d1a75214c6`. Lo stesso commit è pubblicato anche sul branch assegnato `mission04/thermal-proposal-opus`.
**Perimetro:** proposta e verifiche documentali mirate. Esclusi:

- generatore, training e job;
- accesso al cluster, ai risultati della 02 e a TEST;
- nuove campagne con T ideale;
- scelte di architettura.

Non sono stati modificati roadmap, scouting, altre missioni, codice o risultati.

**Etichette** (come negli step precedenti):

| Etichetta | Significato |
|---|---|
| **[D]** | Documentato, con fonte e posizione |
| **[DS]** | Documentato secondo la lettura dell'agente dataset (`cf318f6`); fonte primaria **non** riletta da me |
| **[DM]** | Documentato secondo la lettura dell'agente modelli (`c2980d3`) |
| **[I]** | Mia inferenza |
| **[M]** | Mancante |
| **[V]** | Verificato da me in questa consegna (§B.9) |

**Provenienza dei parametri** (come nello step 2 modelli):

| Sigla | Significato |
|---|---|
| **MIS** | Misurato o dichiarato nella configurazione |
| **COR** | Da correlazione |
| **TRA** | Trasferito da un'altra fonte |
| **IGN** | Ignoto |
| **SENS** | Valore solo per sensibilità; **non qualificato** |

---

# PARTE A — Per Enrico

## A.1 La risposta in cinque righe

1. **Che cosa installerei.** Una **sonda a termocoppia nuda in platino-rodio (tipo R, bead di 0,3 mm)** su un traslatore. La sonda entra nella camera da **porte in una parete metallica** e percorre **traversate radiali** nel piano della PIV, a **5–6 quote assiali**. In tutto circa **50–70 punti** per condizione, ciascuno acquisito per una decina di secondi.
2. **Quando.** In una **campagna separata** dalla PIV, alla stessa condizione operativa. È ciò che fanno, in tutti i casi verificati in testo integrale, gli apparati che misurano con una sonda il gas caldo nella regione della PIV (VT, Delft, PoliMi, HYLON).
3. **Che dati produce.** Per ogni condizione, **un profilo di temperature medie del gas già corrette per l'irraggiamento**, con un'incertezza dichiarata e **punti mancanti** dove la sonda non può stare. Non dà una serie temporale sincronizzata con i campi PIV.
4. **Come lo genererei dalla LES.** Bilancio di energia del bead nel tempo, con la velocità, la temperatura e la composizione LES nel punto. Poi la media della lettura. Infine la **stessa correzione che userebbe lo sperimentatore**: emissività nominale, parete supposta, coefficiente h dalla velocità media misurata con la PIV. L'errore che resta nasce dalla fisica e dalle ipotesi della correzione. Non si aggiunge rumore preso da un'altra fiamma.
5. **Che cosa non posso ancora raccomandare.** Una **termocoppia fissa registrata durante la stessa prova della PIV**, cioè la candidata "lenta e dinamica". È plausibile, ma con la PIV non è documentata in nessun caso letto. La sua risposta temporale non è qualificata in situ. Con 0,5 s di LES e una storia precedente ignota è rappresentabile solo per sonde molto fini. Al §A.6 indico il minimo approfondimento necessario.

## A.2 Perché questa e non un'altra

Sei famiglie di informazione termica possono entrare in un apparato come il nostro. Le ho confrontate su cinque criteri:

1. esistenza documentata in un combustore confinato con PIV;
2. strumento e montaggio descritti;
3. rappresentabilità sulla nostra slice LES;
4. informazione per il target, cioè la T istantanea;
5. compatibilità con la PIV della 02.

| Famiglia | 1. Documentata | 2. Montaggio | 3. Rappresentabile su RealPDEBench | 4. Informazione | 5. Con PIV 02 | Esito |
|---|---|---|---|---|---|---|
| **P. Traversata con termocoppia, campagna separata → profili medi** | Sì: VT, Delft JSC/JHC, HYLON [DS], PoliMi [DS], EM2C | Sì; i dettagli più completi sono divisi fra fonti (§B.2) | **Sì per la media**, con ambiente radiativo da dichiarare e zone escluse (§B.5) | Livello termico locale della condizione: un vincolo sulla T istantanea, non la T istantanea | Nessuna interferenza (prove distinte) | **Raccomandata** |
| D. Termocoppia fissa, stessa prova della PIV → serie lenta | Con la PIV: **non trovata**. Con LDV: solo abstract. Waterloo (pool fire, LDA): verificata | Parziale (§B.7) | Solo filo fine, dopo un transitorio da scartare; bead da 0,3 mm al limite della finestra | Storia filtrata della stessa realizzazione | Sonda nel foglio laser: riflessi, scia, deposito di semina | **Candidata dinamica, non ancora sostenibile** |
| W. Temperatura di parete (fosfori, TC di superficie, pirometro) | Sì: DLR, EM2C, HYLON | Sì | **No con i dati verificati**: nessuna parete identificata nella slice | Condizione al contorno | — | Esclusa per ora (dati insufficienti) |
| S. Termocoppie di servizio (ingresso, plenum, scarico) | Sì, ovunque | Sì | Ingresso: valore nominale, nessuna informazione nuova. Scarico: fuori dalla slice | Scalare di condizione | — | Esclusa (nessuna grandezza LES corrispondente) |
| O. Statistiche ottiche puntuali (Raman/CARS) di un'altra campagna | Sì: DLR GTMC, HYLON | Sì | Sì (media e rms su volume di 0,6 mm) | Media e rms della condizione | Nessuna interferenza | **Alternativa** se si privilegia la coerenza con il GTMC della 02 (§A.7, decisione 2) |
| F. Termometria simultanea planare o binaria (FRS, PIV termografica, isoterma) | Solo apparati specifici | Sì | PIV termografica: limite 900–1000 K, sotto la T della LES. FRS: combustibile su misura | Campo o soglia istantanea | Simultanea per costruzione | Esclusa: lontana dal "lento e sparso" e fuori range |

**Che cosa rende credibile la scelta P** [I sulle evidenze citate]:

- È la forma in cui la temperatura del gas caldo **viene davvero misurata con una sonda** negli apparati con PIV letti.
- Ne conosciamo i **dati pubblicati**: profili di medie corrette, nessuna serie temporale, zone escluse, barre d'incertezza (§B.3).
- Ne conosciamo il **processamento**: il bilancio inverso con h dalla velocità misurata è usato da PoliMi [DS], Delft JHC [DM] e Delft JSC [DM].
- Ne conosciamo il **limite**: hardware modificato e intrusività, che dichiariamo come non rappresentabili.

**Che cosa non è.** Non è la "T ideale sparsa" del Mese 2. Allora si osservavano valori **istantanei esatti** in punti casuali. Qui si osserva un **valore medio di condizione**, distorto dalla sonda e dalla correzione, in punti raggiungibili da una porta.

## A.3 Lo scenario concreto

**Apparato.** Combustore swirl confinato a 1 atm, con accesso ottico, nelle condizioni NH₃/CH₄ di RealPDEBench. La PIV è quella della missione 02: classe GTMC; campo A pieno a basso rateo; campo B di 30×30 mm vicino all'ingresso.

**Campagna termica, separata dalla PIV.**

| Voce | Proposta | Base |
|---|---|---|
| Strumento | Termocoppia **nuda** Pt/Pt-13 %Rh (tipo R), **bead di 0,3 mm** | PoliMi, Solero 2017 [DS] |
| Grandezza misurata | Temperatura della giunzione (f.e.m. riferita al giunto freddo) | Step 2 modelli §1 [DM] |
| Grandezza pubblicata | T del gas media, **corretta per l'irraggiamento**, con h dalla velocità media PIV | PoliMi [DS]; Delft [DM] |
| Supporto | Canna ceramica a due fori su stelo; inserimento radiale da una porta con boccola; traslatore motorizzato | Delft JSC (boccola, traslatore Zaber) [DM]; VT (canna ceramica su tubo d'acciaio) [DM] |
| Accesso | Parete metallica con porte allineate al piano della PIV, al posto di una finestra o in una camera gemella | HYLON (pareti d'acciaio forate) [D, paper; DS per la piastra della TC]; Delft JSC (camera d'acciaio gemella) e JHC (piastra al posto di una finestra) [DM] |
| Posizioni | Traversate radiali, da una parete fino a qualche mm oltre l'asse, a 5–6 quote assiali. Passo radiale di circa 3–4 mm. Più fitte dove il profilo medio cambia rapidamente (§B.4) | Regola dedotta da HYLON [DS], VT [DM] e Delft [DM]; geometria da adattare alla slice |
| Numero di punti | Circa 50–70 per condizione, **acquisiti uno dopo l'altro**. Un solo sensore alla volta | Conseguenza del passo e delle quote, non di un numero fisso |
| Acquisizione | ~10 s per punto (500 Hz, 5000 campioni nella fonte); si pubblica la media | PoliMi [DS] |
| Zone senza dato | Dove la giunzione supererebbe il campo d'impiego documentato, e dove la sonda non arriva | VT (rotture), HYLON (nessun punto in \|x\| < 13 mm a z = 2,7 e 12,7 mm nella fiamma A) [DM, DS] |
| PIV e semina | Nessuna interazione: prove distinte, senza semina durante la traversata | — |

**Modifiche dell'apparato fra le campagne.**

- In tutti i casi letti l'accesso della sonda passa da hardware metallico: camera d'acciaio, piastra o pareti forate.
- In HYLON la PIV stessa è rilasciata anche con due pareti d'acciaio forate (configurazione `2Steel2Quartz`) [DS]. Per avvicinare le due campagne propongo di immaginare la PIV in questa configurazione.
- Il cambiamento di stato termico e di flusso dovuto all'hardware **non è riproducibile** con un post-processing (§B.6).

## A.4 Che dati avremmo davvero

Per ogni condizione operativa, un file di questo tipo:

| Campo | Contenuto |
|---|---|
| Posizione | (x, y) del punto in mm, nel piano della PIV |
| `T_corr` | Media della T del gas corretta, in K |
| `u_decl` | Incertezza dichiarata (attributo della fonte, non deviazione standard) |
| `flag` | Misurato / escluso: sonda non inseribile o oltre il limite di impiego |
| Metadati | Condizione, sonda, durata, procedura di correzione, data della campagna |

Caratteristiche:

- **Non** c'è una serie temporale né un'associazione ai singoli campi PIV. Lo stesso profilo vale per **tutti** i frame della condizione.
- Non c'è una rms della sonda nel prodotto principale. Una rms della lettura grezza a 500 Hz sarebbe fortemente attenuata dall'inerzia. È pubblicata solo se Solero 2017 la riporta: da verificare (§A.6).
- **Una serie lenta della stessa prova e questa media non sono intercambiabili.** La prima segue, filtrata, la realizzazione osservata dalla PIV. La seconda descrive la condizione, misurata in un'altra prova e con altro hardware.

## A.5 Dalla LES all'osservazione

La catena, in parole:

1. Si sceglie un punto della traversata e si leggono, per tutti i 2001 frame, T, le tre componenti di velocità e la composizione nel punto.
2. Si integra nel tempo il **bilancio del bead**. Il gas lo riscalda per convezione, con h dipendente da velocità, temperatura e composizione locali. Il bead scambia per irraggiamento con l'ambiente radiativo, che è un'ipotesi dichiarata. La sua inerzia lo rende lento.
3. Si scarta il transitorio iniziale e si fa la **media della lettura**.
4. Si applica la **correzione dello sperimentatore**. Usa la lettura media, un'emissività nominale, una temperatura di parete supposta e h calcolato dalla **velocità media PIV nel piano**: due componenti, non tre.
5. Si marcano come mancanti i punti non misurabili.

L'errore finale è la somma di:

- irraggiamento non perfettamente corretto;
- non linearità (la correzione usa la media, ma l'irraggiamento va come T⁴);
- h stimato senza la componente di swirl fuori piano;
- statistica su una finestra finita.

**Nessun rumore** viene copiato da un'altra fiamma.

## A.6 Che cosa possiamo approvare ora e che cosa no

**Approvabile ora:**

- famiglia P, cioè profili medi da una campagna separata;
- forma della catena diretta e inversa;
- regola di posizionamento;
- formato del dato.

**Da verificare prima dell'implementazione:**

- **V1:** quanta parte della slice è oltre il campo d'impiego della sonda. Le medie LES sono 1860–2190 K per condizione, ai limiti delle termocoppie Pt-Rh. Questa verifica può **ridurre la copertura a poche zone** o far cambiare lega.
- Lettura diretta di Solero 2017, oggi bloccata da questa sessione.
- Convergenza delle medie in 0,5 s.
- Scelta dell'ambiente radiativo.

**Candidata dinamica.** Prima di ogni decisione servono tre cose:

1. il testo integrale di almeno un lavoro con termocoppia compensata **simultanea alla velocimetria** in fiamma: UMD (Archer 2005, PIV + micro-termocoppia) oppure Heitor 1985 / Ferrão & Heitor 1998 (LDV);
2. un calcolo sui dati TRAIN della frazione di finestra utilizzabile dopo il transitorio;
3. una decisione con la 02 sulla maschera dei vettori PIV attorno alla sonda.

## A.7 Decisioni da discutere con te

1. **Il target resta la T istantanea.** Propongo il profilo medio come **informazione aggiuntiva** per quel target, non come nuovo target.
2. **Coerenza d'apparato o realismo dello strumento.** La PIV della 02 è ancorata al GTMC del DLR. Il GTMC misura la T del gas con **Raman e CARS** in campagne separate, non con termocoppie. Due strade:
   - (a) restare sulla termocoppia: lo strumento "lento e sparso" richiesto da Linzheng, apparati diversi dal GTMC;
   - (b) usare statistiche Raman, coerenti con l'apparato della PIV.

   Raccomando (a) come principale e (b) come variante di confronto. Decidi tu.
3. **Ambiente radiativo.** Accetti che resti un'ipotesi dichiarata, con un valore principale e due estremi (§B.5.3), finché non conosciamo le pareti della LES?
4. **`40NH3_1.2`.** Una media temporale è un uso multi-frame, ma un campione mancante su 2000 ha effetto trascurabile. Includere con dichiarazione, oppure escludere secondo la policy attuale?
5. **Domanda agli autori di RealPDEBench** su pareti, geometria e piano della slice. Toglierebbe le principali ipotesi di questa proposta.

## A.8 Che cosa dipende dalla missione 02

- **Quale configurazione PIV si usa (A o B-in).** Conta solo per la candidata dinamica: con B la sonda fissa può stare a valle, fuori dal campo PIV.
- **Dove la ricostruzione da PIV sbaglia di più.** Serve a interpretare l'utilità dei profili, **non** a scegliere le posizioni: queste devono restare indipendenti dai risultati delle reti.
- **Il disegno della campagna di training della 04.** Matrice, numero di run e budget si fissano dopo la conclusione della 02, come da roadmap.

---

# PARTE B — Tecnica

## B.1 Materiale consultato e commit

| Materiale | Commit | Che cosa ho letto |
|---|---|---|
| Base comune: `mese3/README.md`, `04_thermal_fusion/{README, roadmap04, step1_*, step2_modelli_*}`, `01_observation_state_matrix/data_inventory.md` | `c2980d3fdf66e1f43a54bbf7f12068d1a75214c6` | Per intero; `step1_fonti` e `step2_modelli_fonti` per le parti citate |
| Consegna dataset: `step2_dataset_termici.md`, `step2_dataset_fonti_e_verifiche.md`, `step2_dataset_checks/` (README, elenco di script, JSON e figure) | `cf318f611d12cd4f151edd4f0e1578d1ea4f4114` (branch `mission04/step2-thermal-datasets`) | Rapporto per intero; registro per le voci HYLON, PoliMi e Waterloo |
| Missione 02: `roadmap_tecnica_piv.md` (§1–2), `decisione_R1.md`, `decisione_R2.md`, `README.md`, `sintesi_evidenze_modello_piv.md` (righe pertinenti) | branch `mission02/piv-execution` @ `9aaa87a7ce0cba48a35967e6724fc42301212dcd`; ultimi commit dei file: R1 `05414c2`, R2 e roadmap `82e37e0` | Contratto delle osservazioni; nessun risultato di training o di campagna |

**Precedenze.** R2 prevale su R1, e R1 sulla roadmap, dove dichiarato. Per la 04 conta:

- osservazioni PIV **a singolo frame**, 2C (vi, vj), nessun accesso a T;
- A = pieno campo, W = 1,3 mm, basso rateo (GTMC 5 Hz);
- B = 30×30 mm, W = 1,5 mm, alto rateo (GTMC 5 kHz), posizione B-in adiacente al bordo d'ingresso;
- righe ↔ x laterale (passo 0,581 mm), colonne ↔ y assiale (passo 0,758 mm): esito *probabile* (R1 §3);
- σ_u per condizione;
- training su C149, cioè frame ogni 2,5 ms degli indici 0–1480.

## B.2 Fonti decisive e stato di verifica

| Fonte | Che cosa sostiene | Lettura |
|---|---|---|
| **Solero 2017** (IJETR 7(2), PoliMi, handle 11311/1152656) | Tipo R, bead di 0,3 mm; 500 Hz, 5000 campioni (10 s); correzione radiativa (Morgan 1991) con velocità PIV/LDA; campagne separate; solo figure | **[DS]**. Da questa sessione `re.public.polimi.it` ed `erpublication.org` sono bloccati: CONNECT 403 con curl, DNS con il fetch web (§B.9). **Dipendenza dichiarata** |
| **Vilespy et al. 2026**, CNF 283, 114536 (HAL hal-05347258v1, CC BY) | Doppio bead **all'uscita** del convergente, metodo RRE; T della CRZ **dal Raman**; pareti d'acciaio forate; sessioni PIV; pirometro di parete | **[V]**, PDF sha256 `0bfa8b90…598c` (§B.9) |
| **Archivio TNF HYLON Phase 2-1** (PDF §5.7, profili) | Sonda a doppia giunzione **in camera**, attraverso una piastra forata; 6 quote; ±4 mm; ±10 %; estrapolazione Eq. 4; campagne separate | **[DS]**. `tnfworkshop.org` bloccato da questa sessione |
| **Delft JSC/JHC** (Sampat 2025 e tesi; van den Berg 2024) | Montaggio, bilancio inverso, h dalla velocità PIV, ε(T) | [DM] (TS) |
| **VT** (OSTI 1463254) | Traversata tipo B, protocollo d'equilibrio, isteresi, rotture, liner rimosso | [DM] (TS) |
| **NIST TN 2083r1 / MaCFP NIST_Pool_Fires** | Forma completa del bilancio con τ; TC/TC_RMS misurati, TG stimato | [DM]; README **[V]** con il fetch web |
| **Waterloo** (MaCFP, Weckman & Strong 1996) | TC e LDA simultanee, 125 Hz, filo da 50 µm | README **[V]** con il fetch web |
| **FDS / Fuego / Hubbard 2022** | Precedente del sensore virtuale (bilancio integrato sulla LES) | [DM] |
| **Shaddix 2017** | Conduzione nei fili; sensibilità a scale maggiori del bead | [DM] |

## B.3 Il dato reale da riprodurre (famiglia P)

| Proprietà | Nei casi | Nella proposta |
|---|---|---|
| Grandezza | VT: giunzione all'equilibrio, **non corretta** [DM]. PoliMi, Delft, HYLON: gas **corretto** [DS, DM] | T del gas **corretta**: la forma più diffusa nei casi con correzione. La lettura grezza resta come diagnostica interna |
| Statistica | Medie: VT 3 campioni a 2 Hz con std < 0,5 %; Delft media mobile su un diametro; PoliMi 10 s; HYLON solo medie, nessuna rms TC [DS] | Media sulla finestra disponibile |
| Supporto | Bead di 0,3 mm (PoliMi); ±4 mm dichiarati per la sonda doppia (HYLON); 3 mm per la guaina Delft | Bead puntuale rispetto alla cella (0,58×0,76 mm); la media sul supporto spaziale non serve |
| Posizioni | Profili radiali a più quote: 6 quote e 6–12 punti per quota (HYLON); griglia 16×20 (VT); 5 porte (Delft JHC) | §B.4 |
| Mancanti | Nessun punto in \|x\| < 13 mm a z = 2,7 e 12,7 mm (HYLON A.1) [DS]: **motivo non dichiarato** [M]. Rotture di sonde fini (VT) | Esclusione per limite di impiego e per accesso (§B.4.3) |
| Incertezza dichiarata | HYLON ±10 % (intervallo del metodo di estrapolazione) [DS]; EM2C ≤ 5 % sotto 1200 K; VT errori di tabella e isteresi ≤ 10 %; PoliMi [M] | Attributo `u_decl`. **Non** è usata per generare rumore (§B.5.6) |
| Rapporto con la PIV | Campagne separate o simultaneità non riportata, in tutti i casi; HYLON: PIV in sessioni di 30 s che iniziano 30 s dopo l'accensione, finestre pulite fra le sessioni [V, §2.3.1 del paper] | Stessa condizione nominale, **altra realizzazione e altro stato termico** |

**Nota [I] su HYLON.** Le sessioni PIV iniziano 30 s dopo l'accensione per lo sporcamento delle finestre. Le pareti non sono quindi in equilibrio termico durante la PIV. EM2C, per esempio, attende circa 45 min. Le traversate con sonda richiedono minuti per punto e lasciano la camera più calda. È un motivo concreto per cui "stessa condizione" non significa "stesso stato", oltre alla diversa realizzazione turbolenta.

## B.4 Posizionamento

### B.4.1 Vincoli dalla slice

| Grandezza | Valore |
|---|---|
| Asse laterale (righe) | x ∈ [−36,9; +36,9] mm, asse a x ≈ 0 (riga 63,5) |
| Asse assiale (colonne) | y ∈ [62,9; 159,1] mm; ingresso dal lato delle colonne alte (R1) |
| Pareti e posizione dell'ugello | Ignote [M] |

### B.4.2 Regola

1. **Piano.** Le traversate stanno nel piano della PIV: HYLON misura TC, Raman e PIV nel piano y = 0 [D, DS].
   - [I] Lo stelo della sonda è radiale, quindi i fili giacciono nel piano. I gradienti lungo il filo sono allora disponibili nella slice: è l'unico orientamento per cui la conduzione si può stimare con dati 2D (§B.5.2, passo C).
2. **Direzione.** Radiale, cioè lungo le righe, da un bordo laterale verso l'asse.
   - Si copre un semipiano più 2–3 punti oltre l'asse, per controllare la simmetria: è la pratica di HYLON (x ∈ [0, 38] mm) e di VT (0 < r/D_N < 1,36).
   - Su quale lato entri la sonda è indifferente per la media, che è simmetrica (R1 §2). Propongo il lato x > 0.
3. **Quote assiali: 5–6**, distribuite per struttura:
   - una il più vicino possibile al bordo d'ingresso (radice dei getti e degli strati di taglio; cfr. HYLON z = 2,7 mm);
   - 2–3 nella regione dove il profilo radiale della **velocità media** cambia rapidamente;
   - 1–2 a valle, dove il profilo si appiattisce.

   Le quote si scelgono **dai campi medi di velocità** (grandezze che lo sperimentatore conosce dalla PIV), **non da T** e non dai risultati delle reti. È la stessa disciplina di R1 §7.
4. **Passo radiale: 3–4 mm** (circa 5–7 celle lungo le righe).
   - Base: HYLON usa 6–12 punti su 38 mm, cioè 3–6 mm, con supporto dichiarato ±4 mm.
   - Il bead da 0,3 mm risolverebbe passi minori, ma un passo più fine allunga la campagna (10 s per punto più l'assestamento) senza precedenti nei casi.
5. **Conteggio risultante:** 5–6 quote × circa 11–13 punti = **55–78 punti**, prima delle esclusioni. Il numero definitivo si fissa dopo V2 (§B.8), non per continuità con altri esperimenti.

### B.4.3 Esclusioni

- **(E1) Limite di impiego.** Il punto è escluso se la giunzione simulata supera T_j,max nella media o nel percentile 99 della serie.

  Le temperature documentate nei casi letti sono:
  - VT, tipo B, letture fino a 1600 K [DM];
  - Delft, gas corretto per lo più sotto 1800 K [DM];
  - HYLON, gas estrapolato fino a 1891 K [DS];
  - PoliMi, ~1370 K a 45 mm, da una fonte secondaria.

  Per il tipo R il platino fonde a circa 2041 K. I limiti d'impiego normativi (ASTM/IEC) **non sono stati letti** [M].

  **Proposta:** T_j,max come parametro da qualificare, con valore provvisorio **1900 K** sulla media della giunzione. È l'ordine delle massime temperature documentate in camera, non un limite del materiale.

  **[I] Conseguenza possibilmente decisiva.** Le medie LES per condizione sono 1860–2190 K (inventario 01). Il bead perde per irraggiamento circa 30–120 K a 1500–1900 K [DM §4.3]. Con φ ≥ 1 una parte ampia della slice potrebbe quindi risultare **esclusa**: il dato coprirebbe getti freschi, strati di taglio e zone più magre, ma non il gas combusto più caldo. Questo va quantificato (V1) prima di approvare la configurazione.

- **(E2) Accesso.** Il punto è escluso se lo stelo deve attraversare una zona già esclusa da E1 per raggiungerlo.

  [I] È un'approssimazione fisica: la sonda brucerebbe lungo il percorso. HYLON mostra una lacuna sull'asse vicino all'iniettore, ma la causa non è dichiarata. Non la uso come prova.

## B.5 Catena di trasformazioni (famiglia P)

### B.5.1 Notazione

| Simbolo | Significato |
|---|---|
| p | Punto della traversata (nodo LES, riga r_p, colonna c_p) |
| k = 0…2000 | Indice del frame; t_k = k · 0,25 ms (salvataggio, non passo del solutore) |
| T_g,k, **u**_k | T e vettore velocità a 3 componenti (vi, vj, vk dal raw, non dalle cache) |
| X_k | Composizione: 7 frazioni molari |

### B.5.2 Modello diretto della lettura

```
INPUT  T_g,k(p), u_k(p) (3C), X_k(p), k = 0…2000          # dal raw, condizione c
PARAM  d_b = 0,3 mm                                         # MIS [DS PoliMi]
       ρ_b c_b ≈ 2,8–3,0 MJ m⁻³ K⁻¹                         # TRA (Pt/Pt-Rh); NIST/FDS usano proprietà del Pt
       ε_b(T) = −0,1 + 3,24e-4 T − 1,25e-7 T² + 2,18e-11 T³ # TRA, Shaddix 1999 (via Delft JHC, NIST) [DM]
       T_surr                                               # IPOTESI (§B.5.3)
       Nu = 2 + 0,6 Re^½ Pr^⅓   (Ranz–Marshall, sfera)      # COR (NIST, FDS) [DM]

A. Proprietà del gas al nodo
   λ_g, μ_g, ρ_g, Pr da T_g,k e composizione; N₂ per differenza, O₂ e H₂ assunti   # approssimazione dichiarata
B. h_k = Nu(Re_k, Pr_k) · λ_g / d_b,   Re_k = ρ_g |u_k| d_b / μ_g                 # |u| a 3 componenti
C. Conduzione nei fili: trascurata se L_filo > 10 l_c (criterio NIST App. G)
   Verifica con il gradiente radiale di T nel piano (§B.4.2, punto 1)
D. ρ_b c_b (d_b/6) dT_j/dt = h(t)(T_g(t) − T_j) − ε_b(T_j) σ (T_j⁴ − T_surr⁴)
   T_g, u, X interpolati linearmente fra i frame
   integratore implicito (sistema rigido a T alta), passo ≤ 0,25 ms
E. Inizializzazione: T_j(0) = radice stazionaria di D con T_g,0 e h_0   # ipotesi, non preistoria
   Si scartano i frame con t < t₀;   t₀ = 5 · max_k τ_eff,k
   τ_eff = ρ_b c_b d_b / [6 (h + 4 ε σ T_j³)]
F. Lettura: T̄_j(p) = media di T_j su [t₀, 0,5 s];   Ā_j = media di T_j⁴
   bias del giunto freddo: SENS (VT: −19/−30 K a 1000–1600 K; NI-9213 [M])
G. Esclusione E1/E2 (§B.4.3)
```

| Elemento | Fonte e riferimento | Dato che lo sostiene | Parametro (unità) | Dominio di validità | Trasferimento al nostro caso | Approssimazione |
|---|---|---|---|---|---|---|
| Bilancio del bead (D) | NIST TN 2083r1 §2.1.1; FDS User Guide; Hubbard 2022 §3.3 [DM] | NIST τ = 57 ± 3 ms per un filo da 50 µm (stima di modello) | — | Biot piccolo; conduzione trascurabile | Bead nudo da 0,3 mm: lumped valido [I] | h quasi-stazionario istante per istante |
| d_b | Solero 2017 [DS] | — | 0,3 mm | Combustore swirl a gas naturale | Stessa classe di apparato | Diametro del filo [M] |
| ε(T) | Shaddix 1999 tramite van den Berg 2024 Eq. 3 e NIST [DM] | Polinomio per il Pt | — | Pt vergine | Sonda pulita | Deposito o catalisi [M] |
| Nu | Ranz–Marshall (NIST, FDS) [DM] | — | — | 0 < Re < 200 | Re_b ≈ 1–40 per u = 1–40 m/s e T ≈ 2000 K [I] | Turbolenza del flusso libero non considerata |
| \|u\| a 3C | Scelta: FDS usa il modulo; Fuego la componente normale; Hubbard la rms di due componenti [DM §10.2] | — | — | — | Il modulo è la scelta fisica più semplice | Scelta di modello dichiarata |
| t₀ = 5 τ_eff | Step 2 modelli §6.1 (exp(−t/τ) nella versione lineare) [DM] | — | s | Lineare | Nel non lineare decade con 1/τ_eff(t) | Approssimazione dichiarata |
| Proprietà del gas | Cantera, miscele (step 2 §4.3) [DM] | — | — | — | 7 specie esportate; N₂, O₂, H₂ mancanti (inventario 01 C9) | Errore su λ di pochi %, da quantificare [I] |

### B.5.3 Ambiente radiativo (ipotesi, non misura)

Nella slice non sono identificate pareti [DM §6.1]. T_surr è quindi un **parametro ipotetico**. Distinguo quattro livelli, nessuno dei quali è qualificato:

| Livello | T_surr | Base | Natura |
|---|---|---|---|
| R0 | = T_g locale | Hubbard 2022 [DM] | Limite senza errore radiativo netto; solo controllo |
| **R-principale** | 800 K | Pareti interne misurate in apparati swirl a 1 atm: HYLON LIP 670–1003 K a 2,5–5 kW [DS]; Cardiff NH₃/H₂ 506–551 K [DS]; finestre DLR ~1000–1330 K [DM] | SENS con valore centrale; **non** è una misura della nostra camera |
| R-basso | 550 K | Cardiff NH₃/H₂ | SENS |
| R-alto | 1100 K | DLR, finestre | SENS |

Limiti del livello principale:

- l'irraggiamento del gas (WSGG, usato da Delft JSC) è trascurato: lunghezza di percorso [M];
- i fattori di vista sono posti pari a 1;
- un T_surr uniforme non rappresenta la differenza fra finestre e parti metalliche (HYLON: circa 39 K).

### B.5.4 Procedura inversa dello sperimentatore

```
INPUT  T̄_j(p), velocità media PIV nel piano ū_PIV(p) = (v̄i, v̄j)   # 2C, dalla campagna PIV
PARAM  T_w,ass = T_surr dell'esperimento come lo sperimentatore lo assume   # IPOTESI
       ε_ass(T̄_j) dal polinomio;  Nu_ass dalla stessa correlazione
       proprietà dell'aria (o dei prodotti) a T̄_j o alla temperatura di film
I1. h̄ = Nu_ass(Re(|ū_PIV|), Pr) · λ / d_b
I2. T_corr = T̄_j + ε_ass(T̄_j) σ (T̄_j⁴ − T_w,ass⁴) / h̄             # forma stazionaria [DM §2.2]
I3. Correzione inerziale: nessuna (pratica dei casi; per la media vale circa 0,2 K, NIST [DM])
OUTPUT T_corr(p), u_decl, flag
```

**Differenze diretto–inverso.** Sono volute e documentate dalla pratica:

| Differenza | Fonte |
|---|---|
| h da velocità **media** e **2C** invece che istantanea e 3C | La componente di swirl fuori piano manca: [I] h sottostimato nelle zone di swirl, quindi T_corr sovrastimato. Delft JHC usa perfino una velocità di un'altra condizione [DM] |
| Correzione applicata a T̄_j invece che alla media dei termini istantanei | Bias della non linearità T⁴ [DM §2.4] |
| T_w,ass ≠ T_surr | Lo sperimentatore non conosce l'ambiente esatto |

**Principale:** T_w,ass = T_surr = 800 K, cioè uno sperimentatore informato. **SENS:** T_w,ass = 800 K con T_surr ∈ {550, 1100} K.

**Variante V-RRE.** Inverso a doppio bead con estrapolazione a superficie nulla (HYLON):

```
T_fluid = T_s + S_s (T_s − T_l) / (S_s − S_l)      # [DS] Eq. 4
```

- Forward: due bead.
- Diametri [M] in HYLON: andrebbero assunti (SENS).
- Variante del processamento, **non** principale.

### B.5.5 Statistica e indipendenza dalla realizzazione osservata

La media pubblicata viene da **un'altra prova**. Nella LES abbiamo la stessa realizzazione.

**Proposta:** per ogni frame valutato k*, la media del §B.5.2 (passo F) si calcola **escludendo un blocco** |k − k*| ≤ K. K è dato dal tempo di decorrelazione di T nel punto, stimato su TRAIN. Il profilo varia allora debolmente da frame a frame.

**Diagnostica obbligatoria:**

- differenza fra media con blocco escluso e media completa;
- errore standard della media su 0,5 s, con bootstrap a blocchi temporali (V3).

Stime orientative [I, da verificare]:

| Grandezza | Stima |
|---|---|
| Effetto del blocco | Circa 2K/2001 della media, quindi pochi K |
| Errore standard della media | Circa 1–3 % per σ_T ≈ 300 K e decine di tempi integrali indipendenti in 0,5 s |

Se l'errore standard superasse l'1–2 % in molti punti, la media su 0,5 s sarebbe meno convergente di quella sperimentale (10 s). Il limite andrebbe dichiarato. **Non** lo si colma ripetendo i frame.

### B.5.6 Errori non generati dal modello fisico

| Errore | Trattamento | Base |
|---|---|---|
| Ripetibilità fra campagne o giornate | **SENS**: scarto costante per quota, con ampiezza di 10–60 K | Scarti fra traverse NIST metanolo +36…+62 K [DS]; spostamenti di mappa ULB −16…−25 K, ma non repliche dimostrate [DS]; coppie replicate HYLON, mediana 9,5 K e massimo 29 K [DS]. Apparati diversi: solo sensibilità |
| Posizione | SENS ± 0,5 mm (meno di una cella) | Ingombro e spostamento della sonda (VT) [DM]; valore non documentato in camera [M] |
| Intrusività e hardware modificato | **Non rappresentabili** (§B.6) | HYLON: 3/16 punti della CRZ con +181…+513 K rispetto al Raman, cause non isolate [DS] |
| Catalisi Pt in NH₃/CH₄ | Non rappresentabile; [M] | Step 2 modelli §2.6 |
| Rumore elettrico | Trascurabile sulla media di 5000 campioni | — |
| `u_decl` | Attributo della fonte (±10 % HYLON; PoliMi [M]); non genera rumore | Un'incertezza dichiarata non è rumore gaussiano indipendente |

### B.5.7 Controlli di plausibilità

Sono controlli, **non validazioni**:

- l'errore residuo T_corr − T̄_g deve restare nell'ordine degli errori documentati:
  - ±5–10 % (EM2C, HYLON);
  - correzioni radiative di 11–120 K (VT; stima per un bead da 0,3 mm) [DM];
- frazione di punti esclusi e forma dei profili confrontate con la struttura dei profili HYLON: numero di punti per quota, lacune vicino all'asse.

Un esito fuori da questi intervalli segnala un parametro sbagliato. Non autorizza a tarare il modello sui dati HYLON: altra fiamma, altro combustibile.

## B.6 Fattibilità con i nostri dati

| Punto | Stato | Conseguenza |
|---|---|---|
| **Durata 0,5 s e storia ignota** | Approssimazione da qualificare. Per la media il transitorio pesa poco dopo t₀; per il bead da 0,3 mm τ ≈ 70–190 ms (stima COR [DM §4.3]), quindi t₀ = 5τ_eff circa 0,2–0,5 s | Con τ_eff alto la finestra utile si riduce molto: in alcuni punti potrebbe mancare. **V4** misura la finestra utile per punto. Se t₀ > 0,4 s, il punto non ha dato. Non si allunga la storia |
| **Inizializzazione** | Ipotesi dichiarata (stazionario al frame 0) | Sensibilità: T_j(0) = T_g,0 ± 200 K; si richiede |ΔT̄_j| < 5 K dopo t₀ |
| **Convergenza delle statistiche** | Da verificare (V3) | Errore standard dichiarato; eventuali punti non convergenti sono marcati |
| **Associazione campo–tempo non verificata** | Per la media serve solo che i frame appartengano alla condizione; per l'ODE gli errori di pochi campioni sono ≪ τ (inventario 01 §9, punto 4) | La famiglia P è **poco sensibile**. `40NH3_1.2`: decisione 4 (§A.7) |
| **Orientamento parzialmente qualificato** | Righe ↔ x, *probabile* (R1) | Le traversate lungo le righe presuppongono che x sia laterale. Con l'alternativa (SENS-SWAP della 02) diventerebbero assiali: va dichiarato |
| **Risoluzione** | Bead (0,3 mm) < cella (0,58×0,76 mm); LES liscia a 2–3 mm (R2 §2) | Valore al nodo; la differenza con l'interpolazione bilineare va riportata come diagnostica. La sensibilità a scale maggiori del bead (Shaddix) è rappresentata solo nella misura in cui la LES contiene quelle scale |
| **Proprietà e composizione** | 7 specie; frazioni negative note | Clip a zero e rinormalizzazione dichiarati; N₂ per differenza; O₂ assunto dall'aria residua [I]; effetto su λ da quantificare |
| **Pareti e ambiente radiativo** | Non identificati | §B.5.3: ipotesi con estremi. **Non è una misura qualificata** |
| **Intrusività e hardware** | **Non riproducibili** con post-processing: si dovrebbe simulare l'apparato modificato | Dichiarato come limite; la LES rappresenta lo stato "senza sonda" |
| **Limite d'impiego della sonda** | Possibile esclusione estesa (§B.4.3) | **V1 può cambiare la proposta**: altra lega, condizioni più magre o accettazione di una copertura parziale |
| **TEST** | Non toccato | Profili per TEST solo all'apertura autorizzata |

**Classificazione richiesta dall'incarico:**

| Classe | Elementi |
|---|---|
| Impossibile con post-processing | Intrusività, hardware modificato, catalisi |
| Dati insufficienti | Pareti, ambiente radiativo, porzione di finestra per sonde lente, campo d'impiego |
| Approssimazione da qualificare | Proprietà del gas, inizializzazione, convergenza, \|u\| 3C nel bilancio |

## B.7 Candidata dinamica (famiglia D): stato e minimo approfondimento

**Configurazione candidata.**

- Una sonda fissa a filo fine o a bead nudo, registrata in continuo **durante la prova PIV**.
- Valore associato a ogni campo PIV: T_j(t_k), cioè la lettura grezza o quella compensata.
- Posizione: a valle del campo B-in, per evitare interferenze con la PIV B. In un punto interno al campo A richiederebbe una maschera dei vettori attorno alla sonda (riflessi, scia), da concordare con la 02.

**Che cosa la sostiene:**

- termocoppie di servizio registrate nel tempo durante le prove: VT, bead da 0,762 mm, τ ≈ 1,5 s dal costruttore [DM];
- simultaneità TC–LDA in un pool fire: Waterloo [V] *«Four channels of velocity and temperature data were collected simultaneously … 40,000 independent measurements … at a fixed sampling rate of 125 Hz»*, filo Pt-Pt10Rh da 50 µm, bead di 75–100 µm;
- compensazione digitale in fiamma con LDV: Heitor 1985, Ferrão & Heitor 1998, solo abstract.

**Che cosa manca:**

1. **Simultaneità con la PIV in un combustore:** non trovata. Archer 2005 (UMD, PIV + micro-termocoppia compensata) è noto solo dall'abstract.
2. **τ in situ** per sonde da combustore: mai misurato nei casi letti.
3. **Stato della compensazione nei dati rilasciati.** Waterloo dichiara *«no in situ compensation was applied to the data here, but rather … the temperature data is digitally compensated using several different techniques»* [V]. Non dichiara il metodo né se la rms rilasciata sia compensata.
4. **Effetto della semina e del foglio laser sulla sonda:** solo abstract LDV.
5. **Sopravvivenza di fili fini** a circa 2000 K con semina: VT riporta rotture.

**Che cosa produrrebbe sulla nostra LES.** Il bilancio del §B.5.2 (passi A–E) senza media.

| Sonda | Stima di τ | Esito sulla finestra di 0,5 s |
|---|---|---|
| Bead da 0,3 mm | 70–190 ms | t₀ consuma da metà a tutta la finestra: in gran parte **non rappresentabile** senza preistoria |
| Filo da 50 µm | 10–80 ms | Resta una parte utile della finestra |

**Minimo approfondimento prima di sceglierla.** Nessun filtro arbitrario viene fissato ora.

1. **Testo integrale** di Archer 2005 (DRUM) oppure di Heitor 1985 / Ferrão & Heitor 1998. Servono: diametro del filo, metodo di stima di τ(u, T), distanza fra sonda e volume di misura, rigetti per accrezione.
2. **V4 sui dati TRAIN:** per i punti candidati, τ_eff(t) e frazione di frame validi dopo t₀, per filo da 50 µm e bead da 0,3 mm.
3. **Con la 02:**
   - posizione della sonda rispetto ai campi A e B;
   - eventuale maschera dei vettori PIV;
   - simultaneità fra la frequenza PIV (5 Hz in A) e il campionamento TC.

   Il ritardo di sincronizzazione è [M]; è trascurabile rispetto a τ se i due sistemi condividono il clock [I].
4. **Solo dopo:** decidere fra lettura grezza e lettura compensata. Quest'ultima amplifica il rumore oltre la banda utile [DM §2.3].

## B.8 Verifiche necessarie prima dell'implementazione

| ID | Verifica | Dati | Esito che cambia la proposta |
|---|---|---|---|
| **V1** | Mappe per condizione di T̄_j simulata (forward, R-principale) e frazione di punti candidati con T̄_j > 1900 K | TRAIN, raw, solo punti candidati | Più del 50 % dei punti esclusi in molte condizioni → discutere un'altra lega (tipo B, VT), il solo sottoinsieme magro, o la variante ottica (O) |
| **V2** | Profili radiali medi di vj e vi (solo velocità) per fissare 5–6 quote e il passo | TRAIN | Numero definitivo di punti |
| **V3** | Errore standard della media su 0,5 s (bootstrap a blocchi) ed effetto del blocco escluso | TRAIN | Punti non convergenti marcati |
| **V4** | τ_eff(t), t₀ e finestra utile per punto; sensibilità all'inizializzazione | TRAIN | Punti senza finestra utile; stato della candidata dinamica |
| **V5** | Residuo T_corr − T̄_g per R0, R-principale, R-basso e R-alto; confronto con gli ordini documentati (§B.5.7) | TRAIN | Ambiente radiativo e parametri della correzione |
| **V6** | Lettura diretta di Solero 2017 (biblioteca o host sbloccato): ε, T_w, correlazione di Nu, velocità usata, rms pubblicata, posizioni | Documento | Se diametro, frequenza o metodo differissero da [DS], la sonda principale va ridefinita |
| **V7** | Lettura diretta del PDF TNF HYLON §5.7 (lega, diametri, motivo della lacuna sull'asse) | Documento | Variante V-RRE; regola E2 |
| **V8** | Controllo di `t` e dei duplicati sui frame usati (inventario 01 §9) | TRAIN/VAL | Esclusione o dichiarazione |

V1–V5 sono calcoli CPU leggeri su pochi nodi del raw. Nessuna rete, nessun TEST. Vanno autorizzati separatamente.

## B.9 Registro delle verifiche di questa consegna

| # | Oggetto | Esito | Provenienza |
|---|---|---|---|
| 1 | Vilespy et al. 2026, PDF HAL | Letto §2.1–2.4 e §3.3, Tab. 2 | `https://hal.science/hal-05347258v1/document`, 2 418 526 B, sha256 `0bfa8b90bdad7174f5aa50cb04a7fbc99a382acc703fcb9cc8b53ffd7928598c`; non committato |
| 2 | HYLON, testo verificato (§2.3.2) | *«Gas temperature measurements at the combustion chamber outlet were conducted using a double-bead thermocouple … the Reduced Radiation Error method is used to determine the flow temperature»* | idem |
| 3 | HYLON, T della CRZ | *«the CRZ temperature is deduced from Raman spectroscopy measurements at z = 22.7 and 32.7 mm»* (§3.3); Tab. 2: T_out = 945/1110 K, T_CRZ = 1050/1300 K (A/L) | idem |
| 4 | HYLON, PIV | *«each PIV session starts 30 s after ignition, and ends after 30 s … approximately 200 images … 10 Hz. The windows are subsequently cleaned»*; fori: effetto *«negligible … sufficiently far from the holes»* (§2.3.1) | idem |
| 5 | HYLON, pareti nel paper | Pirometro a due colori Fluke E2RL, tarato contro una TC a contatto; *diverso* dalla LIP dell'archivio TNF [DS] | idem |
| 6 | HYLON, TC in camera | **Non nel paper.** Solo nell'archivio TNF [DS]; `tnfworkshop.org` restituisce CONNECT 403 da questa sessione | curl, 28 nov. |
| 7 | Solero 2017 | **Non raggiungibile**: `re.public.polimi.it` ed `erpublication.org` rifiutati (403 dal proxy; DNS dal fetch web). I dettagli restano [DS] | curl e fetch web, 28 nov. |
| 8 | Waterloo, README MaCFP | Verificati simultaneità, 125 Hz, 40 000 campioni, filo da 50 µm con bead di 75–100 µm, compensazione con *«several different techniques»*, nessuna correzione radiativa o catalitica (*«less than 5%»*). Stato delle rms rilasciate non dichiarato. Solo statistiche rilasciate | `github.com/MaCFP/macfp-db/blob/master/Liquid_Pool_Fires/Waterloo_Methanol/Documentation/README.md`, letto con il fetch web (nessun file salvato) |
| 9 | NIST Pool Fires, README MaCFP | *«The mean gas temperatures (TG) were estimated considering radiative loss and thermal inertia associated with the thermocouples»*; incertezza 5,2 %; tipo S a bead nudo; τ non riportato nel README | `…/NIST_Pool_Fires/Documentation/README.md`, fetch web |
| 10 | Dati LES locali | Assenti in questo container (`data/raw` vuoto): nessun calcolo eseguito | — |

**Host bloccati:** `re.public.polimi.it`, `erpublication.org`, `tnfworkshop.org`, `web.archive.org`. Non ho chiesto di modificare la rete dell'ambiente: la decisione spetta all'utente.

## B.10 Confronto delle evidenze sui punti richiesti

**HYLON.** Paper e archivio vanno distinti.

- Il **paper** [V] usa la sonda a doppio bead **all'uscita** e ricava la T della CRZ dal Raman.
- L'**archivio** [DS] contiene traversate in camera, attraverso una piastra forata, con l'estrapolazione Eq. 4, ±4 mm e ±10 %.
- Per il **montaggio in camera** dipendo dall'agente dataset; per l'uscita ho verificato io.
- Il paper parla di *«multiple and simultaneous diagnostics»* nel novelty statement. Il §2 descrive però procedure distinte: PIV in sessioni dedicate, Raman a KAUST, TC all'uscita. La simultaneità TC–PIV **non** è documentata.
- Ruolo nella proposta: modello di **layout, esclusioni e forma del dato**, non di parametri della sonda.

**Solero 2017.** I dettagli della sonda principale (tipo R, 0,3 mm, 500 Hz, 10 s, correzione con h da PIV/LDA) **non sono verificati da me**. Sono la dipendenza più forte della proposta (V6). Se la verifica fallisse, il ripiego coerente è:

- **Delft JHC**: S con guaina di 3 mm, parametri della correzione quasi completi, ma modello concentrato non validato per una guaina;
- oppure la **variante a doppio bead**.

**NIST.** TG e TG_RMS sono uscite di modello [V]. **Non** le uso per qualificare la catena del §B.5. Uso solo:

- la forma del bilancio;
- l'ordine di τ per fili fini;
- la conclusione qualitativa che l'inerzia sposta poco la media e attenua la rms [DM].

**Scarti TC–Raman di HYLON.** 13 punti su 16 sono compatibili con supporto e barre. 3 punti della CRZ eccedono, con cause non isolate: campagne e laboratori diversi, accesso, Eq. 4, catalisi, definizione di media [DS].

- Non li attribuisco alla sola intrusività.
- Non li uso come ampiezza di un errore da generare.
- Indicano che nella CRZ una sonda può essere **molto** più lontana dall'ottica di quanto dica la sua barra.

**Waterloo.** Va letto su tre piani distinti:

| Piano | Stato |
|---|---|
| Simultaneità delle acquisizioni | Verificata |
| Dati rilasciati | Solo statistiche |
| Compensazione | Applicata alle elaborazioni, metodo non dichiarato; stato delle rms non dichiarato |

È un sostegno alla **fattibilità pratica** della simultaneità TC–velocimetria. Non dà parametri trasferibili a un combustore.

## B.11 Che cosa resta aperto (sintesi)

| Livello | Elementi |
|---|---|
| **Sufficientemente documentati** | Famiglia P come pratica; forma del bilancio diretto (NIST/FDS) e inverso (Delft, PoliMi [DS]); proprietà del Pt ed ε(T); forma del dato pubblicato; separazione dalla PIV; regola di layout (piano, direzione, quote, passo) |
| **Da verificare in modo mirato** | Sonda principale (V6); campo d'impiego (V1); ambiente radiativo (V5); convergenza (V3); finestra utile (V4); TC in camera HYLON (V7) |
| **Da decidere con Enrico** | §A.7, punti 1–5 |
| **Dipendenti dalla 02** | §A.8 |
| **Non rappresentabili** | Intrusività, hardware modificato, catalisi, deposito di semina |
