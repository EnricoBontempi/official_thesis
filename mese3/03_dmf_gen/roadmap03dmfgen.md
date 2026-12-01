# Roadmap 03 — Valutazione di DMF-Gen

**Stato al 1 dicembre 2026:** roadmap approvata da Enrico nella chat della missione 03; pubblicazione del piano, nessuna fase operativa avviata con questa consegna. I prompt dei singoli incarichi saranno preparati successivamente, nella stessa chat.

**Aggiornamento al 1 dicembre 2026:** Fase 1 consegnata, in attesa di discussione: prima versione del report progressivo [analisi02_dmfgen.md](analisi02_dmfgen.md) (branch `mission03/dmfgen-analysis`). La Fase 2 non è avviata.

**Aggiornamento al 1 dicembre 2026 (Fase 2):** passaggio alla Fase 2 autorizzato dall'incarico del coordinatore per l'agente 2 (analisi matematica e tecnica di DMF-Gen, U-Net e GLU sul problema 02), sulla base della consegna Fase 1 `552b71d`. **Fase 2 consegnata, in attesa di discussione:** Parti 3–4 e registro delle correzioni alla Fase 1 in [analisi02_dmfgen.md](analisi02_dmfgen.md), stesso branch. Solo lettura e documentazione; nessun training, inferenza, benchmark o accesso al cluster. Fase 3 e successive non avviate.

**Sequenza approvata:** capire il problema 02 → studiare matematica e codice → completare il giudizio con i risultati 02 → analizzare il problema e i risultati 04 → decidere se e dove provare DMF-Gen → soltanto allora progettare gli eventuali esperimenti.

## 1. Scopo

Capire se DMF-Gen possa offrire un vantaggio concreto rispetto alle implementazioni di U-Net e GLU della tesi nella ricostruzione istantanea della temperatura da osservazioni motivate dalle misure reali.

Valutiamo prima il problema di sola PIV della missione 02. Solo dopo aver completato questa analisi affrontiamo separatamente il problema di fusione termica della missione 04. La decisione sugli eventuali training DMF-Gen viene dopo entrambe le analisi.

Le tre domande restano distinte:

| Asse | Domanda |
| --- | --- |
| Accuratezza | Migliora l'errore e la ricostruzione delle strutture a parità di osservazioni e informazioni disponibili? |
| Incertezza | La distribuzione dei campioni descrive in modo utile e verificabile ciò che le osservazioni lasciano indeterminato? |
| Dati e costo | Quali adattamenti richiede e quanto costano training, inferenza singola e generazione dell'ensemble necessario alla UQ? |

DMF-Gen è un candidato. È ammissibile concludere che non conviene provarlo, che conviene soltanto su uno dei problemi, oppure che servono evidenze ulteriori per decidere.

## 2. Organizzazione e documenti

- **Agente 1:** ricostruisce il problema 02 e i training effettivamente previsti o avviati.
- **Agente 2:** studia matematica e codice dei tre metodi, formula il giudizio preliminare sulla 02 e lo completa quando i risultati sono disponibili.
- Dopo la consegna completa sulla 02, un incarico successivo affronta la 04; assegnazione e prompt vengono discussi nella chat.
- **Agente 3:** prepara la roadmap tecnica soltanto dopo le analisi complete di 02 e 04 e una decisione di Enrico favorevole a un esperimento.
- Preferenza espressa per la revisione: Opus con reasoning high; il modello effettivamente utilizzato deve essere dichiarato nella consegna, senza attribuire un incarico a un modello non usato.
- Ogni fase viene discussa nella chat prima di passare alla successiva. L'approvazione della roadmap non avvia automaticamente agenti, implementazioni o campagne.

Manteniamo **un report progressivo per la 02** e **uno per la 04** nella cartella della missione 03, da creare con i rispettivi incarichi. Il report 02 incorpora prima la ricognizione, poi l'analisi matematica e infine il giudizio sui risultati, preservando la distinzione fra ipotesi iniziali ed evidenze successive. Non creiamo un report concorrente per ogni agente.

Ogni consegna deve avere una parte comprensibile a Enrico e i dettagli tecnici necessari a verificare le conclusioni. Le fonti vengono collegate con branch, commit e percorsi effettivamente letti. I risultati delle altre missioni restano nei loro percorsi canonici.

## 3. Fase 1 — Ricostruire il problema 02

**Dipendenze:** può partire senza attendere i risultati della campagna 02, dopo il relativo incarico.

L'agente 1 deve ricostruire dalle fonti aggiornate:

1. Obiettivo scientifico e motivazione diagnostica della PIV virtuale.
2. Operatore di osservazione: componenti, layout, risoluzione, regioni mancanti, rumore e altre trasformazioni effettivamente previste.
3. Dati, split, normalizzazione, input disponibili alle reti, parametri operativi e target.
4. Matrice dei training: configurazioni, differenze fra run e motivazioni, selezione dei checkpoint e budget dichiarato.
5. Protocollo di valutazione, baseline e domande alle quali gli esperimenti devono rispondere.
6. Stato documentato: deciso, implementato, avviato, concluso, verificato o ancora proposto.

**Consegna:** prima versione del report 02, con descrizione leggibile, contratto del problema e fonti tecniche. Elenco esplicito dei risultati mancanti e di ciò che non è stato verificato. Non è richiesta una nuova campagna né una verifica operativa del cluster.

**Discussione:** controlliamo che la ricostruzione rappresenti il problema che stiamo effettivamente affrontando, prima di affidare l'analisi matematica.

## 4. Fase 2 — Matematica e fattibilità preliminare sulla 02

**Dipendenze:** report della fase 1 discusso; paper DMF-Gen fornito da Enrico. Non richiede ancora tutti i risultati 02.

L'agente 2 deve leggere il paper, il codice pubblico DMF-Gen e le implementazioni effettive della tesi. Non basta confrontare architetture generiche chiamate U-Net e GLU.

L'analisi deve chiarire:

- Che cosa viene appreso, condizionato e prodotto da ogni metodo; loss e procedure di inferenza.
- Come sono rappresentate osservazioni, maschere, identità dei canali e parametri operativi.
- Funzionamento del rectified flow: distribuzione sorgente, training, trasporto e campionamento; differenza fra campo fisico e velocità del trasporto generativo.
- Quale distribuzione condizionata sarebbe pertinente al nostro problema e quali target generare; motivazioni e conseguenze delle alternative, senza fissare prematuramente la soluzione.
- Vantaggi plausibili su accuratezza e incertezza, ipotesi necessarie e possibili cause di insuccesso.
- Compatibilità fra paper, codice pubblico e nostro protocollo: loader, split, normalizzazione, operatori PIV, consistenza con misure rumorose e condizionamento.
- Adattamenti e costi attesi, distinguendo stime documentali da misure mai eseguite.
- Quali evidenze cercare nei risultati 02 per confermare o indebolire l'interesse del candidato.

**Consegna:** aggiornamento del report 02 con spiegazione progressiva, confronto matematico e tecnico, ipotesi verificabili e giudizio preliminare. Dichiarare fonti inaccessibili, differenze fra paper e codice e limiti della revisione statica.

**Discussione:** comprendiamo la teoria e le condizioni del possibile vantaggio. Nessuna implementazione o training DMF-Gen.

## 5. Fase 3 — Giudizio completo usando i risultati 02

**Dipendenze:** fase 2 discussa e risultati 02 conclusi e verificati nel perimetro utilizzato. Risultati parziali possono essere descritti come tali, ma non sostituiscono questa consegna.

Integrare nell'analisi:

1. Dove e come funzionano o falliscono U-Net e GLU, includendo accuratezza, struttura, robustezza e costo disponibili.
2. Quali limiti sono documentati e quali possono dipendere da dati, training, capacità o osservazioni.
3. Se esiste un ruolo concreto per DMF-Gen e quale ipotesi sperimentale permetterebbe di valutarlo.
4. Quale confronto minimo servirebbe a verificare quel ruolo e quali dubbi resterebbero.

**Consegna:** valutazione completa per la sola PIV e raccomandazione motivata, aggiornando lo stesso report 02.

**Discussione:** chiudiamo l'analisi della 02 prima di iniziare quella della 04. Una raccomandazione positiva non autorizza ancora training o implementazione.

## 6. Fase 4 — Analisi separata del problema 04

**Dipendenze:** analisi 02 completata e discussa. Per completare il giudizio sulla 04 occorrono anche i suoi risultati verificati.

Ricostruire la definizione effettiva della fusione termica: configurazione PIV ereditata dalla 02, misure termiche aggiunte, posizioni, risposta temporale, incertezza, accesso temporale e procedure di fusione.

La 04 aggiunge informazione termica a velocità già degradate: i limiti delle misure termiche non implicano automaticamente che il problema sia più difficile.

Ripetere l'analisi di utilità di DMF-Gen per questo problema, riutilizzando la teoria già studiata e approfondendo:

- Come cambia l'informazione disponibile e quali ambiguità rimangono.
- Come U-Net e GLU usano le osservazioni termiche e quali limiti mostrano nei risultati.
- Come DMF-Gen potrebbe condizionarsi alle stesse informazioni, rispettando operatori e tempi fisici delle misure.
- Se l'incertezza generativa potrebbe descrivere il valore aggiunto delle misure termiche.
- Quali adattamenti e costi differiscono dal caso 02.

**Consegna:** report progressivo dedicato alla 04, completato con i suoi risultati, e confronto delle opportunità nei due problemi. Separare proposta, esecuzione ed evidenza verificata.

**Discussione:** esaminiamo insieme entrambe le valutazioni prima di decidere gli esperimenti.

## 7. Fase 5 — Decisione e futura roadmap tecnica

**Dipendenze:** consegne complete e discusse per 02 e 04.

Enrico decide se provare DMF-Gen sulla 02, sulla 04, su entrambe o su nessuna. È possibile anche rinviare la decisione per una lacuna esplicita, senza trasformarla in una campagna automatica.

**Soltanto in caso di decisione favorevole**, l'agente 3 legge i due report e il codice aggiornato e prepara il piano tecnico: file e interfacce da adattare, verifica dei dati, condizionamento, loss, campionamento, controlli necessari, profiling, pilot contenuto, budget e confronto scientifico.

Il confronto proposto deve specificare:

- Stessi split, osservazioni, informazioni e target valutati; eventuali target ausiliari e supervisione aggiuntiva vanno dichiarati.
- Accuratezza della stima puntuale ottenuta dai campioni e qualità dei campi generati, senza selezionare il campione migliore usando la verità.
- Valutazione probabilistica con metriche appropriate: CRPS, copertura e ampiezza degli intervalli, relazione dispersione–errore e coerenza spaziale o quantità di interesse concordate.
- Costo del training, latenza e memoria per un campione e per l'ensemble, numero di passi e campioni, condizioni hardware e dipendenza numerica dal campionamento.
- Selezione su dati di sviluppo e valutazione finale coerenti con il protocollo; la VAL già usata per selezione non diventa una conferma indipendente.
- Criteri motivati per fermarsi o proseguire dal pilot, senza imporre ora soglie numeriche non discusse.

**Consegna:** proposta tecnica concreta e revisionabile. La pianificazione viene aggiunta dopo la decisione e discussa prima dell'esecuzione; questa roadmap non autorizza il pilot o una campagna.

## 8. Principi di interpretazione

- La varianza fra campioni di uno stesso modello non è automaticamente incertezza calibrata.
- La variabilità fra seed di training è distinta dalla variabilità condizionata dei campi generati.
- Un errore elevato di U-Net o GLU non prova un'ambiguità fisica irreducibile, né la necessità di un generatore.
- Il tempo artificiale di generazione non è il tempo fisico della fiamma.
- Un miglior CRPS o una correlazione dispersione–errore non dimostrano da soli calibrazione condizionale o affidabilità fuori distribuzione.
- Il vantaggio può riguardare accuratezza, utilità dell'incertezza o entrambi; il costo deve essere esplicitato.
- Il giudizio non deve giustificare a priori l'adozione di DMF-Gen.

## 9. Fonti iniziali e confini

- [Indice delle missioni](../README.md), [README 03](README.md), [roadmap 02](../02_virtual_piv/roadmap02.md), [roadmap 04](../04_thermal_fusion/roadmap04.md).
- [Diario canonico](../../docs/RESEARCH_LOG.md), report scientifici pertinenti in `docs/month2/` e documenti delle missioni 02 e 04.
- Codice, configurazioni e risultati nelle revisioni effettivamente usate dai singoli esperimenti; cercare anche i branch sorgente aggiornati, senza assumere che siano integrati nel branch di questa roadmap.
- Paper DMF-Gen indicato da Linzheng: https://doi.org/10.48550/arXiv.2610.34709 ; la copia allegata da Enrico sarà la fonte di lavoro dichiarata nell'incarico.
- Codice pubblico: https://github.com/cosmos2w/DMF-Gen ; registrare il commit letto.
- `EnricoBontempi/documents_thesis` consultabile per contesto, senza modificarla.

Fino alla decisione finale: letture, analisi e documentazione negli incarichi assegnati. Nessun training, fitting, inferenza scientifica, installazione pesante, modifica del codice o operazione sul cluster autorizzati da questa roadmap.

## 10. Avanzamento

- [x] Struttura della roadmap discussa e approvata da Enrico.
- [ ] Fase 1 — Ricognizione del problema e dei training 02, consegna e discussione. **Consegnata il 1 dicembre 2026, in attesa di discussione:** [analisi02_dmfgen.md](analisi02_dmfgen.md), Parte 1 e Parte 2.
- [ ] Fase 2 — Analisi matematica e fattibilità preliminare 02, consegna e discussione. **Avviata su incarico del 1 dicembre 2026; consegnata il 1 dicembre 2026, in attesa di discussione:** [analisi02_dmfgen.md](analisi02_dmfgen.md), Parti 3 e 4.
- [ ] Fase 3 — Giudizio completo sui risultati 02, consegna e discussione.
- [ ] Fase 4 — Analisi e giudizio completo sulla 04, consegna e discussione.
- [ ] Fase 5 — Decisione con Enrico; eventuale piano tecnico da discutere.
