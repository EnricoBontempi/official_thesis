# PIV virtuale

**Stato al 4 dicembre 2026 (America/New_York): prima campagna completata, consolidata e revisionata.** Il modello virtuale di osservazione PIV v1.1 è implementato e qualificato; sono conclusi i 35 training principali e le valutazioni best/last, incluse le integrazioni T7 su E0 e U4/U6. Sono disponibili il [rapporto consolidato](risultati_consolidati.md) e l'[indice del pacchetto definitivo](../../results/piv/consolidated_package/package/INDEX.md). La [verifica finale indipendente](https://github.com/EnricoBontempi/official_thesis/blob/6e2658dff8ee8628a60db13c1bd0b2af32a4cdef/mese3/02_virtual_piv/chiusura_consolidamento_neon.md) ha confermato le correzioni numeriche, di provenienza, accounting e figure; le rettifiche testuali residue sono recepite nel rapporto.

I risultati sono di sviluppo su `VAL123` e `seen220`, con T LES come riferimento. **TEST resta chiuso; i training condizionati T8–T11 non sono stati eseguiti e richiedono una decisione successiva.** Restano dichiarati i limiti su orientamento, risoluzione LES e rigetti non calibrati in fiamma. La chiusura riguarda questa campagna e il suo modello PIV documentato, senza validazione sperimentale della T.

---

**Qui costruiamo e studiamo il problema di ricostruzione da osservazioni di velocità motivate dalla PIV.**

L’ordine è:

1. Leggere Sciacchitano e cercare letteratura e dati sperimentali pertinenti.
2. Identificare disposizione dei vettori, risoluzione spaziale, zone mancanti e incertezza.
3. Proporre un modello virtuale realizzabile con i nostri dati, con parametri documentati e ipotesi separati.
4. Discutere e fissare quel modello di misura.
5. Valutare U-Net e GLU esistenti; poi decidere gli eventuali retraining necessari.

**Consegna finale:** un esperimento di ricostruzione legato a un accesso sperimentale preciso. Non soltanto altre intensità di rumore scelte arbitrariamente.

---

**Cronologia — stato al 25 novembre 2026:** [roadmap 02](roadmap02.md) pubblicata; step 1 completato e approvato da Enrico dopo il confronto delle tre letture di Sciacchitano. Consegna: [scheda critica integrata](step1_sciacchitano.md). Prossimo passo: preparare i prompt dei due scout dello step 2 nella chat di missione. Nessuno scouting o esperimento avviato da questo aggiornamento. Per contesto e coordinamento: [indice delle missioni](../README.md).

---

**Aggiornamento del 27 novembre 2026 (esecuzione, branch `mission02/piv-execution`):** Fase 1 della [roadmap tecnica](roadmap_tecnica_piv.md) completata fino alla revisione R1 (F1.1–F1.3): [report R1](fase1_report_R1.md), [nota di orientamento](orientation_note.md), artefatti in [results/piv/phase1/](../../results/piv/phase1/INDEX.md). Nessun training né inferenza; Fase 2 in attesa delle decisioni di R1.

**Revisione R1 chiusa (27 novembre 2026):** [decisione_R1.md](decisione_R1.md). Roadmap tecnica aggiornata (§0). Sonnet può eseguire la Fase 2 da F2.0 a F2.6; F2.7 e Fase 3 solo dopo R2.

**Aggiornamento del 28 novembre 2026 (esecuzione, branch `mission02/piv-execution`):** R1 chiusa ([decisione_R1.md](decisione_R1.md)); Fase 2 completata fino alla revisione R2 (F2.0–F2.6): [report R2](fase2_report_R2.md), specifica congelata `configs/observations/piv_observation_spec_v1.yaml`, artefatti in [results/piv/phase2/](../../results/piv/phase2/INDEX.md). Nessun training né inferenza neurale; F2.7 e Fase 3 in attesa di R2.

**Revisione R2 chiusa (28 novembre 2026):** [decisione_R2.md](decisione_R2.md). Specifica v1.1 additiva (SENS-TAIL, sostituzione 5×5); F2.7 autorizzata subito; Fase 3 dopo F2.8–F2.9 e il controllo dell'hash fra macchine.
