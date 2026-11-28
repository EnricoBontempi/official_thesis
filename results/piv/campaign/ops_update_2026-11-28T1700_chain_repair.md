# Missione 02 – riparazione della catena operativa (2026-11-28 16:59 EST)

Obiettivo: far terminare in autonomia training → estensioni → valutazioni → audit → post-processing. Nessun parametro scientifico cambiato, nessun TEST/T8–T11, nessun job cancellato (`scancel` non usato; nessun job duplicato eseguibile), checkpoint e risultati intatti. Checkout dei job (`1b3012d`) non toccato.

Snapshot (solo launcher/planner/test, `git diff 1b3012d..HEAD` solo in `scripts/engaging/`, `tests/`, `results/piv/campaign/`, `mese3/`, `s7_launch.py`, `piv_chain_guard.py`; verificato da `s7_plan.py code-identity`):
- `ops_fix1` = `b2749c3` (job 30873485_9, 30873486_[10,11]);
- `ops_fix2` = `f75d586` (tutto il resto). I suoi job registrano in `run_identity.json` lo SHA del codice di training `1b3012d` (`S7_TRAIN_CODE_SHA`), lo SHA dello snapshot sta nel ledger (`training_code_sha`, `git_sha`).

## Stato delle 35 run (16:58)
19 concluse (plateau) · 3 estensione 1000→1200 da completare (T1-s0/s1/s2) · 7 running · 6 in coda · 0 bloccate. Audit a secco in memoria con il manifest aggiornato: plateau 19, incomplete 16, failed 0, nessun problema di SHA.

## I sei controlli richiesti
1. **Estensioni future con la correzione "nessun summary → exit 0".** Le 13 estensioni v1 ancora da partire per run in training (normal 0,1,2,13,15; preempt 0–5,8,17) sono state **sostituite** da job v2 per singola run (`piv_extend.sbatch` v2, `PIV_RUN_ID`, `--dependency=afterok:<elemento di training>`, `--kill-on-invalid-dep`), IDs in `chain_repair_2026-11-28.json`. I vecchi task v1 non sono stati cancellati: dipendono ora da `afterany:<job v2>` e quando partono il summary è già terminale → no-op (non possono estendere né duplicare prima del v2). Le altre estensioni v1 (run a plateau, no-op) non possono decidere "extend". Test: `tests/test_piv_chain_repairs.py` (requeue della stessa estensione continua; adozione; nessun invenzione se il job non ha avviato estensioni).
2. **Training incompleto non sblocca una valutazione.** Ogni valutazione pendente (28) ha ora anche `afterok:<piv_eval_guard>`: job CPU che esce 0 solo se summary = `stopped_early_plateau` oppure `completed` a 1200 epoche, ultimo tentativo del ledger concluso con rc 0, `best.pt`/`last.pt` presenti, epoca di `progress.json` = epoca del summary. Verificato sulle 35 run: 19 terminali, 16 non terminali (le 3 T1, le 7+6 in training, T5-piv-s2 `stopped_wall_time`). Se la guardia fallisce la valutazione viene cancellata da Slurm (`kill-on-invalid-dep`) e l'audit segnala la run incompleta.
3. **Requeue e job sostitutivi.** Le dipendenze puntano a ID di elemento stabili (`<array>_<i>`, job singoli) che restano validi attraverso requeue (BatchFlag non cresce con i requeue; `MaxBatchRequeue=5` non si applica). Verificato: nessuna dipendenza pendente verso job inesistenti o falliti (`dangling deps: []`). Le tre estensioni T1 usano il job di adozione/estensione e restano in `afterok` dalle rispettive valutazioni.
4. **Audit e post-processing.** L'audit 30791494 ha ora `afterany` su: tutte le valutazioni, training/estensioni originali, i 13 job v2, le 28 guardie, 30873485 e 30873486 (43 nuove dipendenze); 30791495 resta `afterany:30791494`. L'audit non parte finché ogni job della catena non è terminato.
5. **`aftercorr`.** Nessun task `aftercorr` con training non finito è rimasto in attesa senza rimpiazzo: i 13 placeholder v1 dipendono ora da `afterany` sul v2, gli 8 no-op già pronti avevano la dipendenza stantia rimossa, T1-s1/s2 ordinati dopo i loro nuovi job. Restano solo dipendenze `afterok` su elementi singoli (la forma che ha sempre funzionato).
6. **Percorso valido per ogni run.** Tabella run → training → estensione → guardia → valutazione → audit in `chain_verification_2026-11-28T1659.txt`. 5 valutazioni completate prima e 2 (T2-s4, T4-s2) avviate senza guardia, ma con run già a plateau (guardia eseguita a posteriori: terminali).

## Altre riparazioni
- **Manifest** (`_ledger/piv_manifest.json`, backup `.bak_*`): `mission00_baseline_csv` = copia in `_ledger/mission00_glu_baseline_absolute_per_model.csv` di `results/nonideal/block2/package/tables/absolute_per_model.csv`, con **sha256 uguale** a quello in `package_manifest.json` (`086b72dc…`), colonne `family,variant,cell,role,rmse_K` e GLU `p_on` `R0` = 3 seed × 2 ruoli (modelli congelati `S7-C149-glu-on-s0..2`, GLU originali con batch 8). Aggiunto `training_git_sha` per run per T1-s0/s1/s2 (`b2749c3`, job fix1) perché l'audit confronta lo SHA di `run_identity.json`.
- **Registro** (`_ledger/campaign_registry.json`, backup): `eval_jobs` compilato (35), stato `submitted+repaired`, sezione `repairs` con tutti i nuovi job. **Ledger** per run: eventi `chain_repair` (append-only).
- Provenienza: bundle `_ledger/ops_fix1.bundle`, `ops_fix2.bundle`; piano eseguito in `chain_repair_2026-11-28.json`.

## Limiti residui (non richiedono azione se tutto procede)
- Se una guardia o un'estensione fallisce, la valutazione corrispondente viene cancellata e non ripartita da sola; l'audit lo segnala (`strict_complete=False`) e servirà un intervento umano.
- Tetto QOS di 4 GPU condiviso da training, estensioni, valutazioni; percorso critico: le 6 run GLU su A (≈5 giorni di orologio, stima in `ops_update_2026-11-28T1645.md`).
- Il limite di 2 h del post-processing e di 2 giorni per le valutazioni T5 non sono stati misurati su dati reali.
- I job fix1 (T1) scrivono `b2749c3` in `run_identity.json` (coperto dall'override per run nel manifest).

## Intervento umano
Nessuno indispensabile per avviare la catena. Facoltativo e consigliato al rientro: controllare `squeue -u bontempi`, `STATUS_REPORT.md` dell'audit e, se serve, cancellare i 13 placeholder v1 (resi innocui) con `scancel`.
