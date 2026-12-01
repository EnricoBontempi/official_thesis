# Migrazione operativa PIV-T5-ideal-glu-s0 (preemptible -> normal), 2026-12-01 ~14:10 EST

Autorizzata da Enrico Bontempi, solo per questa run. Nessun parametro scientifico cambiato; nessun accesso a TEST.

- Prima: array task 30791395_0 (job 30791418, mit_preemptable/mit_general/normal), pending per Priority da ~15h; ledger: ultimo evento `attempt_end` rc=143; `last.pt` epoca 552 (sha256 483d4073...1cd2b... vedi registro), `partial_interrupt.pt` presente e NON usato.
- Codice: snapshot `official_thesis_piv_ops_fix3` = commit 277e388 (solo launcher/test rispetto a 1b3012d, `code-identity` ok); il training continua a dichiarare `training_code_sha=1b3012d`.
- Nuovo job: 31217896_0, mit_normal_gpu, account/QOS mit_amf_advanced_gpu, 6h, wall interno 5.4h, requeue; submesso in HOLD poi rilasciato. Parte da `last.pt` (epoca 552) con `S7_MIGRATE_FROM_JOB=30791418 S7_MIGRATE_RUN_ID=PIV-T5-ideal-glu-s0`; il pianificatore accetta solo se: run uguale, vecchio job ultimo e rc!=0, partizione diversa. Senza queste variabili resta "no overwrite, no adoption".
- Dipendenze: estensione v2 30875461 `afterok:30791395_0` -> `afterok:31217896`; audit 30791494 + `afterany:31217896`; guardia 30875528, valutazione 30791441, placeholder v1 30791396_0 e post-processing 30791495 invariati (dipendono dalla v2/audit). Vecchio task cancellato solo dopo il ricollegamento (`CANCELLED`); task 30791395_1/_2 intatti.
- Registro/assignment/ledger aggiornati (backup in `_migration_backup_*`); tentativi precedenti conservati.
- Stato alla consegna: 31217896_0 PENDING (Priority); la ripartenza effettiva dal checkpoint non è ancora osservata.
