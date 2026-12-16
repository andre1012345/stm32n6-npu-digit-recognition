# Log della scheda (porta seriale, PuTTY)

Ogni test della tesi e' un file qui. I log non usati per nessun risultato sono in `discarded/`, ciascuno con il motivo
(`discarded/README.md`); i log di ottobre, prima della tesi, sono in `2026-10_pre-thesis/`. Nessun log viene cancellato.
Formato delle righe: `Training/scripts/lib/logs.py` e Sezione 5.1 della tesi. Nuovi log: `start_log.bat <nome>`.

| Log | Cosa contiene | Dove si usa |
|---|---|---|
| `2026-12-02_bench_model2026-12.log` | benchmark delle 500 immagini MNIST sulla scheda, solo i totali (la versione completa e' il file sotto) | - |
| `2026-12-02_bench_model2026-12_allpred.log` | lo stesso benchmark con la predizione di ogni immagine (`[PRED]`, `[MISS]`) | Sez. 6.2, 6.4; `thesis_statistics.py`, `lib/config.py` (BENCH_LOG) |
| `2026-12-02_paper_pilot.log` | prima prova pilota con la camera, vecchio formato di log | nessuna (sviluppo) |
| `2026-12-03_paper_1.log`, `2026-12-03_paper_2_closer.log`, `2026-12-03_paper_exploratory_*.log` | prove camera del 03/12 (prima del protocollo definitivo) | non usati nella tesi (decisione: omessi) |
| `2026-12-04_daylight_exploratory*.log` | prove di posizionamento prima del test con la luce naturale | nessuna |
| `2026-12-04_paper_3_daylight.log` | test camera, luce naturale | Sez. 6.5, 7.1 |
| `2026-12-04_paper_4_lamp.log` | test camera, luce del soffitto | Sez. 5.1 (estratto), 6.5, 7.1 |
| `2026-12-04_paper_5_shadow.log` | test camera, lampada con ombra | Fig. 1.1, Sez. 6.5, 7.1 |
| `2026-12-04_timing_nodump.log` | tempi delle fasi su 1500 frame, dump spenti | Sez. 6.3 |
| `2026-12-11_B3_2_ceiling.log`, `2026-12-11_B3_3_shadow.log` | nuova sessione con il modello shadow-trained | Sez. 7.2; `board_test.py` |
| `2026-12-15_B4_0_startcheck.log` | B4: benchmark prima di qualsiasi aggiornamento (`BEN,491,500,18,0`) | Sez. 7.3 |
| `2026-12-15_B4_session_3.log` | B4: prova pilota (solo fase 1) | nessuna (pilota) |
| `2026-12-16_B4_1a_ceiling.log` ... `2026-12-16_B4_3b_shadow.log`, `2026-12-16_B4_3b_bench.log` | B4: la prova, un log per fase (1a, 1b, 2a, 2b, 3a, 3b, benchmark) | Sez. 7.3; `b4_board_results.py` |
