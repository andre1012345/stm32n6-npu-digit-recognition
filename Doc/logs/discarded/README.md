# Log scartati (non usati per nessun risultato)

| File | Motivo |
|---|---|
| `2026-12-11_180655.log` | controllo rapido dopo il flash del modello B3_shadow (righe FRM), non un test |
| `2026-12-11_182212.log` | prova camera con B3_shadow del 11/12 interrotta: fogli instabili, posizionamento non riproducibile. Scartata prima di analizzarla |
| `2026-12-11_183410.log` | seconda prova del 11/12, usata per trovare il posizionamento dei fogli e della camera. Scartata prima di analizzarla |
| `2026-12-11_185059.log` | 41 frame registrati per errore aprendo PuTTY prima della prova con l'ombra; non un test |
| `2026-12-10_172611.log`, `2026-12-10_173720.log`, `2026-12-13_122850.log` | prove libere con la camera (solo righe di tempo, nessuna etichetta); non sono test |
| `2026-12-15_183302.log` | log di prova di PuTTY aperto prima di impostare il nome della sessione B4 |
| `2026-12-15_B4_session_1_aborted.log` | B4, fase 1a interrotta: tasto 6 premuto due volte, 0 e 9 non mostrati; pesi del baseline, nessun aggiornamento |
| `2026-12-15_B4_session_2_handheld.log` | B4, fase 1a ripetuta ma con i fogli tenuti in mano da metà sessione (geometria non fissa, posizione corretta guardando il display) |
| `2026-12-16_B4_2a_falsestart.log` | B4, partenza a vuoto della fase 2a: `t` premuto 4 volte (acceso/spento), nessun foglio etichettato, nessun aggiornamento. Ripetuta in `2026-12-16_B4_2a_adapt_ceiling_2.log` |
| `2026-12-16_B4_3a_setA_by_mistake.log` | B4, fase 3a fatta per errore con il set A (fogli dell'adattamento) invece del set B; addestramento spento, nessun aggiornamento. Ripetuta con il set B in `2026-12-16_B4_3a_ceiling_2.log`. Utile solo come dato esplorativo (rete adattata sui fogli visti) |
| `2026-12-02_153433.log`, `2026-12-02_154749.log`, `2026-12-03_164033.log`, `2026-12-03_173218.log`, `2026-12-03_173818.log`, `2026-12-03_174406.log`, `2026-12-03_174754.log` | copie identiche byte per byte (stesso MD5) dei log con nome: `2026-12-02_bench_model2026-12.log`, `..._allpred.log`, `2026-12-03_paper_1.log`, `..._paper_exploratory_173218/173818/174406.log`, `..._paper_2_closer.log`. Nome originale di PuTTY, tenute per completezza |
| `2026-12-02_165252.log` | registrazione originale completa (stesso orario di inizio) da cui e' stato ricavato `2026-12-02_paper_pilot.log` |
| `2026-12-02_162942.log` | solo righe di avvio della scheda, nessun test |
| `2026-12-02_174649.log`, `2026-12-02_174833.log`, `2026-12-02_175038.log` | prove con la camera del 02/12 nel vecchio formato di log (prima delle righe FRM/LBL), non usate |
| `2026-12-04_113239.log` | breve prova del 04/12 prima del test con la luce naturale (2 etichette), non usata |
| `2026-12-18_camera_build_check.log` | registrato come `bench_scale_fix` ma con la build per la camera (`TEST_MODE 0`): solo righe FRM del foglio bianco, nessun benchmark. Mostra comunque che il firmware con la scala letta dal codice generato compila e gira |
| `2026-12-18_bench_refactor_cache_bug.log` | benchmark del firmware diviso in moduli, prima versione: la cache dell'uscita veniva scartata prima di scrivere in memoria l'input e una parte dell'input andava persa (472/500 invece di 492/500). Corretto l'ordine in `nn.c`; ripetuto in `2026-12-18_bench_refactor_2.log` |
