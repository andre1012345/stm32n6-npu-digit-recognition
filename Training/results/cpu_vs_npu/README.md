# Passo 1 - Bypass della NPU (10/12/2026)

Stesso modello int8 (baseline, `models/baseline/`) compilato con ST Edge AI 4.0 per la sola CPU
(Cortex-M55 @ 800 MHz, progetto ufficiale ST CM55_Validation, c-api legacy, pesi in flash esterna
a 0x71000000, attivazioni in RAM interna) e validato sulla scheda con le 500 immagini del benchmark
(`val_500.npz`, le stesse di mnist_test.h). Log: log_1..3, report: out/network_validate_report.txt,
uscite: out/network_val_io.npz.

| | CPU (questa prova) | NPU (benchmark 02/12) |
|---|---|---|
| Corrette su 500 | 492 | 492 |
| Tempo di inferenza | **2,790 ms** (min 2,757, max 2,842; validazione non strumentata, --io-only, log_4) | 0,118 ms (DWT nel firmware) |
| Tempo, validazione strumentata per layer | 2,707 ms (2,551-2,885) | - |
| Cicli CPU (io-only) | 2.231.631 (0,79 cicli/MAC) | - |
| Pesi | 28.952 B | 28.289 B |
| Attivazioni | 7.844 B (RAM interna) | 7.168 B (npuRAM5) |

Confronto delle uscite (int8, tutte e 10 le classi):
- CPU vs PC di riferimento (ONNX Runtime, ORT_DISABLE_ALL): identiche su 500/500, differenza massima 0.
- CPU vs PC ottimizzato (ORT default): stessa cifra 498/500, uscite identiche solo su 2/500.
- CPU vs NPU: stessa cifra 500/500; probabilita' massima uguale su 354/500, differenza massima 13/255
  (le stesse cifre del confronto NPU vs PC di riferimento).
  Nota (18/12): la rete compilata per la NPU ri-quantizza l'uscita con passo 1/256 (STAI_NETWORK_OUT_1_SCALES),
  la CPU e l'ONNX con 1/255: il confronto sopra mette a paragone due scale diverse. Sulla stessa scala
  (board_analysis.ipynb, sezione 2) NPU e PC di riferimento coincidono su 450/500, differenza massima 13/256.

Lettura: la CPU riproduce al bit l'esecuzione di riferimento; la NPU da' le stesse risposte ma con
piccole differenze di arrotondamento nelle probabilita'. La NPU e' circa 24 volte piu' veloce (2,79 / 0,118 ms; i due tempi sono misurati da
firmware diversi). Anche con la CPU il ciclo resterebbe limitato dalla camera: circa 14,5 fps invece di 15,1.
Anche la validazione io-only da' uscite identiche al riferimento (X-cross 100%, rmse 0).
Riportato in tesi: par. 5.3 (paragrafo "The same network on the CPU"), 5.4, tabella 5.7, 6.1, 6.4, 3.2.
