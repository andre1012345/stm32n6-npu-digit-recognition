# B1 - Stress test delle ombre (10/12/2026)

Domanda: quanto deve essere scura un'ombra perche' la rete veda una cifra che non c'e', o perda una cifra vera?

Eseguire: `python Training/scripts/stress_test.py` (circa 40 s; servono numpy, onnxruntime, matplotlib).
Per un altro modello: `python stress_test.py --model ../models/shadow_trained/model_int8.onnx` (file `*_shadow_trained`).
Produce `results_stress.csv` e `stress_curves.png`.

## Metodo
1. **Verifica del pre-processing Python** (`scripts/lib/preprocess.py`) sulla scheda: le immagini RAW dei tre test camera
   del 04/12, passate dal Python, confrontate con l'input della rete registrato dalla scheda (INP), 195 frame:
   differenza media mediana 0,105/255; stessa cifra 191/195; stessa decisione con la soglia 190/195.
   Non al bit perche' il dump RAW e' luminanza intera troncata, mentre il firmware usa valori float da RGB.
2. **Immagini di partenza**: frame reali dei test con luce uniforme (luce naturale + soffitto): 12 fogli bianchi, 112 cifre.
3. **Ombre sintetiche** (`scripts/lib/shadows.py`): luminanza x (1 - c x maschera); 132 forme (bordo dritto, angolo, banda;
   vari orientamenti e posizioni); bordo netto, sfumato 2 px o 4 px; contrasto c da 0 a 0,70.
   Fogli bianchi: tutte le forme. Cifre: 20 forme casuali per frame e per cella (seed 2026).
4. **Rete**: int8, ONNX Runtime di riferimento (`scripts/lib/network.py`) = cio' che calcola la CPU della scheda (vedi `cpu_vs_npu/`);
   stessa cifra della NPU. Risposta se probabilita' massima >= 0,75.

## Risultati (bordo netto, tutte le forme)
| contrasto | fogli bianchi con risposta | cifre riconosciute |
|---|---|---|
| <= 0,15 | 0 % | >= 98,4 % |
| 0,20 | 5,6 % | 96,0 % |
| 0,25 | 22,3 % | 86,4 % |
| 0,30 | 48,2 % | 67,5 % |
| 0,40 | 76,1 % | 44,5 % |
| 0,60 | 76,2 % | 22,9 % |

- Il sistema regge fino a contrasto ~0,15-0,20; oltre, i fogli bianchi diventano cifre e le cifre si perdono.
- Bordi sfumati ritardano il guasto (a 0,30: 48 % netto, 32 % 2 px, 27 % 4 px), ad alto contrasto convergono (~75 %).
- Ombra reale della lampada: contrasto ~0,6 (luminanza ~175 fuori, ~66-75 dentro), bordo ~2-3 px: piena zona di guasto.
  Con luce uniforme la vignettatura vale ~0,09: sotto la soglia.
- Bordo dritto -> quasi sempre "1"; angolo -> "7" o "1".
- Controllo: il test reale con l'ombra nella stessa pipeline da' foglio bianco con risposta 6/6 e cifre corrette
  22/65 (34 %; sulla scheda 35 % dei frame).
- Limite: i 12 fogli bianchi sono quasi identici (scena statica); la varieta' viene dalle forme.
