# Addestramento dell'ultimo strato sulla scheda (B4) - simulazione al PC (14/12/2026)

Script: `scripts/last_layer_sim.py` -> `sim_grid.csv`. Passo di SVILUPPO prima del firmware: tutti i dati usati qui
erano gia' stati usati in precedenza, quindi servono a scegliere i parametri, non a dimostrare un risultato.

## Cosa si simula
- Rete baseline int8 tagliata in due: parte congelata (NPU) immagine -> 64 valori; ultimo strato (CPU, float)
  64 -> 10, inizializzato con i pesi del baseline (650 parametri). Controllo: stessa cifra della rete intera su 500/500.
- Addestramento online, un frame etichettato alla volta (come quando il tester preme il tasto):
  dW = f (p - y), db = p - y, passo `lr`; al massimo `cap` aggiornamenti per foglio.
  Politica `always`: aggiorna su ogni frame; `on_error`: solo quando la rete sbaglia o si astiene.
- Adattamento: frame con dump dei test del 04/12 (luce naturale, soffitto, ombra): 177 frame di cifre, 30 fogli.
  Valutazione: frame con dump della sessione dell'11/12 (soffitto, ombra). MNIST: 500 immagini del benchmark.

## Risultati principali (dump, cifre riconosciute su 10; MNIST su 500)
| | lr | cap | aggiornamenti | MNIST | soffitto 11/12 | ombra 11/12: cifre / frame sbagliati |
|---|---|---|---|---|---|---|
| baseline | - | - | 0 | 492 | 8/10 (persi 0, 1) | 5/10 / 5 su 76 |
| always | 0,003 | 3 | 90 | 479 | 9/10 (perso 7) | 6/10 / 2 su 76 |
| on_error | 0,003 | 3 | 19 | 478 | 9/10 (perso 7) | 6/10 / 2 su 76 |
| always | 0,01 | 3 | 90 | 462 | 8/10 (persi 7, 9) | 7/10 / 2 su 76 |
| always | 0,03 | 1 | 30 | 357 | 5/10 | 5/10 / 16 su 76 |

## Lettura (corretta dopo la revisione di Gemini del 14/12)
1. Fattibile: un passo costa circa 1300 moltiplicazioni; con lr fino a ~0,01 la rete non crolla.
   Con lr >= 0,03 crolla (MNIST da 492 a ~350): le feature arrivano a 9,3, quindi un passo cambia i logit di circa lr*|f|^2.
2. Con luce a soffitto si recuperano 0 e 1 e si perde il 7. Il 7 NON viene letto come 1: la rete si astiene
   (5 frame su 5; p(7) mediana da 0,77 a 0,31). Con il baseline il 7 era riconosciuto su 3 frame su 5, cioe' appena:
   con 5 frame questa perdita e' fragile. (Prima avevo scritto "confine tra 1 e 7": i dati non lo sostengono.)
3. Il foglio bianco peggiora: con l'ombra la rete risponde su 3-4 frame su 10 invece di 1, quasi sempre "1".
   Insegnare l'"1" fa leggere come 1 i bordi dritti dell'ombra (come nello stress test, §5.7).
4. Con l'ombra le risposte sbagliate scendono da 5 a 1-2 su 76 in quasi tutte le impostazioni; le cifre riconosciute
   oscillano tra 4 e 7 su 10 a seconda dell'ordine dei fogli (5 ordini casuali: 4-5/10; ordine di registrazione: 6/10):
   il guadagno di cifre con l'ombra NON e' robusto.
5. MNIST si dimentica poco a lr piccoli (da 492 a 468-490).
6. `on_error` (solo quando sbaglia: il "feedback" del professore) da' gli stessi risultati con circa 5 volte meno aggiornamenti.

## Varianti suggerite da Gemini (on_error, cap 3)
| variante | effetto |
|---|---|
| calcolo in float32 (come la CPU) invece di float64 | nessuna differenza; ora lo script usa float32 |
| foglio bianco addestrato verso "nessuna cifra" (distribuzione uniforme) | foglio bianco con ombra da 4/10 a 3/10; il resto uguale |
| passo normalizzato lr/(|f|^2+1) | molto stabile (MNIST 489-491) ma nessun guadagno in piu' |
| ordine misto dei fogli (5 ordini casuali) | soffitto 8-9/10, ombra 4-5/10: l'ordine conta |
I numeri diagnostici (7, foglio bianco, distanze nelle feature) sono stampati dallo script.

## Limiti
- Pochi dati: 5-13 frame per cifra in valutazione; differenze di una cifra non sono significative.
- I fogli di valutazione sono GLI STESSI fogli fisici dell'adattamento (sessioni diverse, luce diversa):
  la simulazione e' ottimistica. Sulla scheda servono fogli nuovi per la prova.
- L'adattamento include i frame con l'ombra del 04/12; l'ordine delle condizioni cambia il risultato.

## Decisione e protocollo per la prova sulla scheda (fissati il 14/12, PRIMA del firmware e della prova)
Parametri: aggiornamento solo quando la rete sbaglia o si astiene (`on_error`), passo 0,003, al massimo 3 aggiornamenti
per foglio, foglio bianco addestrato verso la distribuzione uniforme (solo quando la rete risponde). Non si cambiano dopo.
Fogli: set A (adattamento, cifre 0-9) e set B (prova, cifre 0-9) scritti apposta, diversi tra loro e dai fogli dei test
precedenti; un foglio bianco. Stesso scrittore, stesso pennarello.
Una sola sessione, stessa luce e distanza, in tre fasi:
1. prova con i pesi del baseline: set B + foglio bianco (luce uniforme, poi ombra);
2. adattamento: set A mostrato una volta con luce uniforme e una volta con l'ombra; il firmware registra ogni aggiornamento;
3. prova con i pesi adattati: set B + foglio bianco (stesse condizioni della fase 1), poi benchmark delle 500 immagini MNIST.
Criteri, fissati ora: si riportano cifre riconosciute, frame sbagliati e foglio bianco, prima e dopo, per ciascuna luce,
e MNIST prima e dopo. Atteso dalla simulazione: meno risposte sbagliate con l'ombra, 0 e 1 recuperati, il foglio bianco
con l'ombra a rischio di essere letto "1", MNIST in calo di poche immagini.

## Controllo del punto di partenza sulla scheda (15/12, prima di qualsiasi addestramento)
Firmware con feature_extractor (64 int8 sulla NPU, scala 0,05525, zp -128) e ultimo layer float sulla CPU con i pesi del baseline.
`BEN,491,500,18,0`: 491/500 corrette, 18 sotto soglia, 0 aggiornamenti.
Atteso dal PC (stesso modello tagliato, uscita quantizzata come sulla NPU, ultimo layer float): 492/500, 18 sotto soglia;
il modello tagliato dà le stesse cifre della rete int8 intera su 500/500.
La differenza di un'immagine viene con ogni probabilità dagli arrotondamenti dei kernel della NPU sulle 64 feature
(Sezione 5.3: la NPU differisce dal riferimento di pochi passi): nella rete intera erano assorbiti dall'uscita int8.
Non blocca la prova; l'immagine non è identificabile perché il benchmark stampa solo il totale.

## Estensione del protocollo: fase 4 (aggiunta il 15/12 alle 19:25, PRIMA della fase 2 e senza aver visto risultati con l'ombra)
Domanda: l'adattamento vale solo per l'ombra usata nella fase 2, o anche per un'ombra diversa?
Fase 3 termina con `b` (benchmark MNIST con i pesi adattati), poi:
4a. pesi adattati, lampada in una posizione DIVERSA (ombra su un'altra parte del riquadro), ferma: set B + foglio bianco;
4b. tasto `r` (pesi del baseline), stessa ombra della 4a: set B + foglio bianco.
Criterio: si confrontano 4a e 4b (stessa ombra, stessi fogli) come le fasi 1 e 3. Risultato riportato come esplorativo
(una sola ombra nuova, un solo scrittore).

## Sessione del 15/12 (log in Doc/logs)
- `2026-12-15_B4_0_startcheck.log`: controllo del punto di partenza (`BEN,491,500,18,0`).
- `discarded/2026-12-15_B4_session_1_aborted.log`: fase 1a interrotta (tasto 6 premuto due volte, 0 e 9 non mostrati).
- `discarded/2026-12-15_B4_session_2_handheld.log`: fase 1a con i fogli tenuti in mano da metà sessione (geometria non fissa).
- `2026-12-15_B4_session_3.log`: PROVA PILOTA, non la prova del protocollo. Fogli fissati alla scatola (aperta con
  start_log.bat); fatta solo la fase 1 (nessun aggiornamento): luce del soffitto 10/10 cifre; con l'ombra si perdono
  l'1 e il 9, il 4 e' al limite. Problemi: B6 mostrato due volte, foglio bianco con l'ombra senza `x` prima del cambio
  di foglio. Interrotta dall'autore alle 19:39; la prova completa (fasi 1-4) si rifa' in una nuova sessione.
- `discarded/2026-12-15_183302.log`: log di prova di PuTTY, prima di impostare il nome.

## Sessione del 16/12 (un log per fase, Doc/logs/2026-12-16_B4_*)
Condizione "ombra": luce del soffitto accesa + lampada da scrivania sul nastro (ombra meno scura che col solo lampada).
Contrasto stimato dal foglio bianco (1 - media del 30 % piu' scuro / media del 30 % piu' chiaro): 1a 0,12; 1b 0,52;
2b 0,50-0,54; 3b 0,43. L'ombra della 3b e' piu' chiara di quella della 1b (probabilmente per la luce del giorno), quindi
il confronto 1b-3b non isola del tutto l'effetto dell'adattamento.
Estensione decisa alle 10:55, dopo aver visto 1b e 3b, PRIMA della fase 4 (va riportata come tale):
4c. dopo la 4b (pesi del baseline gia' ripristinati con `r`), lampada di nuovo sul nastro della fase 1b-3b:
    set B + foglio bianco. Il confronto 3b-4c (stessa posizione, ombra misurata nei due log) controlla l'effetto
    dell'adattamento a parita' di ombra; il confronto 4a-4b fa lo stesso per l'ombra nuova.

Decisione delle 10:58: la fase 4 e l'estensione 4c NON vengono fatte; la sessione si chiude con la fase 3 e il benchmark.
La tapparella era abbassata e la postazione invariata; la differenza di contrasto tra 1b e 3b (sul foglio bianco 0,52
contro 0,43; valori in `board_results.md`) si riporta come variabile misurata, non controllata.
Argomento a supporto, dallo stress test (Sezione 5.7): tra 0,5 e 0,6 il baseline e' nella zona di fallimento, quasi piatta.

### Log validi del 16/12 e risultati
| fase | log | pesi | luce | cifre | frame sbagliati | foglio bianco |
|---|---|---|---|---|---|---|
| 1a | `2026-12-16_B4_1a_ceiling.log` | baseline | soffitto | 10/10 | 2 | 0/138 risposte |
| 1b | `2026-12-16_B4_1b_shadow.log` | baseline | soffitto + lampada | 7/10 (persi 0, 1, 8) | 237 | 144/144 letto "5" |
| 2a | `2026-12-16_B4_2a_adapt_ceiling_2.log` | adattamento set A, 11 aggiornamenti | soffitto | | | |
| 2b | `2026-12-16_B4_2b_adapt_shadow.log` | adattamento set A, 15 aggiornamenti | soffitto + lampada | | | |
| 3a | `2026-12-16_B4_3a_ceiling_2.log` | adattati | soffitto | 10/10 | 0 | 0/156 risposte |
| 3b | `2026-12-16_B4_3b_shadow.log` | adattati | soffitto + lampada | 9/10 (perso 1, astenuto) | 0 | 136/144 letto "1" |
| MNIST | `2026-12-16_B4_3b_bench.log` | adattati | - | `BEN,490,500,22,26` (prima: 491, 18) | | |
Conteggi fatti con `Training/scripts/log_quickcheck.py` (ora `b4_board_results.py`) (6 frame esclusi a ogni estremo; il B7 mostrato due volte nella 3b e'
contato una volta; il tasto `z` nella 1b e il `6` doppio senza frame nella 2b non hanno effetti). Analisi completa: `Training/scripts/b4_board_results.py` -> `board_results.md`, `board_results.csv` e la figura
della tesi `board_training_shadow.png`.
