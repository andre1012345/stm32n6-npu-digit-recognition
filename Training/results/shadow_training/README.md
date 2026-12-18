# Addestramento con ombre - modello shadow-trained (B3, 11/12/2026, tesi §7.2)

Notebook: `notebooks/train_shadow.ipynb` (Colab, TF 2.21.0, seed 42, 20 epoche), `EXPERIMENT = 'shadow'`:
immagini MNIST trasformate in finte foto della camera, ombre di addestramento (curve, `scripts/lib/camera_sim.py`) sul 50 %
delle immagini con contrasto 0,05-0,7, poi pre-processing del firmware. Stessa rete, stessa quantizzazione del modello baseline.
Modello: `models/shadow_trained/` (scale di ingresso e uscita 1/255, -128: compatibile col firmware senza modifiche).
Comandi (dalla cartella `scripts/`): stress test `python stress_test.py --model ../models/shadow_trained/model_int8.onnx`;
confronto `python compare_stress_test.py shadow_trained`; sessione camera `python board_test.py <log>`; numeri della §7.2 `python digit_stats.py`.
Sulla scheda: `compile_npu.bat shadow_trained`, `install_model.bat shadow_trained`, build in CubeIDE, `flash.ps1 -Weights`.

## Test set MNIST, 10 000 immagini, int8 (dal notebook)
| ingresso | baseline | shadow-trained | solo baseline giusta / solo shadow-trained giusta | McNemar |
|---|---|---|---|---|
| MNIST diretto (come il benchmark della scheda) | 98,21 % | 97,99 % | 124 / 102 | p = 0,16 |
| finta camera, senza ombra | 97,02 % | 98,27 % | 95 / 220 | p < 1e-11 |

## Frame reali della camera (04/12), stessa pipeline al PC
| test | baseline: giuste / astenute / sbagliate | shadow-trained: giuste / astenute / sbagliate |
|---|---|---|
| luce naturale, 58 frame | 58 / 0 / 0 | 50 / 8 / 0 |
| luce a soffitto, 54 frame | 54 / 0 / 0 | 49 / 5 / 0 |
| ombra della scheda, 65 frame | 22 / 21 / 22 | **41 / 24 / 0** |
| foglio bianco con ombra, 6 frame | risposta su 6/6 | **risposta su 0/6** |

Con luce uniforme le perdite sono tutte sul "7" (letto "1" con confidenza bassa: astensione) e su due "1".

## Stress test (bordo netto)
Fogli bianchi con risposta: da ~76 % a ~50 % ad alto contrasto. Cifre riconosciute: da 88 % senza ombra (baseline 100 %)
a 36 % a contrasto 0,6 (baseline 23 %). Figura: `compare_baseline_vs_shadow_trained.png`.

## Lettura
- Con l'ombra reale: nessuna risposta sbagliata, foglio bianco mai letto come cifra, cifre giuste da 22 a 41 su 65.
- Prezzo: con luce uniforme il "7" non viene piu' riconosciuto (astensione, non errore). Ipotesi: la barra
  orizzontale del 7 somiglia a un bordo d'ombra, che la rete ha imparato a ignorare. Da verificare.
- Attenzione: i frame reali usati qui sono gli stessi dei test di tesi; scegliere i modelli guardando questi numeri
  li trasforma da test a dati di scelta. La verifica finale va fatta con nuovi test camera sulla scheda.

## Perche' si perde il "7" (11/12, analisi sui frame del 04/12)
- Sui "7" di MNIST il modello va bene (46-47/49 sulle 500 immagini del benchmark, come il baseline): il problema e' il "7"
  reale della camera (p(7) mediana 0,26, p(1) 0,47; modello baseline: p(7) 0,98).
- Cifre reali vs MNIST dopo il pre-processing (mediane): altezza 19 vs 22 px, larghezza 10 vs 16 px,
  spessore del tratto 2,0 vs 2,8 px (definizione non salvata; rifatto l'11/12 con `digit_stats.py`: 1,2 vs 2,1 px, stessa conclusione). Le cifre reali sono piu' sottili, un po' piu' piccole e piu' strette (stampatello).
- Ipotesi: la rete ha imparato a ignorare le linee sottili e dritte (i bordi d'ombra dopo il pre-processing);
  la barra sottile del "7" reale viene scartata.
- Assottigliare le cifre in addestramento e' stato valutato e rinviato: rischia di spezzare i tratti a 32x32,
  di rendere cifre e bordi d'ombra indistinguibili (perdendo il guadagno sulle ombre), corregge solo lo spessore
  e adatterebbe la rete a un solo scrittore.

## Decisione (11/12): provare il modello shadow-trained cosi' com'e' sulla scheda, in una sessione nuova

Protocollo fissato PRIMA del test:
- stesse tre condizioni dei test del 04/12 (luce naturale; luce a soffitto con finestra schermata; lampada da scrivania
  bassa e di lato, con l'ombra della scheda), stessi fogli, stessa procedura (tasti per le etichette, foglio bianco,
  6 frame scartati ai bordi), dump RAW/INP attivi;
- confronto col modello baseline sugli STESSI frame: i RAW della nuova sessione ripassati al PC con il modello
  baseline (pipeline Python verificata: stessa cifra 191/195);
- si riporta tutto: cifre riconosciute, frame giusti/astenuti/sbagliati, foglio bianco, il "7" con luce uniforme;
- criteri: con l'ombra, foglio bianco senza risposta e meno risposte sbagliate del modello baseline;
  con luce uniforme, quante cifre si perdono (atteso: il "7").

## Sessione sulla scheda dell'11/12 - nota fissata PRIMA dell'analisi
- Log `Doc/logs/2026-12-11_B3_2_ceiling.log` (luce a soffitto; contrasto del foglio bianco 0,10 misurato dai RAW,
  coerente con luce uniforme). Ordine delle cifre: 9 4 2 0 8 6 5 1 7 3, poi foglio bianco.
- Errore di procedura dichiarato dal tester prima dell'analisi: dopo l'"1" il tasto `x` e' stato premuto con qualche
  secondo di ritardo, mentre veniva messo il "7" (intervallo dell'"1": 268 frame, gli altri 134-209).
  Regola: l'intervallo dell'"1" si taglia alla lunghezza mediana degli altri nove intervalli di cifre della stessa
  prova (oltre ai 6 frame scartati ai bordi). Si riporta anche il risultato senza taglio.
- Prove precedenti della serata scartate senza analisi: `Doc/logs/discarded/README.md`.

## Risultati della sessione dell'11/12 (`python board_test.py <log>`)

Luce a soffitto (`2026-12-11_B3_2_ceiling.log`, intervallo dell'"1" tagliato come dichiarato):
| | shadow-trained, scheda (tutti i frame) | shadow-trained, PC (65 frame con dump) | baseline, PC (stessi 65 frame) |
|---|---|---|---|
| cifre riconosciute | 9/10 (perso il 7) | 9/10 | 8/10 (persi 0 e 1) |
| frame sbagliati | 0 / 1551 | 0 | 0 |
| foglio bianco con risposta | 0/139 | 0/5 | 0/5 |
Senza taglio dell'"1": scheda 8/10.

Ombra (`2026-12-11_B3_3_shadow.log`):
| | shadow-trained, scheda | shadow-trained, PC (86 frame) | baseline, PC (stessi 86 frame) |
|---|---|---|---|
| cifre riconosciute | 7/10 (persi 0, 1, 7) | 6/10 | 5/10 |
| frame sbagliati | 10 / 2024 | 1 / 76 | 5 / 76 |
| foglio bianco con risposta | 22/250 (come 1, 2) | 0/10 | 1/10 (come 7) |
- Ombra statica (3 7 1 7 5): shadow-trained 2/4 cifre (3, 5), baseline 2/4 (7, 5).
- Ombra variabile (6 8 0 2 4 9), esplorativa: shadow-trained 5/6, baseline 3/6 (il 6 letto 8 dal baseline su 4/8 frame).
- Lo shadow-trained perde 1 e 7 (astensione) anche con l'ombra: coerente con l'ipotesi dei tratti sottili e dritti.
- Lo 0 e' perso da entrambi i modelli in questa sessione.
- Ombra piu' debole e di forma diversa da quella del 04/12 (contrasto ~0,43 contro ~0,6): il modello baseline
  oggi sbaglia il foglio bianco solo su 1/10 frame con dump, contro 159/159 il 04/12.
Cautele: confronto al PC su pochi frame per cifra (5-13); un solo foglio per cifra; un solo scrittore.

## Revisione di Gemini della §5.8 (ora §7.2) (11/12) - verifiche con `python digit_stats.py`
- Frame persi senza ombra (stress test a contrasto 0 = frame a luce uniforme del 04/12): 13 su 112, cioe' 11/11 del "7" e 2/14 dell'"1".
- Range di addestramento: carta 129-148 e inchiostro 34-48 % della carta misurati sui dump, dentro i range 110-200 e 25-55 %.
- Foglio bianco con ombra: dei 22 frame con risposta sulla scheda solo 1 ha il dump (frame 26819). Su quel frame la pipeline
  Python da' "2" a 0,64 (sotto soglia); l'input registrato dalla scheda da' 0,875, come la scheda. Causa: luminanza arrotondata nel RAW.
- Respinto: "la 5.6 usava luce naturale e lampada come luce uniforme" (falso: luce naturale e luce a soffitto).

## Deviazione dal protocollo (decisa l'11/12 sera, PRIMA di eseguire la prova)
La prova con luce naturale (`B3_1_daylight`) NON viene fatta per questo modello. Motivo: nella §6.5 luce naturale e luce a
soffitto danno lo stesso risultato (entrambe uniformi), e il costo del modello con luce uniforme e' gia' misurato due volte
(sessione nuova a soffitto: perso il 7; frame a luce naturale del 04/12 al PC: 7 perso su 11/11 frame). La luce naturale
sara' inclusa nella prova del modello successivo (correzione di 7 e 1), nelle tre condizioni.
