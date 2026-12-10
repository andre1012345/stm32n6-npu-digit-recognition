# Training - modello, analisi ed esperimenti

## Mappa
| Cartella / file | Cosa fa | Risultato | In tesi |
|---|---|---|---|
| `train_mnist_cnn_2026-12.ipynb` | Addestramento (Colab), soglia 0,75, export ONNX + calibrazione | `model_2026-12_adjusted/` | cap. 4 |
| `post_training_quantization.ipynb` | Quantizzazione int8 con ONNX Runtime, float vs int8 sul test set | `model_2026-12_adjusted/*_int8.onnx` | 4.2, 5.2 |
| `data_audit.ipynb` | Analisi dei dati prima dell'addestramento | - | cap. 4 |
| `stedgeai/` | Compilazione per la NPU (`generate_model.bat`, ST Edge AI 4.0 locale) | `stedgeai/out/` -> `../Model/` | 3.2, 4.3 |
| `board_analysis.ipynb` | Analisi dei log della scheda per la tesi. **Congelato**: e' la prova dei numeri gia' scritti | - | 5.3-5.6 |
| `thesis_figures/camera_figures.py` | Figure 5.4 e 5.6 (esiti e confidenza dei test camera) | `../../thesis/figures/` | 5.6 |
| `A1_cpu/` | **A1**: stessa rete sulla sola CPU (progetto ST CM55_Validation) | `A1_cpu/RISULTATI.md` | 5.3, 5.4 |
| `B1_shadow_test/` | **B1**: stress test delle ombre (`run.py`) | `B1_shadow_test/RISULTATI.md` | da scrivere |
| `lib/` | Codice comune agli esperimenti (vedi sotto) | - | - |
| `archive/` | Notebook e modelli di giugno e ottobre (storici) | - | - |

## lib/ - scritto una volta, importato dagli esperimenti
| Modulo | Contenuto |
|---|---|
| `config.py` | percorsi, modello int8, soglia 0,75, nomi dei log dei test camera |
| `logs.py` | lettura dei log della scheda (FRM, LBL, RAW, INP, benchmark) e delle 500 immagini di `mnist_test.h` |
| `network.py` | rete int8 sul PC, esecuzione di riferimento (= CPU della scheda) |
| `preprocess.py` | pre-processing modo 1 del firmware in Python (verificato in B1) |
| `shadows.py` | ombre sintetiche per il test (non usarlo per l'addestramento) |

## Esperimenti (piano del 10/12/2026)
- **A** - cosa costa e cosa compra la NPU: A1 CPU vs NPU (fatto), A2 stima dell'energia, A3 misura dell'energia.
- **B** - l'anello debole: B1 stress test delle ombre (fatto), B2 rumore gaussiano, B3 ombre nell'addestramento,
  B4 addestramento dell'ultimo layer sulla scheda.
Ogni modello nuovo si misura con: test set MNIST (PC), 500 immagini (scheda), B1 (PC), test camera (scheda).

## Catena del modello
| Passo | Strumento | Input -> Output |
|---|---|---|
| 1. Addestramento | Colab, `train_mnist_cnn_2026-12.ipynb` | MNIST -> `model_2026-12_adjusted/` |
| 2. Quantizzazione int8 per canale | ONNX Runtime, `post_training_quantization.ipynb` | ONNX float -> ONNX int8 (QDQ) |
| 3. Compilazione per la NPU | ST Edge AI Core 4.0 locale, `stedgeai/generate_model.bat` | ONNX int8 -> `stedgeai/out/` |
| 4. Integrazione | copia manuale | `stedgeai/out/*` -> `../Model/` |

La compilazione e' locale perche' il runtime NPU nel progetto (`Middlewares/stedgeai-lib`) e' la versione 4.0 e il
codice generato deve corrispondere. `stedgeai/ws/` e `A1_cpu/ws/` sono cartelle temporanee, escluse da git.

## Augmentation
| | rotazione | shear | traslazione | zoom |
|---|---|---|---|---|
| `previous` (giugno/ottobre) | ±15° | 10° | ±10 % | ±15 % |
| `adjusted` (corrente) | ±15° | 10° | ±5 % | solo rimpicciolimento fino a 15 % |

Motivo (`data_audit.ipynb`, sezione 5): con `previous` il 33 % delle cifre tocca il bordo; con `adjusted` il 3,3 %.
