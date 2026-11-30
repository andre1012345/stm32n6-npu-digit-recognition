# Training — dal modello Keras al codice per la NPU

Ogni passo produce file salvati in questa cartella.

## Cartella
| Percorso | Contenuto |
|---|---|
| `data_audit.ipynb` | Analisi dei dati prima del training: bilanciamento, validation, benchmark, resize, cornice firmware, augmentation, calibrazione, immagini PC vs scheda. Giustifica le scelte del notebook di training. |
| `train_mnist_cnn_2026-12.ipynb` | Training corrente (seed 42, 20 epoche reali da 422 batch, augmentation `adjusted`), decisioni su validation (soglia 0.75, cornice 3 px), test finale, export ONNX + calibrazione. |
| `model_2026-12_adjusted/` | Output del training: `.keras`, `.onnx` float, `mnist_calib.npz`, `metrics.json`, `float_pred_first500.npy`, `training_curves.png`. |
| `stedgeai/` | Compilazione locale per la NPU (`generate_model.bat`, `neuralart.json`). |
| `archive/2026-06/` | Notebook originale di giugno (modello in `../Model/archive_2026-06/`). |
| `archive/2026-10/` | Notebook e modello di ottobre (bug delle epoche: ~10 epoche effettive). Modello attualmente sulla scheda. |

## Catena
| Passo | Strumento | Input → Output |
|---|---|---|
| 1. Training | Google Colab, `train_mnist_cnn_2026-12.ipynb` | MNIST → `model_2026-12_adjusted/` |
| 2. Quantizzazione int8 per-canale | ST Edge AI Developer Cloud (calibrazione con `mnist_calib.npz`) | `.onnx` float → `.onnx` quantizzato (da salvare in `model_2026-12_adjusted/`) |
| 3. Compilazione per la NPU | ST Edge AI Core 4.0 locale, `stedgeai/generate_model.bat` | ONNX quantizzato → `stedgeai/out/` (codice C + pesi + report) |
| 4. Integrazione | copia manuale | `stedgeai/out/*` → `../Model/` (`.raw` rinominato `network_atonbuf.xSPI2.bin`) |

Nota: `generate_model.bat` punta ancora al modello di ottobre in `archive/2026-10/`; va aggiornato dopo il passo 2.

Perché il passo 3 è in locale: il runtime NPU nel progetto (`Middlewares/stedgeai-lib`) è la versione 4.0
(ll_aton 1.1.3) e il codice generato deve corrispondere esattamente; la Developer Cloud usa ormai la 4.1.

## Augmentation
| | rotazione | shear | traslazione | zoom |
|---|---|---|---|---|
| `previous` (giugno/ottobre) | ±15° | 10° | ±10 % | ±15 % |
| `adjusted` (corrente) | ±15° | 10° | ±5 % | solo rimpicciolimento fino a 15 % |

Motivo (vedi `data_audit.ipynb`, sezione 5): con `previous` il 33 % delle cifre tocca il bordo; con `adjusted` il 3.3 %.

`stedgeai/ws/` è una cartella temporanea di STEdgeAI, rigenerata dallo script, esclusa da git.
