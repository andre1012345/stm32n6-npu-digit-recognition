# Training - modelli, notebook, script e risultati

```
Training/
├── models/          i modelli: baseline/, shadow_trained/, feature_extractor/ (ognuno con npu/ = codice compilato per la NPU)
├── notebooks/       addestramento, quantizzazione, analisi (Jupyter / Colab)
├── scripts/         script Python e .bat; lib/ = codice comune; st_config/ = file di configurazione ST
├── results/         un README.md per esperimento, con csv, figure e log
└── archive/         notebook e modelli di giugno e ottobre 2026 (storici)
```

## I due modelli
| Modello | Cos'e' | Dove | Tesi |
|---|---|---|---|
| **baseline** | la rete addestrata su MNIST; e' quella in `../Model/` (firmware) | `models/baseline/` | cap. 4, §5.2-5.7 |
| **shadow-trained** | stessa rete, addestrata su immagini con ombre sintetiche | `models/shadow_trained/` | §5.8 |
| feature_extractor | il baseline senza l'ultimo strato (per la NPU) + `last_layer.h` (ultimo strato per la CPU, addestrabile sulla scheda) | `models/feature_extractor/` | B4 |

## Notebook
| File | Cosa fa | Tesi |
|---|---|---|
| `data_audit.ipynb` | analisi dei dati prima dell'addestramento | cap. 4 |
| `train_baseline.ipynb` | addestramento del baseline (Colab), soglia 0,75, export ONNX + calibrazione | cap. 4 |
| `quantize_baseline.ipynb` | quantizzazione int8 con ONNX Runtime, float vs int8 sul test set | 4.2, 5.2 |
| `board_analysis.ipynb` | analisi dei log della scheda. **Congelato**: e' la prova dei numeri gia' scritti | 5.3-5.6 |
| `train_shadow.ipynb` | addestramento con ombre (Colab); `EXPERIMENT` = `shadow`, `noise`, `shadow_blank`, `pipeline` | 5.8 |

## Script (dalla cartella `scripts/`)

**Tutto in un comando:** `python reproduce.py` rigenera tutti i numeri e le figure della tesi e dice se qualcosa e' cambiato (`--full` ricalcola anche lo stress test).

| File | Cosa fa |
|---|---|
| `compile_npu.bat [baseline\|shadow_trained\|feature_extractor]` | compila un modello per la NPU (ST Edge AI Core 4.0 locale) -> `models/<nome>/npu/` |
| `install_model.bat [baseline\|shadow_trained\|feature_extractor]` | copia il modello compilato in `../Model/`; poi build in CubeIDE e `flash.ps1 -Weights` |
| `run_cpu_validation.bat`, `run_cpu_timing.bat` | il baseline sulla sola CPU, senza NPU (progetto ST CM55_Validation) -> `results/cpu_vs_npu/` |
| `stress_test.py [--model ...]` | stress test con ombre sintetiche -> `results/shadow_stress_test/` |
| `compare_stress_test.py shadow_trained` | figura baseline vs shadow-trained nello stress test -> `results/shadow_training/` |
| `board_test.py <log>` | sessione camera: risposte della scheda + stessi frame al PC con entrambi i modelli |
| `digit_stats.py` | numeri della §7.2 (frame persi, luminosita', dimensioni delle cifre) |
| `camera_figures.py` | figure 6.3 e 6.5 della tesi (test camera) -> `../../thesis/figures/` |
| `preprocess_steps.py` | figura 4.9 (i passaggi del pre-processing su due frame reali) -> `../../thesis/figures/` |
| `thesis_statistics.py` | intervalli e test di tutti i confronti della tesi, con autoverifica -> `results/thesis_statistics.md` |
| `b4_board_results.py` | risultati del training dell'ultimo strato sulla scheda (§7.3) -> `results/last_layer_training/board_results.*` e figura 7.3 |
| `log_quickcheck.py <log>` | controllo veloce di un log durante una prova (conteggi per foglio, UPD, BEN); non per i numeri della tesi |
| `make_feature_extractor.py` | divide il baseline: parte per la NPU + ultimo strato per la CPU -> `models/feature_extractor/` |
| `last_layer_sim.py` | simulazione al PC dell'addestramento dell'ultimo strato sulla scheda -> `results/last_layer_training/` |

`scripts/lib/`: `config.py` (percorsi, soglia, log), `logs.py` (lettura dei log), `network.py` (rete int8 sul PC,
esecuzione di riferimento = CPU della scheda), `preprocess.py` (pre-processing del firmware in Python),
`shadows.py` (ombre per il TEST), `camera_sim.py` (finta camera e ombre per l'ADDESTRAMENTO), `quantize.py`.

## Risultati
| Cartella | Esperimento | Piano | Tesi |
|---|---|---|---|
| `results/cpu_vs_npu/` | stessa rete sulla CPU invece che sulla NPU | A1 | 5.3, 5.4 |
| `results/shadow_stress_test/` | quanto deve essere scura un'ombra perche' il sistema sbagli | B1 | 5.7 |
| `results/shadow_training/` | addestramento con ombre, prova sulla scheda | B3 | 5.8 |
| `results/last_layer_training/` | addestrare sulla scheda solo l'ultimo strato (per ora: simulazione al PC) | B4 | da scrivere |

Piano del 10/12/2026 ancora da fare: A2 stima dell'energia, A3 misura dell'energia, B2 rumore gaussiano,
B4 sulla scheda (la simulazione al PC e' fatta).

## Catena del modello
| Passo | Strumento | Input -> Output |
|---|---|---|
| 1. Addestramento | Colab, `notebooks/train_baseline.ipynb` | MNIST -> `models/baseline/` |
| 2. Quantizzazione int8 per canale | ONNX Runtime, `notebooks/quantize_baseline.ipynb` | ONNX float -> ONNX int8 (QDQ) |
| 3. Compilazione per la NPU | ST Edge AI Core 4.0 locale, `scripts/compile_npu.bat` | ONNX int8 -> `models/baseline/npu/` |
| 4. Integrazione | `scripts/install_model.bat` | `models/baseline/npu/` -> `../Model/`, poi build e `flash.ps1 -Weights` |

La compilazione e' locale perche' il runtime NPU nel progetto (`Middlewares/stedgeai-lib`) e' la versione 4.0 e il
codice generato deve corrispondere. `scripts/ws/` e' una cartella temporanea degli strumenti ST, esclusa da git.

## Augmentation
| | rotazione | shear | traslazione | zoom |
|---|---|---|---|---|
| `previous` (giugno/ottobre) | ±15° | 10° | ±10 % | ±15 % |
| `adjusted` (corrente) | ±15° | 10° | ±5 % | solo rimpicciolimento fino a 15 % |

Motivo (`data_audit.ipynb`, sezione 5): con `previous` il 33 % delle cifre tocca il bordo; con `adjusted` il 3,3 %.
