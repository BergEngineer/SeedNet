# SeedNet

**Modelli neurali più compatti grazie alla condivisione procedurale di blocchi di pesi.** Progetto sperimentale open source per addestrare classificatori con NumPy ed esportare l'inferenza intera C99, senza un framework ML sul microcontrollore.

[README internazionale](README.md) · [Avvio rapido](#avvio-rapido) · [Misure](#risultati-misurati) · [Guida completa](docs/usage.md) · [Architettura](docs/architecture.md)

## Risultati misurati

[![Risultati di 27 profili fisici su ESP32-S3: dati modello, latenza e accuratezza](docs/assets/multitask-results.svg)](benchmarks/multitask_esp32s3_report.md)

**Test fisico multi-task del 24 dicembre 2026:** tre dataset, tre seed, 27 profili, 3.744/3.744 confronti esatti sui campioni valutati sul dispositivo.

Rispetto al denso32 ottimizzato ESP-NN, SeedNet Pair risparmia il 67,92% dei dati modello su HAR, il 47,64% su Digits e il 71,81% su Fashion-MNIST. È più veloce su Digits (−6,58%), leggermente più lento su HAR (+6,65%) e nettamente più lento su Fashion (+74,83%). I riferimenti densi INT8 a budget simile sono tutti più veloci; su HAR Pair guadagna circa 9,87 punti percentuali di accuratezza sul test completo valutato in host rispetto al denso più piccolo, sacrificando latenza. Su Digits quel riferimento denso è anche leggermente più accurato in media.

[Report completo con tutti i riferimenti e variazioni per seed](benchmarks/multitask_esp32s3_report.md) · [CSV](benchmarks/multitask_esp32s3_2026-12-24.csv) · [Riproduzione su ESP32-S3](examples/multitask_benchmark/README.md)

Nell'[esperimento HAR precedente, specializzato](benchmarks/espnn_compact_report.md), un singolo seed misurava 20,310 µs contro 23,495 µs del kernel ottimizzato ufficiale ESP-NN, con uguale accuratezza sul sottoinsieme (159/192) e 6.816 byte in meno nell'app singola completa. La build è diversa dal test multi-task: questo risultato non è un vantaggio universale di velocità.

## Avvio rapido

Se vuoi semplicemente provare il progetto senza installare nulla, usa il [notebook Colab interattivo](https://colab.research.google.com/github/BergEngineer/SeedNet/blob/main/examples/SeedNet_quickstart.ipynb).

### 1. Esegui un modello già addestrato

Da Linux, macOS o WSL, con Git e un compilatore C:

```bash
git clone https://github.com/BergEngineer/SeedNet.git
cd SeedNet
cc -std=c99 -O2 examples/har_demo.c -o har-demo
./har-demo
```

Cerca `host parity: 10/10`: controllo numerico dei campioni fissi del demo, non accuratezza sull'intero dataset.

### 2. Addestra un modello ed esportalo in C

Con Python 3.10+ e il compilatore C:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
seednet --model affine --hidden 64 --pools 256,dense --block 32 \
  --terms 2 --bits 8 --schedule pair --epochs 20 --out build/model
cc -std=c99 -O2 build/model/smoke.c -o build/model/smoke
./build/model/smoke
```

Il messaggio finale previsto è `PASS: 10 samples, exact integer logits`. Il modello esportato è `brain.h`, senza dipendenze Python per l'inferenza. `model_info.json` descrive parametri, scale, accuratezza e buffer; `smoke.c` verifica i logit.

Per dati propri usa un file NPZ (vedi [guida completa](docs/usage.md)). La variante Pair richiede un livello nascosto affine INT8 a due termini e un livello di uscita denso; per INT4 o altre strutture supportate usa lo scheduler stationary.

### 3. Porta il modello su ESP32

Segui la [guida hardware](docs/hardware.md), il [benchmark ESP-NN specializzato](examples/espnn_compact/README.md) o il [benchmark dei 27 profili](examples/multitask_benchmark/README.md). Il caricamento del firmware può sostituire l'applicazione presente sulla scheda: esegui prima un backup.

## Come funziona

![Dizionario di pesi, riuso dei prodotti scalari e routing a segno](docs/assets/architecture.svg)

SeedNet apprende un piccolo dizionario di pesi e riutilizza i prodotti scalari fra più neuroni. Il seed determina il routing, non ricostruisce gratuitamente pesi arbitrari; i dati appresi rimangono necessari.

È ricerca su classificatori fully connected piccoli, non una tecnica universale di compressione per LLM. I dati del modello non sono SRAM totale, dimensione del firmware o consumo energetico. Riferimenti densi e modelli compressi vanno confrontati sul proprio dispositivo e sullo stesso compito.

## Contribuire

Sono particolarmente utili riproduzioni indipendenti, segnalazioni di correttezza, ottimizzazioni e confronti riproducibili. Consulta [CONTRIBUTING.md](CONTRIBUTING.md), [validazione](benchmarks/validation_report.md) e i [protocolli di benchmark](docs/benchmarking.md). Codice originale MIT; dati e librerie esterne mantengono le proprie licenze.

## Laboratorio delle prestazioni

**63 profili fisici, 8.736/8.736 confronti esatti** su ESP32-S3, senza riaddestramento. Su Fashion-MNIST il batching SIMD riduce la latenza media da 51,962 a 41,441 µs (−20,25% rispetto al Pair originale); Direct passa a 46,687 µs (−10,15%), con 448 B di array temporanei invece di 1.427 B medi, ma più codice. Su HAR e Digits la variante Pair originale resta la più veloce; il denso ottimizzato è ancora più rapido su Fashion. [Misure fisiche, CSV e raccomandazioni](benchmarks/pair_schedule_esp32s3_report.md) · [Misure host e dimensioni del codice](benchmarks/pair_schedule_report.md).


## Performance Lab: compressione esatta (1.7.0)

Nuovo packing dei percorsi e bias a larghezza ridotta senza perdere precisione. Su HAR i dati modello scendono da 2.084 a **1.721 B**, con accuratezza 84,76% invariata; il riferimento INT8 selezionato sulla validazione usa 4.880 B (84,31%), quello INT4 2.504 B (83,58%). Su Digits scendono a 1.148 B medi e su Fashion a 1.649 B. La decodifica compatta può rallentare: la tabella originale resta il default.

**99 profili fisici, 13.728/13.728 confronti finali INT8 esatti**, su ESP32-S3. Rispetto al Pair originale, HAR passa da 16,708 a 15,554 µs (−6,95%), Digits da 13,668 a 9,859 µs (−27,87%), Fashion-MNIST da 52,065 a 32,885 µs (−36,84%). A parità di modello addestrato. Su HAR la latenza media è comparabile al denso32 ottimizzato con il 68% di dati modello in meno; su Digits è inferiore del 32,62%, a fronte di −1,63 punti di accuratezza. Fashion resta più lento del denso32; Direct aumenta il codice. Il packing della tabella peggiora invece la velocità. Le misure energetiche richiedono ancora strumentazione fisica.

[Report fisico e CSV](benchmarks/performance_lab_esp32s3_report.md).

[Report scientifico](benchmarks/performance_lab_report.md) · [Riproduzione](examples/multitask_benchmark/README.md#performance-lab-99-profile-variant) · [Energia](docs/energy.md)
