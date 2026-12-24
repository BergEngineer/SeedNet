# SeedNet — guida in italiano

**Modelli neurali più compatti grazie alla condivisione procedurale di blocchi di pesi.** Progetto sperimentale open source per addestramento Python e inferenza intera C99 su dispositivi con risorse limitate.

[README internazionale](README.md) · [Guida passo per passo](docs/usage.md) · [Architettura](docs/architecture.md) · [Risultati e limiti](benchmarks/validation_report.md)

## Risultati concreti

**Ultimo test sul dispositivo:** 27 profili, tre dataset, tre seed, 3.744/3.744 confronti numerici esatti. Rispetto a ESP-NN dense32, SeedNet Pair risparmia il 67,92% dei dati su HAR, il 47,64% su Digits e il 71,81% su Fashion-MNIST. È più veloce su Digits (−6,58%), leggermente più lento su HAR (+6,65%) e nettamente più lento su Fashion (+74,83%). I controlli densi a budget simile sono tutti più veloci; su HAR Pair guadagna circa 9,87 punti di accuratezza sul test completo. [Risultati dettagliati e CSV](benchmarks/multitask_esp32s3_report.md).

### Esperimento precedente specializzato HAR (un seed)

![Risultati dell’esperimento specializzato HAR sul vero ESP32-S3](docs/assets/esp32-results.svg)

Sul vero ESP32-S3 a 240 MHz, SeedNet Pair32 U8 ha impiegato 20,310 µs contro 23,495 µs del kernel ottimizzato ufficiale ESP-NN 1.6.0: 13,56% meno latenza, 67,92% meno dati del modello e 6.816 byte in meno nell'applicazione singola completa. Accuratezza identica sul sottoinsieme (159/192); tutte le 2.880 verifiche numeriche sul dispositivo sono esatte. Sul test completo di 2.947 finestre valutato in host, 84,32% contro 83,98%. La media HAR su cinque seed è 84,37% per SeedNet fast contro 84,87% per il denso32; su immagini alcuni riferimenti densi sono preferibili. Non è una superiorità universale, né un risparmio di SRAM o energia dimostrato.

[Report fisico e CSV](benchmarks/espnn_compact_report.md) · [Test indipendenti e limiti](benchmarks/validation_report.md)

## Provalo in pochi secondi su Linux

```bash
git clone https://github.com/BergEngineer/SeedNet.git
cd SeedNet
cc -std=c99 -O2 examples/har_demo.c -o har-demo
./har-demo
```

## Addestra e genera il tuo modello

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
seednet --model affine --hidden 64 --pools 256,dense --block 64 \
  --terms 2 --bits 8 --schedule pair --epochs 20 --out build/model
cc -std=c99 -O2 build/model/smoke.c -o build/model/smoke
./build/model/smoke
```

Il modello esportato è `brain.h`, senza dipendenze di inferenza Python. `model_info.json` descrive parametri, scale, accuratezza e buffer; `smoke.c` verifica i logit. Per dati propri usa il formato NPZ nella [guida completa](docs/usage.md). Per una rete con pesi INT4 o livelli differenti, consulta lo scheduler `stationary`. La variante pair non ricostruisce gratuitamente pesi arbitrari: addestra un dizionario condiviso e usa rotte deterministiche, contabilizzate quando memorizzate.

Per il tuo ESP32 collega la scheda via USB e consulta [le istruzioni hardware](examples/esp32_benchmark/README.md) e [il confronto ESP-NN](examples/espnn_compact/README.md).

## Contribuire

Sono particolarmente utili riproduzioni indipendenti su hardware reale, segnalazioni di correttezza e confronti riproducibili. Consulta [CONTRIBUTING.md](CONTRIBUTING.md). Il codice originale è MIT; i dataset e le librerie esterne mantengono le proprie licenze.
