# SeedNet — guida in italiano

[README inglese](README.md) · [Architettura](docs/architecture.md) · [Report risultati v1.3](benchmarks/v13_report.md)

SeedNet è un progetto sperimentale open source per modelli neurali di piccole dimensioni. Invece di conservare un peso indipendente per ogni connessione, addestra un piccolo dizionario di blocchi di pesi e genera i collegamenti procedurali con uno seed. I pesi appresi restano necessari: il seed **non** ricostruisce gratuitamente una rete arbitraria. L'obiettivo è ridurre lo spazio dei parametri in cambio di calcolo e, in alcune modalità, SRAM temporanea.

Il modello ibrido 4/8 bit ha ottenuto l'84,03% medio su Fashion-MNIST con 2.352 B di dati del modello, contro 84,07% e 6.764 B della rete densa INT8. Non è universalmente più veloce: i confronti includono reti dense INT4 riaddestrate e kernel ARM DSP. Il profilo veloce affine128 a due termini, dopo lo stesso riaddestramento del controllo denso INT8, usa 2.864 B e 16.971 istruzioni ARM emulate contro 6.764 B e 18.811: 57,7% meno dati, 9,8% meno istruzioni (84,13% contro 84,59% di accuratezza; stack 724 B anziché 68 B). Il report distingue dati del modello, codice compilato, stack, istruzioni emulate e tempo fisico (ora misurato su ESP32-S3 per il benchmark HAR).

## Novità v1.4: confronto con CMSIS-NN ufficiale

Sul test UCI HAR con soggetti separati, tre seed e logit INT8 finali, SeedNet fast usa 1.828 B e raggiunge 84,90% di accuratezza media. Il controllo denso INT8 usa le funzioni ottimizzate di Arm CMSIS-NN 8.0.0: 6.496 B, 84,59%. Con compilazione Cortex-M4 `-Os`, SeedNet riduce i dati del modello del 71,86%, le istruzioni emulate del 15,21% e lo stack osservato del 45,07%. Non sono misure di tempo o energia sulla scheda. [Protocollo, limiti, risultati grezzi e riproduzione](benchmarks/cmsis_report.md).

Per il benchmark fisico su ESP32, esegui `python3 tools/run_esp32.py` e segui le [istruzioni di caricamento e acquisizione](examples/esp32_benchmark/README.md). Il firmware è stato compilato per ESP32, ESP32-S3 e ESP32-C3. Sul vero ESP32-S3 a 240 MHz, SeedNet Tiny usa 1.184 B e 122,383 µs per inferenza, contro 6.492 B e 277,141 µs del denso INT8 C: **81,76% meno dati e 2,26× più veloce**. Accuratezza sul sottoinsieme di 192 finestre: 83,33% contro 81,77%; sul test completo host: 82,19% contro 83,64%. SeedNet Balanced usa 1.568 B e 165,821 µs, con 83,75% di accuratezza sul test completo. Tutti i 1.344 confronti dei logit sono esatti. Non è un confronto contro ESP-NN ottimizzato, né una misura energetica. [Report e risultati fisici](benchmarks/esp32s3_report.md).

## Confronto fisico con ESP-NN ufficiale

Sul vero ESP32-S3 a 240 MHz, il profilo SeedNet fast SIMD impiega **22,029 µs** contro **23,497 µs** del kernel ottimizzato ESP-NN 1.6.0, con 1.828 B contro 6.496 B di dati del modello e identica accuratezza sul sottoinsieme (159/192, 82,81%). Riduzione dei dati del modello: **71,86%**; della latenza: **6,25%**. Tutti i 1.920 confronti numerici sono esatti sulla scheda. La specializzazione delle rotte aumenta il codice eseguibile; i byte dei parametri non rappresentano l'intero firmware. È un singolo test, non una dimostrazione di superiorità universale. [Report e CSV](benchmarks/espnn_esp32s3_report.md) · [Riproduzione passo per passo](examples/espnn_benchmark/README.md).

## Variante compatta Pair32 U8: risultato fisico migliorato

Il nuovo kernel impiega 20,310 µs contro 23,495 µs di ESP-NN, con uguale accuratezza sul sottoinsieme (159/192). Riduce la latenza del **13,56%**, i dati del modello del **67,92%** e il firmware singolo di 6.816 byte (330.784 B contro 337.600 B). Tutti i 2.880 confronti sono esatti sulla scheda. [Report e riproduzione](benchmarks/espnn_compact_report.md). Il risparmio di parametri non equivale a risparmio di SRAM, e il risultato riguarda un singolo benchmark e una scheda.

## Novità v1.3: sensori reali e riduzione della SRAM

Su UCI HAR (attività riconosciute da accelerometro/giroscopio, test su persone separate da quelle di addestramento), il profilo ibrido raggiunge 84,45% medio con 1.568 B di parametri e 15.381 istruzioni ARM emulate. Il denso INT8 ottimizzato raggiunge 84,30%, 6.492 B e 18.039 istruzioni: **75,85% meno parametri e 14,73% meno istruzioni** con SeedNet, ma stack 112 B invece di 68 B. La nuova fusione di livelli evita di materializzare tutta l'attivazione nascosta. Questi numeri ARM sono emulati; non dimostrano superiorità universale né consumi energetici.

Prova il classificatore inerziale preaddestrato: `cc -std=c99 -O3 examples/har_demo.c -o har-demo && ./har-demo`. Per caricarlo sulla tua scheda apri `examples/arduino_har/arduino_har.ino`; [guida sensori](examples/arduino_har/README.md).

## 1. Provalo sul computer senza installare librerie AI

```bash
git clone https://github.com/BergEngineer/SeedNet.git
cd SeedNet
cc -std=c99 -O3 examples/affine_demo.c -o affine-demo
./affine-demo
```

Il programma classifica dieci immagini di cifre e controlla che i risultati coincidano con quelli del modello Python di riferimento.

## 2. Installa l'ambiente di addestramento

```bash
# Su Ubuntu, se non hai Python, git o il compilatore:
sudo apt install git python3 python3-venv build-essential
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

## 3. Addestra un modello misto INT4/INT8

```bash
python -m seednet --model affine --pools 1024,256 --block 16 \
  --bits 4,8 --epochs 80 --qat-epochs 8 --cache-rows 32 --arm-dsp \
  --out build/my_model
cc -std=c99 -O3 build/my_model/smoke.c -o build/my_model/smoke
./build/my_model/smoke
```

`brain.h` contiene il modello C; `model_info.json` accuratezza e byte; `smoke.c` verifica il calcolo confrontando i logit interi. Nessun PyTorch o TensorFlow necessario.

## 4. Usa dati tuoi

Salva un file NumPy `.npz` con `x_train`, `y_train`, `x_test`, `y_test`. Ogni riga di `x` è un vettore numerico di caratteristiche; le etichette sono interi da 0 a C−1. Mantieni i dati di test indipendenti. Poi lancia:

```bash
python -m seednet --npz robot_data.npz --model affine --hidden 64 \
  --pools 256,dense --block 8 --bits 8 --epochs 80 --cache-rows 0 \
  --out build/robot
```

La prima prova senza cache è la più prudente per la SRAM. Aggiungi cache da 32, 64 o 128 righe se hai RAM disponibile. `--arm-dsp` abilita istruzioni specifiche ARM quando supportate, altrimenti il kernel è C portabile.

## 5. Caricalo su ESP32 / Arduino

Apri `examples/arduino_affine/arduino_affine.ino` in Arduino IDE. Seleziona la tua scheda e porta seriale, compila, carica, apri il monitor seriale a 115200 baud. Per un modello personalizzato sostituisci `brain.h` nel tuo sketch e fornisci input quantizzati con la stessa normalizzazione dell'addestramento. L'ESP32 usa la versione C portabile. Non ho ancora eseguito questi sketch su una scheda fisica; misurare flash, SRAM, ritardo ed energia sul dispositivo è il passaggio successivo.

Per codice di integrazione e tutti i parametri, consulta [guida completa](docs/usage.md) e [guida hardware](docs/hardware.md).
