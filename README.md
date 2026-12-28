# Environmental Sound Classification with Deep Learning and IoT Monitoring

This project has two connected parts:

1. **[Machine learning](#part-1-machine-learning):** a ResNet18 classifier for 8 urban sounds, reaching **91.01 %** test accuracy.
2. **[IoT system](#part-2-iot-system):** that model running on a Raspberry Pi 4 with LEDs, a buzzer and a phone web app.

![Hardware prototype](docs/images/hardware.jpg)

# Part 1: Machine learning

## Dataset
[UrbanSound8K](https://urbansounddataset.weebly.com/urbansound8k.html) without `air_conditioner` and `jackhammer`: 6,732 clips in 8 classes. The official folds are used for the split.

![Class distribution](docs/images/class_distribution.png)

![Train, validation and test folds](docs/images/data_split.png)

## Input features
Each 4 s mono clip becomes a 3 x 128 x 173 tensor: log-mel spectrogram, delta and delta-delta, each standardised separately. See [Known issues](#known-issues) for the sample rate.

## Model and training
| Item | Setting |
|---|---|
| Backbone | ResNet18, ImageNet-pretrained, all layers fine-tuned |
| Head | Dropout 0.6 + Linear(512, 8) |
| Optimiser | AdamW, learning rate 1e-4, weight decay 1e-4 |
| Loss | Cross-entropy, label smoothing 0.05 |
| Augmentation | SpecAugment (training only) |
| Batch size | 32 |
| Scheduler | ReduceLROnPlateau |
| Early stopping | Patience 8; best epoch 10, stopped at 18 |

![Training and validation loss](docs/images/training_loss.png)

## Experiments
| Stage | Classes | Accuracy |
|---|---|---|
| Baseline, single split | 10 | 82.32 % |
| Grouped 5-fold CV | 10 | 77.55 % (mean) |
| 5-fold CV, 1-channel, stronger augmentation | 10 | 76.37 +/- 3.90 % |
| 5-fold CV, 3-channel | 10 | 78.13 +/- 2.07 % |
| Final model, single split | 8 | 91.01 % |

![Comparison of experiments](docs/images/experiments.png)

These runs differ in classes, protocol and training budget, so the gain cannot be credited to any single change. The repository currently contains only the final training and data verification notebooks.

## Results
Test fold 9 (634 clips), after training on folds 1-6, 8, 10 and validating on fold 7.

| Metric | Value |
|---|---|
| Accuracy | 91.01 % |
| Macro precision | 0.9075 |
| Macro recall | 0.9199 |
| Macro F1 | 0.9113 |

This is the 8-class subset (`air_conditioner` and `jackhammer` removed), measured on a single fold, so it is not directly comparable with 10-class results. Accuracy on the Pi's own microphone may be lower.

![Confusion matrix](docs/images/confusion_matrix.png)

![Class-wise scores](docs/images/class_wise.png)

The largest error is drilling predicted as engine_idling (15 of the 57 test errors).

![Most frequent errors](docs/images/top_errors.png)

# Part 2: IoT system

## Features
- Continuous capture; a 4 s window is classified every 1 s
- 8 classes: car_horn, children_playing, dog_bark, drilling, engine_idling, gun_shot, siren, street_music
- Green / yellow / red LEDs driven by the sound level
- Buzzer for a user-selected class, with a confidence threshold and two-detection debouncing
- Low-confidence results are reported as `unpredictable`
- REST API and mobile web dashboard

## Architecture
![System architecture](docs/images/architecture.png)

## Hardware
Raspberry Pi 4, INMP441 I2S microphone, red/green/yellow LEDs with resistors, active buzzer.

![Wiring diagram](docs/images/wiring.png)

| Part | GPIO (BCM) | Physical pin |
|---|---|---|
| Red LED | 17 | 11 |
| Green LED | 27 | 13 |
| Yellow LED | 22 | 15 |
| Buzzer | 23 | 16 |
| Mic SCK / WS / SD | 18 / 19 / 20 | 12 / 35 / 38 |

# Using the code

## Project structure
```
src/main.py           Raspberry Pi application
src/export_onnx.py    converts best_model.pth to model.onnx
app/index.html        web dashboard
model/labels.json     class names (model files go here)
notebooks/            data verification and final training
docs/images/          figures
```

## Model files
The trained weights are not stored in the repository because of their size. Download them from this repository's **Releases** page into `model/`.

## Run on the Raspberry Pi
Needs Python 3.10 or newer and a configured I2S microphone (ALSA device `hw:INMP441,0`, or set `ALSA_DEVICE`).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/main.py
```

Then open `http://<pi-ip>:8000/app/` on a phone connected to the same Wi-Fi.

`SIMULATE_GPIO=1 python src/main.py` runs without GPIO hardware. Audio capture still needs `arecord` and a microphone.

The API has no authentication, so use it only on a trusted network.

![Web app](docs/images/app.png)

## Training
1. Download [UrbanSound8K](https://urbansounddataset.weebly.com/urbansound8k.html), remove the two classes above (audio files and metadata rows), and place it at `notebooks/UrbanSound8K_filtered/`.
2. `pip install -r requirements-train.txt`
3. Run the notebooks in `notebooks/`.
4. Copy `best_model.pth` to `model/` and run `python src/export_onnx.py`.

## Known issues
- The notebooks do not use one feature configuration. `main.py` uses 44.1 kHz with hop 1024 (173 frames). The training notebook lists 44.1 kHz with hop 512, but its recorded run used cached features with 173 frames. The verification notebook uses 16 kHz and a different fold split.
- Two source recordings appear in more than one fold, according to the verification notebook.
- The dB reading uses a single calibration offset and is not A-weighted.

## Reference
J. Salamon, C. Jacoby and J. P. Bello, "A dataset and taxonomy for urban sound research," ACM Multimedia, 2014.
