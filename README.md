# SpellCatcher

SpellCatcher is a Python project for exploring gesture recognition. It includes a webcam hand-tracking demo and a live spell recognizer that classifies gestures from a phone's nine-channel IMU stream.

## Features

- **Webcam hand tracking:** detects one hand, draws its landmarks, and highlights the index fingertip.
- **Live IMU spell recognition:** listens for sensor data over TCP, calibrates for stillness, detects a gesture, and predicts its class.
- **Recording and training tools:** collect labeled IMU samples, preprocess recordings, and train an SVM classifier.
- **Gesture recording tools:** capture webcam-based landmark sequences for Lumos, Expelliarmus, and Wingardium Leviosa.

The webcam demo currently visualizes hand landmarks; it does not classify spells. Live spell classification is performed by the IMU workflow.

## Requirements

- Python 3
- A webcam for the webcam demo
- For IMU workflows, an Android phone streaming nine comma-separated sensor values over TCP (for example, with HyperIMU)

Install the Python packages from the project root:

```powershell
python -m pip install opencv-python mediapipe numpy joblib scikit-learn
```

## Run the webcam demo

From the project root:

```powershell
python app.py
```

The webcam window displays detected hand landmarks and the index fingertip coordinates. Press **Q** to quit.

## Run live IMU spell recognition

1. Connect the phone and computer to a network where they can reach each other.
2. Configure the phone's sensor-streaming app to send nine comma-separated values per line to the computer's IP address on TCP port **2055**.
3. From the project root, start the recognizer:

   ```powershell
   python src\live_prediction.py
   ```

4. Start the phone's TCP stream. Keep the phone still during the initial calibration, then perform a gesture when ready.
5. Press **Ctrl+C** in the terminal to stop the recognizer.

The recognizer loads `models/imu_spell_model.pkl` and predicts among **Lumos**, **Expelliarmus**, **Wingardium Leviosa**, and **No Spell**. It reports confidence and only activates a spell when its confidence and cooldown checks pass. The server listens on all network interfaces at port 2055; only stream from a trusted network.

## Collect and train IMU data

Run the calibrated data collector from the project root:

```powershell
python src\data_collector.py
```

It listens for a phone stream on port 2055, prompts you to select a label, and saves recordings under `data/calibrated_imu_recordings/`.

To preprocess and train:

```powershell
python src\preprocessing.py
python src\train_model.py
```

The preprocessing script reads labeled CSV recordings from `data/imu_recordings/`, resamples each recording to 64 time steps, and writes `data/processed_dataset.npz`. The training script evaluates an SVM and saves the resulting model to `models/imu_spell_model.pkl`.

The collector and preprocessing script use different input directories: newly collected files are saved in `data/calibrated_imu_recordings/`, while preprocessing reads from `data/imu_recordings/`. Copy recordings you want to include into the appropriate class folders under `data/imu_recordings/` before preprocessing. Recordings must contain `channel_1` through `channel_9` and a `label` column.

## Webcam gesture recording

To record hand-landmark sequences, run:

```powershell
python src\gesture_tracking.py
```

Use **1**, **2**, or **3** to select Lumos, Expelliarmus, or Wingardium Leviosa. Perform the gesture, press **S** to save it, **C** to cancel it, or **Q** to quit. Recordings are saved under `data/spell_patterns/`.

## Project layout

| Path | Purpose |
| --- | --- |
| `app.py` | Webcam hand-landmark visualization |
| `src/live_prediction.py` | Live TCP IMU spell recognition |
| `src/data_collector.py` | Labeled IMU recording tool |
| `src/preprocessing.py` | Builds the processed IMU dataset |
| `src/train_model.py` | Trains and saves the IMU SVM model |
| `src/gesture_tracking.py` | Webcam hand-landmark gesture recorder |
| `data/` | IMU recordings, gesture samples, and processed data |
| `models/` | Serialized spell-recognition models |
| `hand_landmarker.task` | MediaPipe hand-landmarker model asset |
