
import socket
import csv
import os
import time
import re
import numpy as np
from datetime import datetime

# ==========================================
# 1. SETTINGS
# ==========================================

HOST = "0.0.0.0"
PORT = 2055

SENSOR_COUNT = 9

CALIBRATION_SECONDS = 2
RECORD_SECONDS = 3

# Time spent clearing old incoming sensor readings
PREPARE_SECONDS = 1.0

RECORDING_FOLDER = "data/calibrated_imu_recordings"

LABELS = {
    "1": "Lumos",
    "2": "Expelliarmus",
    "3": "Wingardium_Leviosa",
    "4": "No_Spell"
}

os.makedirs(RECORDING_FOLDER, exist_ok=True)


# ==========================================
# 2. SENSOR DATA PARSER
# ==========================================

def parse_sensor_line(line):

    try:
        values = [
            float(value.strip())
            for value in line.strip().split(",")
        ]

        if len(values) != SENSOR_COUNT:
            return None

        values = np.asarray(values, dtype=np.float32)

        if not np.all(np.isfinite(values)):
            return None

        # Ignore completely empty sensor readings
        if np.all(values == 0):
            return None

        return values

    except (ValueError, TypeError):
        return None


# ==========================================
# 3. SENSOR STREAM
# ==========================================

class SensorStream:

    def __init__(self, connection):

        self.connection = connection
        self.buffer = ""

        self.connection.settimeout(0.1)

    def receive_lines(self):

        """
        Read available TCP data and return complete lines.
        TCP does not guarantee that one recv() equals one
        sensor reading, so incomplete lines are preserved.
        """

        data = self.connection.recv(4096)

        if not data:
            raise ConnectionError(
                "HyperIMU disconnected."
            )

        self.buffer += data.decode(
            "utf-8",
            errors="replace"
        )

        lines = re.split(r"[\r\n]+", self.buffer)

        # Preserve incomplete final line
        self.buffer = lines.pop()

        return lines

    def read_for_duration(self, duration):

        samples = []

        start_time = time.monotonic()
        end_time = start_time + duration

        while time.monotonic() < end_time:

            try:

                lines = self.receive_lines()

                for line in lines:

                    if not line.strip():
                        continue

                    values = parse_sensor_line(line)

                    if values is not None:
                        samples.append(values)

            except socket.timeout:
                continue

        return samples

    def discard_for_duration(self, duration):

        """
        Actively read and discard incoming readings.
        This prevents old queued readings from being
        included in the next recording stage.
        """

        start_time = time.monotonic()
        discarded_readings = 0

        while time.monotonic() - start_time < duration:

            try:

                lines = self.receive_lines()

                for line in lines:

                    if parse_sensor_line(line) is not None:
                        discarded_readings += 1

            except socket.timeout:
                continue

        # Drop any incomplete old reading
        self.buffer = ""

        return discarded_readings


# ==========================================
# 4. FILE NAMING
# ==========================================

def get_next_filename(label):

    folder = os.path.join(
        RECORDING_FOLDER,
        label
    )

    os.makedirs(folder, exist_ok=True)

    number = 1

    while True:

        filename = f"{label.lower()}_{number:03d}.csv"

        filepath = os.path.join(
            folder,
            filename
        )

        if not os.path.exists(filepath):
            return filepath

        number += 1


# ==========================================
# 5. SENSOR CALIBRATION
# ==========================================

def calibrate_sensors(stream):

    print("\n" + "=" * 45)
    print("SENSOR CALIBRATION")
    print("=" * 45)

    print("Hold your phone completely STILL.")
    print("Keep the screen facing you.")
    print("Maintain the same phone orientation.")
    print("Do not move or rotate the phone.")

    # Clear old readings while continuously receiving data
    print("\nPreparing sensor stream...")

    discarded = stream.discard_for_duration(
        PREPARE_SECONDS
    )

    print("Old readings cleared:", discarded)

    print("\nMeasuring stationary baseline...")

    samples = stream.read_for_duration(
        CALIBRATION_SECONDS
    )

    if len(samples) < 20:

        raise ValueError(
            f"Only {len(samples)} calibration samples received. "
            "Check HyperIMU connection and sampling settings."
        )

    samples = np.asarray(
        samples,
        dtype=np.float32
    )

    # Calculate average stationary sensor values
    baseline = np.mean(samples, axis=0)

    # Measure stationary sensor variation
    variation = np.std(samples, axis=0)

    print("\nCALIBRATION COMPLETED!")

    print("Calibration samples:", len(samples))

    print("\nStationary baseline:")

    for i, value in enumerate(baseline):

        print(
            f"Channel {i + 1}: {value:.4f}"
        )

    print("\nStationary variation:")

    for i, value in enumerate(variation):

        print(
            f"Channel {i + 1}: {value:.4f}"
        )

    return baseline


# ==========================================
# 6. RECORD GESTURE
# ==========================================

def record_gesture(stream, baseline):

    print("\n" + "=" * 45)
    print("GESTURE RECORDING")
    print("=" * 45)

    print("Get ready...")
    print("Keep your phone in the same orientation.")

    # Clear old readings while preparing
    discarded = stream.discard_for_duration(
        PREPARE_SECONDS
    )

    print("Old readings cleared:", discarded)

    print("\nPERFORM YOUR GESTURE NOW!")

    raw_samples = stream.read_for_duration(
        RECORD_SECONDS
    )

    if len(raw_samples) < 30:

        raise ValueError(
            f"Only {len(raw_samples)} gesture samples received. "
            "Please check your HyperIMU connection."
        )

    raw_samples = np.asarray(
        raw_samples,
        dtype=np.float32
    )

    # Subtract stationary baseline
    calibrated_samples = raw_samples - baseline

    print("\nGESTURE RECORDING COMPLETED!")

    print("Total gesture samples:", len(raw_samples))

    print(
        "Received rows per second:",
        round(len(raw_samples) / RECORD_SECONDS, 2)
    )

    print(
        "Note: This is the received row count per second, "
        "not a verified device sampling rate."
    )

    return calibrated_samples


# ==========================================
# 7. SAVE RECORDING
# ==========================================

def save_recording(label, samples):

    filepath = get_next_filename(label)

    columns = [
        f"channel_{i}"
        for i in range(1, SENSOR_COUNT + 1)
    ]

    with open(
        filepath,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "timestamp",
            *columns,
            "label"
        ])

        for values in samples:

            writer.writerow([
                datetime.now().isoformat(),
                *values.tolist(),
                label
            ])

    print("\nRECORDING SAVED!")

    print("File:", filepath)
    print("Total samples:", len(samples))


# ==========================================
# 8. MAIN PROGRAM
# ==========================================

def main():

    server = socket.socket(
        socket.AF_INET,
        socket.SOCK_STREAM
    )

    server.setsockopt(
        socket.SOL_SOCKET,
        socket.SO_REUSEADDR,
        1
    )

    server.bind((HOST, PORT))
    server.listen(1)

    print("=" * 45)
    print("SPELLCATCHER CALIBRATED COLLECTOR")
    print("=" * 45)

    print(f"\nWaiting for HyperIMU on port {PORT}...")

    connection = None

    try:

        connection, address = server.accept()

        print("\nPHONE CONNECTED:", address)

        stream = SensorStream(connection)

        print("\nHyperIMU connection established!")

        while True:

            print("\n" + "=" * 35)
            print("CHOOSE YOUR SPELL")
            print("=" * 35)

            print("1. Lumos")
            print("2. Expelliarmus")
            print("3. Wingardium Leviosa")
            print("4. No Spell")
            print("Q. Quit")

            choice = input("\nYour choice: ").strip()

            if choice.lower() == "q":
                break

            if choice not in LABELS:

                print("Invalid choice.")
                continue

            label = LABELS[choice]

            print(f"\nSelected spell: {label}")

            input(
                "\nHold your phone vertically and press ENTER "
                "when ready..."
            )

            try:

                # Step 1: Calibrate sensors
                baseline = calibrate_sensors(stream)

                # Step 2: Record gesture
                samples = record_gesture(
                    stream,
                    baseline
                )

                # Step 3: Save recording
                save_recording(label, samples)

            except (ValueError, ConnectionError) as error:

                print("\nRECORDING FAILED:", error)

                print(
                    "Check your HyperIMU connection "
                    "and try again."
                )

    except KeyboardInterrupt:

        print("\nProgram stopped by user.")

    except Exception as error:

        print("\nERROR:", error)

    finally:

        if connection is not None:
            connection.close()

        server.close()

        print("\nSpellCatcher collector closed.")


# ==========================================
# 9. START APPLICATION
# ==========================================

if __name__ == "__main__":
    main()
