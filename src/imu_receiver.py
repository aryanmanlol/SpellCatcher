
import socket
import csv
import os
from datetime import datetime

# Connection settings
HOST = "0.0.0.0"
PORT = 2055

# Save debug recordings separately.
# This prevents changes to your original training dataset.
SAVE_DIR = "data/tcp_debug"
os.makedirs(SAVE_DIR, exist_ok=True)

filename = datetime.now().strftime(
    f"{SAVE_DIR}/session_%Y%m%d_%H%M%S.csv"
)

server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

conn = None

try:
    server.bind((HOST, PORT))
    server.listen(1)

    print("SpellCatcher IMU Receiver")
    print(f"Listening on port {PORT}...")
    print("Start HyperIMU streaming now.")

    conn, addr = server.accept()
    print("PHONE CONNECTED:", addr)

    with open(filename, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)

        # This is laptop receive time, NOT phone sensor time.
        writer.writerow([
            "laptop_received_at",
            "channel_1",
            "channel_2",
            "channel_3",
            "channel_4",
            "channel_5",
            "channel_6",
            "channel_7",
            "channel_8",
            "channel_9"
        ])

        buffer = ""

        while True:
            data = conn.recv(4096)

            if not data:
                print("Phone disconnected.")
                break

            buffer += data.decode("utf-8", errors="replace")

            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                line = line.strip()

                if not line:
                    continue

                values = [value.strip() for value in line.split(",")]

                # We currently expect exactly 9 sensor values.
                if len(values) != 9:
                    print(
                        f"Skipping invalid line: "
                        f"Expected 9 values, received {len(values)}"
                    )
                    continue

                try:
                    sensor_values = [float(value) for value in values]
                except ValueError:
                    print("Skipping non-numeric sensor data:", line)
                    continue

                received_time = datetime.now().isoformat()

                writer.writerow([received_time] + sensor_values)
                csv_file.flush()

                print("Sensor values:", sensor_values)

except KeyboardInterrupt:
    print("\nRecording stopped.")

except Exception as error:
    print("Error:", error)

finally:
    if conn is not None:
        conn.close()

    server.close()

    print("Recording saved:", filename)
