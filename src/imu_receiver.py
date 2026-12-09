
import socket
import csv
import os
from datetime import datetime

# Connection settings
HOST = "0.0.0.0"
PORT = 2055

# Create recordings folder
os.makedirs("data/imu_recordings", exist_ok=True)

# Recording filename
filename = datetime.now().strftime(
    "data/imu_recordings/session_%Y%m%d_%H%M%S.csv"
)

# Create CSV file
csv_file = open(filename, "w", newline="")
writer = csv.writer(csv_file)

# Save raw values initially.
# We will assign sensor names after checking HyperIMU's header.
writer.writerow(["timestamp", "raw_sensor_values"])

server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.bind((HOST, PORT))
server.listen(1)

print("SpellCatcher IMU Collector")
print(f"Listening on port {PORT}...")
print("Start HyperIMU streaming now.")

try:
    conn, addr = server.accept()
    print("PHONE CONNECTED:", addr)

    buffer = ""

    while True:
        data = conn.recv(4096)

        if not data:
            print("Phone disconnected.")
            break

        buffer += data.decode("utf-8", errors="replace")

        # Process complete lines
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            line = line.strip()

            if not line:
                continue

            values = line.split(",")

            # Save incoming sensor values
            writer.writerow([
                datetime.now().isoformat(),
                line
            ])
            csv_file.flush()

            print("Sensor values:", values)

except KeyboardInterrupt:
    print("\nRecording stopped.")

except Exception as e:
    print("Error:", e)

finally:
    try:
        conn.close()
    except:
        pass

    csv_file.close()
    server.close()

    print("Recording saved:", filename)
