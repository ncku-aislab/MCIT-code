import asyncio
from bleak import BleakClient, BleakScanner
import csv
from datetime import datetime

HR_MEASUREMENT_CHAR_UUID = "00002a37-0000-1000-8000-00805f9b34fb"

def parse_heart_rate(data: bytearray):
    hr_format = data[0] & 0x01
    if hr_format == 0:
        return data[1]
    else:
        return int.from_bytes(data[1:3], byteorder='little')

async def main():
    print("正在掃描 Polar H10 裝置...")
    devices = await BleakScanner.discover()

    for d in devices:
        print(f"Name: {d.name}, Address: {d.address}")

    h10 = None
    for d in devices:
        if d.name and "Polar H10" in d.name:
            h10 = d
            break

    if not h10:
        print("找不到 Polar H10")
        return

    print(f"找到裝置：{h10.name} ({h10.address})")

    async with BleakClient(h10.address) as client:
        print("已連接，開始接收心率資料...")

        # 將檔案與 writer 宣告在這裡
        with open("heart_rate_log.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Timestamp", "HeartRate"])

            def callback(sender, data):
                hr = parse_heart_rate(data)
                ts = datetime.now().isoformat()
                writer.writerow([ts, hr])
                print(f"{ts} - 心率: {hr} bpm")

            await client.start_notify(HR_MEASUREMENT_CHAR_UUID, callback)
            print("接收中...（Ctrl+C 中止）")

            try:
                while True:
                    await asyncio.sleep(1)
            except KeyboardInterrupt:
                print("中止接收")
                await client.stop_notify(HR_MEASUREMENT_CHAR_UUID)

if __name__ == "__main__":
    asyncio.run(main())
