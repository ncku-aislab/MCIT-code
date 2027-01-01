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

class PolarH10Connector:
    def __init__(self):
        self._callbacks = []    # 存放註冊的 callback(hr: int)
        self._task = None

    def register_callback(self, fn):
        """註冊一個 callback，signature: fn(hr: int)"""
        self._callbacks.append(fn)

    async def _run(self):
        try:
            print("[BLE] _run() start", flush=True)
            devices = await BleakScanner.discover()
            print(f"[BLE] discover() 回傳 {len(devices)} 台裝置", flush=True)
            polar = next((d for d in devices if d.name and "Polar H10" in d.name), None)
            if not polar:
                print("BLE: 找不到 Polar H10，將不回報心率。")
                return

            async with BleakClient(polar.address) as client:
                print(f"BLE: 已連線 {polar.name}")
                await client.start_notify(HR_MEASUREMENT_CHAR_UUID, self._notify_handler)
                try:
                    while True:
                        await asyncio.sleep(1)
                except asyncio.CancelledError:
                    await client.stop_notify(HR_MEASUREMENT_CHAR_UUID)
        except Exception as e:
            print(f"[BLE] _run() exception: {e}", flush=True)
            raise

    def _notify_handler(self, sender, data):
        hr = parse_heart_rate(data)
        for cb in self._callbacks:
            try:
                cb(hr)
            except Exception:
                pass  # 保證單一 callback 錯誤不影響其他

    def start(self, loop=None):
        """在指定的 event loop 啟動背景任務"""
        loop = loop or asyncio.get_event_loop()
        self._task = loop.create_task(self._run())
        return self._task

    def stop(self):
        """取消背景任務，斷開通知"""
        if self._task:
            self._task.cancel()
