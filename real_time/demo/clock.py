# clock.py
import time
from datetime import datetime, timedelta

class Clock:
    """單一時鐘來源：以 perf_counter 為基準，並能穩定轉回牆鐘"""
    def __init__(self):
        self.t0_wall = datetime.now()
        self.t0_perf = time.perf_counter()

    def now_perf(self) -> float:
        """單調時間（秒）"""
        return time.perf_counter()

    def perf_to_wall(self, t_perf: float) -> datetime:
        """把任何 perf_counter 時間戳轉回牆鐘（同一基準、不受校時影響）"""
        return self.t0_wall + timedelta(seconds=(t_perf - self.t0_perf))

    def wall_now(self) -> datetime:
        """與 perf 同源的『現在』牆鐘"""
        return self.perf_to_wall(self.now_perf())

    @staticmethod
    def format_wall_ms(dt: datetime) -> str:
        return dt.strftime("%Y-%m-%d %H:%M:%S.") + f"{dt.microsecond // 1000:03d}"
