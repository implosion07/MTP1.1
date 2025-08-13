import time, os, csv
from typing import Dict, Any

class RoundTimer:
    def __init__(self):
        self._start = None
    def start(self):
        self._start = time.time()
    def stop(self) -> float:
        if self._start is None:
            return 0.0
        return time.time() - self._start

class CSVLogger:
    def __init__(self, log_dir: str):
        os.makedirs(log_dir, exist_ok=True)
        self.rounds_path = os.path.join(log_dir, "round_metrics.csv")
        self.client_path = os.path.join(log_dir, "client_metrics.csv")
        self._init_file(self.rounds_path, ["round","strategy","cluster_id","metric","value","seconds"])
        self._init_file(self.client_path, ["round","client_id","metric","value"])
    def _init_file(self, path, header):
        if not os.path.exists(path):
            with open(path, "w", newline="") as f:
                csv.writer(f).writerow(header)
    def log_round(self, round_num: int, strategy: str, cluster_id: int, metrics: Dict[str, Any], seconds: float):
        with open(self.rounds_path, "a", newline="") as f:
            w = csv.writer(f)
            for k,v in metrics.items():
                w.writerow([round_num, strategy, cluster_id, k, v, seconds])
    def log_client(self, round_num: int, cid: int, metrics: Dict[str, Any]):
        with open(self.client_path, "a", newline="") as f:
            w = csv.writer(f)
            for k,v in metrics.items():
                w.writerow([round_num, cid, k, v])
