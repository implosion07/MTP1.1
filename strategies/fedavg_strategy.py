from typing import Dict, List, Tuple, Optional
import flwr as fl
import numpy as np
from utils.logger import RoundTimer, CSVLogger

class TimedFedAvg(fl.server.strategy.FedAvg):
    def __init__(self, logdir: str, **kwargs):
        super().__init__(**kwargs)
        self.timer = RoundTimer()
        self.logger = CSVLogger(logdir)
        self.strategy_name = "fedavg"
    def configure_fit(self, server_round, parameters, client_manager):
        self.timer.start()
        return super().configure_fit(server_round, parameters, client_manager)
    def aggregate_fit(self, server_round, results, failures):
        agg = super().aggregate_fit(server_round, results, failures)
        seconds = self.timer.stop()
        # Log round metrics (average val_acc if available)
        vals = []
        for _, fitres in results:
            if fitres.metrics and "val_acc" in fitres.metrics:
                vals.append(fitres.metrics["val_acc"])
        avg_acc = float(np.mean(vals)) if vals else float("nan")
        self.logger.log_round(server_round, self.strategy_name, -1, {"val_acc": avg_acc}, seconds)
        return agg
    def evaluate(self, server_round, parameters):
        # Use FedAvg default evaluation; no extra logging here
        return super().evaluate(server_round, parameters)
