from typing import Dict, List, Tuple, Optional
import flwr as fl
import numpy as np
from collections import defaultdict
from flwr.common import parameters_to_ndarrays, ndarrays_to_parameters, FitIns
from utils.logger import RoundTimer, CSVLogger

class MultiModelClusterStrategy(fl.server.strategy.Strategy):
    """A Strategy maintaining one set of weights per cluster, aggregating separately."""
    def __init__(self, logdir: str, initial_parameters, cluster_map: Dict[int,int], strategy_name: str,
                 fraction_fit: float = 0.1, min_fit_clients: int = 2, min_available_clients: int = 2,
                 on_fit_config_fn=None):
        self.cluster_map = dict(cluster_map)  # cid -> cluster_id
        self.cluster_weights = {}  # cluster_id -> parameters (flwr)
        # initialize all cluster weights with initial parameters
        for cl in set(self.cluster_map.values()):
            self.cluster_weights[cl] = initial_parameters
        self.timer = RoundTimer()
        self.logger = CSVLogger(logdir)
        self.strategy_name = strategy_name
        self.fraction_fit = fraction_fit
        self.min_fit_clients = min_fit_clients
        self.min_available_clients = min_available_clients
        self.on_fit_config_fn = on_fit_config_fn

    def initialize_parameters(self, client_manager):
        # Already have initial parameters
        # Return any cluster's params as global default (Flower requires one set)
        any_params = next(iter(self.cluster_weights.values()))
        return any_params

    def num_fit_clients(self, client_manager):
        n_available = len(client_manager.all().keys())
        n_sampled = max(self.min_fit_clients, int(self.fraction_fit * n_available))
        return n_sampled, self.min_fit_clients

    def configure_fit(self, server_round, parameters, client_manager):
        self.timer.start()
        # Sample clients per cluster and send cluster-specific weights
        # Flower requires a list of (client_proxy, FitIns)
        all_ins = []
        if self.on_fit_config_fn is not None:
            base_cfg = self.on_fit_config_fn(server_round)
        else:
            base_cfg = {}
        # group clients by cluster
        by_cluster = defaultdict(list)
        for cid, cl in self.cluster_map.items():
            if cid in client_manager.all():
                by_cluster[cl].append(cid)
        # for each cluster, sample fraction_fit clients
        for cl, cids in by_cluster.items():
            if not cids:
                continue
            n_sample, _ = self.num_fit_clients(client_manager=type("cm", (), {"all": lambda: {cid: None for cid in cids}})())
            chosen = np.random.choice(cids, size=min(n_sample, len(cids)), replace=False).tolist()
            # prepare FitIns with cluster weights
            params = self.cluster_weights[cl]
            cfg = dict(base_cfg)
            # build ins
            ins = FitIns(params, cfg)
            # map chosen ids to client proxies
            for cid in chosen:
                clproxy = client_manager.all()[cid]
                all_ins.append((clproxy, ins))
        return all_ins

    def aggregate_fit(self, server_round, results, failures):
        # Split updates by cluster
        by_cluster_updates = defaultdict(list)
        # need mapping from client proxy to cid; Flower supplies it in results[0][0].cid
        for (client, fitres) in [r for r in [res for res in results]]:
            cid = int(client.cid)
            cl = self.cluster_map.get(cid, -1)
            by_cluster_updates[cl].append((client, fitres))
        # For each cluster, average weights
        for cl, lst in by_cluster_updates.items():
            if not lst:
                continue
            # average parameters
            weights = [parameters_to_ndarrays(fr.parameters) for _, fr in lst]
            sizes = [fr.num_examples for _, fr in lst]
            # weighted average
            total = sum(sizes)
            avg = [sum(w[i]*n for w,n in zip(weights, sizes))/total for i in range(len(weights[0]))]
            self.cluster_weights[cl] = ndarrays_to_parameters(avg)
            # log cluster metric
            vals = [fr.metrics.get("val_acc", float("nan")) for _, fr in lst if fr.metrics]
            import numpy as np
            avg_acc = float(np.nanmean(vals)) if vals else float("nan")
            seconds = self.timer.stop()
            self.logger.log_round(server_round, self.strategy_name, int(cl), {"val_acc": avg_acc}, seconds)
        # Return any parameters as global
        any_params = next(iter(self.cluster_weights.values()))
        return any_params, {}
    def evaluate(self, server_round, parameters):
        return None
