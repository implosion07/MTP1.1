from typing import Dict, List, Tuple
import flwr as fl
import numpy as np
from flwr.common import parameters_to_ndarrays
from .helpers import weights_to_vec, cosine_sim, cluster_kmeans
from .clustered_base import MultiModelClusterStrategy

class FeSEMOrchestrator(fl.server.strategy.FedAvg):
    """Run warmup FedAvg, collect recent updates, cluster by cosine sim (KMeans), then switch to per-cluster training."""
    def __init__(self, logdir: str, k: int, warmup_rounds: int = 10, window: int = 5, **kwargs):
        super().__init__(**kwargs)
        self.k = k
        self.warmup_rounds = warmup_rounds
        self.window = window
        self.strategy_name = "fesm"
        self._recent_vecs = {}  # cid -> list of vecs
        self._last_params = None
        self._cluster_strategy = None
        self._logdir = logdir
        self._on_fit_config_fn = kwargs.get("on_fit_config_fn", None)

    def _vec(self, params):
        arrs = parameters_to_ndarrays(params)
        return weights_to_vec(arrs)

    def configure_fit(self, server_round, parameters, client_manager):
        if self._cluster_strategy is not None:
            # delegating to cluster strategy
            return self._cluster_strategy.configure_fit(server_round, parameters, client_manager)
        # warmup phase
        self._last_params = parameters
        return super().configure_fit(server_round, parameters, client_manager)

    def aggregate_fit(self, server_round, results, failures):
        if self._cluster_strategy is not None:
            return self._cluster_strategy.aggregate_fit(server_round, results, failures)
        # collect update vecs
        base_vec = self._vec(self._last_params)
        for client, fitres in results:
            cid = int(client.cid)
            vec = self._vec(fitres.parameters) - base_vec
            self._recent_vecs.setdefault(cid, []).append(vec)
            # keep window
            if len(self._recent_vecs[cid]) > self.window:
                self._recent_vecs[cid] = self._recent_vecs[cid][-self.window:]
        agg = super().aggregate_fit(server_round, results, failures)
        if server_round >= self.warmup_rounds:
            # build similarity matrix
            ids = sorted(self._recent_vecs.keys())
            if len(ids) < max(self.k, 2):
                return agg
            reps = [np.mean(self._recent_vecs[cid], axis=0) for cid in ids]
            m = len(ids)
            sim = np.zeros((m,m), dtype=float)
            for i in range(m):
                for j in range(m):
                    sim[i,j] = cosine_sim(reps[i], reps[j])
            mapping = cluster_kmeans(sim, self.k)
            cid_to_cluster = {cid: mapping[i] for i,cid in enumerate(ids)}
            # switch to clustered strategy
            self._cluster_strategy = MultiModelClusterStrategy(
                logdir=self._logdir,
                initial_parameters=agg[0],
                cluster_map=cid_to_cluster,
                strategy_name=self.strategy_name,
                fraction_fit=self.fraction_fit,
                min_fit_clients=self.min_fit_clients,
                min_available_clients=self.min_available_clients,
                on_fit_config_fn=self._on_fit_config_fn,
            )
        return agg
