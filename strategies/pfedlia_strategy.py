from typing import Dict, List, Tuple
import flwr as fl
from flwr.common import FitIns, EvaluateIns, parameters_to_ndarrays, ndarrays_to_parameters
import numpy as np, json, math
from .helpers import cluster_optics
from .clustered_base import MultiModelClusterStrategy

class PFedLIAOrchestrator(fl.server.strategy.FedAvg):
    """Warmup FedAvg, then one LIA phase to build influence matrix and cluster via OPTICS. Continue per-cluster training."""
    def __init__(self, logdir: str, warmup_rounds: int = 10, lia_local_epochs: int = 2, lia_scale: float = 1.0,
                 lia_max_peers: int = 0, **kwargs):
        super().__init__(**kwargs)
        self.warmup_rounds = warmup_rounds
        self.lia_local_epochs = lia_local_epochs
        self.lia_scale = lia_scale
        self.lia_max_peers = lia_max_peers
        self._lia_done = False
        self._base_params = None
        self._cluster_strategy = None
        self._logdir = logdir
        self._on_fit_config_fn = kwargs.get("on_fit_config_fn", None)

    def configure_fit(self, server_round, parameters, client_manager):
        if self._cluster_strategy is not None:
            return self._cluster_strategy.configure_fit(server_round, parameters, client_manager)
        # FedAvg warmup
        self._base_params = parameters
        return super().configure_fit(server_round, parameters, client_manager)

    def aggregate_fit(self, server_round, results, failures):
        if self._cluster_strategy is not None:
            return self._cluster_strategy.aggregate_fit(server_round, results, failures)
        agg = super().aggregate_fit(server_round, results, failures)
        if (not self._lia_done) and server_round >= self.warmup_rounds:
            # Run LIA phase:
            # 1) Ask each client to perform few local epochs from base model and send back parameters (delta producer)
            client_manager = self._server.client_manager  # internal
            all_clients = list(client_manager.all().values())
            # Prepare fit instructions with base params and small local epochs
            ins = FitIns(self._base_params, {"local_epochs": self.lia_local_epochs})
            lia_results = fl.server.client_proxy.enumeration.fit_clients(all_clients, ins, max_workers=8)
            # Build peer deltas list (convert to numpy arrays)
            deltas = []
            for client, fitres in lia_results:
                arrs = parameters_to_ndarrays(fitres.parameters)
                base = parameters_to_ndarrays(self._base_params)
                delta = [arrs[i]-base[i] for i in range(len(arrs))]
                deltas.append((int(client.cid), delta))
            # Optionally subsample peers per client for scoring
            peer_ids = [cid for cid,_ in deltas]
            if self.lia_max_peers and self.lia_max_peers < len(peer_ids):
                chosen_ids = np.random.choice(peer_ids, size=self.lia_max_peers, replace=False).tolist()
                deltas = [(cid, d) for (cid,d) in deltas if cid in chosen_ids]
            # 2) Ask each client to score peer deltas
            influence_rows = {}
            # prepare serialized peer deltas once (order matters)
            ordered = deltas
            peer_payload = json.dumps([ [dd.tolist() for dd in delta] for _,delta in ordered ])
            eval_ins = EvaluateIns(self._base_params, {"mode":"lia_score", "peer_deltas": peer_payload, "lia_scale": self.lia_scale})
            lia_scores = fl.server.client_proxy.enumeration.evaluate_clients(all_clients, eval_ins, max_workers=8)
            for client, evres in lia_scores:
                # metrics['lia_scores'] is a json list aligned with 'ordered'
                metrics = evres.metrics or {}
                scores = metrics.get("lia_scores", "[]")
                try:
                    arr = np.array(json.loads(scores), dtype=float)
                except Exception:
                    arr = np.zeros((len(ordered),), dtype=float)
                influence_rows[int(client.cid)] = arr
            # assemble influence matrix: rows by scorer (i), columns by peer index (j in ordered)
            # remap columns to peer cids
            peer_cids = [cid for cid,_ in ordered]
            # Build matrix of shape (num_clients, num_peers); fill missing with zeros
            all_ids = sorted([int(c.cid) for c in all_clients])
            mat = np.zeros((len(all_ids), len(peer_cids)), dtype=float)
            id_to_row = {cid:i for i,cid in enumerate(all_ids)}
            for cid, row in influence_rows.items():
                mat[id_to_row[cid], :len(row)] = row
            # 3) Cluster using OPTICS on influence rows
            mapping = cluster_optics(mat)
            # translate to cid->cluster_id only for clients present
            cid_to_cluster = {cid: mapping[id_to_row[cid]] for cid in all_ids}
            # 4) Switch to multi-model clustered strategy
            self._cluster_strategy = MultiModelClusterStrategy(
                logdir=self._logdir,
                initial_parameters=agg[0],
                cluster_map=cid_to_cluster,
                strategy_name="pfedlia",
                fraction_fit=self.fraction_fit,
                min_fit_clients=self.min_fit_clients,
                min_available_clients=self.min_available_clients,
                on_fit_config_fn=self._on_fit_config_fn,
            )
            self._lia_done = True
        return agg
