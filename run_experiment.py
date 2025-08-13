import argparse, os, time, json, numpy as np, random
import flwr as fl
import torch
from functools import partial
from datasets import load_dataset, pathological_partition, noisy_partition, make_federated_splits
from models import make_model
from client import FedClient
from flwr.simulation import start_simulation
from flwr.common import ndarrays_to_parameters
from strategies.fedavg_strategy import TimedFedAvg
from strategies.fesm_strategy import FeSEMOrchestrator
from strategies.pfedlia_strategy import PFedLIAOrchestrator

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def gen_run_dir(base="runs"):
    ts = time.strftime("%Y%m%d_%H%M%S")
    path = os.path.join(base, f"run_{ts}")
    os.makedirs(path, exist_ok=True)
    return path

def client_fn_factory(client_data, model_name, dataset_name, num_classes, batch_size, lr, local_epochs):
    def model_fn():
        return make_model(model_name, num_classes, dataset_name)
    def client_fn(cid: str):
        cid_int = int(cid)
        d = client_data[cid_int]
        return FedClient(cid_int, model_fn, d["train"], d["val"], batch_size, lr, local_epochs)
    return client_fn

def initial_parameters(model_name, dataset_name, num_classes):
    m = make_model(model_name, num_classes, dataset_name)
    arrs = [t.detach().cpu().numpy() for t in m.state_dict().values()]
    return ndarrays_to_parameters(arrs)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=["fedavg","fesm","pfedlia"], required=True)
    ap.add_argument("--dataset", choices=["mnist","fashionmnist","cifar10"], default="mnist")
    ap.add_argument("--model", choices=["mlp","cnn","resnet18"], default="cnn")
    ap.add_argument("--partition", choices=["pathological","noisy"], default="pathological")
    ap.add_argument("--num-clients", type=int, default=20)
    ap.add_argument("--num-rounds", type=int, default=30)
    ap.add_argument("--fraction-fit", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--warmup-rounds", type=int, default=10)
    ap.add_argument("--k", type=int, default=3, help="FeSEM K clusters")
    ap.add_argument("--lia-local-epochs", type=int, default=2)
    ap.add_argument("--lia-scale", type=float, default=1.0)
    ap.add_argument("--lia-max-peers", type=int, default=0, help="0 -> use all")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    run_dir = gen_run_dir()
    # Load dataset
    trainset, testset, num_classes = load_dataset(args.dataset, data_dir="./data")
    # Partition
    num_clusters = max(2, args.k) if args.strategy=="fesm" else 5
    if args.partition == "pathological":
        client_indices, client_to_cluster_seed = pathological_partition(trainset, args.num_clients, num_clusters, num_classes)
    else:
        client_indices, client_to_cluster_seed = noisy_partition(trainset, args.num_clients, num_clusters, num_classes, extra_per_client=1)
    client_data = make_federated_splits(trainset, val_ratio=0.25, client_indices=client_indices)
    # Client function
    cfn = client_fn_factory(client_data, args.model, args.dataset, num_classes, args.batch_size, args.lr, args.local_epochs)
    # Initial params
    init_params = initial_parameters(args.model, args.dataset, num_classes)

    # Config function for local epochs / lr
    def on_fit_config_fn(server_round: int):
        return {"lr": args.lr, "local_epochs": args.local_epochs}

    # Strategy
    if args.strategy == "fedavg":
        strat = TimedFedAvg(logdir=run_dir, on_fit_config_fn=on_fit_config_fn, fraction_fit=args.fraction_fit,
                            min_fit_clients=max(2, int(args.fraction_fit*args.num_clients)),
                            min_available_clients=args.num_clients, initial_parameters=init_params)
    elif args.strategy == "fesm":
        strat = FeSEMOrchestrator(logdir=run_dir, k=args.k, warmup_rounds=args.warmup_rounds,
                                  on_fit_config_fn=on_fit_config_fn, fraction_fit=args.fraction_fit,
                                  min_fit_clients=max(2, int(args.fraction_fit*args.num_clients)),
                                  min_available_clients=args.num_clients, initial_parameters=init_params)
    else:
        strat = PFedLIAOrchestrator(logdir=run_dir, warmup_rounds=args.warmup_rounds,
                                    lia_local_epochs=args.lia_local_epochs, lia_scale=args.lia_scale,
                                    lia_max_peers=args.lia_max_peers, on_fit_config_fn=on_fit_config_fn,
                                    fraction_fit=args.fraction_fit,
                                    min_fit_clients=max(2, int(args.fraction_fit*args.num_clients)),
                                    min_available_clients=args.num_clients, initial_parameters=init_params)
    # Start simulation
    start_simulation(
        client_fn=cfn,
        num_clients=args.num_clients,
        config=fl.server.ServerConfig(num_rounds=args.num_rounds),
        strategy=strat,
        client_resources={"num_cpus": 1, "num_gpus": 0.0},
    )

    # Save config for reproducibility
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    print("Run logs at:", run_dir)

if __name__ == "__main__":
    main()
