from typing import Tuple, List, Dict
import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms
import numpy as np
import math, random

def get_transforms(name: str):
    if name in ["mnist", "fashionmnist"]:
        tx = transforms.Compose([transforms.ToTensor()])
    elif name in ["cifar10"]:
        tx = transforms.Compose([transforms.ToTensor()])
    else:
        raise ValueError(f"Unknown dataset {name}")
    return tx

def load_dataset(name: str, data_dir: str = "./data"):
    tx = get_transforms(name)
    if name == "mnist":
        train = datasets.MNIST(data_dir, train=True, download=True, transform=tx)
        test = datasets.MNIST(data_dir, train=False, download=True, transform=tx)
        num_classes = 10
    elif name == "fashionmnist":
        train = datasets.FashionMNIST(data_dir, train=True, download=True, transform=tx)
        test = datasets.FashionMNIST(data_dir, train=False, download=True, transform=tx)
        num_classes = 10
    elif name == "cifar10":
        train = datasets.CIFAR10(data_dir, train=True, download=True, transform=tx)
        test = datasets.CIFAR10(data_dir, train=False, download=True, transform=tx)
        num_classes = 10
    else:
        raise ValueError(f"Unknown dataset {name}")
    return train, test, num_classes

def _labels_of(dataset):
    if hasattr(dataset, "targets"):
        return np.array(dataset.targets)
    # torchvision stores labels differently for some datasets
    return np.array([y for _, y in dataset])

def pathological_partition(trainset, num_clients: int, num_clusters: int, num_classes: int):
    labels = _labels_of(trainset)
    # Assign classes exclusively to clusters
    classes_per_cluster = math.ceil(num_classes / num_clusters)
    assignment = {}
    class_order = list(range(num_classes))
    # fixed order split
    for c in range(num_clusters):
        assignment[c] = class_order[c*classes_per_cluster:(c+1)*classes_per_cluster]
    # map clients to clusters in round-robin
    client_to_cluster = {cid: cid % num_clusters for cid in range(num_clients)}
    client_indices = {cid: [] for cid in range(num_clients)}
    for cls, idxs in ((cls, np.where(labels==cls)[0]) for cls in range(num_classes)):
        # distribute indices for this class across clients belonging to the cluster that owns this class
        # find cluster that has this class
        target_clusters = [cl for cl, clslst in assignment.items() if cls in clslst]
        if not target_clusters: 
            continue
        cl = target_clusters[0]
        clients_in_cluster = [cid for cid, cc in client_to_cluster.items() if cc == cl]
        # split idxs across those clients
        splits = np.array_split(np.random.permutation(idxs), len(clients_in_cluster))
        for s, cid in zip(splits, clients_in_cluster):
            client_indices[cid].extend(s.tolist())
    return client_indices, client_to_cluster

def noisy_partition(trainset, num_clients: int, num_clusters: int, num_classes: int, extra_per_client: int = 1):
    client_indices, client_to_cluster = pathological_partition(trainset, num_clients, num_clusters, num_classes)
    labels = _labels_of(trainset)
    # add random extra classes examples to each client
    for cid in range(num_clients):
        current = set(labels[client_indices[cid]].tolist())
        remaining = [c for c in range(num_classes) if c not in current]
        if not remaining:
            continue
        chosen = np.random.choice(remaining, size=min(extra_per_client, len(remaining)), replace=False)
        # grab a small chunk of those classes
        add_idx = []
        for cls in chosen:
            cls_idx = np.where(labels==cls)[0]
            take = cls_idx[:max(1, len(cls_idx)//(10*num_clients))]  # small slice
            add_idx.extend(take.tolist())
        client_indices[cid].extend(add_idx)
    return client_indices, client_to_cluster

def make_federated_splits(trainset, val_ratio: float, client_indices: Dict[int, List[int]]):
    # For each client, split into train/val
    client_data = {}
    for cid, idxs in client_indices.items():
        if len(idxs) < 2:
            idxs = idxs + idxs  # duplicate if tiny
        idxs = np.random.permutation(idxs).tolist()
        val_size = max(1, int(len(idxs) * val_ratio))
        val_idx = idxs[:val_size]
        tr_idx = idxs[val_size:]
        client_data[cid] = {
            "train": Subset(trainset, tr_idx),
            "val": Subset(trainset, val_idx)
        }
    return client_data
