from typing import Dict, List, Tuple, Optional
import torch, time, json
import torch.nn as nn
from torch.utils.data import DataLoader
import flwr as fl
from copy import deepcopy

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total, correct, loss_sum = 0, 0, 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * yb.size(0)
        total += yb.size(0)
        correct += (logits.argmax(1) == yb).sum().item()
    return loss_sum/total, correct/total

def evaluate_model(model, loader, criterion, device):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss_sum += loss.item() * yb.size(0)
            total += yb.size(0)
            correct += (logits.argmax(1) == yb).sum().item()
    return loss_sum/total, correct/total

class FedClient(fl.client.NumPyClient):
    def __init__(self, cid: int, model_fn, trainset, valset, batch_size: int, lr: float, local_epochs: int):
        self.cid = int(cid)
        self.model = model_fn()
        self.device = get_device()
        self.model.to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.lr = lr
        self.local_epochs = local_epochs
        self.train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=0)
        self.val_loader = DataLoader(valset, batch_size=batch_size, shuffle=False, num_workers=0)

    def get_parameters(self, config):
        return [t.cpu().numpy() for t in self.model.state_dict().values()]

    def set_parameters(self, parameters):
        sd = self.model.state_dict()
        for (k, _), p in zip(sd.items(), parameters):
            sd[k] = torch.tensor(p)
        self.model.load_state_dict(sd, strict=True)

    def fit(self, parameters, config):
        # Config may contain 'lia_mode'
        self.set_parameters(parameters)
        lr = float(config.get("lr", self.lr))
        local_epochs = int(config.get("local_epochs", self.local_epochs))
        optimizer = torch.optim.SGD(self.model.parameters(), lr=lr, momentum=0.9)
        # Train
        for _ in range(local_epochs):
            train_one_epoch(self.model, self.train_loader, self.criterion, optimizer, self.device)
        # Return updated parameters
        params = [t.cpu().detach().numpy() for t in self.model.state_dict().values()]
        # Return metrics
        vloss, vacc = evaluate_model(self.model, self.val_loader, self.criterion, self.device)
        metrics = {"val_loss": float(vloss), "val_acc": float(vacc)}
        return params, len(self.train_loader.dataset), metrics

    def evaluate(self, parameters, config):
        # Two modes: normal evaluation, or LIA scoring for a list of peer deltas
        mode = config.get("mode", "eval")
        if mode == "lia_score":
            # parameters should be base (theta0). config carries peer_deltas (json)
            self.set_parameters(parameters)
            base_loss, _ = evaluate_model(self.model, self.val_loader, self.criterion, self.device)
            peer_deltas_json = config.get("peer_deltas", "[]")
            try:
                peer_deltas = json.loads(peer_deltas_json)
            except Exception:
                peer_deltas = []
            # influence for each peer: sum_z[L(z, theta0) - L(z, theta0 + delta)]
            scores = []
            # Make a copy model once
            base_state = [p.clone().to(self.device) for p in self.model.state_dict().values()]
            for delta in peer_deltas:
                # apply delta with scale
                scale = float(config.get("lia_scale", 1.0))
                # load base
                sd = self.model.state_dict()
                for (k, _), p, d in zip(sd.items(), base_state, delta):
                    sd[k] = p + torch.tensor(d, device=self.device)*scale
                self.model.load_state_dict(sd, strict=True)
                loss_new, _ = evaluate_model(self.model, self.val_loader, self.criterion, self.device)
                scores.append(float(base_loss - loss_new))
            # restore
            sd = self.model.state_dict()
            for (k, _), p in zip(sd.items(), base_state):
                sd[k] = p
            self.model.load_state_dict(sd, strict=True)
            # Return as metrics; loss required by Flower, so return base_loss
            metrics = {"lia_scores": json.dumps(scores)}
            return base_loss, len(self.val_loader.dataset), metrics
        else:
            self.set_parameters(parameters)
            vloss, vacc = evaluate_model(self.model, self.val_loader, self.criterion, self.device)
            return vloss, len(self.val_loader.dataset), {"val_acc": float(vacc)}
