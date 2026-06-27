"""
轻量模型：MLP (PyTorch) 神经网络回归器（3,297 参数）。
"""

import numpy as np
import torch
import torch.nn as nn
from configs.lightweight_config import MLP_PARAMS


class ChargingTimeMLP(nn.Module):
    """充电剩余时间预测 MLP。"""

    def __init__(self, input_dim: int, hidden_dims: list[int] = [64, 32], dropout: float = 0.2):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class MLPWrapper:
    """sklearn 兼容包装器。"""

    def __init__(self, input_dim: int, params: dict | None = None):
        p = params or MLP_PARAMS
        self.input_dim = input_dim
        self.hidden_dims = p.get("hidden_dims", [64, 32])
        self.dropout = p.get("dropout", 0.2)
        self.lr = p.get("learning_rate", 0.001)
        self.batch_size = p.get("batch_size", 1024)
        self.epochs = p.get("epochs", 50)
        self.patience = p.get("patience", 10)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model: ChargingTimeMLP | None = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model = ChargingTimeMLP(self.input_dim, self.hidden_dims, self.dropout).to(self.device)
        ds = torch.utils.data.TensorDataset(
            torch.FloatTensor(X).to(self.device),
            torch.FloatTensor(y).to(self.device),
        )
        loader = torch.utils.data.DataLoader(ds, batch_size=self.batch_size, shuffle=True)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        crit = nn.MSELoss()

        best_loss, wait, best_state = float("inf"), 0, None
        for _ in range(self.epochs):
            self.model.train()
            loss_sum = 0.0
            for bx, by in loader:
                opt.zero_grad()
                loss = crit(self.model(bx), by)
                loss.backward()
                opt.step()
                loss_sum += loss.item()
            avg = loss_sum / len(loader)
            if avg < best_loss - 1e-4:
                best_loss, wait = avg, 0
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        if best_state:
            self.model.load_state_dict(best_state)

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            return self.model(torch.FloatTensor(X).to(self.device)).cpu().numpy()


def build_model(input_dim: int, params: dict | None = None) -> MLPWrapper:
    """构建轻量 MLP 模型（16→64→32→1，3,393 参数）。"""
    return MLPWrapper(input_dim, params or MLP_PARAMS)
