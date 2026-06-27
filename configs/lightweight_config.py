"""
轻量模型配置：MLP (PyTorch) 模型超参数。
"""

# ===== MLP 参数 (轻量模型) =====
MLP_PARAMS = {
    "hidden_dims": [64, 32],
    "dropout": 0.2,
    "learning_rate": 0.001,
    "batch_size": 1024,
    "epochs": 50,
    "patience": 10,  # early stopping
}
