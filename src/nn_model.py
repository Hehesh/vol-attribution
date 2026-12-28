"""Small neural forecaster for log realized variance, trained as a seed ensemble.

An ensemble of `seeds` independent MLPs is trained in one batched pass and the
log-variance predictions are averaged. Averaging inside each coalition fit is the
noise control: coalition utilities then differ mainly because of the DATA, not the
random initialisation. All standardisation uses the coalition's own training rows.
"""
from __future__ import annotations

import numpy as np
import torch

torch.set_num_threads(1)


def _init_params(seeds, n_in, hidden):
    gens = [torch.Generator().manual_seed(int(s)) for s in seeds]

    def uniform(shape, fan_in, g):
        bound = 1.0 / np.sqrt(fan_in)
        return (torch.rand(shape, generator=g) * 2 - 1) * bound

    w1 = torch.stack([uniform((n_in, hidden), n_in, g) for g in gens])
    b1 = torch.zeros(len(seeds), 1, hidden)
    w2 = torch.stack([uniform((hidden, hidden), hidden, g) for g in gens])
    b2 = torch.zeros(len(seeds), 1, hidden)
    w3 = torch.stack([uniform((hidden, 1), hidden, g) for g in gens])
    b3 = torch.zeros(len(seeds), 1, 1)
    params = [w1, b1, w2, b2, w3, b3]
    for p in params:
        p.requires_grad_(True)
    return params


def _forward(params, x):
    w1, b1, w2, b2, w3, b3 = params
    h = torch.tanh(torch.bmm(x, w1) + b1)
    h = torch.tanh(torch.bmm(h, w2) + b2)
    return torch.bmm(h, w3) + b3


def fit_predict_nn(x_train, y_train, x_pred, seeds=(0, 1, 2), hidden=16, epochs=150, lr=0.01, weight_decay=1e-4):
    """Return averaged log-variance predictions for x_pred (any leading shape ending in n_in)."""
    x_train = np.asarray(x_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    mu, sd = x_train.mean(axis=0), x_train.std(axis=0)
    sd[sd == 0] = 1.0
    y_mu, y_sd = y_train.mean(), y_train.std() or 1.0
    xt = torch.tensor((x_train - mu) / sd, dtype=torch.float32)
    yt = torch.tensor((y_train - y_mu) / y_sd, dtype=torch.float32)
    s = len(seeds)
    xb, yb = xt.unsqueeze(0).expand(s, -1, -1), yt.view(1, -1, 1).expand(s, -1, -1)
    params = _init_params(seeds, xt.shape[1], hidden)
    opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((_forward(params, xb) - yb) ** 2).mean()
        loss.backward()
        opt.step()
    x_pred = np.asarray(x_pred, dtype=np.float64)
    shape = x_pred.shape[:-1]
    xp = torch.tensor((x_pred.reshape(-1, x_pred.shape[-1]) - mu) / sd, dtype=torch.float32)
    with torch.no_grad():
        out = _forward(params, xp.unsqueeze(0).expand(s, -1, -1)).mean(dim=0).squeeze(-1).numpy()
    return (out * y_sd + y_mu).reshape(shape)
