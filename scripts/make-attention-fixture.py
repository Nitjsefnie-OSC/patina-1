"""Reference numbers for crates/patina-predict, from PyTorch and scikit-learn.

    pip install torch scikit-learn
    python3 scripts/make-attention-fixture.py

Writes crates/patina-predict/tests/data/attention.json and logistic.json: a
small gated attention network, its answers for made-up patients, and its
weights after two rounds of AdamW; and a penalised logistic regression.
"""

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

OUT = Path(__file__).parent.parent / "crates/patina-predict/tests/data"


class Attention(torch.nn.Module):
    def __init__(self, dim, hidden, inner):
        super().__init__()
        self.project = torch.nn.Linear(dim, hidden)
        self.tanh = torch.nn.Linear(hidden, inner)
        self.gate = torch.nn.Linear(hidden, inner)
        self.weigh = torch.nn.Linear(inner, 1, bias=False)
        self.answer = torch.nn.Linear(hidden, 1)

    def forward(self, x):
        x = torch.relu(self.project(x))
        a = self.weigh(torch.tanh(self.tanh(x)) * torch.sigmoid(self.gate(x)))
        a = torch.softmax(a.T, dim=-1)
        return self.answer(a @ x)[:, 0], a[0]


def numbers(t):
    return [round(v, 9) for v in t.detach().flatten().tolist()]


def weights(net):
    return {n: {"shape": list(t.shape), "values": numbers(t)} for n, t in net.state_dict().items()}


def write(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(value) + "\n")


torch.manual_seed(1)
net = Attention(8, 6, 4)
patients = [(torch.randn(n, 8), positive) for n, positive in [(5, True), (3, False), (1, True)]]
said = {"before": weights(net), "patients": []}
for x, positive in patients:
    answer, a = net(x)
    said["patients"].append(
        {"tiles": numbers(x), "positive": positive, "answer": numbers(answer), "weights": numbers(a)}
    )
by = torch.optim.AdamW(net.parameters(), lr=0.01, weight_decay=0.1)
for x, positive in patients + patients:
    by.zero_grad()
    target = torch.tensor([float(positive)])
    torch.nn.functional.binary_cross_entropy_with_logits(net(x)[0], target).backward()
    by.step()
said["after"] = weights(net)
write("attention.json", said)

rng = np.random.default_rng(1)
x = rng.normal(size=(30, 40)) * rng.uniform(0.1, 10, size=40)
y = x[:, 0] / x[:, 0].std() + rng.normal(size=30) > 0.5
scaled = (x - x.mean(0)) / x.std(0)
fit = LogisticRegression(alpha=1.0, tol=1e-12, max_iter=100000).fit(scaled, y)
write(
    "logistic.json",
    {
        "x": x.round(9).tolist(),
        "y": y.tolist(),
        "p": fit.predict_proba(scaled)[:, 1].round(9).tolist(),
    },
)
