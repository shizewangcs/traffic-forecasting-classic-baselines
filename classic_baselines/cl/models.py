"""Node-count-agnostic forecasting backbones.

All models take x of shape (B, N, T) (already normalised) and return
(B, N, H). `encode` gives a hidden state (B, N, d); `head` maps it to the
forecast. The same weights work for any number of nodes N, which is what makes
cross-region transfer between networks of different size possible.
"""
import torch
import torch.nn as nn


class Backbone(nn.Module):
    def __init__(self, d, horizon):
        super().__init__()
        self.d = d
        self.horizon = horizon
        self.head = nn.Linear(d, horizon)

    def encode(self, x):
        raise NotImplementedError

    def set_graph(self, adj):
        pass

    def forward(self, x, return_hidden=False):
        h = self.encode(x)
        y = self.head(h)
        return (y, h) if return_hidden else y


class LSTMNet(Backbone):
    def __init__(self, d=64, horizon=12, layers=2, **kw):
        super().__init__(d, horizon)
        self.rnn = nn.LSTM(1, d, num_layers=layers, batch_first=True)

    def encode(self, x):
        B, N, T = x.shape
        out, _ = self.rnn(x.reshape(B * N, T, 1))
        return out[:, -1].reshape(B, N, self.d)


class TransformerNet(Backbone):
    def __init__(self, d=64, horizon=12, in_len=12, layers=2, heads=4, **kw):
        super().__init__(d, horizon)
        self.inp = nn.Linear(1, d)
        self.pos = nn.Parameter(torch.zeros(1, in_len, d))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=heads, dim_feedforward=2 * d, dropout=0.1,
            batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=layers,
                                         enable_nested_tensor=False)

    def encode(self, x):
        B, N, T = x.shape
        z = self.inp(x.reshape(B * N, T, 1)) + self.pos[:, :T]
        z = self.enc(z)
        return z.mean(1).reshape(B, N, self.d)


class GCRNN(Backbone):
    """GRU temporal encoder followed by graph convolution layers. The adjacency
    is supplied at run time with set_graph (built from the data of whichever
    region the model is applied to), so N may differ between regions."""

    def __init__(self, d=64, horizon=12, layers=2, **kw):
        super().__init__(d, horizon)
        self.gru = nn.GRU(1, d, batch_first=True)
        self.gc = nn.ModuleList([nn.Linear(d, d) for _ in range(layers)])
        self.adj = None

    def set_graph(self, adj):
        self.adj = torch.as_tensor(adj, dtype=torch.float32)

    def encode(self, x):
        if self.adj is None:
            raise RuntimeError("call set_graph(adj) first")
        B, N, T = x.shape
        out, _ = self.gru(x.reshape(B * N, T, 1))
        h = out[:, -1].reshape(B, N, self.d)
        if self.adj.device != h.device:
            self.adj = self.adj.to(h.device)
        for lin in self.gc:
            h = h + torch.relu(torch.matmul(self.adj, lin(h)))
        return h


MODELS = {"lstm": LSTMNet, "transformer": TransformerNet, "gcrnn": GCRNN}


def build_model(name, in_len=12, horizon=12, d=64):
    if name not in MODELS:
        raise ValueError(f"unknown backbone {name}; choose from {list(MODELS)}")
    return MODELS[name](d=d, horizon=horizon, in_len=in_len)
