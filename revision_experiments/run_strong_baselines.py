"""Strong baselines adapted to the official classic_baselines protocol.

Architectures taken from the authors' public repos (cloned under third_party/):
  - STID:       zezhishao/STID (stid/arch/stid_arch.py)
  - Graph WaveNet: nnzhan/Graph-WaveNet (model.py)
  - AGCRN:      LeiBAI/AGCRN (model/AGCRN.py + AGCRNCell.py + AGCN.py)

Training / evaluation follow THIS project's protocol (not the authors' trainers):
  chronological 60/20/20, horizon 12, per-node z-score on the training split,
  Adam + val early stopping, test MAE/RMSE/MAPE in original units, forecasts
  clipped at zero, eval_stride=6. Numbers are computed here; nothing is copied
  from published tables.

Outputs only under revision_experiments/.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = "/workspace/classic_baselines-deliverables/revision_experiments"
TP = os.path.join(OUT, "third_party")
CB = "/workspace/classic_baselines"
sys.path.insert(0, CB)

from cl.data import load_series, node_scaler, split_series, window_starts, build_adj
from cl.metrics import NPAcc
from cl.utils import set_seed

RESULTS = os.path.join(OUT, "strong_baselines_results.jsonl")
CKPT_DIR = os.path.join(OUT, "strong_baselines_ckpts")
PRED_DIR = os.path.join(OUT, "strong_baselines_predictions")
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)


# -------------------- STID (from official arch, simplified forward) --------------------
class MLP(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.fc1 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=(1, 1), bias=True)
        self.fc2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=(1, 1), bias=True)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(0.15)

    def forward(self, x):
        return x + self.drop(self.act(self.fc2(self.act(self.fc1(x)))))


class STIDNet(nn.Module):
    """Reimplementation of STID forward for history [B,L,N,C] with C=[flow, tod, dow]."""

    def __init__(self, num_nodes, input_len=12, output_len=12, input_dim=1,
                 embed_dim=32, node_dim=32, temp_dim_tid=32, temp_dim_diw=32,
                 num_layer=3, time_of_day_size=288, day_of_week_size=7):
        super().__init__()
        self.num_nodes = num_nodes
        self.input_len = input_len
        self.input_dim = input_dim
        self.time_of_day_size = time_of_day_size
        self.day_of_week_size = day_of_week_size
        self.node_emb = nn.Parameter(torch.empty(num_nodes, node_dim))
        self.time_in_day_emb = nn.Parameter(torch.empty(time_of_day_size, temp_dim_tid))
        self.day_in_week_emb = nn.Parameter(torch.empty(day_of_week_size, temp_dim_diw))
        nn.init.xavier_uniform_(self.node_emb)
        nn.init.xavier_uniform_(self.time_in_day_emb)
        nn.init.xavier_uniform_(self.day_in_week_emb)
        self.time_series_emb_layer = nn.Conv2d(
            in_channels=input_dim * input_len, out_channels=embed_dim, kernel_size=(1, 1), bias=True)
        hidden = embed_dim + node_dim + temp_dim_tid + temp_dim_diw
        self.encoder = nn.Sequential(*[MLP(hidden) for _ in range(num_layer)])
        self.regression_layer = nn.Conv2d(hidden, output_len, kernel_size=(1, 1), bias=True)

    def forward(self, history_data):
        # history_data: [B, L, N, 3]  channels = flow, tod in [0,1), dow in [0,1) as fraction
        input_data = history_data[..., :self.input_dim]
        t_i_d = history_data[..., 1]
        d_i_w = history_data[..., 2]
        tid = self.time_in_day_emb[(t_i_d[:, -1, :] * self.time_of_day_size).long() % self.time_of_day_size]
        diw = self.day_in_week_emb[(d_i_w[:, -1, :] * self.day_of_week_size).long() % self.day_of_week_size]
        B, _, N, _ = input_data.shape
        x = input_data.transpose(1, 2).contiguous().view(B, N, -1).transpose(1, 2).unsqueeze(-1)
        ts = self.time_series_emb_layer(x)
        node = self.node_emb.unsqueeze(0).expand(B, -1, -1).transpose(1, 2).unsqueeze(-1)
        tem = [tid.transpose(1, 2).unsqueeze(-1), diw.transpose(1, 2).unsqueeze(-1)]
        hidden = torch.cat([ts, node] + tem, dim=1)
        hidden = self.encoder(hidden)
        return self.regression_layer(hidden).squeeze(-1).transpose(1, 2)  # B,N,H -> wait
        # regression: [B, H, N, 1] -> we want [B, N, H]
        # Conv2d out: [B, output_len, N, 1]


# fix STID forward return
def _stid_forward_fix(self, history_data):
    input_data = history_data[..., :self.input_dim]
    t_i_d = history_data[..., 1]
    d_i_w = history_data[..., 2]
    tid = self.time_in_day_emb[(t_i_d[:, -1, :] * self.time_of_day_size).long() % self.time_of_day_size]
    diw = self.day_in_week_emb[(d_i_w[:, -1, :] * self.day_of_week_size).long() % self.day_of_week_size]
    B, _, N, _ = input_data.shape
    x = input_data.transpose(1, 2).contiguous().view(B, N, -1).transpose(1, 2).unsqueeze(-1)
    ts = self.time_series_emb_layer(x)
    node = self.node_emb.unsqueeze(0).expand(B, -1, -1).transpose(1, 2).unsqueeze(-1)
    tem = [tid.transpose(1, 2).unsqueeze(-1), diw.transpose(1, 2).unsqueeze(-1)]
    hidden = torch.cat([ts, node] + tem, dim=1)
    hidden = self.encoder(hidden)
    pred = self.regression_layer(hidden)  # B, H, N, 1
    return pred.squeeze(-1).permute(0, 2, 1)  # B, N, H


STIDNet.forward = _stid_forward_fix


# -------------------- Graph WaveNet (from official model.py) --------------------
class nconv(nn.Module):
    def forward(self, x, A):
        return torch.einsum("ncvl,vw->ncwl", (x, A)).contiguous()


class linear(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.mlp = nn.Conv2d(c_in, c_out, kernel_size=(1, 1), bias=True)

    def forward(self, x):
        return self.mlp(x)


class gcn(nn.Module):
    def __init__(self, c_in, c_out, dropout, support_len=3, order=2):
        super().__init__()
        self.nconv = nconv()
        self.mlp = linear((order * support_len + 1) * c_in, c_out)
        self.dropout = dropout
        self.order = order

    def forward(self, x, support):
        out = [x]
        for a in support:
            x1 = self.nconv(x, a)
            out.append(x1)
            for k in range(2, self.order + 1):
                x2 = self.nconv(x1, a)
                out.append(x2)
                x1 = x2
        h = self.mlp(torch.cat(out, dim=1))
        return F.dropout(h, self.dropout, training=self.training)


class GraphWaveNet(nn.Module):
    def __init__(self, num_nodes, dropout=0.3, in_dim=2, out_dim=12,
                 residual_channels=32, dilation_channels=32, skip_channels=256,
                 end_channels=512, kernel_size=2, blocks=4, layers=2):
        super().__init__()
        self.dropout = dropout
        self.blocks = blocks
        self.layers = layers
        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.bn = nn.ModuleList()
        self.gconv = nn.ModuleList()
        self.start_conv = nn.Conv2d(in_dim, residual_channels, kernel_size=(1, 1))
        self.nodevec1 = nn.Parameter(torch.randn(num_nodes, 10), requires_grad=True)
        self.nodevec2 = nn.Parameter(torch.randn(10, num_nodes), requires_grad=True)
        receptive_field = 1
        supports_len = 1  # adaptive only
        for b in range(blocks):
            additional_scope = kernel_size - 1
            new_dilation = 1
            for i in range(layers):
                self.filter_convs.append(nn.Conv2d(residual_channels, dilation_channels,
                                                   kernel_size=(1, kernel_size), dilation=new_dilation))
                self.gate_convs.append(nn.Conv2d(residual_channels, dilation_channels,
                                                 kernel_size=(1, kernel_size), dilation=new_dilation))
                self.residual_convs.append(nn.Conv2d(dilation_channels, residual_channels, kernel_size=(1, 1)))
                self.skip_convs.append(nn.Conv2d(dilation_channels, skip_channels, kernel_size=(1, 1)))
                self.bn.append(nn.BatchNorm2d(residual_channels))
                self.gconv.append(gcn(dilation_channels, residual_channels, dropout, support_len=supports_len))
                new_dilation *= 2
                receptive_field += additional_scope
                additional_scope *= 2
        self.end_conv_1 = nn.Conv2d(skip_channels, end_channels, kernel_size=(1, 1), bias=True)
        self.end_conv_2 = nn.Conv2d(end_channels, out_dim, kernel_size=(1, 1), bias=True)
        self.receptive_field = receptive_field

    def forward(self, input):
        # input: [B, C, N, T]
        if input.size(3) < self.receptive_field:
            x = F.pad(input, (self.receptive_field - input.size(3), 0, 0, 0))
        else:
            x = input
        x = self.start_conv(x)
        skip = 0
        adp = F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=1)
        new_supports = [adp]
        for i in range(self.blocks * self.layers):
            residual = x
            filt = torch.tanh(self.filter_convs[i](residual))
            gate = torch.sigmoid(self.gate_convs[i](residual))
            x = filt * gate
            s = self.skip_convs[i](x)
            try:
                skip = skip[:, :, :, -s.size(3):]
            except Exception:
                skip = 0
            skip = s + skip
            x = self.gconv[i](x, new_supports)
            x = x + residual[:, :, :, -x.size(3):]
            x = self.bn[i](x)
        x = F.relu(skip)
        x = F.relu(self.end_conv_1(x))
        x = self.end_conv_2(x)  # B, H, N, 1 (typically)
        if x.size(-1) == 1:
            x = x.squeeze(-1)  # B,H,N
        return x.permute(0, 2, 1)  # B,N,H


# -------------------- AGCRN (from official) --------------------
class AVWGCN(nn.Module):
    def __init__(self, dim_in, dim_out, cheb_k, embed_dim):
        super().__init__()
        self.cheb_k = cheb_k
        self.weights_pool = nn.Parameter(torch.FloatTensor(embed_dim, cheb_k, dim_in, dim_out))
        self.bias_pool = nn.Parameter(torch.FloatTensor(embed_dim, dim_out))
        nn.init.xavier_uniform_(self.weights_pool)
        nn.init.zeros_(self.bias_pool)

    def forward(self, x, node_embeddings):
        node_num = node_embeddings.shape[0]
        supports = F.softmax(F.relu(torch.mm(node_embeddings, node_embeddings.t())), dim=1)
        support_set = [torch.eye(node_num, device=supports.device), supports]
        for k in range(2, self.cheb_k):
            support_set.append(torch.matmul(2 * supports, support_set[-1]) - support_set[-2])
        supports = torch.stack(support_set, dim=0)
        weights = torch.einsum("nd,dkio->nkio", node_embeddings, self.weights_pool)
        bias = torch.matmul(node_embeddings, self.bias_pool)
        x_g = torch.einsum("knm,bmc->bknc", supports, x).permute(0, 2, 1, 3)
        return torch.einsum("bnki,nkio->bno", x_g, weights) + bias


class AGCRNCell(nn.Module):
    def __init__(self, node_num, dim_in, dim_out, cheb_k, embed_dim):
        super().__init__()
        self.node_num = node_num
        self.hidden_dim = dim_out
        self.gate = AVWGCN(dim_in + dim_out, 2 * dim_out, cheb_k, embed_dim)
        self.update = AVWGCN(dim_in + dim_out, dim_out, cheb_k, embed_dim)

    def forward(self, x, state, node_embeddings):
        state = state.to(x.device)
        z_r = torch.sigmoid(self.gate(torch.cat((x, state), dim=-1), node_embeddings))
        z, r = torch.split(z_r, self.hidden_dim, dim=-1)
        hc = torch.tanh(self.update(torch.cat((x, z * state), dim=-1), node_embeddings))
        return r * state + (1 - r) * hc

    def init_hidden_state(self, batch_size):
        return torch.zeros(batch_size, self.node_num, self.hidden_dim)


class AGCRNNet(nn.Module):
    def __init__(self, num_nodes, input_dim=1, rnn_units=64, output_dim=1, horizon=12,
                 num_layers=2, cheb_k=2, embed_dim=10):
        super().__init__()
        self.num_node = num_nodes
        self.input_dim = input_dim
        self.hidden_dim = rnn_units
        self.output_dim = output_dim
        self.horizon = horizon
        self.num_layers = num_layers
        self.node_embeddings = nn.Parameter(torch.randn(num_nodes, embed_dim), requires_grad=True)
        self.cells = nn.ModuleList()
        self.cells.append(AGCRNCell(num_nodes, input_dim, rnn_units, cheb_k, embed_dim))
        for _ in range(1, num_layers):
            self.cells.append(AGCRNCell(num_nodes, rnn_units, rnn_units, cheb_k, embed_dim))
        self.end_conv = nn.Conv2d(1, horizon * output_dim, kernel_size=(1, rnn_units), bias=True)

    def forward(self, source):
        # source: B, T, N, D
        B = source.shape[0]
        states = [cell.init_hidden_state(B).to(source.device) for cell in self.cells]
        current = source
        for i, cell in enumerate(self.cells):
            state = states[i]
            inner = []
            for t in range(current.shape[1]):
                state = cell(current[:, t, :, :], state, self.node_embeddings)
                inner.append(state)
            current = torch.stack(inner, dim=1)
        output = current[:, -1:, :, :]  # B,1,N,hidden
        output = self.end_conv(output)  # B, H*C, N, 1
        output = output.squeeze(-1).reshape(B, self.horizon, self.output_dim, self.num_node)
        return output.permute(0, 3, 1, 2).squeeze(-1)  # B,N,H


# -------------------- data helpers --------------------
def make_windows(series, starts, T, H, spd, mu, sd, with_time=False):
    starts = np.asarray(starts)
    ix = starts[:, None] + np.arange(T)[None, :]
    iy = starts[:, None] + T + np.arange(H)[None, :]
    x_flow = series[ix].transpose(0, 2, 1)  # B,N,T
    y = series[iy].transpose(0, 2, 1)
    xn = (x_flow - mu[None, :, None]) / sd[None, :, None]
    yn = (y - mu[None, :, None]) / sd[None, :, None]
    if with_time:
        tod = (ix % spd) / float(spd)  # B,T
        dow = ((ix // spd) % 7) / 7.0
        # broadcast to N: B,T,N
        tod_b = np.repeat(tod[:, :, None], series.shape[1], axis=2)
        dow_b = np.repeat(dow[:, :, None], series.shape[1], axis=2)
        # STID wants [B,L,N,C]
        x = np.stack([xn.transpose(0, 2, 1), tod_b, dow_b], axis=-1).astype(np.float32)
    else:
        x = xn.astype(np.float32)
    return x, y.astype(np.float32), yn.astype(np.float32)


def done_keys():
    keys = set()
    if os.path.exists(RESULTS):
        for line in open(RESULTS):
            o = json.loads(line)
            keys.add((o["dataset"], o["method"], o["seed"]))
    return keys


def append(rec):
    with open(RESULTS, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(
        f"{rec['dataset']} {rec['method']:12s} s{rec['seed']} "
        f"MAE={rec['mae']:.3f} RMSE={rec['rmse']:.3f} val={rec['mae_val']:.3f} "
        f"steps={rec['steps_trained']} hit_cap={rec['hit_step_cap']} "
        f"train={rec['train_time']:.1f}s n_params={rec['n_params']}",
        flush=True,
    )


def build_model(name, num_nodes, T, H):
    if name == "stid":
        return STIDNet(num_nodes, input_len=T, output_len=H), True  # with_time
    if name == "gwnet":
        return GraphWaveNet(num_nodes, in_dim=2, out_dim=H), "gwnet"
    if name == "agcrn":
        return AGCRNNet(num_nodes, input_dim=1, horizon=H, rnn_units=64, num_layers=2), False
    raise ValueError(name)


def forward_model(name, model, x, with_time, spd, device):
    """x from make_windows; returns pred normalised [B,N,H]."""
    if name == "stid":
        # x already [B,L,N,3]
        return model(torch.from_numpy(x).to(device))
    if name == "gwnet":
        # need [B,C,N,T] with C=flow + tod
        # rebuild: xn is not separately available; x is [B,N,T] float when with_time False
        # For gwnet we pass with_time special - see train loop
        raise RuntimeError("use gwnet path")
    if name == "agcrn":
        # x [B,N,T] -> [B,T,N,1]
        xt = torch.from_numpy(x).to(device).permute(0, 2, 1).unsqueeze(-1)
        return model(xt)
    raise ValueError(name)


def train_one(series, name, seed, cfg):
    T, H, spd = cfg["T"], cfg["H"], cfg["spd"]
    set_seed(seed)
    device = torch.device("cpu")
    tr, va, te = split_series(series)
    n_tr, n_va = len(tr), len(va)
    mu, sd = node_scaler(tr)
    N = series.shape[1]
    model, time_mode = build_model(name, N, T, H)
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    tr_starts = window_starts(n_tr, T, H, 1)
    va_starts = n_tr + window_starts(n_va, T, H, cfg["val_stride"])
    te_starts = n_tr + n_va + window_starts(len(te), T, H, cfg["eval_stride"])
    rng = np.random.RandomState(seed)
    best, best_state, bad = float("inf"), None, 0
    hit_cap = True
    t0 = time.perf_counter()
    step = 0
    val_hist = []
    best_step = 0

    def batch_xy(starts_batch):
        if name == "stid":
            x, y, yn = make_windows(series, starts_batch, T, H, spd, mu, sd, with_time=True)
            pred = model(torch.from_numpy(x).to(device))
            return pred, torch.from_numpy(yn).to(device), y
        if name == "agcrn":
            x, y, yn = make_windows(series, starts_batch, T, H, spd, mu, sd, with_time=False)
            xt = torch.from_numpy(x).to(device).permute(0, 2, 1).unsqueeze(-1)  # B,T,N,1
            pred = model(xt)
            return pred, torch.from_numpy(yn).to(device), y
        if name == "gwnet":
            x, y, yn = make_windows(series, starts_batch, T, H, spd, mu, sd, with_time=False)
            # add tod channel: [B,2,N,T]
            ix = np.asarray(starts_batch)[:, None] + np.arange(T)[None, :]
            tod = ((ix % spd) / float(spd)).astype(np.float32)  # B,T
            tod = np.repeat(tod[:, None, :], N, axis=1)  # B,N,T
            inp = np.stack([x, tod], axis=1)  # B,2,N,T
            pred = model(torch.from_numpy(inp).to(device))
            return pred, torch.from_numpy(yn).to(device), y
        raise ValueError(name)

    for step in range(1, cfg["max_steps"] + 1):
        model.train()
        s = rng.choice(tr_starts, size=cfg["bs"], replace=len(tr_starts) < cfg["bs"])
        pred, yn, _ = batch_xy(s)
        loss = F.l1_loss(pred, yn)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if step % cfg["eval_every"] == 0 or step == cfg["max_steps"]:
            model.eval()
            acc = NPAcc(H)
            with torch.no_grad():
                for i in range(0, len(va_starts), cfg["eval_bs"]):
                    pred, _, y = batch_xy(va_starts[i:i + cfg["eval_bs"]])
                    p = pred.cpu().numpy() * sd[None, :, None] + mu[None, :, None]
                    acc.update(np.maximum(p, 0.0), y)
            val = acc.result()["mae"]
            val_hist.append([step, float(val)])
            print(f"  step {step} val_mae={val:.4f} best={min(best,val):.4f} elapsed={time.perf_counter()-t0:.0f}s", flush=True)
            if val < best:
                best, bad, best_step = val, 0, step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= cfg["patience"]:
                    hit_cap = False
                    break
    train_time = time.perf_counter() - t0
    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    acc = NPAcc(H)
    preds, ys = [], []
    with torch.no_grad():
        for i in range(0, len(te_starts), cfg["eval_bs"]):
            pred, _, y = batch_xy(te_starts[i:i + cfg["eval_bs"]])
            p = pred.cpu().numpy() * sd[None, :, None] + mu[None, :, None]
            p = np.maximum(p, 0.0)
            acc.update(p, y)
            preds.append(p)
            ys.append(y)
    res = acc.result()
    res.update(
        mae_val=best, train_time=train_time, steps_trained=step, hit_step_cap=hit_cap,
        n_params=int(sum(p.numel() for p in model.parameters())),
        T=T, H=H, best_step=best_step, val_history=val_hist, batch_size=cfg["bs"], implementation="reimpl_from_official_arch",
        source_repo={
            "stid": "https://github.com/zezhishao/STID",
            "gwnet": "https://github.com/nnzhan/Graph-WaveNet",
            "agcrn": "https://github.com/LeiBAI/AGCRN",
        }[name],
    )
    return res, np.concatenate(preds), np.concatenate(ys), best_state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="PEMS04,PEMS08")
    ap.add_argument("--models", default="stid,gwnet,agcrn")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--max_steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--eval_bs", type=int, default=16)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--data_dir", default="/workspace/classic_baselines/data")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg = dict(T=12, H=12, spd=288, eval_stride=6, val_stride=3,
               max_steps=a.max_steps, bs=a.bs, eval_bs=a.eval_bs,
               eval_every=a.eval_every, patience=a.patience, lr=a.lr, wd=a.wd)
    done = done_keys()
    for ds in a.datasets.split(","):
        series = load_series(ds, a.data_dir)
        for name in a.models.split(","):
            for seed in [int(s) for s in a.seeds.split(",")]:
                key = (ds, name, seed)
                if key in done:
                    print("skip", key, flush=True)
                    continue
                print(f"START {key}", flush=True)
                try:
                    res, pred, y, state = train_one(series, name, seed, cfg)
                except Exception as e:
                    rec = dict(kind="strong_baseline", dataset=ds, method=name, seed=seed,
                               error=str(e), status="failed")
                    append(rec)
                    continue
                tag = f"{ds}_{name}_s{seed}"
                torch.save(state, os.path.join(CKPT_DIR, tag + ".pt"))
                np.savez_compressed(os.path.join(PRED_DIR, tag + ".npz"), pred=pred, Y=y)
                rec = dict(kind="strong_baseline", dataset=ds, method=name, seed=seed,
                           hist_steps=int(len(split_series(series)[0])), status="ok", **res)
                append(rec)


if __name__ == "__main__":
    main()
