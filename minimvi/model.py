"""Propagation-first HGNN+ encoders with a three-way VCDN autoencoder."""
from itertools import combinations
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from .data import VIEWS


def mean_propagator(edges, n, device):
    # Same unweighted, duplicate-member-set merge as DHG Hypergraph(merge_op="mean").
    distinct = list(dict.fromkeys(tuple(sorted(e)) for e in edges.tolist()))
    nodes = np.array(distinct).ravel()
    groups = np.repeat(np.arange(len(distinct)), edges.shape[1])
    idx = torch.as_tensor(np.stack([nodes, groups]), device=device)
    h = torch.sparse_coo_tensor(idx, torch.ones(len(nodes), device=device),
                                (n, len(distinct))).coalesce()
    ht = h.t().coalesce()
    degree = torch.as_tensor(np.bincount(nodes, minlength=n), dtype=torch.float32, device=device)[:, None]
    def propagate(x):
        return torch.sparse.mm(h, torch.sparse.mm(ht, x) / edges.shape[1]) / degree
    return propagate


def init_linear(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight)
        nn.init.zeros_(m.bias)


class Branch(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.first = nn.Linear(d, 600)
        self.second = nn.Linear(600, 200)
        self.head = nn.Linear(200, 10)
        init_linear(self.head)
        self.drop = nn.Dropout(0.5)

    def encode(self, x, propagate):
        x = self.drop(F.relu(propagate(x)))
        x = self.drop(F.relu(propagate(self.first(x))))
        return propagate(self.second(x))


class Network(nn.Module):
    def __init__(self, dims, latent):
        super().__init__()
        self.views = nn.ModuleList(Branch(d) for d in dims)
        self.encoder = nn.Sequential(nn.Linear(1000, latent), nn.LeakyReLU(0.25))
        self.decoder = nn.Sequential(nn.Linear(latent, 512), nn.LeakyReLU(0.25), nn.Linear(512, sum(dims)))
        self.encoder.apply(init_linear)
        self.decoder.apply(init_linear)

    def embed(self, xs, prop):
        a,b,c = [v.head(v.encode(x, prop)).sigmoid() for v,x in zip(self.views, xs)]
        return self.encoder((a[:, :, None, None]*b[:, None, :, None]*c[:, None, None, :]).flatten(1))


def train(prepared, weightdir, graphdir, cfg, out):
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(cfg["threads"])
    device = cfg["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    xs = [torch.as_tensor(np.load(prepared / f"{v}_log.npy"), dtype=torch.float32, device=device) for v in VIEWS]
    dims = [x.shape[1] for x in xs]
    prop = mean_propagator(np.load(graphdir / "centered_edges.npy"), len(xs[0]), device)
    w = pd.read_csv(weightdir/"weights.tsv", sep="\t").set_index("view").loc[list(VIEWS),"weight"].to_numpy()
    net = Network(dims, cfg["latent_dim"]).to(device)
    opt = torch.optim.Adam([{"params":net.views.parameters(),"lr":5e-4},
                            {"params":net.encoder.parameters(),"lr":1e-3},
                            {"params":net.decoder.parameters(),"lr":1e-3}])
    con = torch.optim.Adam([p for v in net.views for layer in (v.first,v.second) for p in layer.parameters()], lr=1e-4)
    for epoch in range(cfg["epochs"]+1):
        opt.zero_grad()
        recon = net.decoder(net.embed(xs, prop)).split(dims, dim=1)
        loss = sum(float(wi)*F.mse_loss(y,x) for wi,y,x in zip(w,recon,xs))
        loss.backward()
        opt.step()
        if cfg["consistency_weight"] > 0 and epoch >= cfg["consistency_warmup"]:
            con.zero_grad()
            views = [F.normalize(v.encode(x, prop),dim=1) for v,x in zip(net.views,xs)]
            consistency = sum((a-b).square().sum(1).mean() for a,b in combinations(views,2))/3
            (cfg["consistency_weight"]*consistency).backward()
            con.step()
        if epoch % 50 == 0:
            print(f"  epoch={epoch} reconstruction={loss.item():.5g}", flush=True)
    net.eval()
    with torch.no_grad():
        z = net.embed(xs, prop).cpu().numpy()
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite latent representation")
    np.save(out / "encoder_latent_all.npy", z)
    if cfg["save_models"]:
        torch.save(net.state_dict(), out / "model.pt")
