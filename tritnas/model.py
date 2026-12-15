"""ENAS-inspired shared prefix supernet + joint embedding predictive objective."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from .ternary import ste
from .features import FEATURE_DIM

@dataclass(frozen=True)
class Arch:
    width: int
    depth: int
    precision: str
    def __post_init__(self):
        if self.width not in (27,54,81,108) or self.depth not in (1,2,3) or self.precision not in ("trit","fp32"):
            raise ValueError("architecture outside search space")

SPACE = tuple(Arch(w,d,p) for w in (27,54,81,108) for d in (1,2,3) for p in ("trit","fp32"))

class Supernet(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Parameter(torch.randn(108, FEATURE_DIM)*0.03)
        self.blocks = nn.ParameterList(nn.Parameter(torch.randn(108,108)*0.05) for _ in range(3))
        self.predict = nn.Parameter(torch.randn(108,108)*0.05)

    def linear(self, x, w, a):
        return F.linear(x, ste(w) if a.precision=="trit" else w)

    def encode(self, x, a):
        n = a.width
        z = self.linear(x, self.input[:n], a)
        for w in self.blocks[:a.depth]:
            z = z + torch.tanh(self.linear(z, w[:n,:n], a))
        return z

    def forward(self, x, a):
        return self.linear(self.encode(x,a), self.predict[:a.width,:a.width], a)

    def weights(self, a):
        n=a.width
        return {"input":self.input[:n], **{f"block_{i}":w[:n,:n] for i,w in enumerate(self.blocks[:a.depth])}, "predict":self.predict[:n,:n]}

def diagnostics(z):
    z=z-z.mean(0)
    sv=torch.linalg.svdvals(z.detach())
    p=sv.square()
    p=p/p.sum().clamp_min(1e-12)
    rank=torch.exp(-(p*p.clamp_min(1e-12).log()).sum())
    rank=torch.where(sv.sum()>1e-10,rank,torch.zeros_like(rank))
    return {"mean_std":float(z.detach().std(0,unbiased=False).mean()),"effective_rank":float(rank)}

def jepa_loss(model, x, y, a, variance_weight=1.0, covariance_weight=0.04):
    target=model.encode(y,a)
    pred=model(x,a)
    # Jointly trained target; not EMA teacher. Variance/covariance terms discourage collapse.
    mse=F.mse_loss(pred,target)
    var=F.relu(0.15-(target.var(0,unbiased=False)+1e-4).sqrt()).mean()
    z=target-target.mean(0)
    cov=z.T@z/max(1,len(z)-1)
    off=cov-torch.diag(torch.diagonal(cov))
    return mse+variance_weight*var+covariance_weight*off.square().mean()
