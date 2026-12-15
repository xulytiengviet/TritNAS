"""Shared-weight training and REINFORCE controller; estimates are not device measurements."""
import random
import torch
from torch import nn
from .model import SPACE, Supernet, jepa_loss, diagnostics
from .features import FEATURE_DIM

def estimate(a):
    shapes=[(a.width,FEATURE_DIM)]+[(a.width,a.width)]*(a.depth+1)
    params=sum(m*n for m,n in shapes)
    weight_bytes=sum(((m*n+4)//5+4*m) if a.precision=="trit" else 4*m*n for m,n in shapes)
    return {"parameters":params,"weight_bytes":weight_bytes,
            "macs_per_prediction":params,"activation_lower_bound_bytes":4*(FEATURE_DIM+3*a.width)}

def search(train, valid, steps=60, budget=125000, seed=42):
    if steps<1 or budget<1 or len(train[0])<2 or len(valid[0])<2:
        raise ValueError("invalid search settings")
    torch.manual_seed(seed)
    rng=random.Random(seed)
    model=Supernet()
    opt=torch.optim.Adam(model.parameters(), lr=0.003)
    logits=nn.Parameter(torch.zeros(len(SPACE)))
    policy=torch.optim.Adam([logits],lr=0.03)
    allowed=[i for i,a in enumerate(SPACE) if estimate(a)["weight_bytes"]<=budget]
    if not allowed:
        raise ValueError("no architecture fits weight budget")
    idx=torch.tensor(allowed)
    baseline=0.
    for _ in range(steps):
        a=SPACE[rng.choice(allowed)]
        opt.zero_grad()
        loss=jepa_loss(model,*train,a)
        loss.backward()
        opt.step()
        dist=torch.distributions.Categorical(logits=logits[idx])
        choice=dist.sample()
        a=SPACE[allowed[int(choice)]]
        with torch.no_grad():
            reward=-float(jepa_loss(model,*valid,a))-0.05*estimate(a)["weight_bytes"]/budget
        policy.zero_grad()
        (-(reward-baseline)*dist.log_prob(choice)-0.005*dist.entropy()).backward()
        policy.step()
        baseline=.9*baseline+.1*reward
    rows=[]
    with torch.no_grad():
        for i in allowed:
            a=SPACE[i]
            e=estimate(a)
            loss=float(jepa_loss(model,*valid,a))
            d=diagnostics(model.encode(valid[1],a))
            rows.append({"arch":a,"validation_loss":loss,**e,**d,
                         "controller_probability":float(torch.softmax(logits[idx],0)[allowed.index(i)]),
                         "score":loss+0.05*e["weight_bytes"]/budget})
    # Proxy ranking; final independent retraining/test is required for research conclusions.
    rows.sort(key=lambda r:r["score"])
    return model, rows
