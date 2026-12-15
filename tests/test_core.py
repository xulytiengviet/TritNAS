import numpy as np
import torch
import pytest
from tritnas.ternary import pack5,unpack5
from tritnas.features import base27_ids,features
from tritnas.ir import plan
from tritnas.model import Arch,Supernet,diagnostics
from tritnas.search import search,estimate
from tritnas.export import export,predict_reference

@pytest.mark.parametrize("n",[0,1,4,5,6,27,100])
def test_pack(n):
    a=np.resize(np.array([-1,0,1]),n)
    assert np.array_equal(unpack5(pack5(a),n),a)
def test_bad_pack():
    with pytest.raises(ValueError): pack5([0,0.5])
    with pytest.raises(ValueError): unpack5(bytes([255]),5)
def test_base27():
    assert base27_ids("az ")==[0,25,26]
    with pytest.raises(ValueError): base27_ids("á")
    assert features("ma","ma")[1]["source"] != features("má","ma")[1]["source"]
def test_ir():
    a=torch.randn(2,3); b=torch.randn(4,3)
    p=plan(["row k","col k"],"row col",a,b)
    assert torch.allclose(p.run(a,b),a@b.T)
    with pytest.raises(ValueError): p.run(a,b[:2])
def test_collapse():
    assert diagnostics(torch.zeros(4,27))["effective_rank"]==0
@pytest.mark.parametrize("precision",["trit","fp32"])
def test_export(tmp_path,precision):
    a=Arch(27,2,precision); model=Supernet()
    x=torch.rand(4,283)
    out=tmp_path/"model"
    export(model,a,out)
    np.testing.assert_allclose(predict_reference(out,x.numpy()),model(x,a).detach().numpy(),atol=1e-6,rtol=1e-5)
    (out/"input.bin").write_bytes(b"bad")
    with pytest.raises(ValueError): predict_reference(out,x.numpy())
def test_search():
    torch.set_num_threads(1)
    x=torch.rand(8,283); y=torch.rand(8,283)
    m,rows=search((x[:4],y[:4]),(x[4:],y[4:]),steps=3,budget=5000)
    assert rows and all(r["weight_bytes"]<=5000 for r in rows)
    assert rows[0]["score"]<=rows[-1]["score"]
    with pytest.raises(ValueError): search((x,y),(x,y),steps=1,budget=1)
