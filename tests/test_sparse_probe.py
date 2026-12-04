import numpy as np
import mlx.core as mx
from tools.probe_attention_sparsity import select_blocks, token_indices, gathered_sdpa, sampled_errors


def test_mandatory_and_partial_block():
    x=np.random.default_rng(4).normal(size=(19,8)).astype(np.float32)
    sel=select_blocks(x,x,4,.25,15)
    assert sel.shape==(5,3)
    for i,row in enumerate(sel):
        assert i in row and 3 in row and 4 in row
    idx,valid=token_indices(sel,4,len(x))
    assert idx.max()<19
    assert not valid.all()


def test_gather_matches_explicit_mask():
    rng=np.random.default_rng(42)
    with mx.stream(mx.cpu):
        q,k,v=[mx.array(rng.normal(size=(19,8)).astype(np.float32)) for _ in range(3)]
        sel=select_blocks(np.asarray(q),np.asarray(k),4,.5,15)
        idx,valid=token_indices(sel,4,len(q))
        mask=np.zeros((19,19),bool)
        for i in range(19):mask[i,idx[i//4,valid[i//4]]]=True
        expected=mx.softmax(mx.where(mx.array(mask),(q@k.T)/8**.5,-mx.inf),axis=-1)@v
        actual=gathered_sdpa(q,k,v,sel,4)
        assert np.allclose(np.asarray(actual),np.asarray(expected),atol=1e-5)
        full=select_blocks(np.asarray(q),np.asarray(k),4,1.,15)
        e=sampled_errors(q,k,v,full,4)
        assert abs(e['mass_mean']-1)<1e-6 and e['relative_rmse']<1e-6
