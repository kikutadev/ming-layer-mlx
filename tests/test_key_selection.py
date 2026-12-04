import mlx.core as mx
from tools.probe_key_selection import query_samples,importance,compact_indices,attention

def test_key_selection_retains_reference_and_full_selection_exact():
    q,k,v=[mx.random.normal((20,16)) for _ in range(3)]
    rows=query_samples(20,16,4,2)
    scores,p=importance(q,k,rows,16)
    ix=compact_indices(scores,20,16,.25)
    assert len(ix)==8 and ix[-4:].tolist()==[16,17,18,19]
    full=compact_indices(scores,20,16,1.)
    assert mx.array_equal(attention(q,k,v),attention(q,k,v,full)).item()
    assert mx.all(mx.isfinite(attention(q,k,v,ix))).item()
