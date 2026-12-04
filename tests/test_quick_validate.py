import mlx.core as mx
import numpy as np
from tools.quick_validate import token_errors,policy_metrics

def test_exact_residual_prediction_and_per_frame_gate():
    x=mx.ones((1,8,32));y=x+1
    x1=x+1;y1=x1+1
    data=token_errors(x,y,x1,y1)
    row=policy_metrics(data,4,10,.5,1.)
    assert row['reused']==4 and row['reuse_fraction']==.4
    assert row['worst_frame_output_rmse']==0
    y1=y1.at[:,4:,:].add(1.)
    row=policy_metrics(token_errors(x,y,x1,y1),4,10,.5,1.)
    assert row['worst_frame_output_rmse']>row['generated_output_rmse']>0
