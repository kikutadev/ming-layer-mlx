import numpy as np
from tools.evaluate_student_rgba import metrics

def test_hidden_rgb_evaluation_not_fooled_by_empty_prediction():
    target=np.zeros((2,4,4,4),np.float32)
    target[0,:2,:2]=[1,0,0,1]
    target[1,:,:]=[0,1,0,1]
    pred=target.copy()
    assert metrics(target,pred)[1]['hidden_rgb_mae']==0
    pred[1,:2,:2]=[1,0,0,0]
    row=metrics(target,pred)[1]
    assert row['visible_iou']==1
    assert row['hidden_alpha_iou']==0
    assert abs(row['hidden_rgb_mae']-2/3)<1e-6
