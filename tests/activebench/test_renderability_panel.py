"""Direction sign, actual-value aggregation and missing-query display."""
import numpy as np
import pytest
from activebench.visualization.renderability_panel import direction_bins, render_renderability


def query(points, values, known=None):
    return dict(query_position=[0,0,0], source_revision=7, source_time_s=2.5,
        query_view_kind='evaluated_unselected', arrays=dict(map_points=np.asarray(points,dtype=float),
        query=np.asarray(values,dtype=float),query_known=np.ones(len(values),dtype=bool) if known is None else np.asarray(known,dtype=bool)))


def test_cardinal_outward_world_gravity_directions():
    q=query([[1,0,0],[0,1,0],[-1,0,0],[0,-1,0],[0,0,1],[0,0,-1]],[.1,.2,.3,.4,.5,.6])
    means,counts=direction_bins(q,width=8,height=4)
    for cell,value in [((2,4),.1),((2,6),.2),((2,7),.3),((2,2),.4),((0,4),.5),((3,4),.6)]:
        assert counts[cell]==1 and means[cell]==value
    assert counts.sum()==6


def test_mean_counts_unknown_not_zero_and_no_raw_score_clamp():
    q=query([[1,0,0],[2,0,0],[3,0,0],[0,1,0]],[.2,.8,99,0],[True,True,False,False])
    means,counts=direction_bins(q,width=8,height=4)
    assert counts[2,4]==2 and means[2,4]==.5
    assert counts[2,6]==0 and np.isnan(means[2,6])
    q['arrays']['query'][:2]=[2,4]
    assert direction_bins(q,width=8,height=4)[0][2,4]==3


def test_empty_and_nonselected_historical_labels_do_not_invent_pose():
    empty=render_renderability(None,dict(reason='no native query completed'))
    q=query([[1,0,0]],[.8]); before=dict(q)
    current=render_renderability(q,dict(historical=False,age_s=1))
    historical=render_renderability(q,dict(historical=True,age_s=4))
    assert empty.shape==current.shape==(360,720,3) and empty.dtype==np.uint8
    assert not np.array_equal(empty,current) and not np.array_equal(current,historical)
    assert q.keys()==before.keys() and 'selected_target_pose' not in q
    np.testing.assert_array_equal(empty[200,300], [115,115,115])


def test_input_caps_and_undefined_direction():
    q=query([[0,0,0],[np.nan,0,1]],[1,1])
    means,counts=direction_bins(q)
    assert not counts.any() and np.isnan(means).all()
    q=query(np.zeros((50001,3)),np.zeros(50001))
    with pytest.raises(ValueError):direction_bins(q)
