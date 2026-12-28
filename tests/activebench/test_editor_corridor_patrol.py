"""Tree/bridge patrol contracts; no simulator or GPU dependency."""
import numpy as np
import pytest
from campaign_editor.backends.activebench.corridor_patrol import plan_corridor_patrol
from campaign_editor.backends.activebench.route_generation import plan_route


def fixture(bend=False):
    shape=(81,61)
    data=dict(origin=np.array([0.,0.]),cell=np.array(.1),nav=np.ones(shape,bool),
        floor_supported=np.zeros(shape,bool),nav_y=np.full(shape,.7),
        support_y=np.full(shape,.72),nav_distance=np.full(shape,5.))
    data['floor_supported'][10:61,10]=True
    if bend:
        data['floor_supported'][60,10:41]=True
    return data


def patrol(data,**kwargs):
    options=dict(radius=0.,start_xz=[-100.,-100.],occupied_routes=[],seed=1)
    options.update(kwargs)
    return plan_corridor_patrol(data,**options)


@pytest.mark.parametrize('bend',[False,True])
@pytest.mark.parametrize('mode',['constant','sparse_follow_support_y_v2'])
def test_bridge_has_no_simple_polygon_but_long_closed_walk_is_valid(bend,mode):
    data=fixture(bend)
    assert plan_route(data,0.,[-100.,-100.],[],4.,18.,1)[0] is None
    route,proof=patrol(data,height_mode=mode)
    assert route is not None and proof['route_topology'] == 'closed_corridor_walk_v1'
    assert proof['unique_spatial_length_m'] == pytest.approx(8. if bend else 5.)
    assert proof['length_m'] == pytest.approx(2*proof['unique_spatial_length_m'])
    assert proof['extent_m'] >= 2.5 and proof['area_m2'] == 0.
    assert len(route) == (4 if bend else 2)
    assert not np.array_equal(route[0],route[-1])
    support=proof['support']
    assert support['closing_edge_checked']
    assert len(support['nav_y']) == len(support['endpoint_support_y']) == len(route)
    if mode == 'constant':
        assert len(support['edges']) == len(route)
    else:
        assert {p['sparse_edge_index'] for p in support['dense_edges']} == set(range(len(route)))
    assert proof['capsule_checks'] <= proof['capsule_check_budget']


def test_short_line_cannot_repeat_to_manufacture_unique_distance():
    data=fixture()
    data['floor_supported'][31:]=False
    route,proof=patrol(data)
    assert route is None and proof['rejections']['minimum_unique_length'] > 0


@pytest.mark.parametrize('failure',['furniture','unknown','start','occupied'])
def test_complete_corridor_support_and_clearance_cannot_be_bypassed(failure):
    data=fixture()
    options={}
    if failure == 'furniture':
        data['floor_supported'][34:37,10]=False
    elif failure == 'unknown':
        data['support_y'][34:37,10]=np.nan
    elif failure == 'start':
        options['start_xz']=[3.5,1.]
    else:
        options['occupied_routes']=[dict(route=[[3.5,.5],[3.5,1.5]],radius=.2,closed=False)]
    calls=[]
    route,proof=patrol(data,route_filter=lambda *args:calls.append(args) or True,**options)
    assert route is None and not calls and not proof['success']


def test_floor_following_rejects_nonlinear_long_edge_residual():
    data=fixture()
    bump=.08*np.sin(np.clip((np.arange(81)-10)/50,0,1)*np.pi)
    data['support_y']+=bump[:,None]
    data['nav_y']+=bump[:,None]
    route,proof=patrol(data,height_mode='sparse_follow_support_y_v2')
    assert route is None
    assert proof['rejections']['sparse_support_interpolation_residual'] > 0


def test_extra_filter_can_reject_but_success_preserves_support():
    data=fixture()
    calls=[]
    route,proof=patrol(data,route_filter=lambda route,support:calls.append(support) or False)
    assert route is None and calls
    assert proof['rejections']['additional_route_constraint'] > 0
    route,proof=patrol(data,route_filter=lambda route,support:support['closing_edge_checked'])
    assert route is not None and proof['success']
