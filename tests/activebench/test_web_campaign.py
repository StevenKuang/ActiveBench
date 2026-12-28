"""ROS campaign layout joins use acquisition replay and qualified offline maps."""

import json
import numpy as np
import pytest
from PIL import Image

from activebench.replay import EpisodeReplay, RunIndex, replay_sources, shared_eval_set_dir
from activebench.web_export import discover_reconstructions, export_bundle
from activebench.web_live import LiveBundleCache, discover_live_rounds, live_catalog


def test_viewer_compact_cache_reads_once_and_invalidates(campaign,monkeypatch):
    from pathlib import Path
    from activebench.replay import viewer_replay_sources, _viewer_metadata
    _,episode,offline,_=campaign
    status_path=episode.parent/'status.json'
    status=json.loads(status_path.read_text());status['large_cleanup']={'payload':'x'*1000000}
    status_path.write_text(json.dumps(status))
    _viewer_metadata.cache_clear()
    original=Path.read_text;reads=[]
    def counted(path,*args,**kwargs):
        if path.resolve()==status_path.resolve(): reads.append(path)
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'read_text',counted)
    a=viewer_replay_sources(episode);b=viewer_replay_sources(episode)
    assert len(reads)==1 and 'large_cleanup' not in a.status
    assert a.model_dir==b.model_dir==offline
    a.status['acquisition']='corrupted caller'
    assert viewer_replay_sources(episode).status['acquisition']=='completed'
    status['acquisition']='failed';status['failure']={'message':'real failure'}
    status_path.write_text(json.dumps(status))
    c=viewer_replay_sources(episode)
    assert len(reads)==2 and c.model_dir is None and c.status['failure']==status['failure']
    # The original public reader still exposes its unchanged complete status.
    assert replay_sources(episode).status['large_cleanup']==status['large_cleanup']


def test_viewer_symlink_shares_reads_preserves_logical_paths(campaign,tmp_path,monkeypatch):
    from pathlib import Path
    from activebench.replay import viewer_replay_sources, _viewer_metadata
    _,episode,_,_=campaign
    alias=tmp_path/'alias';alias.symlink_to(episode.parent,target_is_directory=True)
    _viewer_metadata.cache_clear();original=Path.read_text;reads=[]
    def counted(path,*args,**kwargs):
        if path.name=='status.json':reads.append(path)
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'read_text',counted)
    a=viewer_replay_sources(episode);b=viewer_replay_sources(alias/'episode')
    assert len(reads)==1 and a.status==b.status
    assert b.episode_dir==alias/'episode' and b.episode_dir!=a.episode_dir


def test_shared_eval_lookup_uses_compact_cache_and_metadata_invalidation(campaign,tmp_path,monkeypatch):
    from pathlib import Path
    from activebench.replay import _viewer_metadata
    _,episode,_,_=campaign
    assets=tmp_path/'shared'
    first=assets/'room_with_underscores__s0';first.mkdir(parents=True)
    (first/'transforms_eval_shared.json').write_text('{}')
    _viewer_metadata.cache_clear();original=Path.read_text;reads=[]
    def counted(path,*args,**kwargs):
        if path.name=='status.json':reads.append(path)
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'read_text',counted)
    assert shared_eval_set_dir(episode,assets)==first
    assert shared_eval_set_dir(episode,assets)==first
    assert len(reads)==1
    status_path=episode.parent/'status.json'
    status=json.loads(original(status_path));status['acquisition']='failed'
    status_path.write_text(json.dumps(status))
    assert shared_eval_set_dir(episode,assets)==first
    assert len(reads)==2
    metadata=episode.parent/'benchmark-run.json'
    entry=json.loads(original(metadata));entry['config']['seed']=1
    metadata.write_text(json.dumps(entry))
    second=assets/'room_with_underscores__s1';second.mkdir()
    (second/'transforms_eval_shared.json').write_text('{}')
    assert shared_eval_set_dir(episode,assets)==second


def _json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def campaign(tmp_path):
    root = tmp_path / "campaign"
    key = "room_with_underscores__dyn__s0__activegs"
    cell = root / "runs" / "cells" / key
    episode = cell / "episode"
    offline = root / "runs" / "offline" / "room_with_underscores__dyn__s0" / "activegs"
    assets = root / "assets"
    entry = {"key": key, "alias": "activegs",
             "config": {"seed": 0, "campaign": {"scene": "room_with_underscores", "difficulty": "dyn"}},
             "identity_data": {"offline_recipe": {"assets_dir": str(assets)}}}
    _json(root / "runs" / "campaign.json", {"schema": "activebench_realtime_campaign_v1", "cells": [entry]})
    _json(cell / "benchmark-run.json", entry)
    _json(cell / "status.json", {"acquisition": "completed", "comparable": True,
          "qualification": "qualified", "offline_reconstruction": "completed",
          "offline_comparable": True, "offline_output": str(offline)})
    captures = [{"index": i, "time": t, "pose": {"position": [0, 0, 0], "yaw": 0, "pitch": 0}}
                for i, t in enumerate((0.1, 299.9))]
    _json(episode / "manifest.json", {"method": {"name": "activegs"}, "captures": captures,
          "num_captures": 2, "clock": {"mode": "realtime_wall_v1", "max_sim_time": 300,
          "actual_acquisition_wall_s": 300.002, "final_sim_time": 300},
          "reconstruction": {"transforms": "transforms_stream.json", "frames": captures, "num_frames": 2}})
    frames = [{"file_path": f"rgb{i}.png", "depth_path": f"depth{i}.npy",
               "transform_matrix": np.eye(4).tolist()} for i in range(2)]
    _json(episode / "transforms_stream.json", {"w": 2, "h": 2, "fl_x": 1, "fl_y": 1,
          "cx": 1, "cy": 1, "frames": frames})
    for i in range(2):
        Image.new("RGB", (2, 2)).save(episode / f"rgb{i}.png")
        np.save(episode / f"depth{i}.npy", np.ones((2, 2)))
    # Offline training selection intentionally has no legacy capture index.
    _json(offline / "manifest.json", {"reconstruction": {"frames": [{"time": 0.1}]}})
    model = offline / "reconstructions" / "common-gsplat" / "gaussians.npz"
    model.parent.mkdir(parents=True)
    model.touch()
    _json(model.parent / "eval.json", {"appearance_per_stratum": {"all": {"psnr": 21.5}},
                                      "geometry": {"completeness@0.05": 0.25}})
    _json(assets / "eval" / "room_with_underscores__s0" / "transforms_eval_shared.json", {"frames": []})
    return root, episode, offline, model


def test_campaign_roots_and_explicit_metadata(campaign):
    root, episode, offline, model = campaign
    for path in (root, root / "runs"):
        index = RunIndex.scan([path])
        assert index.episode_dir("room_with_underscores", "dyn", "s0", "activegs") == episode
    source = replay_sources(episode)
    assert source.model_dir == offline
    assert discover_reconstructions(episode) == {"common-gsplat": model}
    assert shared_eval_set_dir(episode, source.shared_eval_root).name == "room_with_underscores__s0"


def test_public_layout_reuses_acquisition_and_common_model_readers(campaign, tmp_path):
    from activebench.campaign_output import SCHEMA, manifest_for
    from activebench.configuration import digest
    root, episode, offline, model = campaign
    public = tmp_path/'public'
    (root/'runs').rename(public)
    key = episode.parent.name
    episode = public/'cells'/key/'episode'
    offline = public/'offline/room_with_underscores__dyn__s0/activegs'
    cell = episode.parent
    entry = json.loads((cell/'benchmark-run.json').read_text())
    entry['scene_cell'] = 'room_with_underscores__dyn__s0'
    _json(cell/'benchmark-run.json', entry)
    plan = dict(schema='activebench_realtime_campaign_v1', output_layout=SCHEMA,
        cells=[entry], identity=digest([entry]), denominator=1)
    _json(public/'campaign.json', plan)
    _json(public/'manifest.json', manifest_for(plan))
    status = json.loads((cell/'status.json').read_text())
    status['offline_output'] = '../../offline/room_with_underscores__dyn__s0/activegs'
    _json(cell/'status.json', status)
    assert RunIndex.scan([public]).episode_dir('room_with_underscores', 'dyn', 's0', 'activegs') == episode
    assert replay_sources(episode).model_dir.resolve() == offline
    assert discover_reconstructions(episode)['common-gsplat'].resolve() == offline/'reconstructions/common-gsplat/gaussians.npz'
    assert 'PSNR 21.5' in EpisodeReplay(episode).summary('common-gsplat')
    assert live_catalog(discover_live_rounds([public]))['outcomes']['completed'] == 1


def test_replay_uses_full_acquisition_timeline_and_offline_scores(campaign, tmp_path):
    root, episode, _, _ = campaign
    replay = EpisodeReplay(episode)
    assert len(replay.frames) == 2
    assert replay.t_end == 299.9
    assert "300.0s wall time" in replay.summary("common-gsplat")
    assert "PSNR 21.5" in replay.summary("common-gsplat")
    bundle = export_bundle([episode], tmp_path / "export", reconstruction_runs=[])
    assert bundle["runs"][0]["method"] == "activegs"
    assert [frame["time"] for frame in bundle["runs"][0]["frames"]] == [0.1, 299.9]
    cache = LiveBundleCache(discover_live_rounds([root]), tmp_path / "cache")
    assert cache._shared_eval_for(episode) == replay_sources(episode).shared_eval_root


@pytest.mark.parametrize("changes", [
    {"acquisition": "failed", "failure": {"message": "action rejected"}},
    {"offline_reconstruction": "running"},
    {"offline_comparable": False},
    {"qualification": "invalid"},
])
def test_incomplete_or_unqualified_models_are_not_exposed(campaign, changes):
    _, episode, _, _ = campaign
    path = episode.parent / "status.json"
    status = json.loads(path.read_text())
    _json(path, {**status, **changes})
    assert discover_reconstructions(episode) == {}
    assert "PSNR" not in EpisodeReplay(episode).summary("common-gsplat")


@pytest.mark.parametrize("state,outcome", [("interrupted", "interrupted"), ("blocked_not_started", "blocked"),
                                           ("running", "pending"), ("planned", "pending")])
def test_interrupted_and_blocked_cells_are_not_reported_as_pending(campaign, state, outcome):
    root, episode, _, _ = campaign
    path = episode.parent / "status.json"
    _json(path, {**json.loads(path.read_text()), "acquisition": state})
    outcomes = live_catalog(discover_live_rounds([root]))["outcomes"]
    assert outcomes[outcome] == 1 and outcomes["total"] == 1


def test_failed_comparable_run_keeps_replay_and_failure(campaign):
    root, episode, _, _ = campaign
    path = episode.parent / "status.json"
    status = json.loads(path.read_text())
    _json(path, {**status, "acquisition": "failed", "failure": {"message": "action rejected"}})
    catalog = live_catalog(discover_live_rounds([root]))
    assert catalog["outcomes"]["failed"] == 1
    assert catalog["outcomes"]["completed"] == 0
    assert catalog["views"][0]["reconstruction"] == ""
    assert "acquisition FAILED: action rejected" in EpisodeReplay(episode).summary("")


def test_unsupported_cell_remains_in_denominator_without_replay(campaign):
    root, episode, _, _ = campaign
    path = root / "runs" / "campaign.json"
    roster = json.loads(path.read_text())
    entry = {**roster["cells"][0], "alias": "magician", "key": "unsupported"}
    roster["cells"].append(entry)
    _json(path, roster)
    cell = root / "runs" / "cells" / "unsupported"
    _json(cell / "benchmark-run.json", entry)
    _json(cell / "status.json", {"acquisition": "unsupported_not_started", "unsupported_reason": "mesh required"})
    catalog = live_catalog(discover_live_rounds([root]))
    assert catalog["outcomes"]["total"] == 2
    assert catalog["outcomes"]["unsupported"] == 1
    assert len(catalog["views"]) == 1
    assert catalog["unavailable"][0]["reason"] == "mesh required"
