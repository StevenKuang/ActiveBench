"""Real HTTP routes for the read-only dashboard; no browser or reconstruction."""
import functools
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import threading
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

from activebench.campaign_metrics import _report, _actions


def test_metrics_http_uses_same_viewer_server_and_saved_results(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location('dashboard_http_exporter', repo/'scripts/export_web_demo.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    root = tmp_path/'campaign'; key = 'room__d1__s0__random'; cell = root/'cells'/key
    episode = cell/'episode'; episode.mkdir(parents=True); (root/'report').mkdir()
    def write(path, value):
        path.write_text(json.dumps(value))
    entry = dict(key=key, alias='random', config=dict(seed=0, campaign=dict(scene='room',difficulty='d1')))
    write(root/'campaign.json', dict(schema='activebench_realtime_campaign_v1',cells=[entry]))
    write(cell/'benchmark-run.json', entry)
    write(cell/'status.json', dict(acquisition='completed',qualification='qualified',comparable=True,offline_reconstruction='not_requested'))
    write(episode/'manifest.json', dict(clock=dict(mode='realtime_wall_v1',max_sim_time=300,final_sim_time=300,actual_acquisition_wall_s=300.01),method=dict(name='random'),num_captures=1,captures=[]))
    (episode/'runtime-events.jsonl').write_text(json.dumps(dict(type='command_started',command_id='c1',execution_time_s=2,action=dict(kind='capture')))+'\n'+json.dumps(dict(type='command_completed',command_id='c1',source_time_s=2.1))+'\n')
    write(root/'report/results.json', dict(rows=[dict(scene='room',condition='d1',seed=0,method='random',acquisition='completed',qualification='qualified',comparable=True,offline_reconstruction='not_requested',native_final_evaluation='not_applicable',actual_acquisition_wall_s=300.01,coverage_status='completed',coverage_reference_type='mesh_rendered_surface',coverage_observed_frac=.25,coverage_well_observed_frac=.125,benchmark_metrics=dict(acquisition_scope='qualified',coverage=dict(status='completed',num_frames=1)))]))
    args = SimpleNamespace(runs_dir=[root],rounds_dir=None,cache_dir=tmp_path/'cache',shared_eval_dir=None,reconstruction=None,thumb_width=240,track_dt=.2,rad_builder=None,prune_cache=False,prepare_cache=None,serve=0,share=False)
    def exercise(server, **kwargs):
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        base = 'http://127.0.0.1:%d' % server.server_port
        try:
            with urlopen(base+'/metrics') as response:
                html = response.read().decode(); assert 'text/html' in response.headers['Content-Type']
                assert '/metrics.js' in html and '/view' in html
            for asset, mime in [('metrics.js','javascript'),('metrics.css','text/css')]:
                with urlopen(base+'/'+asset) as response:
                    assert response.status == 200 and mime in response.headers['Content-Type']
            with urlopen(base+'/api/metrics?track=common') as response:
                result = json.load(response); assert response.headers['Cache-Control'] == 'no-store'
            assert result['summary']['total_runs'] == 1
            assert result['rows'][0]['metrics']['coverage_observed']['value'] == 25
            assert result['rows'][0]['metrics']['actions_executed']['value'] == 1
            with pytest.raises(HTTPError) as failure: urlopen(base+'/api/metrics?track=bogus')
            assert failure.value.code == 400
        finally:
            server.shutdown(); server.server_close(); thread.join(timeout=5)
    monkeypatch.setattr(module, 'serve_http_server', exercise)
    module.serve_live(args)
