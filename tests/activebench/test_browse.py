"""Public Spark entry forwarding; no server, browser or model loading."""
import json
from pathlib import Path
import sys

import pytest

from activebench import browse


def root(tmp_path):
    (tmp_path/'campaign.json').write_text(json.dumps(dict(schema='activebench_realtime_campaign_v1')))
    return tmp_path


def test_forward_complete_unfiltered_catalog_and_preserve_interpreter(tmp_path,monkeypatch):
    exporter=tmp_path/'export.py';exporter.write_text('')
    monkeypatch.setattr(browse,'exporter_path',lambda:exporter)
    cmd=browse.command(root(tmp_path),port=8123)
    assert cmd==[sys.executable,str(exporter),'--live','--runs-dir',str(tmp_path),
                 '--cache-dir',str(tmp_path/'viewer'),'--no-rad','--serve','8123']
    assert '--reconstruction' not in cmd
    monkeypatch.setattr(browse.subprocess,'call',lambda args:17 if args==cmd else 99)
    assert browse.main([str(tmp_path),'--port','8123'])==17


@pytest.mark.parametrize('port',[0,65536,True])
def test_port_refused(tmp_path,port):
    with pytest.raises(ValueError,match='port'):browse.command(root(tmp_path),port=port)


def test_noncampaign_refused(tmp_path):
    with pytest.raises(ValueError,match='campaign.json'):browse.command(tmp_path)


def test_release_exporter_preferred_with_its_resources(tmp_path,monkeypatch):
    package=tmp_path/'activebench';resources=package/'_release_resources'
    exporter=resources/'scripts/export_web_demo.py';exporter.parent.mkdir(parents=True);exporter.write_text('')
    (resources/'webdemo').mkdir();(resources/'webdemo/index.html').write_text('')
    monkeypatch.setattr(browse,'__file__',str(package/'browse.py'))
    assert browse.exporter_path()==exporter
