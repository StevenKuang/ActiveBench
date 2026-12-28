"""Export an immutable live-editor snapshot as four shared-frame overview groups.

The existing CDP bridge reads the authoring tab and renders in its own temporary
export tab. It never saves the project or changes the author's editor view.
Use --snapshot-json and --prepare-only for a CPU-only manifest preparation.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import html
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import quote

from campaign_editor.overviews import build_overview_specs

STATIC = Path(__file__).parent/'static'
BRIDGE = STATIC/'overview_capture.js'


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _export_identity(manifest):
    return _fingerprint({key:manifest[key] for key in
                         ('project','specs','source_code_entrypoints','capture_protocol')})


def _write_json(path, value, *, exclusive=False):
    with Path(path).open('x' if exclusive else 'w',encoding='utf8') as stream:
        json.dump(value,stream,indent=2,allow_nan=False)
        stream.write('\n')


def _bridge(mode, port_file, editor_url, filename, output=None):
    node = shutil.which('node')
    if node is None:
        raise RuntimeError('Node is required for the existing overview CDP bridge')
    command = [node,str(BRIDGE),mode,str(port_file),editor_url,str(filename)]
    if output is not None:
        command.append(str(output))
    result = subprocess.run(command,capture_output=True,text=True,timeout=1800 if mode=='render' else 90)
    # Never forward image data or verbose CDP payloads to the CLI console.
    combined = result.stdout+'\n'+result.stderr
    combined = re.sub(r'data:image/[^;]+;base64,[A-Za-z0-9+/=]+','[image data omitted]',combined)
    if output is not None:
        (Path(output)/'capture.log').write_text(combined[-65536:],encoding='utf8')
    if result.returncode:
        raise RuntimeError('Overview '+mode+' bridge failed with exit '+str(result.returncode)+
                           ('; see capture.log' if output is not None else ''))


def prepare_manifest(snapshot, editor_url):
    """Pure CPU preparation from supplied snapshot data; no browser call."""
    if not isinstance(snapshot,dict) or not isinstance(snapshot.get('project'),dict) or not isinstance(snapshot.get('editor'),dict):
        raise ValueError('snapshot must contain project and editor mappings')
    project, editor = copy.deepcopy(snapshot['project']),copy.deepcopy(snapshot['editor'])
    document = editor.get('document')
    path_value = document.get('path') if isinstance(document,dict) else None
    source_path = None
    if isinstance(path_value,str) and path_value:
        candidate = Path(path_value).expanduser()
        if candidate.is_file():
            source_path = candidate.resolve()
    specs = build_overview_specs(project,source_path)
    for spec in specs:
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',spec['scene_id']):
            raise ValueError('scene ID is unsafe as an overview filename: '+repr(spec['scene_id']))
    files = [Path(__file__),Path(__file__).with_name('overviews.py'),BRIDGE,
             STATIC/'overview_scene.js',STATIC/'overview.js',STATIC/'overview.html',STATIC/'motion.js']
    source_code = {str(path.resolve()):_sha(path) for path in files}
    manifest = {'schema':'campaign_editor_overview_export_v1','project':project,'specs':specs,
        'source_editor':editor,'editor_url':editor_url,'source_fingerprint':specs[0]['source_fingerprint'],
        'source_document':{'reported_path':path_value,'fingerprinted_path':str(source_path) if source_path else None,
            'scope':'Live project snapshot is authoritative, including unsaved edits. Existing document.path bytes are independently fingerprinted when accessible; no save is performed.'},
        'source_code_entrypoints':source_code,
        'capture_protocol':{'snapshot':'Read existing matching editor tab through __editorDebug',
            'render':'One separate export tab, scenes rendered serially; source editor state checked afterwards',
            'retained_media':'One PNG triptych per enabled scene; no source assets or RGB/depth sequences copied'}}
    manifest['identity_scope'] = 'Exact project, figure specifications, export/render entrypoint hashes and capture settings. Source-editor cursor/dirty state is metadata, not a new image identity.'
    manifest['export_identity_sha256'] = _export_identity(manifest)
    return manifest


def verify_render(output, manifest):
    """Validate every expected PNG and the bridge's editor-state receipt."""
    output = Path(output)
    receipt = json.loads((output/'render-receipt.json').read_text())
    if receipt.get('complete') is not True:
        raise ValueError('overview render is incomplete')
    if receipt.get('editor_state_unchanged') is not True:
        raise ValueError('source editor state differs after export; panels retained for review')
    if receipt.get('renderer_errors'):
        raise ValueError('overview renderer reported runtime exceptions')
    scenes = receipt.get('scenes',[])
    expected = {spec['scene_id'] for spec in manifest['specs']}
    if len(scenes)!=len(expected) or {row.get('scene_id') for row in scenes}!=expected:
        raise ValueError('overview render receipt omits or duplicates enabled scenes')
    for row in scenes:
        filename = row['scene_id']+'.png'
        if row.get('file') != filename or _sha(output/filename)!=row.get('sha256'):
            raise ValueError('overview PNG differs from its render receipt: '+filename)
    return receipt


def _reusable(output, manifest, prepare_only):
    """An exact identity owns one directory; never rewrite existing artifacts."""
    if not output.exists():
        return None
    previous = json.loads((output/'manifest.json').read_text())
    receipt = json.loads((output/'receipt.json').read_text())
    previous_identity = previous.get('export_identity_sha256')
    if previous_identity!=manifest['export_identity_sha256'] or _export_identity(previous)!=previous_identity:
        raise ValueError('existing overview directory has a different or modified manifest; preserved: '+str(output))
    if receipt.get('status')=='complete':
        verify_render(output,previous)
        if not (output/'index.html').is_file():
            raise ValueError('completed overview gallery is missing; existing output preserved: '+str(output))
        return 'complete'
    if prepare_only and receipt.get('status')=='prepared':
        return 'prepared'
    raise ValueError('overview directory is already prepared or failed; existing artifacts preserved: '+str(output))


def write_gallery(output, manifest, *, rendered):
    escape = html.escape
    panels = []
    for spec in manifest['specs']:
        counts = ' · '.join(level['id'].upper()+': '+str(level['counts']['humans'])+' people, '+str(level['counts']['objects'])+' objects' for level in spec['levels'])
        caption = ('Original mesh/GS scene with viewer-only ceiling clipping at y='+format(spec['cut_y'],'.3f')+
            ' m. Markers show actors at t='+format(spec['time_s'],'g')+
            ' s and complete authored routes. D1, D2 and D3 share one top-down camera. +X is right; -Z is up.')
        media = ('<a href="'+quote(spec['scene_id']+'.png',safe='')+'"><img loading="lazy" src="'+
                 quote(spec['scene_id']+'.png',safe='')+'" alt="'+escape(spec['label'],quote=True)+
                 ' D1 D2 D3 overview"></a>') if rendered else '<p>Prepared; image rendering has not run.</p>'
        panels.append('<section><h2>'+escape(spec['label'])+'</h2><p>'+escape(counts)+'</p>'+media+'<p>'+escape(caption)+'</p></section>')
    document = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Scene distribution overviews</title><style>body{max-width:1500px;margin:32px auto;padding:0 20px;font:16px/1.5 system-ui;color:#20252c}img{display:block;max-width:100%;height:auto}section{margin:32px 0 48px}p{color:#46515e}h1,h2{line-height:1.2}</style><h1>Scene distribution overviews</h1><p>Immutable snapshot; the live project was not saved. These are presentation overviews, not reconstruction or benchmark results.</p>'+''.join(panels)+'</html>'
    (Path(output)/'index.html').write_text(document,encoding='utf8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--editor-url',required=True)
    parser.add_argument('--cdp-port-file',type=Path,required=True)
    parser.add_argument('--output-root',type=Path,required=True)
    parser.add_argument('--snapshot-json','--snapshot',dest='snapshot_json',type=Path,
                        help='Use an existing bridge snapshot instead of reading the editor again')
    parser.add_argument('--prepare-only',action='store_true',help='Prepare manifests/gallery without invoking rendering')
    args = parser.parse_args()
    output = None
    owns_output = False
    receipt = {'schema':'campaign_editor_overview_export_receipt_v1','status':'failed','success':False,
               'prepare_only':args.prepare_only,'live_project_saved':False}
    try:
        if args.snapshot_json is not None:
            snapshot = json.loads(args.snapshot_json.read_text())
        else:
            with tempfile.TemporaryDirectory(prefix='campaign-overview-snapshot-') as temporary:
                temporary_path = Path(temporary)/'snapshot.json'
                _bridge('snapshot',args.cdp_port_file,args.editor_url,temporary_path)
                snapshot = json.loads(temporary_path.read_text())
        manifest = prepare_manifest(snapshot,args.editor_url)
        output = args.output_root.expanduser().resolve()/manifest['export_identity_sha256'][:16]
        reuse_status = _reusable(output,manifest,args.prepare_only)
        if reuse_status is not None:
            print(json.dumps({'status':'reused','existing_status':reuse_status,'output_dir':str(output),'index':str(output/'index.html'),
                              'scope':'Identical existing export identity verified. No files changed.'}))
            return 0
        output.mkdir(parents=True,exist_ok=False)
        owns_output = True
        _write_json(output/'manifest.json',manifest,exclusive=True)
        receipt.update(output_dir=str(output),export_identity_sha256=manifest['export_identity_sha256'],
            source_project_sha256=manifest['source_fingerprint']['project_sha256'],scene_count=len(manifest['specs']))
        write_gallery(output,manifest,rendered=False)
        _write_json(output/'receipt.json',receipt,exclusive=True)
        if args.prepare_only:
            receipt.update(status='prepared',success=True,rendered=False)
        else:
            _bridge('render',args.cdp_port_file,args.editor_url,output/'manifest.json',output)
            result = verify_render(output,manifest)
            write_gallery(output,manifest,rendered=True)
            receipt.update(status='complete',success=True,rendered=True,
                editor_state_unchanged=result['editor_state_unchanged'],
                scenes=[{key:row[key] for key in ('scene_id','file','sha256','bytes')} for row in result['scenes']])
        _write_json(output/'receipt.json',receipt)
        print(json.dumps({'status':receipt['status'],'output_dir':str(output),'index':str(output/'index.html'),
                          'manifest':str(output/'manifest.json'),'scenes':receipt['scene_count']}))
        return 0
    except Exception as exc:
        receipt['error']={'type':type(exc).__name__,'message':str(exc)}
        if owns_output:
            _write_json(output/'receipt.json',receipt)
        print(json.dumps({'status':'failed','output_dir':str(output) if output else None,'error':receipt['error']}),file=sys.stderr)
        return 1


if __name__=='__main__':
    raise SystemExit(main())
