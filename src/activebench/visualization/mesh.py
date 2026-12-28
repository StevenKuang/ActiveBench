"""One-time viewer derivative; no simulator or GPU imports."""
from pathlib import Path
import argparse
import hashlib
import json
import os

import numpy as np

# apartment_1.glb's Habitat default: source up Z/front +Y -> world up Y/front -Z.
HABITAT_WORLD_FROM_GLB = np.array([[1., 0, 0, 0], [0, 0, 1., 0],
                                 [0, -1., 0, 0], [0, 0, 0, 1.]])


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def prepare(source, output_dir, cutaway_z=None):
    """Bake original texture samples to vertex colors; retain all chosen faces.

    COLLADA coordinates are benchmark Y-up, matching its Y_UP metadata. The RViz
    marker rotates them to display Z-up exactly once. This avoids relying on
    Assimp's implicit handling of a Z_UP COLLADA asset.
    """
    import trimesh
    import collada
    source, output_dir = Path(source).resolve(), Path(output_dir).resolve()
    if source.name != 'apartment_1.glb':
        raise ValueError('this source-axis recipe is qualified only for apartment_1.glb')
    output_dir.mkdir(parents=True, exist_ok=True)
    target, receipt = output_dir / 'apartment_viewer.dae', output_dir / 'mesh-provenance.json'
    source_sha = digest(source)
    if target.exists() or receipt.exists():
        old = json.loads(receipt.read_text()) if receipt.exists() else {}
        if (old.get('source_sha256') == source_sha and old.get('cutaway_display_z') == cutaway_z
                and target.exists() and old.get('derivative_sha256') == digest(target)):
            return target, old
        raise FileExistsError('viewer asset directory already contains a different/incomplete derivative; use a new directory')
    scene = trimesh.load(source, force='scene', process=False)
    meshes, input_faces, output_faces = [], 0, 0
    for node in scene.graph.nodes_geometry:
        transform, geometry = scene.graph[node]
        mesh = scene.geometry[geometry].copy()
        input_faces += len(mesh.faces)
        material_kind = mesh.visual.kind
        # Preserve texture appearance approximately, without dangling texture URLs.
        if material_kind == 'texture':
            mesh.visual = mesh.visual.to_color()
        mesh.apply_transform(transform)
        if cutaway_z is not None:
            mesh.update_faces(np.any(mesh.vertices[mesh.faces, 2] <= cutaway_z, axis=1))
        mesh.remove_unreferenced_vertices()
        mesh.apply_transform(HABITAT_WORLD_FROM_GLB)
        output_faces += len(mesh.faces)
        meshes.append(mesh)
    blob = trimesh.exchange.dae.export_collada(meshes)
    # Vertex colors already contain texture values; avoid multiplying by the
    # mesh's mean diffuse color and avoid glossy highlights on baked appearance.
    doc = collada.Collada(__import__('io').BytesIO(blob))
    for effect in doc.effects:
        effect.diffuse = [1., 1., 1., 1.]
        effect.specular = [0., 0., 0., 1.]
        effect.shininess = 0.
    temp = output_dir / 'apartment_viewer.dae.partial'
    doc.write(str(temp))
    os.replace(temp, target)
    metadata = {'schema': 'activebench_viewer_mesh_v1', 'source': str(source),
        'source_sha256': source_sha, 'derivative': str(target), 'derivative_sha256': digest(target),
        'source_axes': 'Habitat .glb default Z-up, front +Y; scene graph transforms retained',
        'source_to_benchmark_yup': HABITAT_WORLD_FROM_GLB.tolist(),
        'derivative_axes': 'benchmark Y-up; COLLADA Y_UP; meters',
        'rviz_marker_to_scene_gt_zup': np.linalg.inv(HABITAT_WORLD_FROM_GLB).tolist(),
        'appearance': 'original texture sampled at mesh vertices; baked RGB, not full texture/PBR fidelity',
        'cutaway_display_z': cutaway_z, 'source_faces': input_faces, 'derivative_faces': output_faces,
        'viewer_only': True, 'online_reconstruction': False,
        'trimesh_version': trimesh.__version__, 'pycollada_version': collada.__version__}
    receipt.write_text(json.dumps(metadata, indent=2) + '\n')
    return target, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--cutaway-z', type=float, help='Viewer-only remove faces wholly above display Z in meters')
    args = parser.parse_args()
    target, metadata = prepare(args.source, args.output_dir, args.cutaway_z)
    print(json.dumps({'mesh': str(target), 'provenance': metadata}, indent=2))


if __name__ == '__main__':
    main()
