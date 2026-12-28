"""Run one read-only observer, optionally with reference/estimated RViz windows."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile


def viewer_layout(filename, *, diagnostic_images, output_dir, reference_view=None):
    """Keep ordinary viewers free of optional diagnostic image docks.

    ``reference_view`` (focal x, y, z in scene_gt_zup, distance) re-frames the
    reference layout for scenes other than the apartment it was laid out for.
    """
    source = Path(__file__).parent / 'rviz' / filename
    reframe = reference_view is not None and filename == 'activebench.rviz'
    if diagnostic_images and not reframe:
        return source
    import yaml
    config = yaml.safe_load(source.read_text())
    if not diagnostic_images:
        for display in config['Visualization Manager']['Displays']:
            topic = display.get('Topic', {})
            name = topic.get('Value', '') if isinstance(topic, dict) else topic
            if '/keyframe/' in name or name.endswith('/renderability_image'):
                display['Enabled'] = False
    if reframe:
        current = config['Visualization Manager']['Views']['Current']
        x, y, z, distance = (float(value) for value in reference_view)
        current['Focal Point'] = dict(X=x, Y=y, Z=z)
        current['Distance'] = distance
    target = Path(output_dir) / filename
    target.write_text(yaml.safe_dump(config, sort_keys=False))
    return target


ROS_PACKAGES = ('rclpy', 'geometry_msgs', 'nav_msgs', 'sensor_msgs', 'std_msgs', 'visualization_msgs', 'tf2_ros')


def require_ros():
    """The viewer is a ROS 2 node: say so in one message instead of an import traceback."""
    from importlib.util import find_spec
    missing = [name for name in ROS_PACKAGES if find_spec(name) is None]
    if missing:
        raise SystemExit(
            'the viewer is a ROS 2 node and this Python (%s) does not see ROS 2: %s not found.\n'
            'Source the ROS 2 Jazzy setup (source /opt/ros/jazzy/setup.bash) and use a Python 3.12 that sees its\n'
            'packages, for example the simulator environment of the container images. The web viewer needs no ROS:\n'
            '    activebench browse CAMPAIGN_ROOT' % (sys.executable, ', '.join(missing)))


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    require_ros()
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--rviz', action='store_true')
    parser.add_argument('--rviz-view', choices=['reference', 'estimated', 'both'], default='reference')
    parser.add_argument('--diagnostic-images', action='store_true')
    parser.add_argument('--rviz-reference-view', nargs=4, type=float, metavar=('X', 'Y', 'Z', 'DISTANCE'))
    viewer_args, arguments = parser.parse_known_args(arguments)
    if viewer_args.diagnostic_images:
        arguments.append('--diagnostic-images')
    viewers = []
    layouts_directory = tempfile.TemporaryDirectory(prefix='activebench-rviz-layout-')
    try:
        if viewer_args.rviz and not any(flag in arguments for flag in ('--help', '-h')):
            layouts = {'reference': ['activebench.rviz'], 'estimated': ['estimated_map.rviz'],
                       'both': ['activebench.rviz', 'estimated_map.rviz']}[viewer_args.rviz_view]
            for filename in layouts:
                config = viewer_layout(filename, diagnostic_images=viewer_args.diagnostic_images,
                    output_dir=layouts_directory.name, reference_view=viewer_args.rviz_reference_view)
                viewers.append(subprocess.Popen(['rviz2', '-d', str(config)]))
        from .node import main as run
        run(arguments)
    finally:
        for viewer in viewers:
            if viewer.poll() is None:
                viewer.terminate()
        for viewer in viewers:
            if viewer.poll() is None:
                try:
                    viewer.wait(timeout=3.)
                except subprocess.TimeoutExpired:
                    viewer.kill()
                    viewer.wait(timeout=1.)
        layouts_directory.cleanup()


if __name__ == '__main__':
    main()
