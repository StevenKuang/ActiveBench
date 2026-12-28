"""Read-only ROS viewer; ROS imports occur only in the node entry point."""


def main(argv=None):
    from .__main__ import main as launch
    return launch(argv)
