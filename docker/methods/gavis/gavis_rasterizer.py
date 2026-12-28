"""Alias for the gavis rasterizer.

The GAVIS codebase imports ``gavis_rasterizer``, while the upstream
xsj01/gavis_rasterizer repo installs its package as ``gavis_rasterization``.
This shim re-exports the installed package under the expected name.
"""

from gavis_rasterization import *  # noqa: F401,F403
from gavis_rasterization import _C  # noqa: F401
