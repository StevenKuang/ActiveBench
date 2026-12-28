# Bundled drone illustration

- Author: Innerscene.
- Model: Quadcopter with flight electronics (original filename `quadcopter-original.glb`).
- Original page and CC0 dedication: https://www.innerscene.com/tools/library/3d-parts/quadcopter-with-flight-electronics-a25968c1
- Download: https://www.innerscene.com/api/library/quadcopter-with-flight-electronics-a25968c1/download
- Library terms: https://www.innerscene.com/tools/library/terms
- License: CC0-1.0; the complete public-domain dedication is retained in `LICENSE.txt`.
- Retrieved: 2026-10-29. This source has no published Git revision; the exact asset is pinned by SHA256.
- SHA256: `0d38b6f44eef969fe17f0c8a54d6747b7a0efb8a3b2e9ab875221d182a6dfb12`.
- Original bytes: 274220. Original asset bytes are unmodified.
- Geometry: 5036 triangles, 7236 accessor vertices, 51 mesh primitives, 9 PBR color materials; no external resources, textures, skins or animations.

## Display alignment

The source uses meters and +Y up. Its front-mounted camera points toward +Z.
The source frame center is `[0, 0.17, 0]` meters. The maximum source-vertex distance
from that center is 0.4382398954583161 meters. The viewer applies a separate center
offset, a half-turn to face the editor camera's -Z direction, and a uniform
`body_radius_m / bounding_radius_m` display scale. It then follows the shared
embodiment center and heading. Contact margin is reserved for the collision
sphere; camera pitch controls the frustum while the illustration stays level.

This is an illustrative quadcopter fitted to the configured collision envelope.
It is not a calibrated hardware CAD model or a new simulator collision mesh.
Changing the illustration does not alter benchmark dynamics, camera extrinsics,
collision tests, measurements, or saved campaign configuration.
