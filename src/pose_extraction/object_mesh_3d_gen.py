"""Compatibility proxy delegating to canonical `opsis.object_mesh_3d_gen`."""

import sys as _sys
import opsis.object_mesh_3d_gen as _opsis_mod

_sys.modules[__name__] = _opsis_mod
