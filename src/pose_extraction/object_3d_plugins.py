"""Compatibility proxy delegating to canonical `opsis.object_3d_plugins`."""

import sys as _sys
import opsis.object_3d_plugins as _opsis_mod

_sys.modules[__name__] = _opsis_mod
