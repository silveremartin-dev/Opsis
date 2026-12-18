"""Compatibility proxy delegating to canonical `opsis.object_solver`."""

import sys as _sys
import opsis.object_solver as _opsis_mod

_sys.modules[__name__] = _opsis_mod
