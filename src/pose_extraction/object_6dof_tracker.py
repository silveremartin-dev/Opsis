"""Compatibility proxy delegating to canonical `opsis.object_6dof_tracker`."""

import sys as _sys
import opsis.object_6dof_tracker as _opsis_mod

_sys.modules[__name__] = _opsis_mod
