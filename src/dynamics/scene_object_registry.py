"""Compatibility proxy delegating to canonical `opsis.scene_object_registry`."""

import sys as _sys
import opsis.scene_object_registry as _opsis_mod

_sys.modules[__name__] = _opsis_mod
