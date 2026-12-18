"""Compatibility proxy delegating to canonical `opsis.visual_object_identifier`."""

import sys as _sys
import opsis.visual_object_identifier as _opsis_mod

_sys.modules[__name__] = _opsis_mod
