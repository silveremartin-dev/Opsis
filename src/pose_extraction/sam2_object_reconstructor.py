"""Compatibility proxy delegating to canonical `opsis.sam2_object_reconstructor`."""

import sys as _sys
import opsis.sam2_object_reconstructor as _opsis_mod

_sys.modules[__name__] = _opsis_mod
