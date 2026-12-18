"""Compatibility proxy delegating to canonical `opsis.grounded_sam2_detector`."""

import sys as _sys
import opsis.grounded_sam2_detector as _opsis_mod

_sys.modules[__name__] = _opsis_mod
