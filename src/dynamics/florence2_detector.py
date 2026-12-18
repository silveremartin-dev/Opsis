"""Compatibility proxy delegating to canonical `opsis.florence2_detector`."""

import sys as _sys
import opsis.florence2_detector as _opsis_mod

_sys.modules[__name__] = _opsis_mod
