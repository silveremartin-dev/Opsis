"""Compatibility proxy delegating to canonical `opsis.web_physical_grounding`."""

import sys as _sys
import opsis.web_physical_grounding as _opsis_mod

_sys.modules[__name__] = _opsis_mod
