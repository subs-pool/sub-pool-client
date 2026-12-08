"""Backwards-compatible alias for the public `sub_pool_client.egress_sidecar` module.

Internal callers and tests that import `sub_pool_client._egress_proxy` receive
the exact same module object as `sub_pool_client.egress_sidecar` so monkeypatches
and shared module state stay unified without duplicating code.
"""
from __future__ import annotations

import sys as _sys

from sub_pool_client import egress_sidecar as _egress_sidecar

_sys.modules[__name__] = _egress_sidecar
