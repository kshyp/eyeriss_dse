"""Accelerator performance simulator using SystemC TLM-2.0."""

import ctypes
import os

# Preload sc_main helper with RTLD_GLOBAL so that libsystemc can resolve
# the sc_main symbol when it is loaded as a dependency of _core.
_helper = ctypes.CDLL(
    os.path.join(os.path.dirname(__file__), "libscmain.so"),
    mode=ctypes.RTLD_GLOBAL,
)

del _helper, ctypes, os

# Import the native extension module
from ._core import *  # noqa: F403
