"""Compatibility import for the original research scripts."""
import sys
from _kwantgpu import wire_cuda as _implementation

sys.modules[__name__] = _implementation
