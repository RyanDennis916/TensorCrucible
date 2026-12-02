"""TensorCrucible"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("tensorcrucible")
except PackageNotFoundError:  # running from source tree
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
