"""QNET 2.0 symbolic algebra adapted for CascQN. See LICENSE and ARCHITECTURE.md."""
from . import _flat_api_tools
from .algebra import _rules, init_algebra

__version__ = "2.0.0-dev"
__git_version__ = "cc20d26dad78691d34c67173e5cd67dcac94208a"

__all__ = []
_flat_api_tools._import_submodules(__all__, __path__, __name__)
_rules._algebraic_rules()
init_algebra()
