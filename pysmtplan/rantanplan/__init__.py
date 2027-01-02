"""The C++ core of RanTanPlan and its Python side, copied; see README.md here."""
# Before the extension module, which then finds its libz3 loaded: a build in
# isolation links one whose path is gone.
import z3 as _z3

from . import _rantanplan

# The extension module must link the exact libz3 the z3 package loads: two
# copies in one process is undefined behavior. The module reports a 4th
# revision component, which is left out.
_built = _rantanplan.z3_version().split(".")[:3]
_installed = _z3.get_version_string().split(".")[:3]
if _built != _installed:
    raise ImportError(
        f"the C++ engine was built against z3 {'.'.join(_built)} but the "
        f"installed z3-solver is {'.'.join(_installed)}: reinstall pysmtplan"
    )
