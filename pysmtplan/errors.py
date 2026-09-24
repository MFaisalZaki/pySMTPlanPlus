"""Exception types raised by pysmtplan."""


class PySMTPlanError(Exception):
    """Base class for all pysmtplan errors."""


class PDDLLoadError(PySMTPlanError):
    """The domain or problem could not be parsed."""


class UnsupportedFeatureError(PySMTPlanError):
    """The input uses a PDDL feature that the encoding does not support."""


class AlgebraError(PySMTPlanError):
    """Continuous change could not be integrated into polynomial flows."""
