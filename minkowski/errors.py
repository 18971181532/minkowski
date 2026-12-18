"""The errors minkowski raises on purpose.

InputError     the caller handed us something that is not a matrix, a vector,
               a certificate, or a command line (exit code 3).
InternalError  an invariant inside minkowski broke (exit code 2).

A false claim found by the checker is not an exception: the oracle returns a
list of problems and the command line exits with code 1.
"""


class MinkowskiError(Exception):
    """Base class for every error raised on purpose."""


class InputError(MinkowskiError):
    def __init__(self, message, where=None):
        self.message = message
        self.where = where
        super().__init__(f"{where}: {message}" if where else message)


class InternalError(MinkowskiError):
    pass
