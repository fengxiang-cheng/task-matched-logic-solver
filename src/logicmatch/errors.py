class LogicMatchError(Exception):
    """Base exception for controlled experiment failures."""


class ConfigError(LogicMatchError):
    pass


class LLMError(LogicMatchError):
    pass


class SolverError(LogicMatchError):
    pass
