class BudgetExceeded(RuntimeError):
    """Raised when a deterministic task budget is exhausted."""

    def __init__(
        self,
        message: str,
        *,
        dimension: str | None = None,
        used: int | float | None = None,
        requested: int | float | None = None,
        limit: int | float | None = None,
        remaining: int | float | None = None,
    ):
        super().__init__(message)
        self.dimension = dimension
        self.used = used
        self.requested = requested
        self.limit = limit
        self.remaining = remaining

    def to_dict(self) -> dict[str, int | float | str | None]:
        return {
            "message": str(self),
            "dimension": self.dimension,
            "used": self.used,
            "requested": self.requested,
            "limit": self.limit,
            "remaining": self.remaining,
        }


class RepositoryError(RuntimeError):
    """Raised when a repository operation is invalid or unsafe."""


class ActionValidationError(ValueError):
    """A model action could not be parsed or did not match the allowed schema."""

    def __init__(self, message: str, *, step_id: str | None = None):
        super().__init__(message)
        self.step_id = step_id


class LLMProviderError(RuntimeError):
    """Base error for LLM provider failures."""


class LLMConnectionError(LLMProviderError):
    """Raised when connection to the LLM backend fails or times out."""


class LLMResponseError(LLMProviderError):
    """Raised when the LLM returns an HTTP error, malformed output, or invalid JSON."""
