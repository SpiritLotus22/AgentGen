"""Machine-readable failure categories shared by CLI and Python consumers."""


class AgentGenError(ValueError):
    def __init__(self, message: str, *, status: str = "invalid_spec", details: dict | None = None):
        super().__init__(message)
        self.status = status
        self.details = details or {}

    def as_dict(self) -> dict:
        return {"status": self.status, "message": str(self), "details": self.details}
