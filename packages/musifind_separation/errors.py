class SeparationError(RuntimeError):
    """Separation failed. `code` is stable for the API, `user_message` is safe to show in the UI."""

    def __init__(self, code: str, user_message: str, detail: str = ""):
        super().__init__(f"{code}: {detail or user_message}")
        self.code = code
        self.user_message = user_message
