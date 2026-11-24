"""The one error the model router raises."""


class LLMError(RuntimeError):
    """The model could not answer; the message says why, for the user."""
