"""
Custom exceptions for PyPredict package.
"""


class PyPredictError(Exception):
    """Base exception for all PyPredict errors."""
    pass


class InvalidTimeFormatError(PyPredictError):
    """Raised when a time string does not match the expected format."""

    def __init__(self, time_string: str, expected_format: str = "HH:MM"):
        self.time_string = time_string
        self.expected_format = expected_format
        super().__init__(
            f"Invalid time format: '{time_string}'. Expected format: {expected_format}"
        )


class InsufficientDataError(PyPredictError):
    """Raised when there is not enough data to train the model."""

    def __init__(self, provided: int, required: int):
        self.provided = provided
        self.required = required
        super().__init__(
            f"Insufficient data: {provided} events provided, but at least {required} required"
        )


class ModelNotTrainedError(PyPredictError):
    """Raised when attempting to use a model that hasn't been trained."""

    def __init__(self, operation: str = "prediction"):
        super().__init__(
            f"Cannot perform {operation}: model has not been trained. "
            f"Call train() method first or load a pre-trained model."
        )


class ModelTrainingError(PyPredictError):
    """Raised when model training fails."""

    def __init__(self, model_name: str, reason: str):
        self.model_name = model_name
        self.reason = reason
        super().__init__(
            f"Failed to train {model_name} model: {reason}"
        )


class InvalidConfigurationError(PyPredictError):
    """Raised when configuration parameters are invalid."""

    def __init__(self, parameter: str, value, reason: str):
        self.parameter = parameter
        self.value = value
        self.reason = reason
        super().__init__(
            f"Invalid configuration for '{parameter}' = {value}: {reason}"
        )
