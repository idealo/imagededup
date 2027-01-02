import logging


def return_logger(name: str) -> logging.Logger:
    """Return a logger with handlers and levels configured by the application."""
    return logging.getLogger(name)
