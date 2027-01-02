import logging
from contextlib import contextmanager
from io import StringIO

import pytest

from imagededup.utils.logger import return_logger


_CHILD = 'imagededup._logger_test'


@contextmanager
def clean_logging():
    # Isolate the affected loggers inside the test, including pytest's handlers.
    root = logging.getLogger()
    package = logging.getLogger('imagededup')
    child = logging.getLogger(_CHILD)
    saved = [
        (logger, logger.handlers[:], logger.level, logger.propagate, logger.disabled)
        for logger in (root, package, child)
    ]
    disable_level = root.manager.disable
    try:
        logging.disable(logging.NOTSET)
        for logger, *_ in saved:
            logger.handlers[:] = []
            logger.setLevel(logging.WARNING if logger is root else logging.NOTSET)
            logger.propagate = True
            logger.disabled = False
        yield root, package, child
    finally:
        for logger, handlers, level, propagate, disabled in saved:
            logger.handlers[:] = handlers
            logger.setLevel(level)
            logger.propagate = propagate
            logger.disabled = disabled
        logging.disable(disable_level)


def attach_handler(logger, level=logging.INFO):
    stream = StringIO()
    logger.addHandler(logging.StreamHandler(stream))
    logger.setLevel(level)
    return stream


@pytest.mark.parametrize('configure_first', [True, False])
def test_root_logging_configuration_respected(configure_first, capsys):
    with clean_logging() as (root, _, child):
        if configure_first:
            stream = attach_handler(root)
            logger = return_logger(_CHILD)
        else:
            logger = return_logger(_CHILD)
            stream = attach_handler(root)
        assert logger is child
        logger.debug('hidden debug')
        logger.info('one record')
    assert stream.getvalue() == 'one record\n'
    assert capsys.readouterr().err == ''


def test_package_logging_configuration_respected(capsys):
    with clean_logging() as (root, package, _):
        root_stream = attach_handler(root)
        package_stream = attach_handler(package, logging.WARNING)
        package.propagate = False
        logger = return_logger(_CHILD)
        logger.info('hidden info')
        logger.warning('one warning')
    assert package_stream.getvalue() == 'one warning\n'
    assert root_stream.getvalue() == ''
    assert capsys.readouterr().err == ''


def test_caller_handler_and_level_preserved():
    with clean_logging() as (_, _, child):
        stream = attach_handler(child, logging.ERROR)
        child.propagate = False
        handlers = child.handlers[:]
        assert return_logger(_CHILD) is child
        assert return_logger(_CHILD) is child
        assert child.level == logging.ERROR
        assert child.handlers == handlers
        assert not child.propagate
        child.warning('hidden warning')
        child.error('one error')
    assert stream.getvalue() == 'one error\n'


def test_unconfigured_warning_fallback(capsys):
    with clean_logging():
        logger = return_logger(_CHILD)
        logger.info('hidden info')
        logger.warning('visible warning')
    assert capsys.readouterr().err == 'visible warning\n'
