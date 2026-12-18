import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger(__name__)

# Databases already switched to WAL in this process (the mode is stored in the
# file, so this only needs to succeed once per database).
_wal_enabled: set[str] = set()


@contextmanager
def connect(path: Path) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection, commit on success, and always close it.

    WAL mode lets readers keep working while a write is in progress (the
    default rollback journal blocks every reader during a write).
    """
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    key = str(path)
    if key not in _wal_enabled:
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            _wal_enabled.add(key)
        except sqlite3.OperationalError as exc:  # e.g. locked right now: retry next time
            logger.info("Could not enable WAL for %s yet: %s", key, exc)
    connection.execute("PRAGMA synchronous=NORMAL")  # safe with WAL, much faster commits
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
