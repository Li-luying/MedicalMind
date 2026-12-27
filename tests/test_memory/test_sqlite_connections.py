"""SQLite 按线程隔离、显式关闭与退出回收。"""

from concurrent.futures import ThreadPoolExecutor
import sqlite3
from threading import Barrier

import pytest

from mediZJ.sqlite_connections import SQLiteConnections


def test_reuse_and_reopen(tmp_path):
    pool = SQLiteConnections(str(tmp_path / "temporary.db"))
    conn = pool.current()
    assert conn is pool.current()
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    pool.close()
    pool.close()
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")
    assert pool.current() is not conn
    pool.close()


def test_thread_exit_closes_only_its_connection(tmp_path):
    pool = SQLiteConnections(str(tmp_path / "temporary.db"))
    primary = pool.current()
    barrier = Barrier(2)

    def worker(_):
        connection = pool.current()
        barrier.wait(timeout=5)
        return connection

    with ThreadPoolExecutor(max_workers=2) as executor:
        workers = list(executor.map(worker, range(2)))
    assert len(set([*workers, primary])) == 3
    for connection in workers:
        with pytest.raises(sqlite3.ProgrammingError):
            connection.execute("SELECT 1")
    assert primary.execute("SELECT 1").fetchone()[0] == 1
    pool.close()
