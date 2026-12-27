"""SQLite 连接按线程复用，在线程退出或存储实例释放时关闭。"""

import sqlite3
import threading
import weakref


class _Handle:
    def __init__(self, path: str):
        # 只有清理回调可能在别的线程运行，业务连接始终由 threading.local 隔离。
        connection = sqlite3.connect(path, check_same_thread=False)
        self.connection = connection
        self.close = weakref.finalize(self, connection.close)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA foreign_keys=ON")
        except BaseException:
            self.close()
            raise


class SQLiteConnections:
    def __init__(self, path: str):
        self.path = path
        self._local = threading.local()

    def current(self) -> sqlite3.Connection:
        if not hasattr(self._local, "handle"):
            self._local.handle = _Handle(self.path)
        return self._local.handle.connection

    def close(self) -> None:
        """只关闭当前线程的连接，下一次访问自动重建。"""
        if hasattr(self._local, "handle"):
            self._local.handle.close()
            del self._local.handle
