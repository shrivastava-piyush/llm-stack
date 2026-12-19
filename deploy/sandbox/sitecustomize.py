"""Loaded by every Python start in the sandbox. Gives DuckDB a memory limit it can keep.

Measured 2026-12-18 (trials/bigdata.py, 1B rows): DuckDB's own default (75 % of the container's memory) let a
sort and a join grow past the container limit, and the kernel killed them. At 60 % it spills to disk in time.
Applied after `import duckdb` (no cost for code that never imports it); code that sets memory_limit itself wins.
"""
import importlib.abc
import importlib.util
import sys

SHARE = 0.6


def _limit():
    try:
        raw = open("/sys/fs/cgroup/memory.max").read().strip()
    except OSError:
        return None
    return None if raw == "max" else f"{int(int(raw) * SHARE) // 2**20}MB"


def _patch(duckdb):
    limit = _limit()
    if not limit:
        return
    connect = duckdb.connect

    def limited_connect(database=":memory:", read_only=False, config=None, **kw):
        return connect(database, read_only=read_only, config={"memory_limit": limit, **(config or {})}, **kw)

    limited_connect.__doc__ = connect.__doc__
    duckdb.connect = limited_connect
    duckdb.set_default_connection(limited_connect())  # duckdb.sql(...) and friends


class _AfterDuckDB(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name != "duckdb":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            _patch(module)
        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _AfterDuckDB())
