"""A DuckLake catalog read at one snapshot, with no engine and no write.

For the offline scripts that read production (``precision_sample.py``): an
engine start writes declaration rows, so these scripts attach the catalog
themselves, ``READ_ONLY`` and pinned with ``SNAPSHOT_VERSION``. Queries run
in the ``phases_v2`` schema, as :class:`~phases_v2.datasets.row_store.DatasetRowStore`
runs them, so the module's SQL reads the same tables.

The catalog is the DuckLake target after ``ducklake:``, for example
``postgres:postgresql://abi@postgres:5432/ducklake`` or ``sqlite:/path/catalog.sqlite``.
It must carry no password: a failed ``ATTACH`` repeats the catalog string in
its error. libpq takes the password from ``PGPASSWORD``.
"""

from __future__ import annotations

import re
from typing import Any

import duckdb

from phases_v2.datasets.schemas import NAMESPACE

ALIAS = "lake"
_PASSWORD_IN_URL = re.compile(r"://[^/@:]*:[^/@]*@")


def _literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def check_catalog(catalog: str) -> None:
    """Refuse a catalog string that carries a password."""
    if "password" in catalog.lower() or _PASSWORD_IN_URL.search(catalog):
        raise ValueError(
            "keep the password out of the catalog string; set PGPASSWORD instead"
        )


class ReadOnlyLake:
    """``query`` over one snapshot of a DuckLake catalog. ``snapshot`` None
    takes the current snapshot, which :attr:`snapshot_id` then names; every
    query reads that snapshot, whatever is written later. Pass it again to
    read the same data."""

    def __init__(self, catalog: str, data_path: str, snapshot: int | None = None):
        check_catalog(catalog)
        self._con = duckdb.connect()
        try:
            self._con.execute("LOAD ducklake")
            if snapshot is None:
                # Name the current snapshot, then read only it: without
                # SNAPSHOT_VERSION each query would read the latest one.
                self._attach(catalog, data_path, None)
                (snapshot,) = self._con.execute(
                    f"FROM {ALIAS}.current_snapshot()"
                ).fetchone()
                self._con.execute(f"DETACH {ALIAS}")
            self.snapshot_id = int(snapshot)
            self._attach(catalog, data_path, self.snapshot_id)
            self._con.execute(f"USE {ALIAS}.{NAMESPACE}")
        except BaseException:
            self._con.close()
            raise

    def _attach(self, catalog: str, data_path: str, snapshot: int | None) -> None:
        options = ["READ_ONLY", f"DATA_PATH {_literal(data_path)}"]
        if snapshot is not None:
            options.append(f"SNAPSHOT_VERSION {int(snapshot)}")
        # ATTACH takes no parameters: the two strings go in as literals.
        self._con.execute(
            f"ATTACH {_literal('ducklake:' + catalog)} AS {ALIAS} "
            f"({', '.join(options)})"
        )

    def query(self, sql: str) -> list[dict[str, Any]]:
        result = self._con.execute(sql)
        columns = [str(column[0]) for column in result.description or []]
        return [dict(zip(columns, raw)) for raw in result.fetchall()]

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> ReadOnlyLake:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
