"""Binding text to CLOB parameters the way every python-oracledb accepts.

python-oracledb 26 sends a string bound with the CLOB input size as LONG
data once it passes a few kilobytes, and Oracle refuses a statement whose
LONG bind comes before an ordinary one (ORA-24816: "Expanded non LONG bind
data supplied after actual LONG or LOB column"). Version 4 sent the same
string as a LOB. A temporary LOB is sent as a LOB by every version, so long
text goes as one; short text keeps the CLOB input size, which both accept.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable

#: Text longer than this (characters) is bound as a temporary LOB. Version
#: 26 accepted 4,100 characters with the CLOB input size and refused 8,204.
LOB_BIND_CHARS = 1000


def bind_clobs(
    cursor: Any, values: Dict[str, Any], keys: Iterable[str]
) -> Dict[str, Any]:
    """``values`` with each of ``keys`` ready to bind to a CLOB.

    Long text becomes a temporary LOB on the cursor's connection; any other
    value (short text, None, an existing LOB) gets the CLOB input size on
    ``cursor``. Returns a new dict; ``values`` is not changed.
    """
    import oracledb

    bound = dict(values)
    sizes = {}
    for key in keys:
        if key not in bound:
            continue
        value = bound[key]
        if isinstance(value, str) and len(value) > LOB_BIND_CHARS:
            bound[key] = cursor.connection.createlob(oracledb.DB_TYPE_CLOB, value)
        elif value is None or isinstance(value, str):
            sizes[key] = oracledb.DB_TYPE_CLOB
    if sizes:
        cursor.setinputsizes(**sizes)
    return bound


__all__ = ["LOB_BIND_CHARS", "bind_clobs"]
