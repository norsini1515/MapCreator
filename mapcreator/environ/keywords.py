"""
The reserved words of MapCreator's config YAMLs, in one place. Every module in
mapcreator.environ reads them from here, so renaming a keyword is a one-line
change. Only keywords in use today are listed; a keyword that has been removed
moves to DEPRECATED, and the parser rejects it with the replacement.

mapcreator.environ.keywords
"""

from __future__ import annotations

from typing import Final, Literal

# -- top-level sections of an inputs file ---------------------------------------
INCLUDE: Final = "include"                   # a path or list of paths merged under this file
DIRS: Final = "dirs"                         # the directory layout (named-entry lists)
FETCHABLES: Final = "fetchables"             # input files, found by glob at build
DELIVERABLES: Final = "deliverables"         # output files, written by the stage

SectionType = Literal["deliverables", "fetchables"]

# -- inside the dirs section ----------------------------------------------------
NAME: Final = "name"                         # an entry's name, unique within its list
ENTRY_KEYS: Final = frozenset({"name", "dir", "parent"})
ENTRY_REQUIRED: Final = ("name", "dir")

# -- interpolation ----------------------------------------------------------------
ENV_NAMESPACE: Final = "env"                 # ${env.KEY}: the run values (PROCESS, RUN_TIMESTAMP)

# -- removed keywords -------------------------------------------------------------
# Removed keyword -> what replaces it. The parser rejects a removed keyword
# (top level of any loaded file) with a message naming the replacement.
DEPRECATED: Final[dict[str, str]] = {
    "extends": INCLUDE,   # include: takes one path or a list of paths
}
