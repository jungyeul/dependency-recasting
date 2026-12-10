"""Stable cache records and compatibility with early command-line caches."""
import pickle
from pathlib import Path
from typing import NamedTuple


class Row(NamedTuple):
    gold: object
    actions: tuple
    sid: str


class CacheUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # Caches written with python -m prepare originally named this class
        # __main__.Row. Resolve it without depending on the current entry point.
        if module == '__main__' and name == 'Row':
            return Row
        return super().find_class(module, name)


def load_cache(path):
    with Path(path).open('rb') as stream:
        return CacheUnpickler(stream).load()
