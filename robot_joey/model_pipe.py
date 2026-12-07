"""File-like wrapper so NumPy uses streaming reads/writes instead of seeking on pipes."""


class ArrayStream:
    def __init__(self, pipe):
        self.read = pipe.read if pipe.readable() else None
        self.write = pipe.write if pipe.writable() else None
