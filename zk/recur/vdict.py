"""An insertion-ordered dict that also keeps its keys in a list, for incremental scans of the entries added since
a position (alg.Alg._msgval) without copying the whole dict per call.  For insert-only use (the transcript
recorders' vsrc): an overwrite keeps the key's first position, exactly as dict order does.  Pickles as a dict."""


class VDict(dict):
    __slots__ = ("keys_",)

    def __init__(self):
        super().__init__()
        self.keys_ = []

    def __setitem__(self, k, v):
        if k not in self:
            self.keys_.append(k)
        super().__setitem__(k, v)

    def values_from(self, i):
        """The values of the entries from insertion position i on (as list(self.values())[i:])."""
        return [self[k] for k in self.keys_[i:]]

    def __reduce__(self):
        return (dict, (dict(self),))
