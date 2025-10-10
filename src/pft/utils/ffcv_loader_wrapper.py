# There is a mem leak in ffcv.  The following is a workaround:
class FFCVClosingIterator:
    def __init__(self, it):
        self.it: EpochIterator = it

    def __next__(self):
        return next(self.it)

    def __iter__(self):
        return self

    def __del__(self):
        self.it.close()
        self.it.join()


class FFCVClosingIterable:
    def __init__(self, it):
        self.it = it

    def __iter__(self):
        return FFCVClosingIterator(iter(self.it))
