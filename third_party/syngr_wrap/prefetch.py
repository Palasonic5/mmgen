"""Round 26: tokenise training batches ahead of time in helper processes (SynGR builds them in the main process, the GPU waits). Only the collator
(deterministic) runs in the helpers; dataset access, shuffling and every random draw stay in the main process in the same order, so the batches
and the RNG states at each epoch end are the same. SYNGR_PREFETCH=<helpers>, 0 = SynGR's way. Test: prefetch part of fast_mask_test.py."""
import collections
import multiprocessing as mp

POOL, COLLATE = None, None


def _work(items):
    return COLLATE(items)


def _init():
    import torch
    torch.set_num_threads(1)


def start(collate, n):
    global POOL, COLLATE
    if POOL is None:
        COLLATE = collate
        POOL = mp.get_context("fork").Pool(n, initializer=_init)          # children never touch CUDA


def stop():
    global POOL
    if POOL is not None:
        POOL.terminate()
        POOL = None


def submit(items):
    return POOL.apply_async(_work, (items,))


class Lookahead:
    """Iterates a dataloader whose collate_fn is submit(): keeps `depth` batches in flight, yields them in order."""

    def __init__(self, dl, depth):
        self.dl, self.depth = dl, depth

    def __len__(self):
        return len(self.dl)

    def __getattr__(self, k):
        return getattr(self.__dict__["dl"], k)

    def __iter__(self):
        q, it = collections.deque(), iter(self.dl)
        for fut in it:
            q.append(fut)
            if len(q) > self.depth:
                yield q.popleft().get()
        while q:
            yield q.popleft().get()
