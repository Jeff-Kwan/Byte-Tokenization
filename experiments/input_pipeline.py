"""Two reusable byte-staging slots with explicit host/device lifetime events."""
import numpy as np
import torch


class PinnedWindowLoader:
    """Stage exact corpus windows; release each returned buffer after backward.

    ``load`` preserves caller window order. The caller must enqueue all uses of
    the returned long tensor on its current stream, then call ``mark_consumed``
    before the next load. Host writes wait only for the previous H2D read of that
    slot. Device conversion waits for the slot's prior consumer, independently
    of work on the other slot. CPU mode is an exact functional fallback.
    """

    def __init__(self, stream, batch_size, length, device):
        if batch_size < 1 or length < 1:
            raise ValueError('positive staging batch and length required')
        self.stream = stream
        self.batch_size = batch_size
        self.length = length
        self.device = torch.device(device)
        self._next = 0
        self._pending = None
        self._closed = False
        cuda = self.device.type == 'cuda'
        self.host = [torch.empty((batch_size, length), dtype=torch.uint8, pin_memory=cuda) for _ in range(2)]
        self.byte = [torch.empty((batch_size, length), dtype=torch.uint8, device=self.device) for _ in range(2)]
        self.long = [torch.empty((batch_size, length), dtype=torch.long, device=self.device) for _ in range(2)]
        self.copy_stream = torch.cuda.Stream(device=self.device) if cuda else None
        self.host_read = [torch.cuda.Event() for _ in range(2)] if cuda else None
        self.ready = [torch.cuda.Event() for _ in range(2)] if cuda else None
        self.consumed = [torch.cuda.Event() for _ in range(2)] if cuda else None
        self._used = [False, False]
        if cuda:
            self.copy_stream.wait_stream(torch.cuda.current_stream(self.device))
            for tensor in (*self.byte, *self.long):
                tensor.record_stream(self.copy_stream)

    def load(self, starts, length=None):
        if self._closed:
            raise RuntimeError('staging loader is closed')
        if self._pending is not None:
            raise RuntimeError('mark_consumed must follow all uses before loading again')
        starts = list(starts)
        length = self.length if length is None else length
        if not starts or len(starts) > self.batch_size or not 1 <= length <= self.length:
            raise ValueError('window batch/length exceeds staging capacity')
        if any(start < 0 or start + length > len(self.stream) for start in starts):
            raise ValueError('window falls outside corpus')
        index = self._next
        cuda = self.copy_stream is not None
        if cuda and self._used[index] and not self.host_read[index].query():
            self.host_read[index].synchronize()
        target = self.host[index].numpy()
        for row, start in enumerate(starts):
            np.copyto(target[row, :length], self.stream[start:start+length])
        shape = (slice(0, len(starts)), slice(0, length))
        host, byte, tokens = self.host[index][shape], self.byte[index][shape], self.long[index][shape]
        if cuda:
            consumer = torch.cuda.current_stream(self.device)
            with torch.cuda.stream(self.copy_stream):
                byte.copy_(host, non_blocking=True)
                self.host_read[index].record(self.copy_stream)
                if self._used[index]:
                    self.copy_stream.wait_event(self.consumed[index])
                tokens.copy_(byte)
                self.ready[index].record(self.copy_stream)
            consumer.wait_event(self.ready[index])
            self.long[index].record_stream(consumer)
        else:
            byte.copy_(host)
            tokens.copy_(byte)
        self._pending = index
        self._next = 1-index
        return tokens

    def mark_consumed(self):
        if self._pending is None:
            raise RuntimeError('no pending staged windows')
        index = self._pending
        if self.copy_stream is not None:
            self.consumed[index].record(torch.cuda.current_stream(self.device))
        self._used[index] = True
        self._pending = None

    def close(self):
        if self._pending is not None:
            raise RuntimeError('mark pending windows consumed before closing')
        if self.copy_stream is not None:
            self.copy_stream.synchronize()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        if self._pending is not None:
            # All uses have been enqueued on the caller's current stream.
            self.mark_consumed()
        self.close()
