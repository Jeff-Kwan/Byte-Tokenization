"""Host-only NVML sampling shared by training telemetry and diagnostics."""
import ctypes
import ctypes.util
import threading
import time


def window_average(samples, start, end, key='gpu'):
    """Time-weighted nearest-sample estimate over exactly [start, end]."""
    ordered = sorted((r for r in samples if start <= r['time'] <= end), key=lambda r:r['time'])
    if not ordered or end <= start:
        return None
    edges = [start] + [(a['time']+b['time'])/2 for a,b in zip(ordered,ordered[1:])] + [end]
    return sum(r[key]*(right-left) for r,left,right in zip(ordered,edges,edges[1:]))/(end-start)


class NvmlSampler:
    """Read NVML counters on a host thread; never submits CUDA work."""
    class Utilization(ctypes.Structure):
        _fields_ = [('gpu',ctypes.c_uint),('memory',ctypes.c_uint)]

    def __init__(self, index=0, interval=.05, uuid=None):
        path = ctypes.util.find_library('nvidia-ml') or 'libnvidia-ml.so.1'
        self.lib = ctypes.CDLL(path)
        self.handle = ctypes.c_void_p()
        self.lib.nvmlInit_v2.restype = ctypes.c_int
        self.lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint,ctypes.POINTER(ctypes.c_void_p)]
        self.lib.nvmlDeviceGetHandleByUUID.argtypes = [ctypes.c_char_p,ctypes.POINTER(ctypes.c_void_p)]
        self.lib.nvmlDeviceGetUtilizationRates.argtypes = [ctypes.c_void_p,ctypes.POINTER(self.Utilization)]
        self._check(self.lib.nvmlInit_v2(), 'nvmlInit')
        if uuid is None:
            code=self.lib.nvmlDeviceGetHandleByIndex_v2(index,ctypes.byref(self.handle))
        else:
            code=self.lib.nvmlDeviceGetHandleByUUID(str(uuid).encode(),ctypes.byref(self.handle))
        if code:
            self.lib.nvmlShutdown()
            self._check(code,'nvmlDeviceGetHandle')
        self.interval = interval
        self.samples = []
        self.error = None
        self.stop_event = threading.Event()
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self._run,daemon=True)
        self._closed = False

    @staticmethod
    def _check(code, operation):
        if code:
            raise RuntimeError(f'{operation} returned NVML error {code}')

    def sample(self):
        value = self.Utilization()
        self._check(self.lib.nvmlDeviceGetUtilizationRates(self.handle,ctypes.byref(value)), 'nvmlDeviceGetUtilizationRates')
        return dict(time=time.perf_counter(),gpu=int(value.gpu),memory=int(value.memory))

    def _run(self):
        try:
            while not self.stop_event.is_set():
                self.samples.append(self.sample())
                self.ready.set()
                self.stop_event.wait(self.interval)
        except Exception as error:
            self.error = repr(error)
            self.ready.set()

    def start(self):
        self.thread.start()
        if not self.ready.wait(5):
            raise RuntimeError('NVML sampling did not start')
        if self.error:
            raise RuntimeError(self.error)

    def close(self):
        if self._closed:return
        self._closed=True
        self.stop_event.set()
        if self.thread.ident is not None:self.thread.join(timeout=5)
        self.lib.nvmlShutdown()

