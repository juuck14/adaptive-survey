"""FP64 OpenCL panel likelihood for the 8,192-draw survey recovery."""

import ctypes as c
from pathlib import Path
import threading

import numpy as np


NDRAWS = 8192
WORKGROUP = 128
SEGMENTS = 8
CL = None
INT, UINT, SIZE, PTR, LONG = c.c_int32, c.c_uint32, c.c_size_t, c.c_void_p, c.c_uint64
P_INT, P_UINT, P_SIZE, P_PTR = map(c.POINTER, (INT, UINT, SIZE, PTR))
MEM_READ_ONLY, MEM_COPY_HOST_PTR = 4, 32


def check(status):
    if status:
        raise RuntimeError(f"OpenCL error {status}")


class OpenCL:
    def __init__(self):
        library = c.WinDLL("OpenCL.dll")
        functions = [
            ("GetPlatformIDs", INT, [UINT, P_PTR, P_UINT]),
            ("GetDeviceIDs", INT, [PTR, LONG, UINT, P_PTR, P_UINT]),
            ("GetDeviceInfo", INT, [PTR, UINT, SIZE, PTR, P_SIZE]),
            ("CreateContext", PTR, [PTR, UINT, P_PTR, PTR, PTR, P_INT]),
            ("CreateCommandQueue", PTR, [PTR, PTR, LONG, P_INT]),
            ("CreateProgramWithSource", PTR, [PTR, UINT, c.POINTER(c.c_char_p), P_SIZE, P_INT]),
            ("BuildProgram", INT, [PTR, UINT, P_PTR, c.c_char_p, PTR, PTR]),
            ("GetProgramBuildInfo", INT, [PTR, PTR, UINT, SIZE, PTR, P_SIZE]),
            ("CreateKernel", PTR, [PTR, c.c_char_p, P_INT]),
            ("CreateBuffer", PTR, [PTR, LONG, SIZE, PTR, P_INT]),
            ("SetKernelArg", INT, [PTR, UINT, SIZE, PTR]),
            ("EnqueueWriteBuffer", INT, [PTR, PTR, UINT, SIZE, SIZE, PTR, UINT, PTR, PTR]),
            ("EnqueueReadBuffer", INT, [PTR, PTR, UINT, SIZE, SIZE, PTR, UINT, PTR, PTR]),
            ("EnqueueNDRangeKernel", INT, [PTR, PTR, UINT, P_SIZE, P_SIZE, P_SIZE, UINT, PTR, PTR]),
            ("ReleaseMemObject", INT, [PTR]),
        ]
        for name, result, arguments in functions:
            function = getattr(library, "cl" + name)
            function.restype = result
            function.argtypes = arguments
            setattr(self, name, function)

        device = self.nvidia_device()
        devices = (PTR * 1)(device)
        self.context = self.create(self.CreateContext, None, 1, devices, None, None)
        self.queue = self.create(self.CreateCommandQueue, self.context, device, 0)
        source = Path(__file__).with_name("kernels.cl").read_bytes()
        source_text = (c.c_char_p * 1)(source)
        lengths = (SIZE * 1)(len(source))
        program = self.create(self.CreateProgramWithSource, self.context, 1, source_text, lengths)
        status = self.BuildProgram(program, 1, devices, b"-cl-std=CL1.2", None, None)
        if status:
            length = SIZE()
            self.GetProgramBuildInfo(program, device, 0x1183, 0, None, c.byref(length))
            log = c.create_string_buffer(length.value)
            self.GetProgramBuildInfo(program, device, 0x1183, len(log), log, None)
            raise RuntimeError(f"OpenCL compilation failed: {log.value.decode(errors='replace')}")
        self.kernels = {name: self.create(self.CreateKernel, program, name.encode()) for name in
                        ("probabilities", "panels", "normalize", "gradient")}

    def nvidia_device(self):
        count = UINT()
        check(self.GetPlatformIDs(0, None, c.byref(count)))
        platforms = (PTR * count.value)()
        check(self.GetPlatformIDs(count, platforms, None))
        for platform in platforms:
            status = self.GetDeviceIDs(platform, 4, 0, None, c.byref(count))
            if status:
                continue
            devices = (PTR * count.value)()
            check(self.GetDeviceIDs(platform, 4, count, devices, None))
            for device in devices:
                vendor = c.create_string_buffer(256)
                check(self.GetDeviceInfo(device, 0x102C, len(vendor), vendor, None))
                if b"NVIDIA" in vendor.value:
                    return device
        raise RuntimeError("No NVIDIA OpenCL device was found")

    @staticmethod
    def create(function, *args):
        status = INT()
        handle = function(*args, c.byref(status))
        check(status.value)
        return handle

    def new_buffer(self, *, host=None, size=None, readonly=False):
        flags = MEM_READ_ONLY if readonly else 1
        if host is not None:
            size = host.nbytes
            flags |= MEM_COPY_HOST_PTR
        return self.create(self.CreateBuffer, self.context, flags, size,
                           host.ctypes.data if host is not None else None)

    def send(self, memory, value):
        check(self.EnqueueWriteBuffer(self.queue, memory, 1, 0, value.nbytes,
                                      value.ctypes.data, 0, None, None))

    def read(self, memory, value):
        check(self.EnqueueReadBuffer(self.queue, memory, 1, 0, value.nbytes,
                                     value.ctypes.data, 0, None, None))

    def run(self, name, global_size, *arguments):
        kernel = self.kernels[name]
        for index, arg in enumerate(arguments):
            value = arg if isinstance(arg, INT) else PTR(arg)
            check(self.SetKernelArg(kernel, index, c.sizeof(value), c.byref(value)))
        check(self.EnqueueNDRangeKernel(self.queue, kernel, 1, None, (SIZE * 1)(global_size),
                                        (SIZE * 1)(WORKGROUP), 0, None, None))


class ResidentSurvey:
    def __init__(self, cl, survey, draws):
        self.cl, self.survey, self.draws = cl, survey, draws
        self.memory = []
        if draws.shape != (NDRAWS, 5) or survey.r_matrix.shape != (4 * survey.g, 5):
            raise ValueError("Expected a panel with 5 random coefficients and 8,192 draws")
        back = survey.respondents_by_choice
        if not (np.all((survey.r_matrix == 0) | (survey.r_matrix == 1)) and np.all(back.data == 1)):
            raise ValueError("OpenCL panel requires binary random-design coding and unique person-task rows")

        try:
            self.mask = self.buffer(host=np.asarray(survey.r_matrix @ (1 << np.arange(5)), dtype=np.uint32), readonly=True)
            self.observed = self.buffer(host=np.ascontiguousarray(survey.indices, dtype=np.int32), readonly=True)
            self.starts = self.buffer(host=np.ascontiguousarray(back.indptr, dtype=np.int32), readonly=True)
            self.respondents = self.buffer(host=np.ascontiguousarray(back.indices, dtype=np.int32), readonly=True)
            self.seeds = self.buffer(host=np.ascontiguousarray(draws.T), readonly=True)
            self.tastes = self.buffer(size=8 * NDRAWS * 5, readonly=True)
            self.fixed = self.buffer(size=8 * 4 * survey.g, readonly=True)
            self.logp = self.buffer(size=8 * 4 * survey.g * NDRAWS)
            self.prob = self.buffer(size=8 * 4 * survey.g * NDRAWS)
            self.posterior = self.buffer(size=8 * survey.n * NDRAWS)
            self.marginal = self.buffer(size=8 * survey.n)
            self.partials = self.buffer(size=8 * survey.g * SEGMENTS * 9)
        except Exception:
            self.close()
            raise
        self.marginals = np.empty(survey.n)
        self.gradient = np.empty((survey.g, SEGMENTS, 9))

    def buffer(self, **options):
        handle = self.cl.new_buffer(**options)
        self.memory.append(handle)
        return handle

    def close(self):
        for handle in self.memory:
            self.cl.ReleaseMemObject(handle)
        self.memory.clear()

    def evaluate(self, theta):
        cl, survey = self.cl, self.survey
        cl.send(self.fixed, np.ascontiguousarray(survey.x_matrix @ theta[:survey.k]))
        cl.send(self.tastes, np.ascontiguousarray((self.draws * theta[survey.k:]).T))
        cl.run("probabilities", survey.g * NDRAWS,
               self.fixed, self.mask, self.tastes, self.logp, self.prob)
        cl.run("panels", survey.n * NDRAWS, self.observed, self.logp, INT(survey.t), self.posterior)
        cl.run("normalize", survey.n * WORKGROUP, self.posterior, self.marginal)
        cl.run("gradient", SEGMENTS * survey.g * WORKGROUP, self.starts, self.respondents,
               self.posterior, self.prob, self.mask, self.seeds, self.partials)
        cl.read(self.marginal, self.marginals)
        cl.read(self.partials, self.gradient)
        mean_score = self.gradient[:, :, :4].sum(axis=1).ravel() @ survey.x_matrix
        sd_score = self.gradient[:, :, 4:].sum(axis=(0, 1))
        nll = (np.log(NDRAWS) - self.marginals.mean()) / survey.t
        return float(nll), -np.r_[mean_score, sd_score] / survey.size


RESIDENT = None
LOCK = threading.Lock()


def panel_objective(survey, theta, draws):
    global CL, RESIDENT
    with LOCK:
        if CL is None:
            CL = OpenCL()
        if RESIDENT is None or RESIDENT.survey is not survey or RESIDENT.draws is not draws:
            if RESIDENT is not None:
                RESIDENT.close()
                RESIDENT = None
            RESIDENT = ResidentSurvey(CL, survey, draws)
        return RESIDENT.evaluate(theta)
