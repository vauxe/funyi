from __future__ import annotations

import ctypes
from functools import cache
from weakref import finalize

import torch

try:
    from cuda.bindings import driver, nvrtc
    from cuda.pathfinder import DynamicLibNotAvailableError, DynamicLibNotFoundError
except ImportError:
    driver = nvrtc = None


_STOP_KERNEL = b"""
extern "C" __device__ void cudaGraphSetConditional(unsigned long long, unsigned int);

extern "C" __global__ void set_decode_condition(
    unsigned long long handle, const long long *position,
    const long long *token, const long long *limits) {
    cudaGraphSetConditional(handle, position[0] < limits[0] && token[0] != limits[1]);
}
"""


class _DriverError(RuntimeError):
    def __init__(self, code):
        super().__init__(f"CUDA conditional decode graph: {code.name}")
        self.code = code


def _driver_call(result):
    code, *values = result
    if code == driver.CUresult.CUDA_ERROR_OUT_OF_MEMORY:
        raise torch.OutOfMemoryError("Allocating a CUDA conditional decode graph")
    if code != driver.CUresult.CUDA_SUCCESS:
        raise _DriverError(code)
    if len(values) > 1:
        return tuple(values)
    return values[0] if values else None


def _nvrtc_call(result):
    code, *values = result
    if code != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        raise RuntimeError(f"CUDA decode loop compilation: {code.name}")
    return values[0] if values else None


@cache
def _condition_image() -> bytes:
    program = _nvrtc_call(
        nvrtc.nvrtcCreateProgram(_STOP_KERNEL, b"decode_condition.cu", 0, [], [])
    )
    try:
        (code,) = nvrtc.nvrtcCompileProgram(program, 1, [b"--gpu-architecture=sm_120"])
        if code != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            size = _nvrtc_call(nvrtc.nvrtcGetProgramLogSize(program))
            message = bytearray(size)
            _nvrtc_call(nvrtc.nvrtcGetProgramLog(program, message))
            raise RuntimeError(bytes(message).rstrip(b"\0").decode(errors="replace"))
        image = bytearray(_nvrtc_call(nvrtc.nvrtcGetCUBINSize(program)))
        _nvrtc_call(nvrtc.nvrtcGetCUBIN(program, image))
        return bytes(image)
    finally:
        _nvrtc_call(nvrtc.nvrtcDestroyProgram(program))


def _destroy(context, executable, module, _captured_buffers) -> None:
    (code,) = driver.cuCtxPushCurrent(context)
    if code != driver.CUresult.CUDA_SUCCESS:
        if code != driver.CUresult.CUDA_ERROR_DEINITIALIZED:
            raise _DriverError(code)
        return
    try:
        try:
            _driver_call(driver.cuGraphExecDestroy(executable))
        finally:
            _driver_call(driver.cuModuleUnload(module))
    finally:
        _driver_call(driver.cuCtxPopCurrent())


class DeviceDecodeLoop:
    @staticmethod
    @cache
    def available() -> bool:
        if nvrtc is None:
            return False
        try:
            code, major, minor = nvrtc.nvrtcVersion()
        except (DynamicLibNotAvailableError, DynamicLibNotFoundError):
            return False
        return code == nvrtc.nvrtcResult.NVRTC_SUCCESS and (major, minor) >= (12, 8)

    @classmethod
    def create(cls, body, position, token) -> DeviceDecodeLoop | None:
        with torch.cuda.device(position.device):
            try:
                raw = driver.CUgraph(body.raw_cuda_graph())
                _, count = _driver_call(driver.cuGraphGetNodes(raw))
                if not count:
                    return None
                nodes, _ = _driver_call(driver.cuGraphGetNodes(raw, count))
                # Some CUDA drivers crash when instantiating a conditional child with a copy node.
                if any(
                    _driver_call(driver.cuGraphNodeGetType(node))
                    != driver.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL
                    for node in nodes
                ):
                    return None
                return cls(body, raw, position, token)
            except _DriverError as error:
                if error.code != driver.CUresult.CUDA_ERROR_NOT_SUPPORTED:
                    raise
                return None

    def __init__(
        self,
        body: torch.cuda.CUDAGraph,
        raw_body,
        position: torch.Tensor,
        token: torch.Tensor,
    ):
        self.position = position
        limits = position.new_empty(2)
        self.stop_position, self.eos_token = limits.unbind()
        context = _driver_call(driver.cuCtxGetCurrent())
        module = _driver_call(driver.cuModuleLoadData(_condition_image()))
        executable = None
        try:
            graph = _driver_call(driver.cuGraphCreate(0))
            try:
                executable = self._build(
                    graph, module, context, raw_body, position, token, limits
                )
            finally:
                _driver_call(driver.cuGraphDestroy(graph))
        except BaseException:
            try:
                if executable is not None:
                    _driver_call(driver.cuGraphExecDestroy(executable))
            finally:
                _driver_call(driver.cuModuleUnload(module))
            raise
        self.executable = executable
        # The child graph borrows the captured allocation pool and tensor addresses.
        cleanup = finalize(
            self,
            _destroy,
            context,
            self.executable,
            module,
            (body, position, token, limits),
        )
        cleanup.atexit = False

    @staticmethod
    def _build(graph, module, context, body, position, token, limits):
        handle = _driver_call(
            driver.cuGraphConditionalHandleCreate(
                graph, context, 0, driver.CU_GRAPH_COND_ASSIGN_DEFAULT
            )
        )
        node = driver.CUDA_KERNEL_NODE_PARAMS()
        node.func = _driver_call(
            driver.cuModuleGetFunction(module, b"set_decode_condition")
        )
        node.gridDimX = node.gridDimY = node.gridDimZ = 1
        node.blockDimX = node.blockDimY = node.blockDimZ = 1
        node.ctx = context
        arguments = tuple(
            ctypes.c_uint64(value)
            for value in (
                int(handle),
                position.data_ptr(),
                token.data_ptr(),
                limits.data_ptr(),
            )
        )
        pointers = (ctypes.c_void_p * len(arguments))(
            *(ctypes.addressof(arg) for arg in arguments)
        )
        node.kernelParams = ctypes.addressof(pointers)
        first = _driver_call(driver.cuGraphAddKernelNode(graph, [], 0, node))

        condition = driver.CUgraphNodeParams()
        condition.type = driver.CUgraphNodeType.CU_GRAPH_NODE_TYPE_CONDITIONAL
        condition.conditional.type = (
            driver.CUgraphConditionalNodeType.CU_GRAPH_COND_TYPE_WHILE
        )
        condition.conditional.handle = handle
        condition.conditional.ctx = context
        condition.conditional.size = 1
        _driver_call(driver.cuGraphAddNode(graph, [first], None, 1, condition))
        loop_body = condition.conditional.phGraph_out[0]
        step = _driver_call(driver.cuGraphAddChildGraphNode(loop_body, [], 0, body))
        _driver_call(driver.cuGraphAddKernelNode(loop_body, [step], 1, node))
        return _driver_call(driver.cuGraphInstantiate(graph, 0))

    def run(self, last_position: int, eos: int) -> int:
        with torch.cuda.device(self.position.device):
            self.stop_position.fill_(last_position)
            self.eos_token.fill_(eos)
            stream = torch.cuda.current_stream()
            _driver_call(
                driver.cuGraphLaunch(
                    self.executable, driver.CUstream(stream.cuda_stream)
                )
            )
            try:
                return int(self.position.item())
            except BaseException:
                stream.synchronize()
                raise
