"""The GPU: compiled kernels, shared memory and command buffers, on Metal through pyobjc."""

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import Metal
import numpy as np
from numpy.typing import NDArray

_SHADER = Path(__file__).with_name("kernels.metal")

Threads = tuple[int, ...]
Run = Callable[[str, Sequence[Any], Threads], None]


class GpuError(RuntimeError):
    """Metal had no memory, or did not finish a command buffer."""


class Gpu:
    """The kernels of `kernels.metal`, for any number of threads at once."""

    def __init__(self) -> None:
        self._device = Metal.MTLCreateSystemDefaultDevice()
        if self._device is None:
            raise RuntimeError("Metal is not available")
        options = Metal.MTLCompileOptions.new()
        options.setFastMathEnabled_(False)  # the kernels match VLFeat's arithmetic
        library, error = self._device.newLibraryWithSource_options_error_(
            _SHADER.read_text(), options, None
        )
        if library is None:
            raise RuntimeError(error.localizedDescription())
        self._queue = self._device.newCommandQueue()
        self._spare: list[Any] = []
        self._pipelines = {}
        for name in library.functionNames():
            function = library.newFunctionWithName_(name)
            pipeline, error = self._device.newComputePipelineStateWithFunction_error_(
                function, None
            )
            if pipeline is None:
                raise RuntimeError(error.localizedDescription())
            self._pipelines[name] = pipeline

    def buffer(self, size: int) -> Any:
        """`size` bytes of zeros that the GPU and the host share."""
        buffer = self._device.newBufferWithLength_options_(size, Metal.MTLResourceStorageModeShared)
        if buffer is None:
            raise GpuError(f"no buffer of {size / 2**20:.0f} MiB")
        return buffer

    @contextmanager
    def workspace(self, size: int) -> Iterator[Any]:
        """A buffer of at least `size` bytes with any contents. It is kept for the next user: on
        large images fresh memory takes longer than the kernels that fill it."""
        try:
            buffer = self._spare.pop()
        except IndexError:  # the first one, or other threads have them
            buffer = None
        if buffer is None or buffer.length() < size:
            buffer = None  # frees it before the larger one is made
            buffer = self.buffer(size)
        yield buffer
        self._spare.append(buffer)

    def upload(self, array: NDArray[Any]) -> Any:
        buffer = self.buffer(array.nbytes)
        buffer.contents().as_buffer(array.nbytes)[:] = array.tobytes()
        return buffer

    @contextmanager
    def commands(self) -> Iterator[Run]:
        """Gives the function that dispatches a kernel. The kernels run in their order and have
        finished when the block ends."""
        commands = self._queue.commandBuffer()
        encoder = commands.computeCommandEncoder()

        def run(kernel: str, arguments: Sequence[Any], threads: Threads) -> None:
            """An argument is a buffer, a buffer with an offset in bytes, or an array, which goes
            by value (at most 4 KB)."""
            pipeline = self._pipelines[kernel]
            encoder.setComputePipelineState_(pipeline)
            for i, value in enumerate(arguments):
                if isinstance(value, np.ndarray):
                    encoder.setBytes_length_atIndex_(value.tobytes(), value.nbytes, i)
                else:
                    buffer, offset = value if isinstance(value, tuple) else (value, 0)
                    encoder.setBuffer_offset_atIndex_(buffer, offset, i)
            most, wide = pipeline.maxTotalThreadsPerThreadgroup(), pipeline.threadExecutionWidth()
            group = (most, 1, 1) if len(threads) == 1 else (wide, most // wide, 1)
            grid = (*threads, 1, 1)[:3]
            encoder.dispatchThreads_threadsPerThreadgroup_(grid, group)

        try:
            yield run
        finally:
            encoder.endEncoding()  # Metal aborts the process when an open encoder is freed
        commands.commit()
        commands.waitUntilCompleted()
        if commands.status() != Metal.MTLCommandBufferStatusCompleted:
            raise GpuError(commands.error().localizedDescription())


def read(buffer: Any, dtype: Any, count: int) -> NDArray[Any]:
    """A copy of the first `count` values of a buffer."""
    if not count:
        return np.zeros(0, dtype)
    size = count * np.dtype(dtype).itemsize
    return np.frombuffer(buffer.contents().as_buffer(size), dtype).copy()
