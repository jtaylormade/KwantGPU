"""CUDA graph for the device part of a single, checked prepared-tree chunk."""

from copy import copy


class TreeGraph:
    def __init__(self, engine, sample, budget):
        import cupy as cp

        from .graph_blas import GraphBlas

        # The static maps live on the engine. Give capture its own stream,
        # cuBLAS workspace and private pool so temporary addresses stay valid.
        cp.cuda.get_current_stream().synchronize()
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.blas = GraphBlas(self.stream)
        self.pool = cp.cuda.MemoryPool()
        self.pool.set_limit(size=budget)
        recorder = copy(engine)
        recorder.stream, recorder.blas = self.stream, self.blas
        with self.stream, cp.cuda.using_allocator(self.pool.malloc):
            self.src = sample.copy(order="C")
            for _ in range(2):
                recorder.evaluate(self.src)
            self.stream.synchronize()
            self.stream.begin_capture()
            try:
                self.output = recorder.evaluate(self.src)
            finally:
                self.graph = self.stream.end_capture()

    def run(self, shifts):
        import cupy as cp

        cp.copyto(self.src, shifts)
        self.graph.launch(cp.cuda.get_current_stream())
        # The caller copies both outputs before launching another chunk.
        return self.output


def evaluate(engine, shifts, budget):
    """Keep only one shape. Preserve the usual per-device flags and retries."""
    import cupy as cp

    key = (shifts.shape, shifts.dtype, engine.fuse_channels, engine.use_tiles)
    cached = getattr(engine, "_chunk_graph", None)
    if cached is None or cached[0] != key or cached[1].pool.total_bytes() > budget:
        engine._chunk_graph = cached = None
        try:
            graph = TreeGraph(engine, shifts, budget)
        except (MemoryError, cp.cuda.memory.OutOfMemoryError):
            graph = None
        if graph is None:
            return engine.evaluate(shifts), 0
        engine._chunk_graph = key, graph
    else:
        graph = cached[1]
    return graph.run(shifts), graph.pool.total_bytes()
