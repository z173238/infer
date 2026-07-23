import queue
import threading
import time
import traceback

import torch

from multi_model_registration.pipeline.logging import HiddenPrints
from multi_model_registration.matching.compaction import CompactHostBufferPool, compact_matcher_batch
from multi_model_registration.matching.inputs import (
    empty_matcher_predictions,
    prepare_valid_matcher_batch,
)
from multi_model_registration.matching.native_output import _NativeOutputSilencer, _prefer_cusolver_linalg_backend

class _AsyncWorkerFailure:
    def __init__(self, rank, device, batch_seq, message):
        self.rank = rank
        self.device = device
        self.batch_seq = batch_seq
        self.message = message


class _AsyncMultiGpuDispatcher:
    """
    单进程、多线程、多 GPU batch dispatcher（v2 修复版）。

    v1 问题：每 GPU 一个有界输入队列，主线程提交到慢 GPU 队列时可能阻塞，
    同时无法及时回收其它 GPU 的结果，容易形成反压链，表现为进度条卡住。

    v2 修复：
    1. 使用一个共享任务队列，空闲 GPU worker 主动取任务，避免慢卡拖住全部提交。
    2. submit_nowait() 非阻塞提交；队列满时主线程先回收结果，再继续提交。
    3. 结果队列默认容量更大，降低 GPU worker 因结果未及时回收而阻塞的概率。
    4. async 线程内默认不使用 HiddenPrints，避免多线程修改 stdout/stderr 的全局副作用。
    """

    def __init__(
        self,
        models,
        devices,
        profile,
        queue_depth=1,
        result_queue_depth=16,
        enable_tile_vis=False,
        save_interval=10,
        feature_chunk_size=4,
        runtime_config=None,
    ):
        self.models = models
        self.devices = [torch.device(d) for d in devices]
        self.profile = profile
        self.enable_tile_vis = bool(enable_tile_vis)
        self.save_interval = max(1, int(save_interval))
        self.feature_chunk_size = max(1, int(feature_chunk_size))
        self.runtime_config = runtime_config
        self.queue_depth = max(1, int(queue_depth))
        self.input_queue = queue.Queue(maxsize=max(1, self.queue_depth * max(1, len(self.devices))))
        self.result_queue = queue.Queue(maxsize=max(4, int(result_queue_depth)))
        # 错误通道必须无界且独立，避免 result_queue 已满时 worker 连错误都发不出来。
        self.error_queue = queue.SimpleQueue()
        self.cancel_event = threading.Event()
        self.threads = []
        self._closed = False

        for rank, (model, device) in enumerate(zip(self.models, self.devices)):
            t = threading.Thread(
                target=self._worker_loop,
                args=(rank, model, device),
                name=f"AsyncGpuWorkerV2-{rank}-{device}",
                daemon=True
            )
            t.start()
            self.threads.append(t)

    def submit_nowait(self, batch_seq, batch):
        if self._closed:
            raise RuntimeError("Async dispatcher already closed")
        failure = self._get_error_nowait()
        if failure is not None:
            raise RuntimeError(failure.message)
        if self.cancel_event.is_set():
            raise RuntimeError("Async dispatcher has been cancelled")
        try:
            self.input_queue.put_nowait((batch_seq, batch))
            return True
        except queue.Full:
            return False

    def get_nowait(self):
        failure = self._get_error_nowait()
        if failure is not None:
            return failure
        try:
            return self.result_queue.get_nowait()
        except queue.Empty:
            return None

    def get(self, timeout=None):
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        while True:
            failure = self._get_error_nowait()
            if failure is not None:
                return failure
            wait = 0.1
            if deadline is not None:
                wait = min(wait, max(0.0, deadline - time.monotonic()))
                if wait <= 0.0:
                    raise queue.Empty
            try:
                return self.result_queue.get(timeout=wait)
            except queue.Empty:
                if deadline is not None and time.monotonic() >= deadline:
                    raise

    def _get_error_nowait(self):
        try:
            return self.error_queue.get_nowait()
        except queue.Empty:
            return None

    def _publish_result(self, result):
        while not self.cancel_event.is_set():
            try:
                self.result_queue.put(result, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _publish_failure(self, failure):
        self.error_queue.put(failure)
        self.cancel_event.set()

    def close(self):
        if self._closed:
            return
        self.cancel_event.set()
        # 取消尚未开始的 batch，释放输入队列容量。
        while True:
            try:
                self.input_queue.get_nowait()
                self.input_queue.task_done()
            except queue.Empty:
                break
        # sentinel 使用非阻塞写入；取消事件会让正在运行的 worker 不再阻塞发布结果。
        for _ in self.threads:
            try:
                self.input_queue.put_nowait(None)
            except queue.Full:
                break
        deadline = time.monotonic() + 30.0
        for t in self.threads:
            remaining = max(0.0, deadline - time.monotonic())
            t.join(timeout=remaining)
        alive = [thread.name for thread in self.threads if thread.is_alive()]
        # 清空结果载荷，主动释放可能残留的 pinned host / GPU tensor 引用。
        release_errors = []
        while True:
            try:
                result = self.result_queue.get_nowait()
            except queue.Empty:
                break
            release = getattr(result, "release", None)
            if callable(release):
                try:
                    release()
                except Exception as exc:
                    release_errors.append(exc)
        self.models = []
        self.devices = []
        if alive:
            raise RuntimeError(
                "Async matcher workers failed to stop before Warp: "
                + ", ".join(alive)
            )
        if release_errors:
            raise RuntimeError(
                "Async matcher result payload cleanup failed before Warp"
            ) from release_errors[0]
        self.threads = []
        self._closed = True

    def _worker_loop(self, rank, model, device):
        try:
            prefer_cusolver = True if self.runtime_config is None else bool(
                self.runtime_config.get("MATCHER_PREFER_CUSOLVER", True)
            )
            _prefer_cusolver_linalg_backend(prefer_cusolver)
            if device.type == 'cuda':
                torch.cuda.set_device(device)
                stream = torch.cuda.Stream(device=device)
            else:
                stream = None

            model.eval()
            host_buffer_pool = CompactHostBufferPool(
                slot_count=int(
                    self.runtime_config.get("MATCHER_COMPACT_HOST_BUFFERS_PER_GPU", 3)
                    if self.runtime_config is not None else 3
                ),
                pin_memory=device.type == 'cuda',
            )

            while True:
                item = self.input_queue.get()
                if item is None:
                    self.input_queue.task_done()
                    break

                batch_seq, batch = item
                try:
                    result = self._run_one_batch(
                        rank,
                        model,
                        device,
                        stream,
                        batch_seq,
                        batch,
                        self.profile,
                        self.enable_tile_vis,
                        self.save_interval,
                        self.feature_chunk_size,
                        host_buffer_pool,
                    )
                    self._publish_result(result)
                except BaseException:
                    msg = traceback.format_exc()
                    self._publish_failure(_AsyncWorkerFailure(rank, str(device), batch_seq, msg))
                finally:
                    self.input_queue.task_done()
        except BaseException:
            msg = traceback.format_exc()
            self._publish_failure(_AsyncWorkerFailure(rank, str(device), -1, msg))

    def _run_one_batch(
        self,
        rank,
        model,
        device,
        stream,
        batch_seq,
        batch,
        profile,
        enable_tile_vis,
        save_interval,
        feature_chunk_size,
        host_buffer_pool,
    ):
        (
            inp0,
            inp1,
            x_A_batch,
            y_A_batch,
            valid_batch,
            x_B_batch,
            y_B_batch,
            parent_id_batch,
            candidate_id_batch,
            candidate_prior_batch,
        ) = batch
        current_bs = inp0.size(0)
        tile_origins = torch.stack(
            (x_A_batch, y_A_batch, x_B_batch, y_B_batch), dim=1
        ).cpu().numpy()
        tile_valid = valid_batch.cpu().numpy()

        use_hidden_prints = bool(
            self.runtime_config.get("MATCHER_ASYNC_USE_HIDDEN_PRINTS", False)
            if self.runtime_config is not None else False
        )
        suppress_native_warnings = bool(
            self.runtime_config.get("MATCHER_SUPPRESS_NATIVE_WARNINGS", False)
            if self.runtime_config is not None else False
        )

        if device.type == 'cuda' and stream is not None:
            with torch.cuda.stream(stream):
                prepared = prepare_valid_matcher_batch(
                    inp0, inp1, valid_batch, device
                )
                inp0_gpu, inp1_gpu = prepared.image0, prepared.image1
                batch_input = None
                if prepared.global_indices.numel() == 0:
                    preds = empty_matcher_predictions(inp0_gpu)
                else:
                    batch_input = {'image0': inp0_gpu, 'image1': inp1_gpu}
                    batch_input['global_indices'] = prepared.global_indices.view(-1, 1)
                    with torch.inference_mode():
                        if suppress_native_warnings:
                            # fd 级抑制可屏蔽 MAGMA/CUDA 后端直接写出的 warning；
                            # 该模式会用全局锁保护 stdout/stderr，可能牺牲部分 async 并行度。
                            with _NativeOutputSilencer(enabled=True, suppress_stdout=True, suppress_stderr=True):
                                preds = model(batch_input)
                        elif use_hidden_prints:
                            # HiddenPrints 会修改全局 stdout/stderr，多线程下可能互相干扰。
                            # 默认关闭；仅在确实需要屏蔽模型输出时手动开启。
                            with HiddenPrints():
                                preds = model(batch_input)
                        else:
                            preds = model(batch_input)
                result = compact_matcher_batch(
                    inp0_gpu,
                    inp1_gpu,
                    preds,
                    tile_origins,
                    tile_valid,
                    profile,
                    batch_seq=batch_seq,
                    enable_tile_vis=enable_tile_vis,
                    save_interval=save_interval,
                    feature_chunk_size=feature_chunk_size,
                    host_buffer_pool=host_buffer_pool,
                    original_batch_size=prepared.original_batch_size,
                    valid_global_indices=prepared.global_indices,
                    tile_parent_ids=parent_id_batch.cpu().numpy(),
                    tile_candidate_ids=candidate_id_batch.cpu().numpy(),
                    tile_candidate_priors=candidate_prior_batch.cpu().numpy(),
                )
        else:
            prepared = prepare_valid_matcher_batch(inp0, inp1, valid_batch, device)
            inp0_gpu, inp1_gpu = prepared.image0, prepared.image1
            batch_input = None
            if prepared.global_indices.numel() == 0:
                preds = empty_matcher_predictions(inp0_gpu)
            else:
                batch_input = {'image0': inp0_gpu, 'image1': inp1_gpu}
                batch_input['global_indices'] = prepared.global_indices.view(-1, 1)
                with torch.inference_mode():
                    if suppress_native_warnings:
                        with _NativeOutputSilencer(enabled=True, suppress_stdout=True, suppress_stderr=True):
                            preds = model(batch_input)
                    elif use_hidden_prints:
                        with HiddenPrints():
                            preds = model(batch_input)
                    else:
                        preds = model(batch_input)
            result = compact_matcher_batch(
                inp0_gpu,
                inp1_gpu,
                preds,
                tile_origins,
                tile_valid,
                profile,
                batch_seq=batch_seq,
                enable_tile_vis=enable_tile_vis,
                save_interval=save_interval,
                feature_chunk_size=feature_chunk_size,
                host_buffer_pool=host_buffer_pool,
                original_batch_size=prepared.original_batch_size,
                valid_global_indices=prepared.global_indices,
                tile_parent_ids=parent_id_batch.cpu().numpy(),
                tile_candidate_ids=candidate_id_batch.cpu().numpy(),
                tile_candidate_priors=candidate_prior_batch.cpu().numpy(),
            )

        # 立刻删除 GPU 引用，避免输出在显存中跨 batch 累积。
        del preds, batch_input, prepared, inp0_gpu, inp1_gpu
        return result
