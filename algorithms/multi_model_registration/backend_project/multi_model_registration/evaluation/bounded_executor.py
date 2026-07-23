"""为大量候选任务提供有界并发，避免一次性创建数万个 Future。"""

from concurrent.futures import FIRST_COMPLETED, wait


def iter_bounded_results(executor, worker, items, max_pending):
    """按提交顺序有界执行候选任务。

    调用方提前停止迭代时，生成器会取消尚未开始的任务。线程池中最多只剩一个
    有界批次需要收尾，不会像一次性提交全部候选那样继续处理成千上万个窗口。

    即使后提交的窗口先完成，也必须等前面的窗口返回后再计入前 1024 个有效样本。
    这样固定随机种子才会得到稳定的样本集合，同时仍只保留 ``max_pending`` 个
    Future。Evaluation 没有无序调用者，因此不再暴露可能误改评估协议的开关。
    """

    max_pending = max(1, int(max_pending))
    item_iter = iter(items)

    # Future 完成顺序与结果提交顺序解耦。后续任务先完成时先进入小型重排
    # 缓冲区，并立即补充新任务，避免最早的慢任务让其余 worker 全部空闲。
    # pending + buffered 最多为 2 * max_pending，仍保持严格有界。
    pending = {}
    buffered = {}
    exhausted = False
    next_submit = 0
    next_yield = 0
    reorder_limit = max_pending * 2

    def fill_ordered():
        nonlocal exhausted, next_submit
        while (
            not exhausted
            and len(pending) < max_pending
            and len(pending) + len(buffered) < reorder_limit
        ):
            try:
                item = next(item_iter)
            except StopIteration:
                exhausted = True
                break
            future = executor.submit(worker, item)
            pending[future] = next_submit
            next_submit += 1

    fill_ordered()
    try:
        while pending or buffered:
            if next_yield in buffered:
                result = buffered.pop(next_yield)
                next_yield += 1
                fill_ordered()
                yield result
                continue

            completed, _ = wait(set(pending), return_when=FIRST_COMPLETED)
            for future in completed:
                sequence_id = pending.pop(future)
                buffered[sequence_id] = future.result()
            fill_ordered()
    finally:
        for future in pending:
            future.cancel()
