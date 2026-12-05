import queue
import threading
import uuid
import shutil
from concurrent.futures import Future
from .rosetta_calc import StabilityRewardCalculator
import torch
import logging
from contextlib import suppress
logger=logging.getLogger(__name__)

class ESMFoldManager:
    def __init__(self, device_ids: list[str]):
        if not device_ids:
            raise ValueError("device_ids must contain at least one device.")
        self._device_ids = device_ids
        self._prompt_queue = queue.Queue()
        self._result_queue = queue.Queue()
        self._futures: dict[str, Future] = {}
        self._workers: list[threading.Thread] = []
        self._running = True
        self._model_loaded=False
    
    def _load_model(self):
        self._start_workers()
        self._result_collector_thread = threading.Thread(target=self._collect_results, daemon=True)
        self._result_collector_thread.start()
        logger.info("ESMFoldManager initialized on devices: %s", self._device_ids)
        self._model_loaded=True

    def _worker_thread_func(self, worker_id: int, device: str):
        calculator = StabilityRewardCalculator(device=device)

        while self._running:
            try:
                item = self._prompt_queue.get(timeout=1)
            except queue.Empty:
                continue

            if item is None:
                self._prompt_queue.task_done()
                break

            task_id, sequence, retry_count, return_structure = item
            try:
                result = calculator.calculate_energies(sequence, return_structure=return_structure)
                self._result_queue.put((task_id, result))
            except torch.cuda.OutOfMemoryError as oom:
                torch.cuda.empty_cache()
                if retry_count < 3:
                    logger.error(f"[Worker {worker_id} on {device}] OOM: Retry count: {retry_count+1}, Sequence length: {len(sequence)}")
                    self._prompt_queue.put((task_id, sequence, retry_count + 1, return_structure))
                else:
                    logger.error(f"[Worker {worker_id} on {device}] OOM: MAX_RETRY exceeded, task failed.")
                    self._result_queue.put((task_id, oom))
            except Exception as e:
                logger.error("[Worker %s on %s] Error: %s", worker_id, device, e)
                self._result_queue.put((task_id, e))
            finally:
                self._prompt_queue.task_done()

        logger.info("[Worker %s on %s] Worker thread stopped.", worker_id, device)
                                                                                                                                 
    def _start_workers(self):
        for i, device in enumerate(self._device_ids):
            worker = threading.Thread(
                target=self._worker_thread_func,
                args=(i, device),
                name=f"ModelWorker-{i}-{device}",
                daemon=True,
            )
            worker.start()
            self._workers.append(worker)
            logger.info("[%s] Assigned device: %s", worker.name, device)

    def _collect_results(self):
        while self._running or not self._result_queue.empty():
            try:
                task_id, result = self._result_queue.get(timeout=1)
                if task_id in self._futures:
                    if isinstance(result, Exception):
                        self._futures[task_id].set_exception(result)
                    else:
                        self._futures[task_id].set_result(result)
                    del self._futures[task_id]
                else:
                    logger.warning("Received result for unknown task ID %s.", task_id)
            except queue.Empty:
                if not self._running:
                    break
                continue
            except Exception as e:
                logger.info("Result collector thread error: %s", e)
        logger.info("Result collector thread stopped.")

    def submit_prompt(self, sequence: str, return_structure: bool = False) -> Future:
        if not self._model_loaded:
            self._load_model()
        if not self._running:
            raise RuntimeError("ESMFoldManager is closed and cannot accept new prompts.")
        task_id = str(uuid.uuid4())
        future = Future()
        self._futures[task_id] = future
        self._prompt_queue.put((task_id, sequence, 0, bool(return_structure)))
        return future

    def submit_structure(self, sequence: str) -> Future:
        return self.submit_prompt(sequence, return_structure=True)

    def close(self, remove_pdb_cache: bool = True):
        if not self._running:
            logger.info("ESMFoldManager is already closed.")
            return
        logger.info("Shutting down ESMFoldManager; waiting for pending prompts to finish...")
        self._running = False
        self._prompt_queue.join()
        for _ in self._workers:
            self._prompt_queue.put(None)
        for worker in self._workers:
            worker.join(timeout=5)
            if worker.is_alive():
                logger.warning("Worker thread %s did not stop before timeout.", worker.name)
        with suppress(AttributeError):
            self._result_collector_thread.join(timeout=5)
            if self._result_collector_thread.is_alive():
                logger.warning("Result collector thread did not stop before timeout.")
        logger.info("ESMFoldManager closed.")
        if remove_pdb_cache:
            try:
                from .config import Config
                shutil.rmtree(Config['rosetta_calc']['cache_dir'])
                logger.info(f"`{Config['rosetta_calc']['cache_dir']}` removed")
            except Exception as e:
                logger.debug(f"err while removing `{Config['rosetta_calc']['cache_dir']}` folder:{e}")
