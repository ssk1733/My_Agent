"""Persistent cross-environment adapter for the local structure-aware sequence predictor predictor.

My_Agent and structure-aware sequence predictor use incompatible PyTorch/Python stacks.  The
adapter therefore keeps one JSON-lines worker alive in the sequence model conda
environment instead of importing sequence model into the planner process or starting a
new model process for every molecule.
"""

from __future__ import annotations

import atexit
import json
import math
import os
import select
import shutil
import subprocess
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Dict, Mapping, Optional


class StructureSequenceInferenceError(RuntimeError):
    """Raised when the isolated sequence model predictor cannot serve a request."""


class StructureSequenceProcessPredictor:
    """Expose structure-aware sequence predictor's native augmented predictor through ``run``.

    The public ``run(target, topk=...)`` method follows the same contract as
    ChemEnzy's graph template classifier and ONMT wrappers, so it can participate in multi-model
    fusion and MCTS* expansion without special search code.
    """

    def __init__(
        self,
        *,
        project_root: str,
        model_path: str,
        worker_script: str,
        conda_env: str = "structure_sequence_env",
        conda_executable: str = "conda",
        gpu: int = 0,
        beam_size: int = 50,
        max_top_k: int = 50,
        augmentation: int = 10,
        batch_size: int = 64,
        seed: int = 2024,
        startup_timeout: float = 180.0,
        request_timeout: float = 180.0,
    ) -> None:
        self.project_root = str(Path(project_root).expanduser().resolve())
        self.model_path = str(Path(model_path).expanduser().resolve())
        self.worker_script = str(Path(worker_script).expanduser().resolve())
        self.conda_env = str(conda_env)
        requested_conda = str(conda_executable)
        self.conda_executable = (
            shutil.which(requested_conda)
            or os.environ.get("CONDA_EXE")
            or (
                "/root/miniconda3/bin/conda"
                if Path("/root/miniconda3/bin/conda").is_file()
                else requested_conda
            )
        )
        self.gpu = int(gpu)
        self.beam_size = max(int(beam_size), int(max_top_k))
        self.max_top_k = max(1, int(max_top_k))
        self.augmentation = max(1, int(augmentation))
        self.batch_size = max(1, int(batch_size))
        self.seed = int(seed)
        self.startup_timeout = float(startup_timeout)
        self.request_timeout = float(request_timeout)
        self._process: Optional[subprocess.Popen] = None
        self._lock = threading.RLock()
        self._stderr = deque(maxlen=80)
        self._stderr_thread: Optional[threading.Thread] = None
        self._info: Dict[str, Any] = {}
        self._requests = 0
        self._cache: Dict[str, Dict[str, Any]] = {}
        atexit.register(self.close)

    def _command(self):
        return [
            self.conda_executable,
            "run",
            "--no-capture-output",
            "-n",
            self.conda_env,
            "python",
            "-u",
            self.worker_script,
            "--project-root",
            self.project_root,
            "--model-path",
            self.model_path,
            "--gpu",
            str(self.gpu),
            "--beam-size",
            str(self.beam_size),
            "--max-top-k",
            str(self.max_top_k),
            "--augmentation",
            str(self.augmentation),
            "--batch-size",
            str(self.batch_size),
            "--seed",
            str(self.seed),
        ]

    def _drain_stderr(self) -> None:
        process = self._process
        if process is None or process.stderr is None:
            return
        for line in iter(process.stderr.readline, ""):
            self._stderr.append(line.rstrip())

    def _read_message(self, timeout: float) -> Mapping[str, Any]:
        process = self._process
        if process is None or process.stdout is None:
            raise StructureSequenceInferenceError("sequence model worker is not running")
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise StructureSequenceInferenceError(
                    "sequence model worker response timed out; stderr tail: %s"
                    % " | ".join(self._stderr)
                )
            ready, _, _ = select.select([process.stdout], [], [], remaining)
            if not ready:
                continue
            line = process.stdout.readline()
            if not line:
                code = process.poll()
                raise StructureSequenceInferenceError(
                    "sequence model worker exited with code %s; stderr tail: %s"
                    % (code, " | ".join(self._stderr))
                )
            try:
                value = json.loads(line)
            except ValueError:
                self._stderr.append("non-json stdout: " + line.rstrip())
                continue
            if isinstance(value, Mapping):
                return value

    def _start(self) -> None:
        if self._process is not None and self._process.poll() is None:
            return
        for path in (self.project_root, self.model_path, self.worker_script):
            if not Path(path).exists():
                raise StructureSequenceInferenceError("required sequence model path does not exist: %s" % path)
        self._stderr.clear()
        self._process = subprocess.Popen(
            self._command(),
            cwd=self.project_root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=dict(os.environ),
        )
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            name="structure_sequence-stderr",
            daemon=True,
        )
        self._stderr_thread.start()
        message = self._read_message(self.startup_timeout)
        if message.get("event") != "ready":
            self.close()
            raise StructureSequenceInferenceError("unexpected sequence model startup message: %r" % message)
        self._info = dict(message.get("predictor") or {})

    @staticmethod
    def _slice_result(result: Mapping[str, Any], top_k: int) -> Dict[str, Any]:
        fields = (
            "reactants",
            "scores",
            "costs",
            "templates",
            "template",
            "sources",
            "source_ranks",
            "source_top_ks",
            "candidate_metadata",
        )
        output = {}
        for field in fields:
            if field in result:
                value = result[field]
                output[field] = list(value[:top_k]) if isinstance(value, list) else value
        return output

    def predict_precursors(self, target: str, topk: Optional[int] = None) -> Dict[str, Any]:
        requested = max(1, min(int(topk or self.max_top_k), self.max_top_k))
        cache_key = "%s\t%d" % (str(target), requested)
        with self._lock:
            if cache_key in self._cache:
                return dict(self._cache[cache_key])
            for cached_width in range(self.max_top_k, requested - 1, -1):
                wider_key = "%s\t%d" % (str(target), cached_width)
                if wider_key in self._cache:
                    result = self._slice_result(
                        self._cache[wider_key], requested
                    )
                    self._cache[cache_key] = dict(result)
                    return result
            self._start()
            request_id = uuid.uuid4().hex
            request = {
                "id": request_id,
                "action": "predict",
                "target_smiles": str(target),
                "top_k": requested,
            }
            assert self._process is not None and self._process.stdin is not None
            self._process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
            self._process.stdin.flush()
            message = self._read_message(self.request_timeout)
            if message.get("id") != request_id:
                raise StructureSequenceInferenceError("sequence model response id mismatch: %r" % message)
            if not message.get("ok"):
                raise StructureSequenceInferenceError(str(message.get("error") or "sequence model prediction failed"))
            raw = dict(message.get("result") or {})
            reactants = list(raw.get("reactants") or ())[:requested]
            scores = [float(value) for value in list(raw.get("scores") or ())[:requested]]
            count = min(len(reactants), len(scores))
            scores = scores[:count]
            reactants = reactants[:count]
            result = {
                "reactants": reactants,
                "scores": scores,
                "costs": [-math.log(max(1.0e-12, min(1.0, value))) for value in scores],
                "template": list(raw.get("templates") or [None] * count)[:count],
                "sources": ["STRUCTURE_SEQUENCE"] * count,
                "source_ranks": list(range(1, count + 1)),
                "source_top_ks": [requested] * count,
                "candidate_metadata": [
                    {"augmentation": self.augmentation, "beam_size": self.beam_size}
                    for _ in range(count)
                ],
            }
            self._requests += 1
            self._cache[cache_key] = dict(result)
            return result

    run = predict_precursors

    def predict_precursors_batch(
        self, targets, topk: Optional[int] = None
    ) -> Dict[str, Dict[str, Any]]:
        requested = max(1, min(int(topk or self.max_top_k), self.max_top_k))
        ordered = list(dict.fromkeys(str(value) for value in targets))
        with self._lock:
            missing = [
                target
                for target in ordered
                if "%s\t%d" % (target, requested) not in self._cache
            ]
            self._start()
            for offset in range(0, len(missing), self.batch_size):
                chunk = missing[offset : offset + self.batch_size]
                request_id = uuid.uuid4().hex
                request = {
                    "id": request_id,
                    "action": "predict_many",
                    "target_smiles_list": chunk,
                    "top_k": requested,
                }
                assert self._process is not None
                assert self._process.stdin is not None
                self._process.stdin.write(
                    json.dumps(request, ensure_ascii=False) + "\n"
                )
                self._process.stdin.flush()
                message = self._read_message(self.request_timeout)
                if message.get("id") != request_id:
                    raise StructureSequenceInferenceError(
                        "sequence model batch response id mismatch: %r" % message
                    )
                if not message.get("ok"):
                    raise StructureSequenceInferenceError(
                        str(message.get("error") or "sequence model batch prediction failed")
                    )
                rows = list(message.get("results") or ())
                if len(rows) != len(chunk):
                    raise StructureSequenceInferenceError(
                        "sequence model batch response size mismatch: %d != %d"
                        % (len(rows), len(chunk))
                    )
                for target, row in zip(chunk, rows):
                    raw = dict(row.get("result") or {})
                    reactants = list(raw.get("reactants") or ())[:requested]
                    scores = [
                        float(value)
                        for value in list(raw.get("scores") or ())[:requested]
                    ]
                    count = min(len(reactants), len(scores))
                    scores = scores[:count]
                    reactants = reactants[:count]
                    result = {
                        "reactants": reactants,
                        "scores": scores,
                        "costs": [
                            -math.log(max(1.0e-12, min(1.0, value)))
                            for value in scores
                        ],
                        "template": list(
                            raw.get("templates") or [None] * count
                        )[:count],
                        "sources": ["STRUCTURE_SEQUENCE"] * count,
                        "source_ranks": list(range(1, count + 1)),
                        "source_top_ks": [requested] * count,
                        "candidate_metadata": [
                            {
                                "augmentation": self.augmentation,
                                "beam_size": self.beam_size,
                            }
                            for _ in range(count)
                        ],
                    }
                    self._cache["%s\t%d" % (target, requested)] = result
                self._requests += len(chunk)
            return {
                target: dict(self._cache["%s\t%d" % (target, requested)])
                for target in ordered
            }

    def info(self) -> Dict[str, Any]:
        return {
            "backend": "persistent_conda_worker",
            "project_root": self.project_root,
            "model_path": self.model_path,
            "conda_env": self.conda_env,
            "gpu": self.gpu,
            "beam_size": self.beam_size,
            "max_top_k": self.max_top_k,
            "augmentation": self.augmentation,
            "requests": self._requests,
            "cache_entries": len(self._cache),
            "worker": dict(self._info),
        }

    def close(self) -> None:
        with self._lock:
            process = self._process
            self._process = None
            if process is None:
                return
            if process.poll() is None:
                try:
                    if process.stdin is not None:
                        process.stdin.write('{"action":"shutdown"}\n')
                        process.stdin.flush()
                    process.wait(timeout=5.0)
                except Exception:
                    process.terminate()
                    try:
                        process.wait(timeout=5.0)
                    except Exception:
                        process.kill()


__all__ = ["StructureSequenceProcessPredictor", "StructureSequenceInferenceError"]
