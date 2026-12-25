from __future__ import annotations

import json
import math
import statistics
import subprocess
from tempfile import TemporaryDirectory
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from utils.config_utils import resolve_path
from monitor.common import _build_day_segmentation_cfg, _to_relative_or_abs
from utils.onnx_engine import OnnxModel
from monitor.model_quality import MODEL_SIZES, choose_model_size


class ModelsMixin:
    _latencies: dict[tuple, tuple[float, str]] = {}

    def _resolve_model_reference_for_cfg(self, model_cfg: dict[str, Any]) -> tuple[OnnxModel, str, Path]:
        """Resolve an explicitly selected or configured local ONNX model."""
        selected = str(model_cfg.get("selected_model_path", "")).strip()
        local_dir = resolve_path(model_cfg.get("local_weights_dir", "models/base"))
        name = str(model_cfg.get("name", "")).strip()
        candidates = [resolve_path(selected)] if selected else []
        if name:
            candidates.append(resolve_path(local_dir / name))

        for path in candidates:
            if path.is_file() and path.suffix.lower() == ".onnx":
                device, device_id = self._device_request()
                model = OnnxModel(path, device=device, device_id=device_id)
                runtime = getattr(self, "runtime_cfg", {})
                model.configure_batch(int(runtime.get("gpu_batch_size", 8)))
                return model, str(path), path
        requested = selected or str(local_dir / name)
        raise FileNotFoundError(f"Local ONNX model not found: {requested}")

    def _resolve_model_reference(self) -> tuple[OnnxModel, str, Path]:
        return self._resolve_model_reference_for_cfg(self.model_cfg)

    def _rebuild_predict_kwargs(self) -> None:
        self.predict_kwargs = {
            "conf": float(self.inference_cfg.get("conf", 0.35)),
            "imgsz": getattr(getattr(self, "model", None), "imgsz", 640),
            "max_det": int(self.inference_cfg.get("max_det", 100)),
        }
        classes = self.inference_cfg.get("classes")
        if isinstance(classes, list) and classes:
            self.predict_kwargs["classes"] = [int(item) for item in classes]
        self.day_seg_predict_kwargs = dict(self.predict_kwargs, compact_masks=True)

    def _uniform_detection_enabled(self) -> bool:
        return bool(self.uniform_cfg.get("enabled", True))

    def _day_segmentation_model_cfg(self) -> dict[str, Any]:
        return _build_day_segmentation_cfg(self.model_cfg)

    def _snapshot_settings_state(self) -> dict[str, dict[str, Any]]:
        return {
            key: dict(getattr(self, f"{key}_cfg"))
            for key in ("model", "inference", "tracker", "security", "uniform", "events", "runtime")
        }

    def _format_setting_value(self, value: Any) -> str:
        if isinstance(value, float):
            return f"{value:.6g}"
        if isinstance(value, (list, dict, tuple, set)):
            try:
                return json.dumps(value, ensure_ascii=True, sort_keys=True, default=str)
            except Exception:  # noqa: BLE001
                return str(value)
        return str(value)

    def _collect_setting_changes(
        self, before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]]
    ) -> list[str]:
        changes = []
        for section in sorted(set(before) | set(after)):
            for key in sorted(set(before.get(section, {})) | set(after.get(section, {}))):
                old, new = before.get(section, {}).get(key), after.get(section, {}).get(key)
                if old != new:
                    changes.append(
                        f"{section}.{key}: {self._format_setting_value(old)} -> {self._format_setting_value(new)}"
                    )
        return changes

    def _device_request(self) -> tuple[str, int]:
        device = str(self.inference_cfg.get("device", "auto")).lower()
        return ("cpu" if device == "cpu" else "auto", max(0, int(self.inference_cfg.get("device_id", 0))))

    def _refresh_provider_status(self) -> None:
        models = [self.model, self.day_seg_model]
        state = tuple(model.provider if model is not None else None for model in models)
        batch_state = tuple(
            (getattr(m, "batch_backend", None), getattr(m, "batch_reason", None), getattr(m, "batch_size", 1))
            for m in models
        )
        if state == getattr(self, "_provider_state", None) and batch_state == getattr(
            self, "_batch_state", None
        ):
            return
        self._provider_state = state
        self._batch_state = batch_state
        labels = []
        for name, model in zip(("Detekcja", "Segmentacja"), models):
            if model is None:
                continue
            label = (
                f"GPU {self._loaded_device[1]} (DirectML)"
                if model.provider == "DmlExecutionProvider"
                else "CPU"
            )
            if getattr(model, "batch_backend", "single") != "single":
                precision = getattr(model, "batch_precision", "fp32").upper()
                label = f"GPU {self._loaded_device[1]} ({model.batch_backend} · {precision} ×{model.batch_size})"
            if getattr(model, "batch_reason", None):
                self._log(f"[warn] {name} · {model.batch_reason}")
            labels.append(f"{name}: {label}")
            if model.fallback_reason:
                self._log(f"[warn] {name} → CPU: {model.fallback_reason}")
        self._provider_label = "  •  ".join(labels)
        self._log(self._provider_label)
        if hasattr(self, "runtime_info_label"):
            self.runtime_info_label.setText(self._provider_label)
            self._sync_monitor_controls()

    def _log_active_model_runtime(self, *, reason: str) -> None:
        self._log(
            f"Model runtime [{reason}] path={self.model_reference or '-'} | ONNX Runtime {self._provider_label} imgsz={self.model.imgsz} end-to-end | conf={self.predict_kwargs.get('conf')} max_det={self.predict_kwargs.get('max_det')} | day_seg={self.day_seg_model_reference or '-'}"
        )

    def _prepare_model_bundle(self):
        # Stage every enabled model before changing the active runtime. A bad
        # segmentation choice must not leave detection switched to a new model.
        model, reference, path = self._resolve_model_reference()
        if model.task != "detect":
            raise ValueError(f"Expected a detection model: {path}")
        seg_model = None
        seg_reference = ""
        seg_path = None
        seg_cfg = self._day_segmentation_model_cfg()
        if self._uniform_detection_enabled() and bool(seg_cfg.get("enabled", True)):
            seg_model, seg_reference, seg_path = self._resolve_model_reference_for_cfg(seg_cfg)
            if seg_model.task != "segment":
                raise ValueError(f"Expected a segmentation model: {seg_path}")

        return model, reference, path, seg_model, seg_reference, seg_path, seg_cfg

    def _measure_model_pair_latency(self, detect_path: Path, seg_path: Path | None) -> tuple[float, str]:
        device, device_id = self._device_request()
        # Re-evaluate only after a device, provider or weights change.
        key = (
            device,
            device_id,
            getattr(self, "_provider_state", None),
            tuple((p, p.stat().st_mtime_ns, p.stat().st_size) for p in (detect_path, seg_path) if p),
        )
        if key in self._latencies:
            return self._latencies[key]
        # Run probes out of process. A driver fault during calibration must
        # never take down the monitoring UI or its active recording writers.
        cmd = [sys.executable]
        if not getattr(sys, "frozen", False):
            cmd.append(str(Path(__file__).resolve().parents[1] / "inference_app.py"))
        # A windowed Windows executable has no usable stdout.
        with TemporaryDirectory(prefix="intrusion-probe-") as directory:
            result = Path(directory) / "latency.json"
            cmd.extend(
                [
                    "--measure-pair",
                    str(detect_path),
                    str(seg_path or "-"),
                    device,
                    str(device_id),
                    str(result),
                ]
            )
            subprocess.run(
                cmd, check=True, timeout=60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
            value, provider = json.loads(result.read_text(encoding="utf-8"))
        self._latencies[key] = value, provider
        return value, provider

    @staticmethod
    def _probe_model_pair(detect_path, seg_path, device, device_id, result) -> int:
        detect_model = OnnxModel(detect_path, device=device, device_id=int(device_id))
        seg_model = OnnxModel(seg_path, device=device, device_id=int(device_id)) if seg_path != "-" else None
        if detect_model.task != "detect" or (seg_model and seg_model.task != "segment"):
            raise ValueError("Invalid pair")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        kwargs = {"conf": 0.27, "imgsz": 640, "max_det": 100}

        def measure(model, *, compact: bool = False) -> float:
            call_kwargs = dict(kwargs)
            if compact:
                call_kwargs["compact_masks"] = True
            samples = []
            for _ in range(3):
                started = time.perf_counter()
                model.predict(source=[frame], **call_kwargs)
                samples.append((time.perf_counter() - started) * 1000.0)
            return statistics.median(samples)

        detect_model.predict(source=[frame], **kwargs)
        if seg_model is not None:
            seg_model.predict(source=[frame], **kwargs, compact_masks=True)
        detect_ms = measure(detect_model)
        seg_ms = measure(seg_model, compact=True) if seg_model is not None else 0.0
        measured = max(detect_ms, seg_ms)
        provider = detect_model.provider
        if seg_model and seg_model.provider == "CPUExecutionProvider":
            provider = seg_model.provider
        with Path(result).open("x", encoding="utf-8") as file:
            json.dump([measured, provider], file)
        return 0

    def _calibrate_auto_model_pair(self, enabled_source_count: int | None = None):
        """Measure eligible pairs and return a choice; safe to call off the Qt thread."""
        if str(self.inference_cfg.get("model_selection", "manual")).lower() != "auto":
            return None
        count = max(1, int(enabled_source_count or len(self._get_enabled_sources())))
        seg_cfg = dict(self._day_segmentation_model_cfg())
        local_dir = resolve_path(self.model_cfg.get("local_weights_dir", "models/base"))
        seg_dir = resolve_path(seg_cfg.get("local_weights_dir", local_dir))
        directories = [local_dir]
        if getattr(sys, "frozen", False):
            adjacent = Path(sys.executable).resolve().parent / "models" / "base"
            if adjacent.resolve() not in {path.resolve() for path in directories}:
                directories.append(adjacent)
        segmentation_enabled = self._uniform_detection_enabled() and bool(seg_cfg.get("enabled", True))
        candidates: dict[str, tuple[Path, Path | None]] = {}
        for size in MODEL_SIZES:
            detect_path = next(
                (
                    directory / f"yolo26{size}.onnx"
                    for directory in directories
                    if (directory / f"yolo26{size}.onnx").is_file()
                ),
                None,
            )
            seg_directories = [seg_dir, *directories]
            seg_path = next(
                (
                    directory / f"yolo26{size}-seg.onnx"
                    for directory in seg_directories
                    if (directory / f"yolo26{size}-seg.onnx").is_file()
                ),
                None,
            )
            if detect_path is not None and (not segmentation_enabled or seg_path is not None):
                candidates[size] = (detect_path, seg_path if segmentation_enabled else None)
        # A smaller input is an auto-only pressure fallback. Keep it separate
        # from the user's configured model and from the normal N/S/M ladder.
        if getattr(self, "_auto_allow_512", False):
            small_detect = next(
                (
                    directory / "yolo26n-512.onnx"
                    for directory in directories
                    if (directory / "yolo26n-512.onnx").is_file()
                ),
                None,
            )
            small_seg = next(
                (
                    directory / "yolo26n-seg-512.onnx"
                    for directory in [seg_dir, *directories]
                    if (directory / "yolo26n-seg-512.onnx").is_file()
                ),
                None,
            )
            if small_detect is not None and (not segmentation_enabled or small_seg is not None):
                candidates["n512"] = (small_detect, small_seg if segmentation_enabled else None)
        if not candidates:
            return None
        self._auto_candidates = candidates
        latencies = {}
        configured_fps = float(self.runtime_cfg.get("model_target_fps", self.model_target_fps))
        step = getattr(self, "_auto_step", None)
        for size, (detect, seg) in candidates.items():
            if self._quality_cancel.is_set():
                return None
            if step and (size == "m" or (size == "s" and step != "s")):
                continue
            if size in ("s", "m") and "n" in latencies and latencies["n"] * count * configured_fps > 750:
                continue
            try:
                duration, _ = self._measure_model_pair_latency(detect, seg)
                if not math.isfinite(duration) or duration <= 0:
                    continue
            except Exception:
                continue
            if configured_fps <= 0:
                configured_fps = 10.0
            latencies[size] = duration
        if not latencies:
            return None
        selected = choose_model_size(
            {key: value for key, value in latencies.items() if key != "n512"},
            enabled_source_count=count,
            target_fps_per_source=configured_fps,
            available_sizes=list(candidates),
        )
        if selected is None:
            return None
        if selected == "n" and "n512" in latencies and latencies["n512"] < latencies["n"]:
            selected = "n512"
        return (selected, latencies[selected], count)

    def _prepare_auto_bundle(self, size: str):
        detect, seg = self._auto_candidates[size]
        self.model_cfg.update(name=detect.name, selected_model_path=str(detect))
        if seg:
            self.model_cfg["day_segmentation"] = dict(
                self._day_segmentation_model_cfg(), name=seg.name, selected_model_path=str(seg)
            )
        return self._prepare_model_bundle()

    def _set_auto_model_status(self, size: str, latency_ms: float, source_count: int) -> None:
        if hasattr(self, "model_selection_status_label"):
            label = "N · 512 × 512" if size == "n512" else f"{size.upper()} · 640 × 640"
            self.model_selection_status_label.setText(
                f"Auto · YOLO26{label} · {latency_ms:.1f} ms · źródła: {source_count}"
            )

    def _activate_model_bundle(self, bundle) -> None:
        model, reference, path, seg_model, seg_reference, seg_path, seg_cfg = bundle
        self.model = model
        self.model_reference = reference
        self.current_model_path = path
        self.day_seg_model = seg_model
        self.day_seg_model_reference = seg_reference
        self.current_day_seg_model_path = seg_path
        if seg_model is not None and seg_path is not None:
            self.model_cfg["day_segmentation"] = dict(
                seg_cfg, selected_model_path=_to_relative_or_abs(seg_path)
            )
        self.model_cfg["selected_model_path"] = _to_relative_or_abs(path)
        self._rebuild_predict_kwargs()
        self._loaded_device = self._device_request()
        self._provider_state = None
        self._refresh_provider_status()
        self._log(f"Wczytano model: {reference}")
        if self.day_seg_model is not None:
            self._log(f"Wczytano model segmentacji dziennej: {self.day_seg_model_reference}")
        self._log_active_model_runtime(reason="load")

    def _load_model(self) -> None:
        self._activate_model_bundle(self._prepare_model_bundle())
