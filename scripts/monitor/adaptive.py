"""Background device calibration, committed only for the current monitoring setup."""

from __future__ import annotations

from concurrent.futures import Future
from copy import deepcopy
from threading import Event, Thread

from monitor.models import ModelsMixin
from monitor.model_quality import quality_signal


def portable_model_config(model, inference):
    """External packs can move. Auto always boots using the bundled pair."""
    if inference.get("model_selection") != "auto":
        return dict(model)
    return dict(
        model,
        name="yolo26n.onnx",
        local_weights_dir="models/base",
        selected_model_path="",
        day_segmentation=dict(
            model.get("day_segmentation", {}),
            name="yolo26n-seg.onnx",
            local_weights_dir="models/base",
            selected_model_path="",
        ),
    )


def _calibrate(snapshot, count, current, future):
    try:
        choice = snapshot._calibrate_auto_model_pair(count)
        bundle = None
        if choice and choice[0] != current and not snapshot._quality_cancel.is_set():
            bundle = snapshot._prepare_auto_bundle(choice[0])
        future.set_result((choice, bundle))
    except Exception as exc:
        future.set_exception(exc)


class AdaptiveMixin:
    def _auto_512_allowed(self) -> bool:
        active_models = [getattr(self, "model", None), getattr(self, "day_seg_model", None)]
        return not any(
            str(getattr(model, "batch_backend", "")).casefold() == "tensorrt"
            for model in active_models
            if model is not None
        )

    def _init_quality_scheduler(self):
        self._quality_key = None
        self._quality_cancel = Event()
        self._quality_job = None
        self._quality_deadline = 0.0
        self._quality_pressure_since = 0.0
        self._quality_recovery_since = 0.0
        self._quality_pressure = False
        self._quality_last_change = 0.0
        self._quality_step = None
        self._quality_sample_due = 0.0

    def _tick_quality(self, count: int, now: float) -> None:
        # Coalesce source edits. A manual selection or device change supersedes
        # any result still being prepared for the previous configuration.
        if not count or self.inference_cfg.get("model_selection") != "auto":
            self._quality_key = None
            self._quality_cancel.set()
            self._quality_pressure_since = self._quality_recovery_since = 0.0
            self._quality_pressure = False
            self._quality_step = None
            if self._quality_job and self._quality_job[1].done():
                self._quality_job = None
            return
        if now >= self._quality_sample_due:
            self._quality_sample_due = now + 0.5
            self._sample_quality(now)
        self._schedule_quality(count, now)

    def _sample_quality(self, now):
        balance = getattr(self, "_decoder_balance", None)
        signal = quality_signal(self.runtimes, getattr(balance, "delivered", {}), self.model_target_fps)
        if signal < 0:
            self._quality_recovery_since = 0.0
            self._quality_pressure_since = self._quality_pressure_since or now
            if now - self._quality_pressure_since >= 5.0 and (
                not self._quality_pressure or now - self._quality_last_change >= 10.0
            ):
                self._quality_pressure = True
                self._quality_last_change = now
                current = self.current_model_path.stem.removeprefix("yolo26")
                self._quality_step = {"m": "s", "s": "n"}.get(
                    current, "n512" if self._auto_512_allowed() else "n"
                )
        elif signal > 0:
            self._quality_pressure_since = 0.0
            self._quality_recovery_since = self._quality_recovery_since or now
            if now - self._quality_recovery_since >= 15.0 and self._quality_pressure:
                self._quality_pressure = False
                self._quality_step = None
                self._quality_last_change = now
        else:
            self._quality_pressure_since = self._quality_recovery_since = 0.0

    def _schedule_quality(self, count, now):
        # A TensorRT plan may become active while a background probe is still
        # running. A 512 fallback prepared before that change is no longer valid.
        allow_512 = self._quality_step == "n512" and self._auto_512_allowed()
        segmentation = self._day_segmentation_model_cfg()
        key = (
            count,
            self._device_request(),
            self._provider_state,
            self.model_target_fps,
            self._uniform_detection_enabled(),
            self.inference_cfg.get("conf"),
            self.inference_cfg.get("max_det"),
            self._quality_step,
            allow_512,
            self.runtime_cfg.get("gpu_batch_size", 8),
            self.model_cfg.get("local_weights_dir"),
            segmentation["local_weights_dir"],
            segmentation["enabled"],
        )
        if self._quality_key != key:
            self._quality_cancel.set()
            self._quality_key = key
            self._quality_deadline = now + 1.0
        if self._quality_job is not None:
            token, job = self._quality_job
            if not job.done() or self.settings_dirty:
                return
            self._quality_job = None
            if token is not self._quality_key:
                return
            try:
                choice, bundle = job.result()
                if not choice:
                    raise RuntimeError("Brak zgodnych modeli ONNX.")
                if bundle is not None:
                    self._stop_inference_worker()
                    try:
                        self._activate_model_bundle(bundle)
                        self.model_cfg["name"] = bundle[2].name
                        self._suppress_setting_autosave = True
                        self._set_model_combo_value(self.model_cfg)
                        self._set_day_seg_model_combo_value(self._day_segmentation_model_cfg())
                        for name, runtime in self.runtimes.items():
                            last_evidence = runtime.event_last_visibility_infer_ts
                            self._clear_async_state_for_source(name)
                            runtime.event_last_visibility_infer_ts = last_evidence
                    finally:
                        self._suppress_setting_autosave = False
                        self._start_inference_worker()
                    self._sync_monitor_controls()
                self._set_auto_model_status(*choice)
                self._log(self.model_selection_status_label.text())
            except Exception as exc:
                self._log(f"[warn] Dobór modelu: {exc}")
                self.model_selection_status_label.setText("Pozostawiono aktywny model. Sprawdź logi.")
            return
        if not self._quality_deadline or now < self._quality_deadline or self.settings_dirty:
            return
        self._quality_deadline = 0.0
        snapshot = ModelsMixin()
        self._quality_cancel = snapshot._quality_cancel = Event()
        for section in (
            "model_cfg",
            "uniform_cfg",
            "inference_cfg",
            "runtime_cfg",
            "model_target_fps",
            "_provider_state",
        ):
            setattr(snapshot, section, deepcopy(getattr(self, section)))
        snapshot._auto_step = self._quality_step
        snapshot._auto_allow_512 = allow_512
        if self._quality_pressure:
            nominal = float(snapshot.runtime_cfg.get("model_target_fps", snapshot.model_target_fps) or 10.0)
            snapshot.runtime_cfg["model_target_fps"] = nominal * 1.35
        job = Future()
        self._quality_job = self._quality_key, job
        self.model_selection_status_label.setText("Pomiar szybkości modeli w tle…")
        current = self.current_model_path.stem.removeprefix("yolo26").replace("-512", "512")
        Thread(
            target=_calibrate, args=(snapshot, count, current, job), name="model-calibration", daemon=False
        ).start()
