from __future__ import annotations

from typing import Any

from utils.config_utils import load_yaml, save_yaml
from utils.inference_utils import protect_stream_url, unprotect_stream_url
from monitor.common import _safe_name, _ensure_unique_name, _clamp


class SourceConfigMixin:
    def _normalize_sources_entries(self, raw_sources: Any) -> list[dict[str, Any]]:
        if not isinstance(raw_sources, list):
            return []

        normalized: list[dict[str, Any]] = []
        existing_names: set[str] = set()
        for item in raw_sources:
            if not isinstance(item, dict):
                continue

            source_type = str(item.get("type", "video")).strip().lower() or "video"
            if source_type not in {"camera", "video", "stream"}:
                continue
            raw_value = item.get("value")
            if source_type == "camera":
                try:
                    value: Any = int(raw_value)
                except Exception:  # noqa: BLE001
                    continue
            else:
                value = str(raw_value or "").strip()
                if not value:
                    continue
                if source_type == "stream":
                    from urllib.parse import urlsplit

                    try:
                        parsed = urlsplit(value)
                        if (
                            parsed.scheme.lower() not in {"rtsp", "rtsps", "http", "https"}
                            or not parsed.hostname
                        ):
                            continue
                    except ValueError:
                        continue

            name_hint = str(item.get("name", "")).strip() or f"{source_type}_source"
            source_name = _ensure_unique_name(existing_names, _safe_name(name_hint, f"{source_type}_source"))
            existing_names.add(source_name)
            normalized.append(
                {
                    "name": source_name,
                    "type": source_type,
                    "value": value,
                    "enabled": bool(item.get("enabled", True)),
                }
            )
            if bool(item.get("random_start", False)):
                normalized[-1]["random_start"] = True

            ignore_polys: list[list[tuple[float, float]]] = []
            raw_polys = item.get("ignore_polys")
            if isinstance(raw_polys, list):
                for poly in raw_polys:
                    if not isinstance(poly, list):
                        continue
                    points: list[tuple[float, float]] = []
                    for pt in poly:
                        if isinstance(pt, (list, tuple)) and len(pt) == 2:
                            try:
                                x = float(pt[0])
                                y = float(pt[1])
                            except Exception:  # noqa: BLE001
                                continue
                            points.append((_clamp(x, 0.0, 1.0), _clamp(y, 0.0, 1.0)))
                    if len(points) >= 3:
                        ignore_polys.append(points)

            if not ignore_polys:
                raw_poly = item.get("ignore_poly")
                if isinstance(raw_poly, list):
                    points = []
                    for pt in raw_poly:
                        if isinstance(pt, (list, tuple)) and len(pt) == 2:
                            try:
                                x = float(pt[0])
                                y = float(pt[1])
                            except Exception:  # noqa: BLE001
                                continue
                            points.append((_clamp(x, 0.0, 1.0), _clamp(y, 0.0, 1.0)))
                    if len(points) >= 3:
                        ignore_polys.append(points)

            if not ignore_polys:
                rect = item.get("ignore_rect")
                if isinstance(rect, (list, tuple)) and len(rect) == 4:
                    try:
                        x0, y0, x1, y1 = [float(v) for v in rect]
                        ignore_polys.append(
                            [
                                (_clamp(x0, 0.0, 1.0), _clamp(y0, 0.0, 1.0)),
                                (_clamp(x1, 0.0, 1.0), _clamp(y0, 0.0, 1.0)),
                                (_clamp(x1, 0.0, 1.0), _clamp(y1, 0.0, 1.0)),
                                (_clamp(x0, 0.0, 1.0), _clamp(y1, 0.0, 1.0)),
                            ]
                        )
                    except Exception:  # noqa: BLE001
                        ignore_polys = []

            if ignore_polys:
                normalized[-1]["ignore_polys"] = ignore_polys

        return normalized

    def _load_sources_config(self) -> list[dict[str, Any]]:
        loaded_sources: list[dict[str, Any]] = []
        if self.sources_settings_path.exists():
            settings_payload = load_yaml(self.sources_settings_path)
            raw_saved = settings_payload.get("sources")
            # Decryption errors deliberately propagate: falling back to legacy config
            # could later overwrite the only surviving copy of protected credentials.
            if isinstance(raw_saved, list):
                raw_saved = [
                    (
                        {**item, "value": unprotect_stream_url(str(item.get("value", "")))}
                        if isinstance(item, dict) and str(item.get("type", "")).lower() == "stream"
                        else item
                    )
                    for item in raw_saved
                ]
            loaded_sources = self._normalize_sources_entries(raw_saved)
            if not isinstance(raw_saved, list) or len(loaded_sources) != len(raw_saved):
                raise ValueError(f"Invalid sources in {self.sources_settings_path}")
            return loaded_sources

        legacy_sources = self._normalize_sources_entries(self.config.get("sources", []))
        if legacy_sources:
            self._save_sources_config(legacy_sources)
        return legacy_sources

    def _save_sources_config(self, sources: list[dict[str, Any]] | None = None) -> None:
        selected_sources = sources if sources is not None else self.sources
        persisted_sources = []
        for item in selected_sources:
            persisted = dict(item)
            if str(persisted.get("type", "")).lower() == "stream":
                value = str(persisted.get("value", ""))
                # UI/runtime values are decrypted. Preserve already protected values
                # verbatim; otherwise protect before writing the config.
                persisted["value"] = value if value.startswith("dpapi:v1:") else protect_stream_url(value)
            persisted_sources.append(persisted)
        payload = {
            "version": 1,
            "sources": persisted_sources,
        }
        save_yaml(self.sources_settings_path, payload)

    def _rebuild_source_lookup(self) -> None:
        self.source_by_name = {
            str(source.get("name", "")): source for source in self.sources if str(source.get("name", ""))
        }

    def _load_app_config_overlay(self) -> None:
        if not self.app_config_path.exists():
            return
        overlay = load_yaml(self.app_config_path)
        legacy_pt = (
            str(overlay.get("model", {}).get("name", "")).lower().endswith(".pt")
            if isinstance(overlay.get("model"), dict)
            else False
        )
        # Preserve an explicitly chosen model from pre-adaptation profiles.
        old = overlay.get("model", {})
        if (
            isinstance(old, dict)
            and not legacy_pt
            and "model_selection" not in (overlay.get("inference") or {})
        ):
            selected = str(old.get("selected_model_path", "")).replace(chr(92), "/")
            seg = old.get("day_segmentation") or {}
            if (
                old.get("name", "yolo26n.onnx") != "yolo26n.onnx"
                or selected not in ("", "models/base/yolo26n.onnx")
                or seg.get("name", "yolo26n-seg.onnx") != "yolo26n-seg.onnx"
                or str(seg.get("selected_model_path", "")).replace(chr(92), "/")
                not in ("", "models/base/yolo26n-seg.onnx")
            ):
                overlay.setdefault("inference", {})["model_selection"] = "manual"
        for key in ("model", "inference", "tracker", "security", "uniform", "events", "runtime"):
            if legacy_pt and key in {"model", "inference", "tracker"}:
                continue
            if key in overlay:
                current = self.config.get(key)
                incoming = overlay.get(key)
                if isinstance(current, dict) and isinstance(incoming, dict):
                    self.config[key] = {**current, **incoming}
                else:
                    self.config[key] = incoming
