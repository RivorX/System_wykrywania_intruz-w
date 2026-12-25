import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from utils.config_utils import load_yaml, resolve_path, save_yaml
from utils.inference_utils import resolve_security_mode, should_raise_alert


class PersistenceTests(unittest.TestCase):
    def test_autosave_writes_only_dirty_files_and_retries_failed_writes(self):
        from monitor.models import ModelsMixin
        from monitor.settings_apply import SettingsApplyMixin
        from monitor.source_config import SourceConfigMixin

        class Profile(SettingsApplyMixin, SourceConfigMixin, ModelsMixin):
            def _log(self, _message):
                pass

        with TemporaryDirectory() as tmp:
            owner = Profile()
            for section in ("model", "inference", "tracker", "security", "uniform", "events", "runtime", "debug"):
                setattr(owner, section + "_cfg", {})
            owner.config = {}
            owner.sources = [{"name": "a", "type": "video", "value": "a.mp4"}]
            owner.live_tile_header_visible = owner.navigation_tabs_visible = True
            owner._last_saved_config_signature = ""
            owner.app_config_path = Path(tmp) / "app.yaml"
            owner.sources_settings_path = Path(tmp) / "sources.yaml"
            with patch("monitor.settings_apply.save_yaml", wraps=save_yaml) as settings, \
                    patch("monitor.source_config.save_yaml", wraps=save_yaml) as sources:
                self.assertTrue(owner._persist_config(show_message=False))
                self.assertTrue(owner._persist_config(show_message=False))
                self.assertEqual((settings.call_count, sources.call_count), (1, 1))
                owner.runtime_cfg["last_recording_path"] = "b.mp4"
                self.assertTrue(owner._persist_config(show_message=False))
                self.assertEqual((settings.call_count, sources.call_count), (2, 1))
                owner.sources[0]["ignore_polys"] = [[[0, 0], [1, 1], [1, 0]]]
                sources.side_effect = PermissionError("busy")
                with patch("monitor.settings_apply.QMessageBox.warning"):
                    self.assertFalse(owner._persist_config(show_message=False))
                sources.side_effect = None
                self.assertTrue(owner._persist_config(show_message=False))
                self.assertEqual((settings.call_count, sources.call_count), (2, 3))
                self.assertEqual(load_yaml(owner.sources_settings_path)["sources"], owner.sources)
                owner.app_config_path.unlink()
                self.assertTrue(owner._persist_config(show_message=False))
                self.assertTrue(owner.app_config_path.is_file())

    def test_failed_replace_preserves_previous_file(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.yaml"
            save_yaml(path, {"active": True})
            with patch("utils.config_utils.os.replace", side_effect=PermissionError):
                with self.assertRaises(PermissionError):
                    save_yaml(path, {"active": False})
            self.assertEqual(load_yaml(path), {"active": True})
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_profile_is_separate_from_resources(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"INTRUSION_DATA_DIR": tmp}):
            self.assertTrue(resolve_path("config/inference.yaml").is_file())
            self.assertEqual(resolve_path("logs/app"), Path(tmp).resolve() / "logs/app")

    def test_overnight_schedule_and_thresholds(self):
        cfg = {"night_start_hour": 22, "night_end_hour": 6, "day_person_threshold": 2}
        with patch("utils.inference_utils.datetime") as clock:
            for hour, mode in [(21, "day"), (22, "night"), (0, "night"), (5, "night"), (6, "day")]:
                clock.now.return_value.hour = hour
                self.assertEqual(resolve_security_mode(cfg), mode)
        self.assertTrue(should_raise_alert(1, "night", cfg))
        self.assertFalse(should_raise_alert(1, "day", cfg))
        self.assertTrue(should_raise_alert(2, "day", cfg))
