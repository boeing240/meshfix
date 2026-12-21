import tempfile
import unittest
from pathlib import Path

from PySide6.QtCore import QSettings

from meshfix import settings as store


def _ini(tmp: str) -> QSettings:
    return QSettings(str(Path(tmp) / "meshfix.ini"), QSettings.Format.IniFormat)


class SettingsMigrationTest(unittest.TestCase):
    def test_v0_preserves_existing_keys_and_clamps_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = _ini(tmp)
            s.setValue("ai/key", "secret")
            s.setValue("ai/url", "http://localhost:1234")
            s.setValue("repair/hole_size", 999999999.0)
            s.setValue("repair/smooth_steps", 0)
            s.setValue("repair/fragment_fraction", "bogus")
            s.setValue("window/inspector_width", 9999)
            s.setValue("custom/keep", "yes")
            s.sync()

            self.assertEqual(store.migrate(s), store.SETTINGS_VERSION)
            self.assertEqual(s.value("ai/key"), "secret")
            self.assertEqual(s.value("ai/url"), "http://localhost:1234")
            self.assertEqual(s.value("custom/keep"), "yes")
            self.assertEqual(float(s.value("repair/hole_size")), 1_000_000.0)
            self.assertEqual(int(s.value("repair/smooth_steps")), 1)
            self.assertIsNone(s.value("repair/fragment_fraction"))
            self.assertEqual(int(s.value("window/inspector_width")), 460)
            self.assertEqual(int(s.value(store.SCHEMA_KEY)), store.SETTINGS_VERSION)

    def test_v1_collapses_ai_section_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = _ini(tmp)
            s.setValue(store.SCHEMA_KEY, 1)
            s.setValue("ui/sections/ai_assistant", True)
            s.sync()
            store.migrate(s)
            self.assertIs(s.value("ui/sections/ai_assistant", type=bool), False)
            s.setValue("ui/sections/ai_assistant", True)
            store.migrate(s)
            self.assertIs(s.value("ui/sections/ai_assistant", type=bool), True)

    def test_migrate_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = _ini(tmp)
            store.migrate(s)
            s.setValue("repair/hole_size", 5.0)
            self.assertEqual(store.migrate(s), store.SETTINGS_VERSION)
            self.assertEqual(float(s.value("repair/hole_size")), 5.0)

    def test_repair_values_fall_back_and_clamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = _ini(tmp)
            s.setValue("repair/hole_size", 42.0)
            s.setValue("repair/smooth_steps", "oops")
            defaults = {
                "weld": True,
                "hole_size": 3.0,
                "smooth_steps": 10,
                "decimate_target": 300_000,
            }
            values = store.repair_values(s, defaults)
            self.assertTrue(values["weld"])
            self.assertEqual(values["hole_size"], 42.0)
            self.assertEqual(values["smooth_steps"], 10)
            self.assertEqual(values["decimate_target"], 300_000)

    def test_save_repair_values_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = _ini(tmp)
            values = {
                "weld": False,
                "hole_size": 2.5,
                "smooth_steps": 20,
                "decimate_target": 500_000,
            }
            store.save_repair_values(s, values)
            s.sync()
            self.assertEqual(store.repair_values(s, values), values)

    def test_inspector_width_clamped(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = _ini(tmp)
            s.setValue("window/inspector_width", 100)
            self.assertEqual(store.inspector_width(s), 280)
            s.setValue("window/inspector_width", "bad")
            self.assertEqual(store.inspector_width(s), 360)

    def test_recent_files_round_trip_and_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = _ini(tmp)
            self.assertEqual(store.recent_files(s), [])
            for i in range(7):
                store.add_recent_file(s, f"D:/scans/part_{i}.stl")
            expected = [f"D:/scans/part_{i}.stl" for i in (6, 5, 4, 3, 2)]
            self.assertEqual(store.recent_files(s), expected)
            store.add_recent_file(s, "D:/scans/part_4.stl")
            self.assertEqual(store.recent_files(s)[0], "D:/scans/part_4.stl")
            self.assertEqual(len(store.recent_files(s)), store.RECENT_LIMIT)
            store.clear_recent_files(s)
            self.assertEqual(store.recent_files(s), [])

    def test_recent_files_tolerates_single_string(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = _ini(tmp)
            s.setValue(store.RECENT_KEY, "D:/scans/only.stl")
            self.assertEqual(store.recent_files(s), ["D:/scans/only.stl"])


if __name__ == "__main__":
    unittest.main()
