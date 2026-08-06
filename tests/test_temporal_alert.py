import math
import unittest

from utils.temporal_alert import AlertConfig, TemporalAlertSystem


PASSIVE_DETECTION = [[0, 0, 10, 10, 0.9, 1]]


class TemporalAlertSystemTest(unittest.TestCase):
    def make_system(self):
        return TemporalAlertSystem(AlertConfig(
            window_size=1,
            active_warn_ratio=1.0,
            active_alert_ratio=1.0,
            passive_warn_ratio=1.0,
            passive_alert_ratio=1.0,
            alert_hold_time=3.0,
            high_conf=0.5,
        ))

    def test_alert_hold_uses_supplied_video_time(self):
        system = self.make_system()
        self.assertEqual(system.update(PASSIVE_DETECTION, timestamp=0.0), "alert")
        self.assertEqual(system.update([], timestamp=2.9), "alert")
        self.assertEqual(system.update([], timestamp=3.0), "warning")
        self.assertEqual(system.update([], timestamp=3.1), "normal")

    def test_event_count_includes_current_alert(self):
        system = self.make_system()
        system.update(PASSIVE_DETECTION, timestamp=0.0)
        self.assertEqual(system.get_stats()["alert_events"], 1)

    def test_duration_is_not_reported_as_lead_time(self):
        system = self.make_system()
        system.update(PASSIVE_DETECTION, timestamp=0.0)
        system.update([], timestamp=3.0)
        self.assertEqual(system.get_average_alert_duration(), 3.0)
        self.assertTrue(math.isnan(system.get_alert_lead_time()))


if __name__ == "__main__":
    unittest.main()
