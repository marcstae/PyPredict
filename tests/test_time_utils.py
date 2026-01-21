"""
Tests for time_utils module.
"""

import unittest
import pandas as pd
import numpy as np

from pypredict.time_utils import TimeConverter
from pypredict.exceptions import InvalidTimeFormatError


class TestTimeConverter(unittest.TestCase):
    """Test cases for TimeConverter class."""

    def test_validate_time_format_valid(self):
        """Test validation of valid time formats."""
        valid_times = ['00:00', '09:30', '12:45', '23:59']
        for time_str in valid_times:
            self.assertTrue(TimeConverter.validate_time_format(time_str))

    def test_validate_time_format_invalid(self):
        """Test validation of invalid time formats."""
        invalid_times = ['24:00', '12:60', '9:30', '12:5', 'invalid', '']
        for time_str in invalid_times:
            self.assertFalse(TimeConverter.validate_time_format(time_str))

    def test_time_to_minutes(self):
        """Test conversion from time string to minutes."""
        self.assertEqual(TimeConverter.time_to_minutes('00:00'), 0)
        self.assertEqual(TimeConverter.time_to_minutes('01:00'), 60)
        self.assertEqual(TimeConverter.time_to_minutes('12:30'), 750)
        self.assertEqual(TimeConverter.time_to_minutes('23:59'), 1439)

    def test_time_to_minutes_invalid(self):
        """Test that invalid time format raises exception."""
        with self.assertRaises(InvalidTimeFormatError):
            TimeConverter.time_to_minutes('25:00')

    def test_minutes_to_time(self):
        """Test conversion from minutes to time string."""
        self.assertEqual(TimeConverter.minutes_to_time(0), '00:00')
        self.assertEqual(TimeConverter.minutes_to_time(60), '01:00')
        self.assertEqual(TimeConverter.minutes_to_time(750), '12:30')
        self.assertEqual(TimeConverter.minutes_to_time(1439), '23:59')

    def test_minutes_to_time_overflow(self):
        """Test handling of minutes >= 1440."""
        self.assertEqual(TimeConverter.minutes_to_time(1440), '00:00')
        self.assertEqual(TimeConverter.minutes_to_time(1500), '01:00')

    def test_times_to_series(self):
        """Test conversion of time list to Series."""
        times = ['10:00', '11:30', '13:00']
        series = TimeConverter.times_to_series(times)

        self.assertIsInstance(series, pd.Series)
        self.assertEqual(len(series), 3)
        self.assertEqual(series.iloc[0], 600)
        self.assertEqual(series.iloc[1], 690)
        self.assertEqual(series.iloc[2], 780)

    def test_calculate_intervals(self):
        """Test interval calculation."""
        series = pd.Series([600, 690, 780])
        intervals = TimeConverter.calculate_intervals(series)

        self.assertEqual(len(intervals), 2)
        self.assertEqual(intervals.iloc[0], 90)
        self.assertEqual(intervals.iloc[1], 90)

    def test_get_time_statistics(self):
        """Test statistical measures calculation."""
        series = pd.Series([600, 690, 780, 870])
        stats = TimeConverter.get_time_statistics(series)

        self.assertEqual(stats['total_events'], 4)
        self.assertEqual(stats['mean_interval'], 90.0)
        self.assertEqual(stats['median_interval'], 90.0)
        self.assertEqual(stats['std_interval'], 0.0)
        self.assertEqual(stats['min_interval'], 90.0)
        self.assertEqual(stats['max_interval'], 90.0)

    def test_detect_patterns_regular(self):
        """Test pattern detection for regular intervals."""
        series = pd.Series([600, 690, 780, 870, 960])
        pattern = TimeConverter.detect_patterns(series)

        self.assertTrue(pattern['pattern_detected'])
        self.assertEqual(pattern['pattern_type'], 'regular')
        self.assertLess(pattern['coefficient_of_variation'], 0.1)

    def test_detect_patterns_irregular(self):
        """Test pattern detection for irregular intervals."""
        series = pd.Series([600, 650, 800, 820, 1000])
        pattern = TimeConverter.detect_patterns(series)

        self.assertTrue(pattern['pattern_detected'])
        self.assertEqual(pattern['pattern_type'], 'irregular')


if __name__ == '__main__':
    unittest.main()
