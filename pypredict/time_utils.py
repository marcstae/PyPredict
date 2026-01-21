"""
Time conversion and validation utilities for PyPredict.
"""

import re
from datetime import datetime, timedelta
from typing import List, Tuple
import numpy as np
import pandas as pd

from .exceptions import InvalidTimeFormatError


class TimeConverter:
    """Handles conversion between time formats and validation."""

    TIME_PATTERN = re.compile(r'^([01]\d|2[0-3]):([0-5]\d)$')

    @staticmethod
    def validate_time_format(time_str: str) -> bool:
        """
        Validates if a time string matches HH:MM format.

        Args:
            time_str: Time string to validate

        Returns:
            True if valid, False otherwise
        """
        return bool(TimeConverter.TIME_PATTERN.match(time_str))

    @staticmethod
    def time_to_minutes(time_str: str) -> int:
        """
        Converts a time string (HH:MM) to total minutes since midnight.

        Args:
            time_str: Time in HH:MM format

        Returns:
            Total minutes since midnight

        Raises:
            InvalidTimeFormatError: If time format is invalid
        """
        if not TimeConverter.validate_time_format(time_str):
            raise InvalidTimeFormatError(time_str)

        hours, minutes = map(int, time_str.split(':'))
        return hours * 60 + minutes

    @staticmethod
    def minutes_to_time(minutes: float) -> str:
        """
        Converts minutes since midnight to HH:MM format.

        Args:
            minutes: Total minutes since midnight

        Returns:
            Time string in HH:MM format
        """
        # Handle negative values and values >= 1440 (24 hours)
        minutes = minutes % 1440
        hours = int(minutes // 60)
        mins = int(minutes % 60)
        return f'{hours:02d}:{mins:02d}'

    @staticmethod
    def times_to_series(time_strings: List[str]) -> pd.Series:
        """
        Converts a list of time strings to a pandas Series of minutes.

        Args:
            time_strings: List of time strings in HH:MM format

        Returns:
            pandas Series of minutes since midnight

        Raises:
            InvalidTimeFormatError: If any time format is invalid
        """
        minutes = [TimeConverter.time_to_minutes(t) for t in time_strings]
        return pd.Series(minutes, dtype=float)

    @staticmethod
    def calculate_intervals(time_series: pd.Series) -> pd.Series:
        """
        Calculates time intervals between consecutive events.

        Args:
            time_series: Series of event times in minutes

        Returns:
            Series of intervals between events
        """
        return time_series.diff().dropna()

    @staticmethod
    def get_time_statistics(time_series: pd.Series) -> dict:
        """
        Computes statistical measures for a time series.

        Args:
            time_series: Series of event times

        Returns:
            Dictionary containing statistical measures
        """
        intervals = TimeConverter.calculate_intervals(time_series)

        if len(intervals) == 0:
            return {
                'mean_interval': None,
                'median_interval': None,
                'std_interval': None,
                'min_interval': None,
                'max_interval': None,
                'total_events': len(time_series),
            }

        return {
            'mean_interval': float(intervals.mean()),
            'median_interval': float(intervals.median()),
            'std_interval': float(intervals.std()),
            'min_interval': float(intervals.min()),
            'max_interval': float(intervals.max()),
            'total_events': len(time_series),
            'interval_count': len(intervals),
        }

    @staticmethod
    def detect_patterns(time_series: pd.Series) -> dict:
        """
        Detects common patterns in event times.

        Args:
            time_series: Series of event times in minutes

        Returns:
            Dictionary containing pattern information
        """
        intervals = TimeConverter.calculate_intervals(time_series)

        if len(intervals) < 2:
            return {'pattern_detected': False, 'pattern_type': None}

        # Calculate coefficient of variation
        cv = intervals.std() / intervals.mean() if intervals.mean() > 0 else float('inf')

        # Detect pattern type based on variation
        if cv < 0.1:
            pattern_type = 'regular'
        elif cv < 0.3:
            pattern_type = 'semi-regular'
        else:
            pattern_type = 'irregular'

        return {
            'pattern_detected': True,
            'pattern_type': pattern_type,
            'coefficient_of_variation': float(cv),
            'consistency_score': max(0, 1 - cv),  # 1 = very consistent, 0 = very inconsistent
        }
