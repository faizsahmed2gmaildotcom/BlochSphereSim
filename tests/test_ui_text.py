"""Tests for numeric formatting and scrollbar geometry."""

from __future__ import annotations

import unittest

import pygame

from blochspheresim.ui.hit import scrollPercentFromThumb, scrollbarThumb
from blochspheresim.ui.text import formatSig, formatDec, formatDisplay


class FormatSigDecTest(unittest.TestCase):
    """All displayed numbers use three significant figures."""

    def testThreeSignificantFigures(self) -> None:
        """Format zero, fractions, negatives, and large values."""
        cases = {
            0.0: "0.00",
            1.0: "1.00",
            1.2345: "1.23",
            0.0012345: "0.00123",
            -12.345: "-12.3",
            123456.0: "123000",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(formatSig(value, 3), expected)

    def testCustomSignificantFigures(self) -> None:
        """Support a wider precision for the inline editor."""
        self.assertEqual(formatSig(1.234567, 6), "1.23457")

    def testThreeDecimalPlaces(self) -> None:
        """Format zero, fractions, negatives, and large values."""
        cases = {
            0.0: "0.000",
            1.0: "1.000",
            1.2345: "1.234",
            0.0015432: "0.002",
            -12.345: "-12.345",
            123456.0: "123456.000",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(formatDec(value, 3), expected)

    def testCustomDecimalPlaces(self):
        """Support a wider precision for the inline editor."""
        self.assertEqual(formatDec(1.23456789, 6), "1.234568")


class FormatDisplayTest(unittest.TestCase):
    """Widget values render in their configured dtype and display mode."""

    def testStandardFormats(self) -> None:
        """Show floats with decimals and integers without them."""
        self.assertEqual(formatDisplay(1.2345, "float", "standard"), "1.234")
        self.assertEqual(formatDisplay(1.23456, "float", "standard", 4), "1.2346")
        self.assertEqual(formatDisplay(1000000, "int", "standard"), "1000000")

    def testScientificFormats(self) -> None:
        """Use e-notation for floats and compact powers for integers."""
        self.assertEqual(formatDisplay(1e6, "float", "scientific"), "1.000e+06")
        self.assertEqual(formatDisplay(10 ** 6, "int", "scientific"), "1e6")
        self.assertEqual(formatDisplay(1, "int", "scientific"), "1e0")


class ScrollbarTest(unittest.TestCase):
    """Thumb sizing keeps a draggable minimum and clamps travel."""

    def testThumbLengthHasMinimum(self) -> None:
        """Use the minimum thumb length for very long content."""
        track = pygame.Rect(0, 0, 8, 200)
        thumb = scrollbarThumb(track, content_height=10_000, viewport_height=200,
                               scroll_percent=0.0, minimum=24)
        self.assertEqual(thumb.height, 24)
        self.assertEqual(thumb.y, 0)

    def testThumbPositionFollowsPercent(self) -> None:
        """Move the thumb to the bottom at full scroll."""
        track = pygame.Rect(0, 10, 8, 200)
        thumb = scrollbarThumb(track, content_height=400, viewport_height=200,
                               scroll_percent=1.0, minimum=24)
        self.assertEqual(thumb.height, 100)
        self.assertEqual(thumb.bottom, track.bottom)

    def testNoScrollbarWhenContentFits(self) -> None:
        """Return the full track when no scrolling is needed."""
        track = pygame.Rect(0, 0, 8, 200)
        thumb = scrollbarThumb(track, content_height=100, viewport_height=200,
                               scroll_percent=0.0, minimum=24)
        self.assertEqual(thumb, track)

    def testPercentFromThumbRoundTrip(self) -> None:
        """Convert a thumb drag back into a scroll percentage."""
        track = pygame.Rect(0, 0, 8, 200)
        thumb = scrollbarThumb(track, content_height=400, viewport_height=200,
                               scroll_percent=0.5, minimum=24)
        percent = scrollPercentFromThumb(track, thumb, thumb.y, 0)
        self.assertAlmostEqual(percent, 0.5, places=2)


if __name__ == "__main__":
    unittest.main()
