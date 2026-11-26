"""Data source adapters.

Only the results/lap/pit-stop adapter is enabled by default. The live-timing
adapter is intentionally not implemented: since 2025 the F1 timing feed needs
an F1 account (HTTP 401 without credentials), and OpenF1 currently blocks
unauthenticated access while a session is live. See docs/decisions.
"""

from .fastf1_ergast import FastF1ErgastSource

__all__ = ["FastF1ErgastSource"]
