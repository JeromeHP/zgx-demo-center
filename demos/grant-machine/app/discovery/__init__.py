"""Outbound research clients. Every request here goes through app/egress.py.

`state_sources` is the exception that proves it: a local file, it makes no request.
"""

from .grants_gov import GrantsGovClient, Opportunity
from .state_sources import StateDirectory, US_STATES, canonical_state
from .web import WebResearch

__all__ = ["GrantsGovClient", "Opportunity", "StateDirectory", "US_STATES", "WebResearch", "canonical_state"]
