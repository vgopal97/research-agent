"""Research tools. Each returns a JSON-serialisable dict; numbers come from here, never from a model."""

from research_agent.tools.catalog_search import catalog_search
from research_agent.tools.common import ToolError
from research_agent.tools.event_study import event_study
from research_agent.tools.filings import filings
from research_agent.tools.price_stats import price_stats
from research_agent.tools.sql import run_sql

__all__ = ["catalog_search", "event_study", "filings", "price_stats", "run_sql", "ToolError"]
