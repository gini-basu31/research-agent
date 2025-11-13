"""
Multi-Agent Research Assistant - Agent Definitions
"""

from .searcher import SearcherAgent
from .summarizer import SummarizerAgent
from .critic import CriticAgent
from .presenter import PresenterAgent

__all__ = ['SearcherAgent', 'SummarizerAgent', 'CriticAgent', 'PresenterAgent']
