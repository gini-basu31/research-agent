"""
LangGraph Workflow - Orchestrates the multi-agent research pipeline
"""

from typing import Dict, Any, TypedDict, Annotated, Sequence
import operator
from langgraph.graph import StateGraph, END
from agents import SearcherAgent, SummarizerAgent, CriticAgent, PresenterAgent


class ResearchState(TypedDict):
    """
    State definition for the research workflow
    """
    query: str
    refined_query: str
    search_results: list
    summary: str
    critique: str
    confidence_score: int
    status: str
    final_output: str
    messages: Annotated[Sequence[dict], operator.add]
    pdf_context: str  # For PDF Q&A feature


class ResearchWorkflow:
    """
    Main workflow orchestrator using LangGraph
    """

    def __init__(self, model_name: str = "gpt-4o"):
        self.model_name = model_name

        # Initialize agents
        self.searcher = SearcherAgent(model_name=model_name)
        self.summarizer = SummarizerAgent(model_name=model_name)
        self.critic = CriticAgent(model_name=model_name)
        self.presenter = PresenterAgent(model_name=model_name)

        # Build the graph
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """
        Build the LangGraph workflow
        """
        # Create the state graph
        workflow = StateGraph(ResearchState)

        # Add nodes for each agent
        workflow.add_node("searcher", self._searcher_node)
        workflow.add_node("summarizer", self._summarizer_node)
        workflow.add_node("critic", self._critic_node)
        workflow.add_node("presenter", self._presenter_node)

        # Define the workflow edges
        workflow.set_entry_point("searcher")
        workflow.add_edge("searcher", "summarizer")
        workflow.add_edge("summarizer", "critic")
        workflow.add_edge("critic", "presenter")
        workflow.add_edge("presenter", END)

        return workflow.compile()

    def _searcher_node(self, state: ResearchState) -> ResearchState:
        """Execute the searcher agent"""
        return self.searcher.execute(state)

    def _summarizer_node(self, state: ResearchState) -> ResearchState:
        """Execute the summarizer agent"""
        return self.summarizer.execute(state)

    def _critic_node(self, state: ResearchState) -> ResearchState:
        """Execute the critic agent"""
        return self.critic.execute(state)

    def _presenter_node(self, state: ResearchState) -> ResearchState:
        """Execute the presenter agent"""
        return self.presenter.execute(state)

    def run(self, query: str, pdf_context: str = "") -> Dict[str, Any]:
        """
        Run the complete research workflow

        Args:
            query: Research question
            pdf_context: Optional PDF context for enhanced research

        Returns:
            Final state with research results
        """
        # Initialize state
        initial_state = {
            "query": query,
            "refined_query": "",
            "search_results": [],
            "summary": "",
            "critique": "",
            "confidence_score": 0,
            "status": "",
            "final_output": "",
            "messages": [],
            "pdf_context": pdf_context
        }

        # Run the workflow
        final_state = self.graph.invoke(initial_state)

        return final_state

    def stream_run(self, query: str, pdf_context: str = ""):
        """
        Run workflow with streaming updates for each agent

        Args:
            query: Research question
            pdf_context: Optional PDF context

        Yields:
            State updates from each agent
        """
        initial_state = {
            "query": query,
            "refined_query": "",
            "search_results": [],
            "summary": "",
            "critique": "",
            "confidence_score": 0,
            "status": "",
            "final_output": "",
            "messages": [],
            "pdf_context": pdf_context
        }

        for state in self.graph.stream(initial_state):
            yield state


if __name__ == "__main__":
    # Example usage
    import os
    from dotenv import load_dotenv

    load_dotenv()

    workflow = ResearchWorkflow()
    result = workflow.run("What are the latest developments in AI agents?")

    print("\n" + "=" * 80)
    print("FINAL RESEARCH OUTPUT")
    print("=" * 80)
    print(result["final_output"])
