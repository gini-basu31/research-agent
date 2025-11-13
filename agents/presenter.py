"""
Presenter Agent - Creates final polished output
"""

import os
from typing import Dict, Any
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate


class PresenterAgent:
    """
    Agent responsible for creating the final polished presentation of research
    """

    def __init__(self, model_name: str = "gpt-4o"):
        self.model_name = model_name
        self.llm = ChatOpenAI(model=model_name, temperature=0.6)

    def create_presentation(self, query: str, summary: str, critique: str,
                           confidence_score: int, search_results: list) -> str:
        """
        Create a polished final presentation

        Args:
            query: Original query
            summary: Generated summary
            critique: Critic's analysis
            confidence_score: Confidence score from critic
            search_results: Original search results

        Returns:
            Final formatted presentation
        """
        # Format sources
        sources_text = "\n"
        for idx, result in enumerate(search_results, 1):
            sources_text += f"[{idx}] {result.get('title', 'N/A')}\n    {result.get('link', 'N/A')}\n\n"

        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert research presenter.
            Create a polished, professional presentation of research findings.

            Your output should:
            1. Start with a clear executive summary
            2. Present key findings in an organized manner
            3. Include relevant details and insights
            4. End with conclusions or implications
            5. Be well-formatted with headers, bullets, and sections
            6. Be engaging and easy to read

            Use markdown formatting for better readability.
            """),
            ("human", """Original Query: {query}

            Research Summary:
            {summary}

            Quality Assessment:
            - Confidence Score: {confidence}/100

            Critic's Notes:
            {critique}

            Sources:
            {sources}

            Please create a polished final presentation.""")
        ])

        chain = prompt | self.llm
        result = chain.invoke({
            "query": query,
            "summary": summary,
            "confidence": confidence_score,
            "critique": critique,
            "sources": sources_text
        })

        return result.content

    def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Main execution method for the presenter agent

        Args:
            state: Current workflow state

        Returns:
            Updated state with final presentation
        """
        query = state.get("query", "")
        summary = state.get("summary", "")
        critique = state.get("critique", "")
        confidence_score = state.get("confidence_score", 0)
        search_results = state.get("search_results", [])

        final_output = self.create_presentation(
            query, summary, critique, confidence_score, search_results
        )

        # Update state
        state["final_output"] = final_output
        state["messages"] = state.get("messages", []) + [
            {
                "agent": "Presenter",
                "action": "Created final presentation",
                "results": "Research complete!"
            }
        ]

        return state
