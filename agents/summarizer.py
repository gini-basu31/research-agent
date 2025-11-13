"""
Summarizer Agent - Condenses search results into coherent summaries
"""

import os
from typing import Dict, Any, List
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate


class SummarizerAgent:
    """
    Agent responsible for summarizing search results into coherent information
    """

    def __init__(self, model_name: str = "gpt-4o"):
        self.model_name = model_name
        self.llm = ChatOpenAI(model=model_name, temperature=0.5)

    def summarize_results(self, query: str, search_results: List[Dict[str, str]]) -> str:
        """
        Summarize search results into a coherent response

        Args:
            query: Original search query
            search_results: List of search results

        Returns:
            Summary text
        """
        # Format search results for the prompt
        formatted_results = ""
        for idx, result in enumerate(search_results, 1):
            formatted_results += f"\n\n--- Source {idx} ---\n"
            formatted_results += f"Title: {result.get('title', 'N/A')}\n"
            formatted_results += f"Link: {result.get('link', 'N/A')}\n"
            formatted_results += f"Content: {result.get('snippet', 'N/A')}\n"

        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert research summarizer.
            Your task is to synthesize information from multiple sources into a
            clear, comprehensive, and well-structured summary.

            Guidelines:
            - Organize information logically with clear sections
            - Include key facts, statistics, and insights
            - Maintain objectivity and accuracy
            - Cite sources by reference number [1], [2], etc.
            - Use bullet points for clarity when appropriate
            - Aim for comprehensive coverage while being concise
            """),
            ("human", """Query: {query}

            Search Results:{results}

            Please provide a comprehensive summary of the above information.""")
        ])

        chain = prompt | self.llm
        result = chain.invoke({
            "query": query,
            "results": formatted_results
        })

        return result.content

    def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Main execution method for the summarizer agent

        Args:
            state: Current workflow state

        Returns:
            Updated state with summary
        """
        query = state.get("query", "")
        search_results = state.get("search_results", [])

        if not search_results:
            summary = "No search results available to summarize."
        else:
            summary = self.summarize_results(query, search_results)

        # Update state
        state["summary"] = summary
        state["messages"] = state.get("messages", []) + [
            {
                "agent": "Summarizer",
                "action": "Generated comprehensive summary",
                "results": f"Summary length: {len(summary)} characters"
            }
        ]

        return state
