"""
Searcher Agent - Finds relevant web content using Serper API
"""

import os
import requests
from typing import Dict, List, Any
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate


class SearcherAgent:
    """
    Agent responsible for searching the web and finding relevant content
    """

    def __init__(self, api_key: str = None, model_name: str = "gpt-4o"):
        self.serper_api_key = api_key or os.getenv("SERPER_API_KEY")
        self.model_name = model_name
        self.llm = ChatOpenAI(model=model_name, temperature=0.3)

        if not self.serper_api_key:
            raise ValueError("SERPER_API_KEY not found in environment variables")

    def search_web(self, query: str, num_results: int = 5) -> List[Dict[str, str]]:
        """
        Perform web search using Serper API

        Args:
            query: Search query string
            num_results: Number of results to return

        Returns:
            List of search results with title, link, and snippet
        """
        url = "https://google.serper.dev/search"

        payload = {
            "q": query,
            "num": num_results
        }

        headers = {
            "X-API-KEY": self.serper_api_key,
            "Content-Type": "application/json"
        }

        try:
            response = requests.post(url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()

            results = []
            if "organic" in data:
                for item in data["organic"][:num_results]:
                    results.append({
                        "title": item.get("title", ""),
                        "link": item.get("link", ""),
                        "snippet": item.get("snippet", "")
                    })

            return results
        except Exception as e:
            print(f"Error during web search: {str(e)}")
            return []

    def refine_query(self, user_query: str) -> str:
        """
        Use LLM to refine and optimize the search query

        Args:
            user_query: Original user query

        Returns:
            Refined search query
        """
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a search query optimization expert.
            Given a user's research question, create an optimized search query
            that will return the most relevant and accurate results.

            Keep the query concise but comprehensive. Include key terms and concepts.
            Return ONLY the optimized query, nothing else."""),
            ("human", "User's question: {query}")
        ])

        chain = prompt | self.llm
        result = chain.invoke({"query": user_query})

        return result.content.strip()

    def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Main execution method for the searcher agent

        Args:
            state: Current workflow state

        Returns:
            Updated state with search results
        """
        query = state.get("query", "")

        # Refine the query using LLM
        refined_query = self.refine_query(query)

        # Perform web search
        search_results = self.search_web(refined_query, num_results=5)

        # Update state
        state["refined_query"] = refined_query
        state["search_results"] = search_results
        state["messages"] = state.get("messages", []) + [
            {
                "agent": "Searcher",
                "action": f"Searched for: {refined_query}",
                "results": f"Found {len(search_results)} results"
            }
        ]

        return state
