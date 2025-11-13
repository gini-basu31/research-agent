"""
Critic Agent - Verifies factual accuracy and identifies potential issues
"""

import os
from typing import Dict, Any, List
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate


class CriticAgent:
    """
    Agent responsible for critical analysis and fact-checking
    """

    def __init__(self, model_name: str = "gpt-4o"):
        self.model_name = model_name
        self.llm = ChatOpenAI(model=model_name, temperature=0.2)

    def critique_summary(self, query: str, summary: str, search_results: List[Dict[str, str]]) -> Dict[str, Any]:
        """
        Critically analyze the summary for accuracy and completeness

        Args:
            query: Original query
            summary: Generated summary
            search_results: Original search results

        Returns:
            Dictionary with critique, confidence score, and suggestions
        """
        # Format search results for verification
        formatted_results = ""
        for idx, result in enumerate(search_results, 1):
            formatted_results += f"\n[{idx}] {result.get('title', '')}: {result.get('snippet', '')}"

        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a critical thinking expert and fact-checker.
            Your role is to analyze summaries for:
            1. Factual accuracy - Are claims supported by sources?
            2. Completeness - Does it address the query fully?
            3. Bias or misleading information
            4. Logical consistency
            5. Citation accuracy

            Provide:
            - A confidence score (0-100)
            - Specific concerns or inaccuracies found
            - Suggestions for improvement
            - Whether the summary is acceptable or needs revision

            Format your response as:
            CONFIDENCE: [score]
            STATUS: [APPROVED/NEEDS_REVISION]
            CONCERNS: [list any issues]
            SUGGESTIONS: [improvements]
            """),
            ("human", """Query: {query}

            Summary to Review:
            {summary}

            Original Sources:
            {sources}

            Please provide your critical analysis.""")
        ])

        chain = prompt | self.llm
        result = chain.invoke({
            "query": query,
            "summary": summary,
            "sources": formatted_results
        })

        critique_text = result.content

        # Parse the critique
        confidence = 75  # Default
        status = "APPROVED"

        lines = critique_text.split('\n')
        for line in lines:
            if line.startswith('CONFIDENCE:'):
                try:
                    confidence = int(''.join(filter(str.isdigit, line)))
                except:
                    pass
            if line.startswith('STATUS:'):
                if 'NEEDS_REVISION' in line:
                    status = "NEEDS_REVISION"

        return {
            "critique": critique_text,
            "confidence_score": confidence,
            "status": status
        }

    def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Main execution method for the critic agent

        Args:
            state: Current workflow state

        Returns:
            Updated state with critique
        """
        query = state.get("query", "")
        summary = state.get("summary", "")
        search_results = state.get("search_results", [])

        critique_result = self.critique_summary(query, summary, search_results)

        # Update state
        state["critique"] = critique_result["critique"]
        state["confidence_score"] = critique_result["confidence_score"]
        state["status"] = critique_result["status"]
        state["messages"] = state.get("messages", []) + [
            {
                "agent": "Critic",
                "action": "Performed critical analysis",
                "results": f"Confidence: {critique_result['confidence_score']}%, Status: {critique_result['status']}"
            }
        ]

        return state
