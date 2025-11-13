"""
PDF Processing Module - Handles PDF upload and Q&A capability
"""

import os
from typing import List, Dict, Any
from pypdf import PdfReader
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


class PDFProcessor:
    """
    Handles PDF document processing and Q&A
    """

    def __init__(self, model_name: str = "gpt-4o"):
        self.model_name = model_name
        self.llm = ChatOpenAI(model=model_name, temperature=0.3)
        self.embeddings = OpenAIEmbeddings()
        self.vectorstore = None
        self.qa_chain = None

    def extract_text_from_pdf(self, pdf_file) -> str:
        """
        Extract text from uploaded PDF file

        Args:
            pdf_file: Uploaded PDF file object (from Streamlit)

        Returns:
            Extracted text content
        """
        try:
            pdf_reader = PdfReader(pdf_file)
            text = ""

            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"

            return text
        except Exception as e:
            raise Exception(f"Error extracting PDF text: {str(e)}")

    def create_vectorstore(self, text: str) -> FAISS:
        """
        Create vector store from text for semantic search

        Args:
            text: Document text

        Returns:
            FAISS vectorstore
        """
        # Split text into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )

        chunks = text_splitter.split_text(text)

        # Create vectorstore
        vectorstore = FAISS.from_texts(chunks, self.embeddings)

        return vectorstore

    def setup_qa_chain(self, pdf_file) -> str:
        """
        Set up the Q&A chain for the PDF

        Args:
            pdf_file: Uploaded PDF file

        Returns:
            Summary of the PDF content
        """
        # Extract text
        text = self.extract_text_from_pdf(pdf_file)

        # Create vectorstore
        self.vectorstore = self.create_vectorstore(text)

        # Create QA chain
        prompt_template = """Use the following pieces of context to answer the question at the end.
        If you don't know the answer, just say that you don't know, don't try to make up an answer.

        Context: {context}

        Question: {question}

        Answer: """

        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )

        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vectorstore.as_retriever(search_kwargs={"k": 3}),
            chain_type_kwargs={"prompt": PROMPT}
        )

        # Generate a summary
        summary = self.summarize_document(text[:5000])  # First 5000 chars

        return summary

    def summarize_document(self, text: str) -> str:
        """
        Create a summary of the document

        Args:
            text: Document text (or excerpt)

        Returns:
            Summary
        """
        from langchain.prompts import ChatPromptTemplate

        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a document summarization expert. Create a concise summary of the document."),
            ("human", "Document:\n{text}\n\nProvide a brief summary:")
        ])

        chain = prompt | self.llm
        result = chain.invoke({"text": text})

        return result.content

    def ask_question(self, question: str) -> str:
        """
        Ask a question about the PDF

        Args:
            question: User's question

        Returns:
            Answer from the document
        """
        if not self.qa_chain:
            return "Please upload a PDF document first."

        try:
            result = self.qa_chain.invoke({"query": question})
            return result["result"]
        except Exception as e:
            return f"Error answering question: {str(e)}"

    def get_relevant_context(self, query: str, k: int = 3) -> str:
        """
        Get relevant context from PDF for enhancing web search

        Args:
            query: Search query
            k: Number of relevant chunks to retrieve

        Returns:
            Relevant context from PDF
        """
        if not self.vectorstore:
            return ""

        try:
            docs = self.vectorstore.similarity_search(query, k=k)
            context = "\n\n".join([doc.page_content for doc in docs])
            return context
        except Exception as e:
            print(f"Error retrieving context: {str(e)}")
            return ""


if __name__ == "__main__":
    # Example usage
    processor = PDFProcessor()
    print("PDF Processor initialized successfully")
