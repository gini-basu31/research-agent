"""
Multi-Agent Research Assistant - Streamlit Application
"""

import os
import streamlit as st
from dotenv import load_dotenv
from workflow import ResearchWorkflow
from pdf_processor import PDFProcessor

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Multi-Agent Research Assistant",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stAlert {
        margin-top: 1rem;
    }
    .agent-message {
        padding: 10px;
        border-radius: 5px;
        margin: 5px 0;
        background-color: #f0f2f6;
    }
    </style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialize session state variables"""
    if 'workflow' not in st.session_state:
        st.session_state.workflow = None
    if 'pdf_processor' not in st.session_state:
        st.session_state.pdf_processor = None
    if 'pdf_uploaded' not in st.session_state:
        st.session_state.pdf_uploaded = False
    if 'pdf_summary' not in st.session_state:
        st.session_state.pdf_summary = ""
    if 'research_history' not in st.session_state:
        st.session_state.research_history = []


def check_api_keys():
    """Check if required API keys are set"""
    openai_key = os.getenv("OPENAI_API_KEY")
    serper_key = os.getenv("SERPER_API_KEY")

    missing_keys = []
    if not openai_key:
        missing_keys.append("OPENAI_API_KEY")
    if not serper_key:
        missing_keys.append("SERPER_API_KEY")

    return missing_keys


def sidebar():
    """Render sidebar with configuration"""
    with st.sidebar:
        st.title("⚙️ Configuration")

        # Check API keys
        missing_keys = check_api_keys()

        if missing_keys:
            st.error(f"Missing API keys: {', '.join(missing_keys)}")
            st.info("Please add them to your .env file")

            with st.expander("How to get API keys"):
                st.markdown("""
                **OpenAI API Key:**
                1. Go to [OpenAI Platform](https://platform.openai.com)
                2. Sign up or log in
                3. Navigate to API Keys section
                4. Create a new API key

                **Serper API Key:**
                1. Go to [Serper.dev](https://serper.dev)
                2. Sign up for free account
                3. Get your API key from dashboard
                """)
        else:
            st.success("✅ API keys configured")

        st.divider()

        # Model selection
        model = st.selectbox(
            "Select Model",
            ["gpt-4o", "gpt-4-turbo", "gpt-3.5-turbo"],
            index=0
        )

        st.divider()

        # About section
        st.subheader("About")
        st.markdown("""
        This Multi-Agent Research Assistant uses:
        - **Searcher Agent**: Finds relevant web content
        - **Summarizer Agent**: Condenses information
        - **Critic Agent**: Verifies accuracy
        - **Presenter Agent**: Creates final output

        Built with LangGraph, OpenAI, and Streamlit.
        """)

        return model


def research_tab():
    """Main research interface"""
    st.header("🔍 AI Research Assistant")

    # Check if API keys are configured
    missing_keys = check_api_keys()
    if missing_keys:
        st.warning("⚠️ Please configure API keys in the sidebar to use the research assistant.")
        return

    # Research query input
    col1, col2 = st.columns([3, 1])

    with col1:
        query = st.text_input(
            "What would you like to research?",
            placeholder="e.g., What are the latest developments in AI agents?",
            key="research_query"
        )

    with col2:
        st.write("")  # Spacing
        st.write("")  # Spacing
        use_pdf = st.checkbox("Use PDF context", value=False)

    # Research button
    if st.button("🚀 Start Research", type="primary", use_container_width=True):
        if not query:
            st.warning("Please enter a research question.")
            return

        # Initialize workflow if not already done
        if not st.session_state.workflow:
            with st.spinner("Initializing research workflow..."):
                st.session_state.workflow = ResearchWorkflow(model_name=st.session_state.get('model', 'gpt-4o'))

        # Get PDF context if available
        pdf_context = ""
        if use_pdf and st.session_state.pdf_uploaded:
            pdf_context = st.session_state.pdf_processor.get_relevant_context(query)

        # Create containers for agent updates
        status_container = st.container()
        progress_bar = st.progress(0)

        with status_container:
            st.subheader("Agent Activity")

            # Agent status placeholders
            searcher_status = st.empty()
            summarizer_status = st.empty()
            critic_status = st.empty()
            presenter_status = st.empty()

            # Run workflow with streaming
            try:
                agent_steps = {
                    "searcher": (searcher_status, "🔍 Searcher Agent", 0.25),
                    "summarizer": (summarizer_status, "📝 Summarizer Agent", 0.50),
                    "critic": (critic_status, "🔬 Critic Agent", 0.75),
                    "presenter": (presenter_status, "🎨 Presenter Agent", 1.0)
                }

                final_state = None

                for state_update in st.session_state.workflow.stream_run(query, pdf_context):
                    for agent_name, state in state_update.items():
                        if agent_name in agent_steps:
                            placeholder, label, progress = agent_steps[agent_name]

                            # Update progress
                            progress_bar.progress(progress)

                            # Get the latest message for this agent
                            messages = state.get("messages", [])
                            if messages:
                                last_msg = messages[-1]
                                placeholder.info(f"{label}: {last_msg.get('results', 'Working...')}")

                            final_state = state

                # Display final results
                if final_state:
                    st.divider()
                    st.subheader("📊 Research Results")

                    # Confidence score
                    confidence = final_state.get("confidence_score", 0)
                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.metric("Confidence Score", f"{confidence}%")
                    with col2:
                        st.metric("Sources Found", len(final_state.get("search_results", [])))
                    with col3:
                        status = final_state.get("status", "N/A")
                        st.metric("Status", status)

                    # Final output
                    st.markdown("---")
                    st.markdown(final_state.get("final_output", "No output generated"))

                    # Sources
                    with st.expander("📚 View Sources"):
                        for idx, result in enumerate(final_state.get("search_results", []), 1):
                            st.markdown(f"**[{idx}] {result.get('title')}**")
                            st.markdown(f"🔗 {result.get('link')}")
                            st.markdown(f"_{result.get('snippet')}_")
                            st.markdown("---")

                    # Add to history
                    st.session_state.research_history.append({
                        "query": query,
                        "output": final_state.get("final_output", ""),
                        "confidence": confidence
                    })

            except Exception as e:
                st.error(f"Error during research: {str(e)}")
                st.exception(e)

    # Show research history
    if st.session_state.research_history:
        st.divider()
        with st.expander("📜 Research History"):
            for idx, item in enumerate(reversed(st.session_state.research_history), 1):
                st.markdown(f"**{idx}. {item['query']}** (Confidence: {item['confidence']}%)")
                st.markdown("---")


def pdf_tab():
    """PDF upload and Q&A interface"""
    st.header("📄 PDF Document Analysis")

    # Check if API keys are configured
    missing_keys = check_api_keys()
    if missing_keys:
        st.warning("⚠️ Please configure API keys in the sidebar to use PDF analysis.")
        return

    # File upload
    uploaded_file = st.file_uploader("Upload a PDF document", type=['pdf'])

    if uploaded_file:
        if not st.session_state.pdf_uploaded or st.session_state.get('last_pdf') != uploaded_file.name:
            with st.spinner("Processing PDF..."):
                try:
                    # Initialize PDF processor
                    if not st.session_state.pdf_processor:
                        st.session_state.pdf_processor = PDFProcessor(
                            model_name=st.session_state.get('model', 'gpt-4o')
                        )

                    # Process PDF
                    summary = st.session_state.pdf_processor.setup_qa_chain(uploaded_file)

                    st.session_state.pdf_uploaded = True
                    st.session_state.pdf_summary = summary
                    st.session_state.last_pdf = uploaded_file.name

                    st.success("✅ PDF processed successfully!")

                except Exception as e:
                    st.error(f"Error processing PDF: {str(e)}")
                    return

        # Display summary
        if st.session_state.pdf_summary:
            st.subheader("📋 Document Summary")
            st.info(st.session_state.pdf_summary)

        st.divider()

        # Q&A Interface
        st.subheader("💬 Ask Questions About Your Document")

        question = st.text_input(
            "Enter your question:",
            placeholder="e.g., What are the main findings of this document?",
            key="pdf_question"
        )

        if st.button("Ask Question", type="primary"):
            if not question:
                st.warning("Please enter a question.")
            else:
                with st.spinner("Finding answer..."):
                    try:
                        answer = st.session_state.pdf_processor.ask_question(question)
                        st.markdown("### Answer")
                        st.success(answer)
                    except Exception as e:
                        st.error(f"Error answering question: {str(e)}")

        # Enhanced research option
        st.divider()
        st.info("💡 **Tip**: Enable 'Use PDF context' in the Research tab to enhance web research with your PDF content!")


def main():
    """Main application"""
    initialize_session_state()

    # Title
    st.title("🤖 Multi-Agent Research Assistant")
    st.markdown("*Powered by LangGraph, OpenAI GPT-4o, and Serper API*")

    # Sidebar
    model = sidebar()
    st.session_state.model = model

    # Main tabs
    tab1, tab2 = st.tabs(["🔍 Research", "📄 PDF Analysis"])

    with tab1:
        research_tab()

    with tab2:
        pdf_tab()


if __name__ == "__main__":
    main()
