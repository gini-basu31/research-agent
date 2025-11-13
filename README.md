# 🤖 Multi-Agent Research Assistant

A sophisticated AI-powered research assistant that leverages multiple specialized agents to conduct comprehensive research, fact-check information, and provide polished outputs. Built with LangGraph, OpenAI GPT-4o, and Streamlit.

![Python](https://img.shields.io/badge/python-3.9+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2.28-orange.svg)

## ✨ Features

### 🔄 Multi-Agent Architecture
- **Searcher Agent**: Intelligently searches the web for relevant information using Serper API
- **Summarizer Agent**: Condenses and synthesizes information from multiple sources
- **Critic Agent**: Performs fact-checking and verifies accuracy with confidence scoring
- **Presenter Agent**: Creates polished, well-formatted final outputs

### 📄 PDF Integration
- Upload and analyze PDF documents
- Ask questions about your documents using RAG (Retrieval Augmented Generation)
- Enhance web research with document context

### 🎨 User Interface
- Clean, intuitive Streamlit interface
- Real-time agent activity monitoring
- Research history tracking
- Source citation and transparency

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────┐
│           User Query / PDF Upload               │
└────────────────┬────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────┐
│         LangGraph Workflow Orchestrator         │
└────────────────┬────────────────────────────────┘
                 │
    ┌────────────┼────────────┬─────────────┐
    ▼            ▼            ▼             ▼
┌────────┐  ┌──────────┐  ┌────────┐  ┌───────────┐
│Searcher│→ │Summarizer│→ │ Critic │→ │ Presenter │
└────────┘  └──────────┘  └────────┘  └───────────┘
    │            │            │             │
    ▼            ▼            ▼             ▼
┌─────────────────────────────────────────────────┐
│          Final Research Output + Sources        │
└─────────────────────────────────────────────────┘
```

## 🚀 Quick Start

### Prerequisites

- Python 3.9 or higher
- OpenAI API key
- Serper API key (free tier available)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/research-agent.git
   cd research-agent
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**
   ```bash
   cp .env.example .env
   ```

   Edit `.env` and add your API keys:
   ```env
   OPENAI_API_KEY=your_openai_api_key_here
   SERPER_API_KEY=your_serper_api_key_here
   MODEL_NAME=gpt-4o
   TEMPERATURE=0.7
   ```

### Getting API Keys

#### OpenAI API Key
1. Visit [OpenAI Platform](https://platform.openai.com)
2. Sign up or log in
3. Navigate to API Keys section
4. Create a new API key

#### Serper API Key
1. Visit [Serper.dev](https://serper.dev)
2. Sign up for a free account (2,500 free searches)
3. Copy your API key from the dashboard

### Running the Application

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

## 📖 Usage Guide

### Basic Research

1. Open the application in your browser
2. Navigate to the "Research" tab
3. Enter your research question
4. Click "Start Research"
5. Watch the agents work in real-time
6. View the final polished output with sources

### PDF Analysis

1. Navigate to the "PDF Analysis" tab
2. Upload a PDF document
3. Read the automatic summary
4. Ask questions about the document
5. Get AI-powered answers based on document content

### Enhanced Research with PDF Context

1. Upload a PDF in the PDF Analysis tab
2. Go back to the Research tab
3. Enable "Use PDF context" checkbox
4. Enter your research question
5. The agents will use your document as additional context

## 🛠️ Technical Stack

| Component | Technology |
|-----------|-----------|
| Agent Orchestration | LangGraph |
| LLM | OpenAI GPT-4o |
| Web Search | Serper API |
| UI Framework | Streamlit |
| PDF Processing | PyPDF |
| Vector Store | FAISS |
| Embeddings | OpenAI Embeddings |

## 📁 Project Structure

```
research-agent/
├── agents/
│   ├── __init__.py
│   ├── searcher.py      # Web search agent
│   ├── summarizer.py    # Content summarization agent
│   ├── critic.py        # Fact-checking agent
│   └── presenter.py     # Output formatting agent
├── workflow.py          # LangGraph orchestration
├── pdf_processor.py     # PDF handling and Q&A
├── app.py              # Streamlit application
├── requirements.txt     # Python dependencies
├── .env.example        # Environment template
└── README.md           # This file
```

## 🔧 Configuration Options

### Model Selection
Choose from different OpenAI models in the sidebar:
- `gpt-4o` (recommended) - Most capable
- `gpt-4-turbo` - Fast and powerful
- `gpt-3.5-turbo` - Cost-effective

### Temperature
Adjust in `.env` file (0.0 - 1.0):
- Lower values (0.3): More focused and deterministic
- Higher values (0.7): More creative and diverse

## 🎯 Use Cases

1. **Academic Research**: Gather and synthesize information on complex topics
2. **Market Research**: Analyze trends and compile reports
3. **Technical Documentation**: Research technical concepts with verification
4. **Document Analysis**: Extract insights from PDFs and related web content
5. **Fact-Checking**: Verify claims with AI-powered analysis

## 🔍 How It Works

### Agent Workflow

1. **Searcher Agent**
   - Refines user query using LLM
   - Performs web search via Serper API
   - Returns top relevant results

2. **Summarizer Agent**
   - Analyzes search results
   - Synthesizes information
   - Creates coherent narrative with citations

3. **Critic Agent**
   - Reviews summary for accuracy
   - Checks source alignment
   - Assigns confidence score
   - Flags potential issues

4. **Presenter Agent**
   - Formats final output
   - Adds structure and clarity
   - Includes sources and references
   - Ensures professional presentation

## 🚧 Limitations

- Relies on external APIs (rate limits apply)
- Quality depends on search result relevance
- PDF processing limited by file size and format
- Confidence scores are estimates, not guarantees

## 🔜 Future Enhancements

- [ ] Support for multiple LLM providers (AWS Bedrock, Anthropic)
- [ ] Advanced citation management
- [ ] Export to multiple formats (PDF, DOCX, Markdown)
- [ ] Conversation memory and follow-up questions
- [ ] Multi-language support
- [ ] Custom agent configuration
- [ ] Collaborative research sessions

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Built with [LangGraph](https://github.com/langchain-ai/langgraph)
- Powered by [OpenAI](https://openai.com)
- Search via [Serper](https://serper.dev)
- UI with [Streamlit](https://streamlit.io)

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

**⭐ If you find this project helpful, please consider giving it a star!**
