# 🧬 AIBioStatAgent
**Autonomous Agentic RAG Framework for Clinical Data Analysis and Reporting**

AIBioStatAgent is an end-to-end, multi-agent AI pipeline designed to automate clinical biostatistics, quality control, and medical report synthesis. Built on **Streamlit** and orchestrated via **LangGraph**, this framework integrates advanced survival analysis (Kaplan-Meier, Cox Proportional Hazards) with Retrieval-Augmented Generation (RAG) to produce peer-reviewed quality clinical narratives.

## ✨ Key Features

*   **Multi-Source Data Ingestion:** Supports local clinical CSV file uploads and live remote querying from PostgreSQL (e.g., Supabase) databases.
*   **Automated Quality Control (QC):** Deterministic evaluation of missingness, 1.5x IQR outlier detection, and automated data cleaning/standardization.
*   **Advanced Biostatistics:** Generates Clinical Correlation Matrix heatmaps, Kaplan-Meier Survival Curves, and fits Cox Proportional Hazards (PH) models using `lifelines`.
*   **Knowledge Base (RAG):** Automatically parses local clinical PDFs (using `PyPDFLoader`), chunks them, and stores dense vector embeddings in a local `ChromaDB` using `HuggingFaceEmbeddings` for methodology grounding.
*   **Multi-Provider LLM Synthesis:** Choose dynamically between local and cloud LLMs to synthesize results into a formal Markdown report:
    *   Local: Phi-3.5 (via Ollama) - Configured for large context (8k tokens) & anti-looping.
    *   Cloud: Google Gemini (3.8 Flash, 3.1 Pro Preview)
    *   Cloud: DeepSeek V4 Pro
*   **Automated Communication:** Extracts an executive summary and dispatches completion notifications to stakeholders via secure SMTP.
*   **Event-Driven Architecture:** Includes an asynchronous PostgreSQL `LISTEN/NOTIFY` script (`pg_listener.py`) to trigger downstream actions based on real-time database events.

## 📂 Project Structure

```text
AIBioStatAgent/
│
├── app.py                                  # Main Streamlit Dashboard & LangGraph Orchestrator
├── build_rag_db.py                         # Standalone script to parse PDFs & build ChromaDB
│
├── agent_tools/
│   ├── biostats.py                         # Stats, Plots, & RAG Retrieval Node
│   ├── clinical_ingestion_qc.py            # Data Cleaning & QC Node
│   ├── report_synthesizer.py               # LLM Narrative Generation Node
│   ├── communication_agent.py              # Email Dispatcher Node
│   ├── RAG_docs/                           # Put source PDF reference documents here
│   └── chroma_db/                          # Automatically generated Vector DB directory
│
├── database/
│   └── pg_listener.py                      # Asynchronous Supabase LISTEN/NOTIFY script
│
├── reports_repository/                     # Generated final Markdown reports and plot images
├── workspace/                              # Cached cleaned CSVs (if selected)
└── .env                                    # Environment variables (Credentials)

```

## 🚀 Setup & Installation

**1. Clone the repository and navigate to the project directory:**

```bash
git clone <repository-url>
cd AIBioStatAgent

```

**2. Create a virtual environment and activate it:**

```bash
python3 -m venv aibioagent
source aibioagent/bin/activate  # On Windows: aibioagent\Scripts\activate

```

**3. Install Dependencies:**
Ensure you have the required packages installed. *(A `requirements.txt` should contain at minimum: `streamlit`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `lifelines`, `langgraph`, `langchain-core`, `langchain-ollama`, `langchain-google-genai`, `langchain-openai`, `langchain-community`, `langchain-chroma`, `langchain-huggingface`, `pypdf`, `sqlalchemy`, `psycopg2`, `python-dotenv`)*

```bash
pip install -r requirements.txt

```

**4. Configure Environment Variables:**
Create a `.env` file in the root directory and add the following keys:

```env
# Database
SUPABASE_URI=postgresql://user:password@host:port/dbname

# LLM Providers (If using cloud models)
GOOGLE_API_KEY=your_google_gemini_api_key
DEEPSEEK_API_KEY=your_deepseek_api_key

# Email Dispatcher (Optional)
SENDER_EMAIL=your_email@gmail.com
SENDER_PASSWORD=your_app_specific_password
RECIPIENT_EMAIL=pi_email@example.com

```

**5. (Optional) Run local models:**
If using the local Ollama provider, ensure [Ollama](https://ollama.com/) is running locally and you have pulled the `phi3.5` model:

```bash
ollama run phi3.5

```

## 🖥️ Usage

**1. Build the RAG Knowledge Base:**
Place your reference PDF documents into `agent_tools/RAG_docs/`. You can build the database from the Streamlit UI sidebar, or run it manually:

```bash
python build_rag_db.py

```

**2. Start the Streamlit Dashboard:**

```bash
streamlit run app.py

```

This will launch the Web UI on `http://localhost:8501`.

* Select your data source (CSV or Postgres).
* Select your desired LLM.
* Click **Start Autonomous Analysis**.

**3. Run the Database Listener (Optional):**
To listen for asynchronous events in your Supabase database:

```bash
python database/pg_listener.py

```

## 📊 Outputs

Upon a successful run, the application will generate a timestamped folder inside `reports_repository/` containing:

* `clinical_biostats_report.md` (The final synthesized LLM report)
* `kaplan_meier_curve.png`
* `clinical_correlation_matrix.png`
* A cached `*_clean.csv` of the processed cohort data.

```eof

