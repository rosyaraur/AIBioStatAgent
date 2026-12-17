''' ============================================================================================
 STREAMLIT CLINICAL AI WEB APPLICATION SCRIPT                                             
 ===============================================================================================
This script serves as the primary frontend and orchestration layer for the AIBioStatAgent.
It provides a Streamlit GUI for data ingestion, model selection, RAG management, 
and initiates the LangGraph node-based autonomous execution pipeline.
============================================================================================='''

# ------------------------------------------
# PACKAGE IMPORTS & DESCRIPTIONS
# ------------------------------------------

# 'os' & 'datetime': Standard Python libraries. Used for path resolution, creating output directories, and time-stamping report runs.
import os
from datetime import datetime

# 'streamlit' (st): The core framework used to build the interactive web dashboard- Handles all UI elements (buttons, sidebars, file uploaders) and reactive state.
import streamlit as st

# 'pandas' (pd): Data manipulation library. Used here for reading uploaded CSVs, fetching SQL tables, and writing them to the standardized workspace.
import pandas as pd

# 'load_dotenv': Utility to securely load environment variables (like SUPABASE_URI) from a .env file.
from dotenv import load_dotenv

# 'TypedDict': Python typing utility used to strictly define the schema of the LangGraph state.
from typing import TypedDict

# 'create_engine': SQLAlchemy function to create a connection pool to a PostgreSQL/Supabase database. Required for pandas.read_sql to execute queries against a live database.
from sqlalchemy import create_engine

# 'StateGraph', 'END': Core LangGraph components. StateGraph manages the flow of data between nodes. END signifies the termination of the pipeline.
from langgraph.graph import StateGraph, END

# Import streamlined execution nodes from the agent tools package
from agent_tools.biostats import biostats_execution_node
from agent_tools.report_synthesizer import single_report_node
from build_rag_db import build_local_database
# --------------------------------------------------------------------------------------------------------------

# Securely load environment variables from the local .env configuration file
load_dotenv()

# 1. Define the Simplified Global State Schema for LangGraph
# This dictionary acts as the shared memory for the AI agent. Every node reads from and writes to this state.
# A SimpleBiostatsState class (inheriting from TypedDict) is defined to structure the global state. This acts as
# the shared memory for the LangGraph agent, storing file paths, model configurations, generated Markdown tables,
# and text retrieved from the RAG system.

class SimpleBiostatsState(TypedDict, total=False):
    dataset_path: str             # Path to the cleaned CSV data
    reports_repo_path: str        # Output directory for plots and the final report
    clinical_focus: str           # The medical context/disease scope provided by the user
    model_config: dict            # Selected LLM provider and model name
    km_plot_path: str             # File path to the generated Kaplan-Meier plot
    cox_summary_markdown: str     # Markdown table of the Cox PH results
    corr_matrix_markdown: str     # Markdown table of the Correlation Matrix
    km_data_markdown: str         # Markdown table of the Kaplan-Meier risk stats
    methodology_context: str      # Text retrieved from the ChromaDB RAG system
    final_report_path: str        # Path to the finalized Markdown report

#--------------------------------------------------------------------------------------
### PAGE layout - Settings 
#---------------------------------------------------------------------------------------
# UI configuration and styling

# Configure Streamlit page layout and metadata settings
st.set_page_config(page_title="AIBioStatAgent", page_icon="🧬", layout="wide")

# Custom CSS for UI tuning - Injects CSS directly into the Streamlit frontend
# Custom CSS is injected to style the application. This includes setting a custom background color, adjusting layout compactness,
# styling the dark sidebar, explicitly overriding text
# colors to ensure visibility (especially inside the file uploader drop zone), and customizing button colors and container borders.

st.markdown("""
<style>
/* App background styling */
.stApp {
    background-color: #c6d2c6;
}

/* Compact layout adjustments */
.block-container {
    padding-top: 5.5rem !important; 
    padding-bottom: 3rem !important;
}
div[data-testid="stVerticalBlock"] {
    gap: 0.3rem !important;
}

/* Dark sidebar styling */
[data-testid="stSidebar"] {
    background-color: #003300;
    color: #333300;
}
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3, [data-testid="stSidebar"] p {
    color: #FFFFFF !important;
}

/* Fix hidden text by explicitly setting color for specific sub-elements, EXCEPT buttons */
[data-testid="stSidebar"] label, 
[data-testid="stSidebar"] .stFileUploader label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] .css-10tr5yj,
[data-testid="stSidebar"] .st-emotion-cache-10tr5yj {
    color: #FFFFFF !important;
    font-size: 1.1rem !important; 
    font-weight: 500 !important;
}

/* Explicitly fix the text color inside the file uploader drop zone using wildcards */
[data-testid="stSidebar"] [data-testid="stFileUploadDropzone"] * {
    color: #1F2937 !important;
}

[data-testid="stSidebar"] .stFileUploader * {
    color: #1F2937 !important;
}

/* Explicitly fix the "Browse files" button text color inside the sidebar uploader */
[data-testid="stSidebar"] .stFileUploader button, 
[data-testid="stSidebar"] .stFileUploader button span {
    color: #1F2937 !important; /* Dark text for visibility */
}

/* Change Primary Button Color (Start Autonomous Analysis & Sidebar Button) */
button[kind="primary"] {
    background-color: #D97706 !important; /* Rich Orange/Rust */
    border-color: #D97706 !important;
    color: white !important;
    font-weight: 600 !important;
}
button[kind="primary"]:hover {
    background-color: #B45309 !important; /* Darker Orange on Hover */
    border-color: #B45309 !important;
}

/* Style the native Streamlit containers to look like clean cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF;
    border-radius: 8px;
    padding: 10px;
    box-shadow: 0 1px 2px rgba(0,0,0,0.03);
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# SIDEBAR: Knowledge Base (RAG) Management Only
# ---------------------------------------------------------
# The sidebar provides an interface for users to upload reference documents (.pdf, .rtf, .txt).
# It displays telemetry regarding the current state of the Knowledge Base (RAG), including the
# number of documents and the timestamp of the last database update.
# A "REBUILD VECTOR DB" button triggers the backend script (build_local_database())
# to process newly uploaded documents and update the ChromaDB.

with st.sidebar:
    st.markdown("### 📚 Knowledge Base (RAG)")
    
    #  margin-bottom to 20px to add space between text and the uploader box
    st.markdown("<p style='color: #FFFFFF; font-size: 0.9rem; font-weight:500; margin-bottom: 20px;'>Upload documents (.pdf, .rtf, .txt)</p>", unsafe_allow_html=True)
    
    # Streamlit file uploader allowing multiple document uploads for the vector DB
    rag_uploads = st.file_uploader("Upload documents", accept_multiple_files=True, key="sidebar_rag", label_visibility="collapsed")
    
    rag_docs_dir = "agent_tools/RAG_docs"
    os.makedirs(rag_docs_dir, exist_ok=True)
    
    # Get current DB creation timestamp based on the chroma_db folder's modified time
    chroma_db_dir = "agent_tools/chroma_db"
    db_timestamp_str = "Not created yet"
    if os.path.exists(chroma_db_dir):
        mtime = os.path.getmtime(chroma_db_dir)
        db_timestamp_str = datetime.fromtimestamp(mtime).strftime('%Y-%m-%d %H:%M:%S')

    # Display telemetry about the current RAG knowledge base
    current_doc_count = len(os.listdir(rag_docs_dir))
    st.markdown(f"<p style='color: #ccFFFF; font-size: 1.5rem; font-weight:600; margin-top:10px; margin-bottom:2px;'>Current Base: {current_doc_count} docs</p>", unsafe_allow_html=True)
    st.markdown(f"<p style='color: #A3E635; font-size: 0.8rem; font-style: italic; margin-top:0px; margin-bottom:15px;'>Last Updated: {db_timestamp_str}</p>", unsafe_allow_html=True)
    
    # Button to trigger the backend ChromaDB rebuild
    if st.button("🔄 REBUILD VECTOR DB", use_container_width=True, type="primary"):
        if rag_uploads:
            # Write uploaded files (stored in memory) to the local disk
            for file in rag_uploads:
                file_path = os.path.join(rag_docs_dir, file.name)
                with open(file_path, "wb") as f:
                    f.write(file.getbuffer())
        with st.spinner("Rebuilding Vector DB..."):
            build_local_database() # Executes the parsing and embedding script
        st.success(f"✅ Vector DB rebuilt successfully at {datetime.now().strftime('%H:%M:%S')}!")

# ---------------------------------------------------------
# MAIN CONTENT AREA: Header
# ---------------------------------------------------------
# The main area is split into two primary cards.
# Card 1 (Data Input): Allows the user to select the data source, either uploading a local CSV file or specifying a PostgreSQL table name to query from Supabase.
# It also allows the user to define the storage destination for the cleaned data and specify the clinical focus of the analysis

# Card 2 (Model Configuration): Provides a dropdown menu for the user to select the desired LLM provider (Local Ollama, Google Gemini, or DeepSeek).
# It includes the master trigger button: "START AUTONOMOUS ANALYSIS".

col_logo, col_title = st.columns([0.08, 0.92], vertical_alignment="center")
with col_logo:
    logo_path = "assets/dashboard.jpeg" # local file for icon 
    if os.path.exists(logo_path):
        st.image(logo_path, width=70) 
with col_title:
    st.markdown("<h1 style='margin: 0; padding: 0; font-size: 2.2rem; color: #111827;'>AIBioStatAgent: Autonomous Agentic RAG Framework for Clinical Data Analysis and Reporting</h1>", unsafe_allow_html=True)

# ---------------------------------------------------------
# MAIN CONTENT AREA: Cards (Using Native st.container)
# ---------------------------------------------------------
st.markdown("<br>", unsafe_allow_html=True)
col_card1, col_card2 = st.columns(2, gap="small")

with col_card1:
    with st.container(border=True):
        st.markdown("#### 1. DATA INPUT, STORAGE & SCOPE")
        
        # Toggle between uploading a local CSV file or querying a remote PostgreSQL database
        data_source_mode = st.radio(
            "Select Data Source", 
            ["📁 Local CSV Upload", "🗄️ PostgreSQL Database Table"], 
            horizontal=True,
            label_visibility="collapsed"
        )
        
        uploaded_file = None
        db_table_name = ""

        if "Local CSV" in data_source_mode:
            uploaded_file = st.file_uploader("UPLOAD CLINICAL DATA", type="csv", label_visibility="collapsed")
            if uploaded_file:
                file_size_kb = round(uploaded_file.size / 1024, 1)
                st.markdown(f"<p style='font-size: 0.8rem; color: #475569; margin-top:-10px;'>✅ <b>{uploaded_file.name}</b> ({file_size_kb}KB)</p>", unsafe_allow_html=True)
        else:
            db_table_name = st.text_input("PostgreSQL Table Name", value="postgres", label_visibility="collapsed")
            st.markdown("<small style='color: #64748B;'>Querying live from Supabase.</small>", unsafe_allow_html=True)
            
        storage_destination = st.selectbox(
            "📁 Storage Target",
            options=["workspace/ (Local Workspace)", "database/ (Database Folder)", "reports_repository/ (Run Repository)"],
            index=0
        )

        clinical_focus = st.text_input("Analysis Scope:", value="Lung cancer cohorts survival analysis")
#--------------------------------------------------------------------------------------------------------------------
with col_card2:
    with st.container(border=True):
        st.markdown("#### 🤖 2. MODEL CONFIGURATION")
        
        # Dictionary mapping UI display names to the specific provider and model requirements
        available_models = {
            "Local: Phi-3.5 (Ollama)": {"provider": "ollama", "model_name": "phi3.5:latest"},
            "Google: Gemini 3.8 Flash": {"provider": "google", "model_name": "gemini-3.8-flash"},
            "Google: Gemini 3.1 Pro Preview": {"provider": "google", "model_name": "gemini-3.1-pro-preview"},
            "DeepSeek: V4 Pro": {"provider": "deepseek", "model_name": "deepseek-reasoner"}
        }

        selected_model_display = st.selectbox(
            "Select LLM Model",
            options=list(available_models.keys()),
            index=0
        )
        model_config = available_models[selected_model_display]

        st.info("🟢 **Model Status:** Active &nbsp; | &nbsp; 📚 **RAG Connection:** Up-to-date")

        # The master trigger for the LangGraph agent pipeline
        initialize_clicked = st.button("🚀 START AUTONOMOUS ANALYSIS", type="primary", use_container_width=True)

# ---------------------------------------------------------
# PIPELINE EXECUTION & RESULTS
# ---------------------------------------------------------
# Pipeline Execution (LangGraph Orchestration)
# When the "START AUTONOMOUS ANALYSIS" button is clicked, the script validates the data source inputs.
# It sets up dynamic, timestamped repository folders for the outputs and extracts/caches the cleaned dataset based on the user's input selections.
# LangGraph Construction: The script builds the StateGraph workflow, defining a linear execution flow: biostats -> reporter -> END.
# Execution and Telemetry: The initial state is populated, and the pipeline is executed (clinical_app.stream). The script provides real-time UI updates (telemetry)
# as each node completes its task. During this execution, a CSS-animated bouncing robot is displayed to indicate processing.
# Results Display: Upon completion, the animated robot is removed, a success message is displayed, and the finalized Markdown report is rendered
# in a scrollable container. The user is also provided with a button to download the report as a .md file

if initialize_clicked:
    # 1. Validation check to ensure the user has provided valid data inputs before execution
    has_valid_source = False
    if "Local CSV" in data_source_mode and uploaded_file is not None:
        has_valid_source = True
    elif "PostgreSQL" in data_source_mode and db_table_name.strip() != "":
        has_valid_source = True

    if not has_valid_source:
        st.error("⚠️ Please provide a valid data source (upload a CSV file or specify a PostgreSQL table name).")
    else:
        run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 2. Establish the table reference name and create a unique directory for this specific run
        if "Local CSV" in data_source_mode:
            dataset_basename = os.path.splitext(uploaded_file.name)[0]
            table_reference = f"clinical_{dataset_basename.strip().lower().replace(' ', '_')}"
        else:
            table_reference = f"clinical_{db_table_name.strip().lower().replace(' ', '_')}"
            
        repo_path = os.path.join("reports_repository", f"{table_reference}_{run_timestamp}")
        os.makedirs(repo_path, exist_ok=True)
        
        # Determine target folder for cleaned dataset storage based on user selection
        if "workspace/" in storage_destination:
            target_folder = "workspace"
        elif "database/" in storage_destination:
            target_folder = "database"
        else:
            target_folder = repo_path # dynamic run folder inside reports_repository
            
        os.makedirs(target_folder, exist_ok=True)
        
        # 3. Read the data (via pandas or sqlalchemy) and save a localized copy for the pipeline to process
        if "Local CSV" in data_source_mode:
            clean_dataset_path = os.path.join(target_folder, f"{table_reference}_clean.csv")
            df = pd.read_csv(uploaded_file)
            df.to_csv(clean_dataset_path, index=False)
        else:
            supabase_uri = os.getenv("SUPABASE_URI")
            if not supabase_uri:
                st.error("❌ SUPABASE_URI is unset in your .env file.")
                st.stop()
                
            engine = create_engine(supabase_uri) # Create database connection pool
            try:
                # Query the remote database and download it into a DataFrame
                df = pd.read_sql(db_table_name.strip(), engine)
                clean_dataset_path = os.path.join(target_folder, f"{table_reference}_clean.csv")
                df.to_csv(clean_dataset_path, index=False) # Cache locally
            except Exception as e:
                st.error(f"❌ Failed to query table '{db_table_name}' from database: {e}")
                st.stop()

        # 4. Construct the LangGraph State Machine Workflow
        workflow = StateGraph(SimpleBiostatsState)
        workflow.add_node("biostats", biostats_execution_node) # Node 1: Stats, Plots, & RAG Retrieval
        workflow.add_node("reporter", single_report_node)      # Node 2: LLM Narrative Synthesis
        
        # Define the strict linear execution flow: Start -> Biostats -> Reporter -> End
        workflow.set_entry_point("biostats")
        workflow.add_edge("biostats", "reporter")
        workflow.add_edge("reporter", END)

        clinical_app = workflow.compile()

        # Populate the initial state dictionary passed into the first node
        initial_state = {
            "dataset_path": clean_dataset_path,  
            "reports_repo_path": repo_path,      
            "clinical_focus": clinical_focus if clinical_focus else "Advanced Cohort Survival Analysis",
            "model_config": model_config  
        }

        st.markdown("### 📡 Pipeline Telemetry")
#---------------------------------------------------------------------------------------------------------------
        
        # --- ANIMATED ROBOT COMPONENT ---
        robot_placeholder = st.empty()
        robot_placeholder.markdown(
            """
            <style>
            @keyframes bounce-robot {
                0%, 100% { transform: translateY(0); }
                50% { transform: translateY(-15px); }
            }
            .animated-robot {
                font-size: 3rem;
                text-align: center;
                animation: bounce-robot 1s infinite ease-in-out;
                margin-bottom: 10px;
            }
            </style>
            <div class="animated-robot">🤖 ⚙️ Model Processing...</div>
            """, 
            unsafe_allow_html=True
        )

        with st.status("Executing Biostatistics and Reporting Pipeline...", expanded=True) as status:
            source_desc = f"CSV File: {uploaded_file.name}" if "Local CSV" in data_source_mode else f"PostgreSQL Table: {db_table_name}"
            st.write(f"⚙️ Source: **{source_desc}** | Model: **{selected_model_display}**")
            status_container = st.empty()
            
            final_state = {}
            # 5. Execute the pipeline and stream outputs to update the UI progressively
            for output in clinical_app.stream(initial_state):
                node_key = list(output.keys())[0]
                final_state.update(output[node_key])
                
                # Provide real-time UI updates as each node finishes
                if node_key == "biostats":
                    status_container.success("✅ Biostatistics completed: Kaplan-Meier and Cox PH models fitted.")
                elif node_key == "reporter":
                    status_container.success("✅ Clinical narrative generated and formatted.")
                
            status.update(label="Pipeline Execution Complete!", state="complete", expanded=False)
            
        # Clear the animated robot once execution is complete
        robot_placeholder.empty()

        st.success(f"🎉 Single clinical report generated successfully. Cleaned dataset stored at `{clean_dataset_path}`.")
        
        # 6. Retrieve and display the finalized Markdown report from disk
        final_report = final_state.get("final_report_path", "")
        if os.path.exists(final_report):
            with open(final_report, "r") as f:
                report_content = f.read()
                
            st.markdown("### 📄 Final Clinical Report")
            # Render the report inside a scrollable container for better UX
            st.markdown(f'<div style="height: 400px; overflow-y: scroll; border: 1px solid #ccc; padding: 10px; border-radius: 5px; background-color: white;">{report_content}</div>', unsafe_allow_html=True)
            
            # Provide a native download button for the generated .md file
            st.download_button(
                label="📥 Download Markdown Report",
                data=report_content,
                file_name=f"clinical_report_{run_timestamp}.md",
                mime="text/markdown"
            )
# -------------------------------------------------------------------------
# AI USAGE CITATION
# Tool: Gemini
# Prompt: "Create dashboard template with two split panels - left and right panels, where files can be manually uploaded"
# Usage: Suggested template was used as start point with additional changes to meet needs of the project  
# -------------------------------------------------------------------------

# -------------------------------------------------------------------------
# AI USAGE CITATION
# Tool: Gemini
# Prompt: "Suggest improvment in dashboard using css styles, the dashboard need to be compact and has two part partition of the UI"
# Usage: Suggested some changes were incorporated into the dashboard. 
# -------------------------------------------------------------------------

# -------------------------------------------------------------------------
# AI USAGE CITATION
# Tool: Gemini
# Prompt: "Provide suggestion for animated robot - make the UI interesting"
# Usage: Suggested some changes were incorporated into the dashboard. 
# -------------------------------------------------------------------------
#
