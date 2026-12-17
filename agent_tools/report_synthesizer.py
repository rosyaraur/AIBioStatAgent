''' ============================================================================================
# REPORT SYNTHESIZER & LLM FACTORY SCRIPT
# ==============================================================================================
# This script manages multi-provider LangChain LLM initializations, converts generated 
# visual artifacts into base64 strings, and orchestrates the final clinical narrative synthesis,
# ensuring both plots and the generated data tables are appended.
================================================================================================'''

# -------------------------------------------------------------------------------------------------
# PACKAGE IMPORTS & DESCRIPTIONS
# -------------------------------------------------------------------------------------------------

#Standard Python libraries used for operating system functionality and system-specific parameters.
# Used here for path manipulation and appending the virtual environment site-packages to ensure dependencies load correctly.
import os
import sys

# Standard Python library used for encoding binary data (like images) into printable ASCII characters.
# Used here to embed generated Matplotlib plots directly into the Markdown report.
import base64

# Ensure the correct virtual environment path is accessible # replace with your path while setting 
venv_site_packages = "/Users/umeshrosyara/Documents/GoogleDrive/EasternUniversity/capstone_project/aibioagent/lib/python3.13/site-packages"
if venv_site_packages not in sys.path:
    sys.path.append(venv_site_packages)

# A LangChain wrapper that allows interaction with locally running open-source  LLMs (like Llama 3, Phi, or Mistral) hosted via the Ollama application.
from langchain_ollama import ChatOllama

# 'ChatGoogleGenerativeAI': A LangChain wrapper to interact with Google's Gemini models via the Google GenAI API.
from langchain_google_genai import ChatGoogleGenerativeAI

# 'ChatOpenAI': A LangChain wrapper primarily built for OpenAI, but highly versatile. Used here as a standard interface to connect to DeepSeek models by pointing it at DeepSeek's API endpoint.
from langchain_openai import ChatOpenAI

# 'ChatPromptTemplate', 'SystemMessagePromptTemplate', 'HumanMessagePromptTemplate': LangChain core prompt classes used to structure the instructions passed to the LLM. 
# They allow separating the "persona/instructions" (System) from the "input data" (Human).
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate


# ================================================================================================
''' LLM factory function
This function dynamically instantiates and returns a LangChain chat model based on the user's UI selection (passed via the model_config dictionary).
It routes the request to the correct provider (Ollama, Google, or DeepSeek), sets the specific model name, configures endpoints/API keys,
and enforces a low temperature=0.2 across all models to ensure analytical consistency and reduce hallucinations.
'''

def get_llm(model_config: dict):
    """
    Initializes and returns the specific LLM based on the user's selection in the UI.
    
    Parameters:
        model_config (dict): A dictionary containing 'provider' (e.g., 'ollama', 'google') 
                             and 'model_name' (e.g., 'phi3.5:latest').
    """
    provider = model_config.get("provider")
    model_name = model_config.get("model_name")
    
    if provider == "ollama":
        # Connect to local Ollama instance running on port 11434. Low temperature for analytical consistency.
        return ChatOllama(model=model_name, temperature=0.2, base_url="http://localhost:11434")
    elif provider == "google":
        # Connect to Google Gemini API. Requires GOOGLE_API_KEY in the environment.
        return ChatGoogleGenerativeAI(model=model_name, temperature=0.2)
    elif provider == "deepseek":
        # Connect to DeepSeek utilizing the OpenAI-compatible wrapper. Requires DEEPSEEK_API_KEY.
        return ChatOpenAI(model=model_name, api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com", temperature=0.2)
    else:
        raise ValueError(f"Unsupported model provider: {provider}")
#========================================================================================================

''' Image Encoding Helper Function
 A utility function that checks if an image file (like the generated plots) exists on the disk.
 If found, it reads the binary file and converts it into a base64-encoded UTF-8 string. This is required to embed images directly
 into a self-contained Markdown file without relying on external file links.
'''
def get_base64_image(image_path: str) -> str:
    """
    Reads an image file from disk and encodes it into a base64 string.
    This guarantees flawless rendering when embedded directly into Streamlit/Markdown.
    """
    if image_path and os.path.exists(image_path):
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode("utf-8")
    return ""
#=========================================================================================================

''' LangGraph Execution Node
This is the core function executed by the LangGraph state machine. It takes the global state dictionary as input and performs the following sequence:
LLM Initialization -> Prompt Construction -> LLM Invocation -> Artifact assembly - > Final output and state update

- LLM Initialization: Extracts the model_config from the state and passes it to get_llm to load the selected model.
- Prompt Construction - System Prompt: Defines the persona (Principal Biostatistician) and enforces a strict 4-section report structure
    (Study Overview, Survival Analysis, Empirical Results, Clinical Discussion).
    It explicitly commands the LLM to integrate the RAG methodology context into the analysis rather than just summarizing it.
    Human Prompt: Acts as the data injection template, formatting the placeholders for the QC summary, methodology context, and Cox model stats.
- LLM Invocation: Combines the prompts, injects the corresponding Markdown strings from the state, and calls the LLM to generate the narrative text (draft).

- Artifact Assembly: Retrieves the file paths for the correlation matrix and Kaplan-Meier plots from the state. Passes those paths to the get_base64_image function
    and formats the resulting base64 strings into Markdown image syntax. Retrieves the pre-computed Markdown tables (Cox summary, Correlation Matrix,
     Kaplan-Meier data). Assembles all visual and tabular artifacts into a structured appendix_markdown string.
- Final Output & State Update: Concatenates the LLM-generated narrative and the appendix, writes the complete text to clinical_biostats_report.md in
    the designated run directory, and returns the final file path to update the LangGraph state.

'''
def single_report_node(state: dict) -> dict:
    """
    LangGraph execution node responsible for compiling data quality summaries, RAG context, 
    and statistical outputs into a formal, structured clinical study report.
    """
    print("-> [Report Synthesizer] Drafting final clinical narrative...")
    repo_path = state.get("reports_repo_path", "reports_repository")
    
    # Initialize the specific LLM chosen from the UI configuration dictionary
    llm = get_llm(state.get("model_config", {"provider": "ollama", "model_name": "phi3.5:latest"}))

    # Define the system prompt establishing the expert biostatistician persona and report structure
    system_prompt = """You are a Principal Biostatistician writing a formal, peer-reviewed Clinical Study Report.
Your goal is to synthesize data quality metrics, statistical outputs, and methodological context (RAG) into a comprehensive medical narrative.

STRUCTURE REQUIREMENTS:
# Clinical Biostatistical Report: {focus}

## 1. Study Overview & Data Quality
Summarize the cohort size and note any missing data or outlier issues flagged in the QC summary. Discuss how these data characteristics might influence downstream analysis.

## 2. Survival Analysis & Methodological Framework
Detail the use of the Kaplan-Meier estimator and Cox Proportional Hazards model. Critically integrate the provided METHODOLOGY CONTEXT here. Explain the rationale for these models and reference any clinical standards, literature, or prognostic scoring systems mentioned in the context.

## 3. Empirical Results & Hazard Modeling
Synthesize the hazard ratios (HR), 95% confidence intervals, and p-values from the Cox model summary. Clearly identify which covariates are statistically significant predictors of mortality or survival. Avoid causal claims, focusing strictly on hazard associations.

## 4. Clinical Discussion & Interpretation
This is the most critical section. Extensively contextualize the empirical findings using the provided METHODOLOGY CONTEXT. 
- Discuss how the significant factors from our Cox model align with or diverge from established clinical literature and prognostic scores mentioned in the context.
- Elaborate on the clinical implications of these findings for patient prognosis and care.
- Provide a grounded, insightful conclusion based exclusively on the intersection of our statistical results and the provided clinical context.

CRITICAL RULES:
- Tone: Objective, authoritative, academic.
- RAG Integration: You MUST explicitly discuss and weave the information from the METHODOLOGY CONTEXT into Sections 2 and 4. Do not just summarize the context separately; use it to explain the empirical results.
- Grounding: Never hallucinate numbers not present in the summary tables. Do not invent medical facts outside the provided RAG context.
"""

    # Define the human prompt passing state variables into the template
    human_prompt = """Generate the report using the following inputs:

=== DATA QUALITY SUMMARY ===
{qc_summary}

=== METHODOLOGY CONTEXT (RAG) ===
{methodology}

=== COX MODEL STATISTICAL OUTPUT ===
{stats}
"""

    # Assemble the final prompt using LangChain templates
    prompt = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(system_prompt),
        HumanMessagePromptTemplate.from_template(human_prompt)
    ])

    # Invoke the language model chain to generate the core narrative draft
    chain = prompt | llm
    draft = chain.invoke({
        "focus": state.get("clinical_focus", "Advanced Survival Cohort"),
        "qc_summary": state.get("qc_summary_markdown", "No QC data available."),
        "methodology": state.get("methodology_context", "Standard survival analysis protocols."),
        "stats": state.get("cox_summary_markdown", "No statistical output available.")
    }).content

    # Retrieve and encode generated plot artifacts into base64 strings
    corr_plot_path = state.get("qc_plot_path", os.path.join(repo_path, "clinical_correlation_matrix.png"))
    km_plot_path = state.get("km_plot_path", os.path.join(repo_path, "kaplan_meier_curve.png"))

    corr_b64 = get_base64_image(corr_plot_path)
    km_b64 = get_base64_image(km_plot_path)

    corr_markdown = f"![Clinical Feature Correlation Matrix](data:image/png;base64,{corr_b64})" if corr_b64 else "*Correlation matrix not generated.*"
    km_markdown = f"![Kaplan-Meier Curve](data:image/png;base64,{km_b64})" if km_b64 else "*Kaplan-Meier curve not generated.*"
    
    # Retrieve Markdown Table Data generated in the biostats node
    cox_table_markdown = state.get('cox_summary_markdown', '*Cox Proportional Hazards Model Results not available.*')
    corr_matrix_markdown = state.get('corr_matrix_markdown', '*Correlation Matrix Data not available.*')
    km_data_markdown = state.get('km_data_markdown', '*Kaplan-Meier Data not available.*')

    # Append visual charts and Data Tables to the report body
    appendix_markdown = f"""

---

### Appendix: Clinical Data Summaries

#### Table 1: Cox Proportional Hazards Model Results
{cox_table_markdown}

#### Table 2: Clinical Feature Correlation Matrix
{corr_matrix_markdown}

#### Table 3: Kaplan-Meier Survival Probabilities (Sampled Trace)
{km_data_markdown}

#### Figure 1: Clinical Feature Correlation Matrix
{corr_markdown}

#### Figure 2: Kaplan-Meier Survival Curve
{km_markdown}
"""
    final_report_text = draft + appendix_markdown

    # Save the complete finalized markdown report to disk
    os.makedirs(repo_path, exist_ok=True)
    final_report_path = os.path.join(repo_path, "clinical_biostats_report.md")
    with open(final_report_path, "w") as f:
        f.write(final_report_text)

    return {"final_report_path": final_report_path}
# -------------------------------------------------------------------------
# AI USAGE CITATION
# Tool: Gemini
# Prompt: "Suggest prompt to create markdown report"
# Usage: The markdown reporting template was used.  
# -------------------------------------------------------------------------


