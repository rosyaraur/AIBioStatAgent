''' ===================================================================================
BIOSTATISTICAL EXECUTION NODE SCRIPT
=======================================================================================
This script loads and preprocesses clinical datasets, queries the local ChromaDB 
vector store for relevant methodological RAG context, generates Kaplan-Meier 
survival curves, fits a Cox Proportional Hazards model, and passes key statistical 
outputs and plot file paths downstream to the report synthesis node.
========================================================================================'''


# ---------------------------------------------------------------------------------------
# PACKAGE IMPORTS & DESCRIPTIONS
# ---------------------------------------------------------------------------------------

# 'os': Standard Python library used for operating system dependent functionality. Used here for directory creation,
# path manipulation, and reading environment variables.
import os

# 'pandas' (pd): The industry standard Python library for data manipulation and analysis.
# Used extensively here to read cleaned CSVs, manipulate columns for survival endpoints,
# compute grouping aggregations for the Kaplan-Meier trace, and format results as Markdown.
import pandas as pd

# 'numpy' (np): The foundational package for scientific computing in Python.
# Used here to select numeric columns, calculate correlation metrics, and define upper triangle masks.
import numpy as np

# 'matplotlib.pyplot' (plt): A low-level graph plotting library in Python.
# Used to instantiate figures, add titles, and save the final analytical plots (KM and Correlation).
import matplotlib.pyplot as plt

# 'seaborn' (sns): A high-level data visualization library built on top of matplotlib.
# Used here to generate the highly readable, annotated correlation heatmap matrix.
import seaborn as sns

# 'lifelines': The premier Python library for survival analysis.
# 'KaplanMeierFitter': Used to estimate and plot non-parametric survival probabilities over time.
# 'CoxPHFitter': Used to fit a semi-parametric Cox Proportional Hazards regression model to assess covariate impact.
from lifelines import KaplanMeierFitter, CoxPHFitter

# 'Chroma': A LangChain vector store wrapper for ChromaDB. 
# Used here to connect to the previously built local database and query it for relevant medical context.
from langchain_chroma import Chroma

# 'HuggingFaceEmbeddings': A LangChain wrapper to use Hugging Face's sentence-transformers models.
# Used here to embed the user's RAG query into the same vector space as the stored documents.
from langchain_huggingface import HuggingFaceEmbeddings

# ==================================================================================================
# Intial setup
# It configures a connection to a local ChromaDB vector database using Hugging Face embeddings to enable RAG functionality.

# Initialize local HuggingFace embedding model for vector similarity search
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
# Connect to the persisted local ChromaDB vector database directory
vectorstore = Chroma(persist_directory="agent_tools/chroma_db", embedding_function=embeddings)
# Configure a retriever to fetch the top 2 most relevant context chunks
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})



def biostats_execution_node(state: dict) -> dict:
    """
    LangGraph execution node that cleans survival data, computes Kaplan-Meier estimates, 
    runs Cox proportional hazards modeling, retrieves RAG methodology guidelines, 
    and saves output visualization artifacts.
    """
    print("-> [Biostatistics Node] Executing survival analysis and fetching context...")
    
    # Establish output repository path for saving plots and reports
    repo_path = state.get("reports_repo_path", "reports_repository")
    os.makedirs(repo_path, exist_ok=True)
    dataset_path = state.get("dataset_path", "")
    
    # 1. Clean and prepare data for survival modeling
    df = pd.read_csv(dataset_path).dropna()
    
    # It generates a correlation matrix heatmap of the numeric variables (using seaborn) and saves it as an image file
    # while simultaneously exporting a Markdown summary table of the correlations.
    # Calculate Correlation Matrix if we have numeric columns
    num_cols = df.select_dtypes(include=[np.number]).columns
    qc_plot_path = os.path.join(repo_path, "clinical_correlation_matrix.png")
    
    corr_matrix_markdown = "*Correlation Matrix Data not available.*"
    if len(num_cols) > 1:
        plt.figure(figsize=(9, 7))
        corr_matrix = df[num_cols].corr()
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", vmax=1, vmin=-1, square=True, linewidths=0.5)
        plt.title('Clinical Feature Correlation Matrix')
        plt.tight_layout()
        plt.savefig(qc_plot_path, dpi=150)
        plt.close()
        
        # Save as Markdown Data Table
        corr_matrix_markdown = corr_matrix.round(3).to_markdown()
    else:
        qc_plot_path = ""
    
    df['event'] = (df['status'] == 1).astype(int)
    df = df.drop(columns=['status'], errors='ignore')
    
    # One-hot encode categorical variables like 'sex' if present in the dataset
    if 'sex' in df.columns:
        df = pd.get_dummies(df, columns=['sex'], drop_first=True)
        for col in df.select_dtypes(include=['bool']).columns:
            df[col] = df[col].astype(int)

    # 2. Generate and save the Kaplan-Meier survival curve plot
    # The script standardizes endpoints (converting 'status' to 'event') 
    # It then fits a Kaplan-Meier model to the data, generating a survival curve plot that is saved to the local directory.
    # It also creates a sampled Markdown table of the survival probabilities.
    km_plot_path = os.path.join(repo_path, "kaplan_meier_curve.png")
    plt.figure(figsize=(9, 5))
    kmf = KaplanMeierFitter()
    kmf.fit(df['time'], event_observed=df['event'], label="Overall Cohort")
    kmf.plot_survival_function(linewidth=2)
    plt.title('Kaplan-Meier Overall Survival Estimate')
    plt.xlabel('Time (Days)')
    plt.ylabel('Survival Probability')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(km_plot_path, dpi=150)
    plt.close()

    # Kaplan-Meier Markdown Data Table (Sampled for brevity)
    km_df = df[['time', 'event']].copy().sort_values(by='time')
    km_stats = []
    n_at_risk = len(km_df)
    for t, group in km_df.groupby('time'):
        d_i = group['event'].sum()
        km_stats.append({'Time (Days)': t, 'N at Risk': n_at_risk, 'Events': d_i})
        n_at_risk -= len(group)
    km_stats_df = pd.DataFrame(km_stats)
    km_stats_df['Survival Prob.'] = (1 - km_stats_df['Events'] / km_stats_df['N at Risk']).cumprod().round(4)
    km_data_markdown = km_stats_df.iloc[::15].to_markdown(index=False)

    # 3. Fit the Cox Proportional Hazards Model with L2 penalization for stability
    # he script fits a Cox Proportional Hazards regression model (using L2 penalization) to assess the impact of clinical covariates.
    # It extracts the hazard ratios, confidence intervals, and p-values into a Markdown table.
    cph = CoxPHFitter(penalizer=0.01)
    cph.fit(df, duration_col='time', event_col='event')
    
    # Extract essential statistical metrics (Hazard Ratios, confidence intervals, and p-values)
    cox_summary_df = cph.summary[['exp(coef)', 'exp(coef) lower 95%', 'exp(coef) upper 95%', 'p']]
    
    # 4. Query the local RAG vector database for methodological context
    # the node queries the local ChromaDB vector database using the user's specific clinical focus to retrieve relevant
    # methodological guidelines and prognostic context. It returns a dictionary containing the file paths to the generated plots,
    # the formatted Markdown tables,and the retrieved context string, passing this state downstream to the report synthesizer node
    print("   -> Querying local RAG database for methodological context...")
    rag_query = f"Survival analysis methodology and prognostic scores for {state.get('clinical_focus', 'lung cancer')}"
    docs = retriever.invoke(rag_query)
    methodology_context = "\n\n".join([doc.page_content for doc in docs])

    # Generate 2D or 3D RAG similarity plot (set dimensions=3 for 3D)
    rag_plot_path = os.path.join(repo_path, "rag_similarity_plot.png")
    rag_plot_path = plot_rag_similarity(
        vectorstore=vectorstore,
        embeddings=embeddings,
        rag_query=rag_query,
        output_path=rag_plot_path,
        top_k=2,
        dimensions=2,  # Switch to 3 for a 3D plot
    )

    return {
        "km_plot_path": km_plot_path,
        "qc_plot_path": qc_plot_path,
        "rag_plot_path": rag_plot_path,
        "cox_summary_markdown": cox_summary_df.to_markdown(),
        "corr_matrix_markdown": corr_matrix_markdown,
        "km_data_markdown": km_data_markdown,
        "methodology_context": methodology_context,
    }

##
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


def plot_rag_similarity(
    vectorstore,
    embeddings,
    rag_query: str,
    output_path: str,
    top_k: int = 2,
    dimensions: int = 2,
) -> str:
    """
    Projects ChromaDB document embeddings and the RAG query into 2D or 3D space
    using PCA, highlighting the top-k most similar chunks with cosine similarity scores.

    Parameters:
        vectorstore: Initialized langchain_chroma.Chroma instance.
        embeddings: Initialized HuggingFaceEmbeddings instance.
        rag_query (str): The query string used for RAG retrieval.
        output_path (str): File path to save the resulting PNG plot.
        top_k (int): Number of top retrieved chunks to highlight (default: 2).
        dimensions (int): 2 for a 2D scatter plot, 3 for a 3D scatter plot.

    Returns:
        str: Path to the saved plot image, or "" if the database is empty.
    """
    # 1. Fetch all stored embeddings and metadata from ChromaDB
    data = vectorstore.get(include=["embeddings", "documents", "metadatas"])
    doc_embeddings = np.array(data["embeddings"])

    if len(doc_embeddings) == 0:
        print("⚠️ ChromaDB is empty. Skipping RAG similarity plot.")
        return ""

    # 2. Embed the query into the same vector space
    query_vec = np.array(embeddings.embed_query(rag_query))

    # 3. Compute cosine similarity between query and all stored chunks
    doc_norms = np.linalg.norm(doc_embeddings, axis=1)
    query_norm = np.linalg.norm(query_vec)
    similarities = np.dot(doc_embeddings, query_vec) / (doc_norms * query_norm + 1e-10)

    # Identify indices of the top-k most similar chunks
    top_k = min(top_k, len(doc_embeddings))
    top_indices = np.argsort(similarities)[::-1][:top_k]

    # 4. Reduce dimensionality (384D -> 2D or 3D) with PCA
    n_components = 3 if dimensions == 3 else 2
    combined_vectors = np.vstack([doc_embeddings, query_vec.reshape(1, -1)])

    if len(combined_vectors) < n_components:
        print("⚠️ Not enough vectors for PCA projection.")
        return ""

    pca = PCA(n_components=n_components)
    reduced = pca.fit_transform(combined_vectors)

    doc_coords = reduced[:-1]
    query_coord = reduced[-1]

    # Separate background chunks from top-k picks
    mask = np.ones(len(doc_coords), dtype=bool)
    mask[top_indices] = False
    bg_coords = doc_coords[mask]
    top_coords = doc_coords[top_indices]

    # 5. Render 2D or 3D Plot
    fig = plt.figure(figsize=(10, 7))

    if n_components == 3:
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(
            bg_coords[:, 0], bg_coords[:, 1], bg_coords[:, 2],
            c="#94A3B8", alpha=0.45, s=35, label="ChromaDB Chunks"
        )
        ax.scatter(
            top_coords[:, 0], top_coords[:, 1], top_coords[:, 2],
            c="#16A34A", edgecolors="black", s=130, depthshade=False,
            label=f"Top {top_k} Retrieved Chunks"
        )
        ax.scatter(
            query_coord[0], query_coord[1], query_coord[2],
            c="#DC2626", marker="*", s=300, edgecolors="black",
            label="RAG Query"
        )

        for rank, idx in enumerate(top_indices, start=1):
            pt = doc_coords[idx]
            sim_score = similarities[idx]
            ax.plot(
                [query_coord[0], pt[0]],
                [query_coord[1], pt[1]],
                [query_coord[2], pt[2]],
                color="#DC2626", linestyle="--", linewidth=1.2, alpha=0.7
            )
            ax.text(
                pt[0], pt[1], pt[2],
                f"  Top {rank} (sim: {sim_score:.2f})",
                fontsize=9, fontweight="bold", color="#14532D"
            )

        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
        ax.set_zlabel(f"PC3 ({pca.explained_variance_ratio_[2]*100:.1f}%)")
        ax.set_title("3D RAG Embedding Space: Query vs. Top Retrieved Chunks", pad=15)

    else:
        ax = fig.add_subplot(111)
        ax.scatter(
            bg_coords[:, 0], bg_coords[:, 1],
            c="#94A3B8", alpha=0.5, s=40, label="ChromaDB Chunks"
        )
        ax.scatter(
            top_coords[:, 0], top_coords[:, 1],
            c="#16A34A", edgecolors="black", s=140, zorder=4,
            label=f"Top {top_k} Retrieved Chunks"
        )
        ax.scatter(
            query_coord[0], query_coord[1],
            c="#DC2626", marker="*", s=320, edgecolors="black", zorder=5,
            label="RAG Query"
        )

        for rank, idx in enumerate(top_indices, start=1):
            pt = doc_coords[idx]
            sim_score = similarities[idx]
            ax.plot(
                [query_coord[0], pt[0]],
                [query_coord[1], pt[1]],
                color="#DC2626", linestyle="--", linewidth=1.2, alpha=0.7, zorder=3
            )
            ax.annotate(
                f"Top {rank} (sim: {sim_score:.2f})",
                (pt[0], pt[1]),
                textcoords="offset points",
                xytext=(8, 6),
                fontsize=9,
                fontweight="bold",
                color="#14532D",
            )

        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
        ax.set_title("2D RAG Embedding Space: Query vs. Top Retrieved Chunks")
        ax.grid(True, alpha=0.3)

    ax.legend(loc="best", frameon=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    return output_path

