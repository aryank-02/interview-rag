import streamlit as st
import requests
import os
import plotly.express as px
import pandas as pd
from sklearn.decomposition import PCA
import numpy as np
import base64

# Configurable API Endpoint
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")

# Page Configuration
st.set_page_config(
    page_title="Neural Archive",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize Session States
if 'dark_mode' not in st.session_state: st.session_state['dark_mode'] = False
if 'history' not in st.session_state: st.session_state['history'] = []
if 'last_form_query' not in st.session_state: st.session_state['last_form_query'] = ""
if 'last_answer' not in st.session_state: st.session_state['last_answer'] = ""
if 'last_context' not in st.session_state: st.session_state['last_context'] = []
if 'last_query_embeddings' not in st.session_state: st.session_state['last_query_embeddings'] = []
if 'last_query_docs' not in st.session_state: st.session_state['last_query_docs'] = []
if 'is_source_mask' not in st.session_state: st.session_state['is_source_mask'] = []
if 'show_map' not in st.session_state: st.session_state['show_map'] = False

# Theme Palette Definitions
if st.session_state['dark_mode']:
    BKG = "#0F172A"
    TEXT = "#F8FAFC"
    CARD = "#1E293B"
    BORDER = "#334155"
    ACCENT = "#818CF8"
else:
    BKG = "#F8FAFC"
    TEXT = "#1E293B"
    CARD = "#FFFFFF"
    BORDER = "#E2E8F0"
    ACCENT = "#6366F1"

# --- ZENITH ABSOLUTE CSS ---
SUN_PATH = "<circle cx='12' cy='12' r='5'/><path d='M12 1v2M12 21v2M4.22 4.22l1.42 1.42M18.36 18.36l1.42 1.42M1 12h2M21 12h2M4.22 19.78l1.42-1.42M18.36 5.64l1.42-1.42'/>"
MOON_PATH = "<path d='M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z'/>"
# Target State Logic: Show what you'll GET when you click
ACTIVE_PATH = SUN_PATH if st.session_state['dark_mode'] else MOON_PATH
ICON_SVG = f'<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="{TEXT}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{ACTIVE_PATH}</svg>'
ICON_B64 = base64.b64encode(ICON_SVG.encode()).decode()

st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;600;800&display=swap');
    
    header[data-testid="stHeader"] {{
        background-color: {BKG} !important;
        border-bottom: 1px solid {BORDER} !important;
        height: 60px !important;
    }}

    /* Global Typography */
    .main, .stApp {{
        background-color: {BKG} !important;
        color: {TEXT} !important;
        font-family: 'Plus Jakarta Sans', sans-serif;
    }}

    /* ZENITH ANCHOR: THEME TOGGLE (HORIZON ALIGNMENT) */
    div.st-key-theme_toggle {{
        position: fixed !important;
        top: 8px !important;
        right: 124px !important;
        z-index: 10000000 !important;
        width: auto !important;
    }}

    div.st-key-theme_toggle button {{
        width: 42px !important;
        height: 42px !important;
        border-radius: 12px !important;
        background-color: {CARD} !important;
        border: 2px solid {BORDER} !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        padding: 0 !important;
        position: relative !important;
        transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05) !important;
    }}

    div.st-key-theme_toggle button:hover {{
        transform: translateY(-1px) !important;
        border-color: {ACCENT} !important;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1) !important;
    }}

    /* SVG ICON INJECTION */
    div.st-key-theme_toggle button * {{
        display: none !important;
    }}

    div.st-key-theme_toggle button::after {{
        content: "";
        width: 24px;
        height: 24px;
        background-image: url('data:image/svg+xml;base64,{ICON_B64}') !important;
        background-size: contain !important;
        background-position: center !important;
        background-repeat: no-repeat !important;
        display: block !important;
        position: absolute !important;
        top: 50% !important;
        left: 50% !important;
        transform: translate(-50%, -50%) !important;
    }}

    /* HAMBURGER SIDEBAR TOGGLE */
    button[data-testid="stExpandSidebarButton"] svg,
    button[data-testid="stExpandSidebarButton"] span,
    div[data-testid="stSidebarCollapseButton"] button svg,
    div[data-testid="stSidebarCollapseButton"] button span {{
        display: none !important;
    }}

    button[data-testid="stExpandSidebarButton"]::after,
    div[data-testid="stSidebarCollapseButton"] button::after {{
        content: "≡" !important;
        font-size: 32px !important;
        color: {TEXT} !important;
        font-weight: 800 !important;
        line-height: 1 !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
    }}

    /* SEARCH & AREA BOXES - ABSOLUTE VOID */
    [data-testid="stTextInputRootElement"], 
    [data-testid="stTextInputRootElement"] > div,
    [data-testid="stTextInputRootElement"] input,
    [data-testid="stTextAreaRootElement"],
    [data-testid="stTextAreaRootElement"] > div,
    [data-testid="stTextAreaRootElement"] textarea {{
        background-color: {"rgba(255,255,255,0.05)" if st.session_state['dark_mode'] else "rgba(0,0,0,0.02)"} !important;
        background: {"rgba(255,255,255,0.05)" if st.session_state['dark_mode'] else "rgba(0,0,0,0.02)"} !important;
        color: {TEXT} !important;
        border: none !important;
        box-shadow: none !important;
    }}
    
    [data-testid="stTextInputRootElement"],
    [data-testid="stTextAreaRootElement"] {{
        border-bottom: 2px solid {BORDER} !important;
        border-radius: 4px 4px 0 0 !important;
    }}

    .stTextInput input {{
        font-size: 32px !important;
        font-weight: 300 !important;
        padding: 20px 15px !important;
        height: auto !important;
        line-height: normal !important;
    }}

    .stTextArea textarea {{
        font-size: 16px !important;
        font-weight: 300 !important;
        padding: 15px !important;
    }}

    .stTextInput input::placeholder,
    .stTextArea textarea::placeholder {{
        color: {"rgba(255,255,255,0.2)" if st.session_state['dark_mode'] else "rgba(0,0,0,0.2)"} !important;
    }}

    /* FILE UPLOADER - TITAN UNIFICATION */
    .stButton > button, [data-testid="stFormSubmitButton"] button, [data-testid="stFileUploader"] button {{
        background-color: {ACCENT} !important;
        color: white !important;
        border: none !important;
        border-radius: 4px !important;
        padding: 10px 20px !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
    }}
    
    .stButton > button:hover, [data-testid="stFormSubmitButton"] button:hover, [data-testid="stFileUploader"] button:hover {{
        opacity: 0.9 !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 4px 12px rgba(99, 102, 241, 0.4) !important;
    }}

    [data-testid="stFileUploader"] section {{
        background-color: {CARD} !important;
        border: 1px dashed {BORDER} !important;
        border-radius: 8px !important;
        color: {TEXT} !important;
        padding: 10px !important;
    }}

    /* FIXED: File Uploader Info Text Visibility */
    [data-testid="stFileUploader"] section div, 
    [data-testid="stFileUploader"] section span,
    [data-testid="stFileUploadDropzone"] div {{
        color: {TEXT} !important;
        opacity: 0.7 !important;
    }}

    [data-testid="stSidebar"] {{
        background-color: {CARD};
        border-right: 1px solid {BORDER};
    }}
    
    .label-caps {{
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.25em;
        text-transform: uppercase;
        color: {ACCENT};
        margin-bottom: 24px;
        display: block;
    }}

    .bento-card {{
        background: {CARD};
        border: 1px solid {BORDER};
        border-radius: 8px;
        padding: 40px;
        margin-bottom: 16px;
    }}
    </style>
""", unsafe_allow_html=True)

# --- THEME CONTROL (ZENITH RENDER) ---
if st.button("🌙" if not st.session_state['dark_mode'] else "☀️", key="theme_toggle"):
    st.session_state['dark_mode'] = not st.session_state['dark_mode']
    st.rerun()

# --- SIDEBAR: TITAN CONTROLS ---
with st.sidebar:
    st.markdown('<div style="height: 40px;"></div>', unsafe_allow_html=True)
    st.markdown('<span class="label-caps">≡ SYNTHESIS HISTORY</span>', unsafe_allow_html=True)
    
    if not st.session_state['history']:
        st.markdown('<p style="color: #64748B; font-size: 12px;">No active history found.</p>', unsafe_allow_html=True)
    else:
        for item in reversed(st.session_state['history'][-10:]):
            if st.button(f"🔍 {item[:25]}...", key=f"hist_{item}", use_container_width=True):
                st.session_state['last_form_query'] = item
                st.rerun()

    st.markdown('<div style="height: 32px;"></div>', unsafe_allow_html=True)
    if st.button("RESET SESSION", use_container_width=True):
        st.session_state['history'] = []
        st.session_state['last_form_query'] = ""
        st.rerun()

# --- MAIN LAYOUT ---
col_left, col_mid, col_right = st.columns([1.2, 0.2, 2.5])

with col_left:
    st.markdown('<div style="height: 100px;"></div>', unsafe_allow_html=True)
    st.markdown('<span class="label-caps">ARCHIVE CORE</span>', unsafe_allow_html=True)
    st.markdown(f"<h1 style='color: {TEXT}'>NEURAL<br>ARCHIVE</h1>", unsafe_allow_html=True)
    st.markdown(f"""
        <p style="color: #64748B; font-weight: 300; line-height: 1.8; margin-top: 32px; font-size: 15px;">
            High-performance RAG platform designed for technical research and interview synthesis.
        </p>
    """, unsafe_allow_html=True)
    
    st.markdown('<div style="height: 64px;"></div>', unsafe_allow_html=True)
    
    st.markdown('<span class="label-caps">DATA INGESTION</span>', unsafe_allow_html=True)
    up_files = st.file_uploader("Index docs", type=["pdf", "txt"], accept_multiple_files=True, label_visibility="collapsed")
    if st.button("INTEGRATE DATA"):
        if up_files:
            with st.spinner("INTEGRATING..."):
                files = [("files", (f.name, f.getvalue())) for f in up_files]
                try:
                    requests.post(f"{BACKEND_URL}/upload", files=files)
                    st.success("SUCCESS.")
                except:
                    st.error("FAILED.")

    st.markdown('<div style="height: 32px;"></div>', unsafe_allow_html=True)
    if st.button("OPEN NEURAL MAP", use_container_width=True):
        st.session_state['show_map'] = True

with col_right:
    st.markdown('<div style="height: 100px;"></div>', unsafe_allow_html=True)
    
    if st.session_state.get('show_map'):
        st.markdown('<span class="label-caps">3D NEIGHBORHOOD VISUALIZER</span>', unsafe_allow_html=True)
        try:
            embeddings = st.session_state.get('last_query_embeddings', [])
            if len(embeddings) > 0:
                embeddings = np.array(embeddings)
                n_samples = len(embeddings)
                is_source = st.session_state.get('is_source_mask', [True] * n_samples)
                
                if n_samples >= 3:
                    pca = PCA(n_components=3)
                    coords = pca.fit_transform(embeddings)
                    df = pd.DataFrame(coords, columns=['x', 'y', 'z'])
                else:
                    padded = np.zeros((n_samples, 3))
                    limit = min(embeddings.shape[1], 3)
                    padded[:, :limit] = embeddings[:, :limit]
                    df = pd.DataFrame(padded, columns=['x', 'y', 'z'])
                
                docs = st.session_state.get('last_query_docs', [])
                df['content'] = [d[:150] + "..." for d in docs[:n_samples]]
                df['type'] = ["PRIMARY SOURCE" if s else "SEMANTIC NEIGHBOR" for s in is_source[:n_samples]]
                df['size'] = [12 if s else 6 for s in is_source[:n_samples]]
                
                fig = px.scatter_3d(df, x='x', y='y', z='z', 
                                    hover_name='content',
                                    color='type',
                                    size='size',
                                    color_discrete_map={
                                        "PRIMARY SOURCE": ACCENT,
                                        "SEMANTIC NEIGHBOR": "#64748B" if st.session_state['dark_mode'] else "#CBD5E1"
                                    },
                                    template='plotly_dark' if st.session_state['dark_mode'] else 'plotly_white')
                
                # Force transparent background and theme-sync colors
                fig.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    scene=dict(
                        xaxis=dict(backgroundcolor='rgba(0,0,0,0)', color=TEXT, gridcolor='rgba(255,255,255,0.05)' if st.session_state['dark_mode'] else 'rgba(0,0,0,0.05)'),
                        yaxis=dict(backgroundcolor='rgba(0,0,0,0)', color=TEXT, gridcolor='rgba(255,255,255,0.05)' if st.session_state['dark_mode'] else 'rgba(0,0,0,0.05)'),
                        zaxis=dict(backgroundcolor='rgba(0,0,0,0)', color=TEXT, gridcolor='rgba(255,255,255,0.05)' if st.session_state['dark_mode'] else 'rgba(0,0,0,0.05)'),
                    ),
                    margin=dict(l=0, r=0, b=0, t=0), 
                    height=500, 
                    showlegend=False
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("AWAITING QUERY DATA FOR NEURAL MAPPING.")
        except Exception as e:
            st.warning(f"Visualizer offline: {str(e)}")
        if st.button("CLOSE MAP"):
            st.session_state['show_map'] = False
            st.rerun()
    
    tab1, tab2 = st.tabs(["RETRIEVAL", "EVALUATION"])
    
    with tab1:
        st.markdown('<div style="height: 32px;"></div>', unsafe_allow_html=True)
        st.markdown('<span class="label-caps">SEARCH ARCHIVE</span>', unsafe_allow_html=True)
        
        with st.form("search_form", border=False):
            query = st.text_input("SEARCH ARCHIVE", value=st.session_state.get('last_form_query', ""), placeholder="Ask the archive...", label_visibility="collapsed")
            submit_search = st.form_submit_button("QUERY ARCHIVE")
            
            if submit_search and query:
                st.session_state['last_form_query'] = query
                with st.spinner("RECOVERING..."):
                    try:
                        res = requests.post(f"{BACKEND_URL}/ask", json={"query": query})
                        if res.status_code == 200:
                            data = res.json()
                            st.session_state['last_answer'] = data.get('answer', "")
                            st.session_state['last_context'] = data.get('context', [])
                            st.session_state['last_query_embeddings'] = data.get('map_embeddings', [])
                            st.session_state['last_query_docs'] = data.get('map_docs', [])
                            st.session_state['is_source_mask'] = data.get('is_source', [])
                            st.rerun()
                        else:
                            st.error(f"NEURAL LINK ERROR: {res.status_code}")
                    except Exception as e:
                        st.error(f"ARCHIVE LINK SEVERED: {str(e)}")
        
        # Persistent Insight Section
        if st.session_state.get('last_answer'):
            st.markdown('<div style="height: 48px;"></div>', unsafe_allow_html=True)
            st.markdown('<span class="label-caps">INSIGHT RECOVERY</span>', unsafe_allow_html=True)
            st.markdown(f"""
                <div class="bento-card" style="border-left: 4px solid {ACCENT};">
                    <div style="font-size: 20px; font-weight: 300; line-height: 1.7; color: {TEXT};">
                        {st.session_state['last_answer'].replace("###", "")}
                    </div>
                </div>
            """, unsafe_allow_html=True)
        elif not st.session_state.get('last_form_query'):
            st.markdown(f'<div style="height: 200px; display: flex; align-items: center; justify-content: center; border: 1px dashed {BORDER}; border-radius: 8px; color: #94A3B8; font-size: 12px; letter-spacing: 0.1em;">AWAITING QUERY INPUT</div>', unsafe_allow_html=True)

    with tab2:
        st.markdown('<div style="height: 32px;"></div>', unsafe_allow_html=True)
        st.markdown('<span class="label-caps">EVALUATION PROMPT</span>', unsafe_allow_html=True)
        p_query = st.text_input("SIM TOPIC", value=query if query else "", placeholder="Topic...", key="eval_topic")
        u_ans = st.text_area("RESPONSE", height=300, placeholder="Type your response...", key="eval_ans")
        
        if st.button("EXECUTE EVAL"):
            if p_query and u_ans:
                with st.spinner("ANALYZING..."):
                    try:
                        res = requests.post(f"{BACKEND_URL}/evaluate", json={"query": p_query, "user_answer": u_ans})
                        st.markdown(f"""
                            <div class="bento-card" style="border-top: 4px solid {ACCENT};">
                                <span class="label-caps">EXPERT FEEDBACK</span>
                                <div style="font-size: 16px; line-height: 1.7; color: {TEXT}; margin-top: 16px;">
                                    {res.json()['feedback'].replace("###", "")}
                                </div>
                            </div>
                        """, unsafe_allow_html=True)
                    except:
                        st.error("SERVICE OFFLINE.")
