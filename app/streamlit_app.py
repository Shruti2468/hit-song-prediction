"""Entry point:  streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

st.set_page_config(page_title="Music explorer", page_icon=":material/library_music:", layout="wide")

pages = [
    st.Page("views/explorer.py", title="Song explorer", icon=":material/search:", default=True),
    st.Page("views/analysis.py", title="Dataset analysis", icon=":material/monitoring:"),
    st.Page("views/models.py", title="Models and map", icon=":material/hub:"),
]
st.navigation(pages).run()
