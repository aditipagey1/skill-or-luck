"""Skill or Luck? -- landing page. Run: streamlit run app/streamlit_app.py"""
import streamlit as st

st.set_page_config(page_title="Skill or Luck?", page_icon="🃏")
st.title("Skill or Luck?")
st.markdown("""
How many poker hands does it take to tell a winning player from a lucky one?

- **Dashboard**: see how win rate, variance and sample size interact.
- **Skill or Luck?**: look at real simulated results and guess whether the player is a long-run winner,
  then compare your guesses with a Bayesian posterior.

Pick a page in the sidebar.
""")
