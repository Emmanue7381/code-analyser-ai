import os
import streamlit as st
from dotenv import load_dotenv
from typing import TypedDict, Annotated
from operator import add

from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END


st.set_page_config(
    page_title="CodeLens AI",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed"
)


if "conversation" not in st.session_state:
    st.session_state.conversation = []
if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "System"
if "auto_rerun" not in st.session_state:
    st.session_state.auto_rerun = False


load_dotenv(".env")
load_dotenv("goq.env")
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    try:
        api_key = st.secrets.get("GROQ_API_KEY")
    except (FileNotFoundError, KeyError):
        api_key = None

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    api_key=api_key
) if api_key else None




class CodeState(TypedDict):
    query: str
    context: str
    messages: list
    response: str




def analyze_code_context(query: str) -> str:
    """Analyze code and provide context."""

    return f"Analyzing the following code snippet:\n\n{query}"




def get_code_analysis_guidance(query: str) -> str:
    """Get guidance on how to analyze code properly."""

    return f"""
Analyze the following code carefully.

Check for:
- Syntax errors
- Logical errors
- Runtime errors
- Incorrect imports
- Incorrect variable usage
- Possible improvements
- Code quality
- Performance issues

Code:
{query}
"""



def create_prompt_node(state: CodeState) -> CodeState:
    """Create a structured prompt with the code snippet."""

    query = state["query"]

    context = analyze_code_context(query)

    prompt = f"""
You are a professional code analysis assistant.

Context:
{context}

Task:
- Analyze the code snippet.
- Identify potential issues or bugs.
- Suggest improvements or optimizations.
- Explain the errors clearly.
- Provide corrected code when necessary.
- Explain the reasoning step by step.

User Code:
{query}
"""

    return {
        **state,
        "context": context,
        "messages": [HumanMessage(content=prompt)],
        "response": ""
    }




def generate_response_node(state: CodeState) -> CodeState:
    """Generate response using the LLM."""

    if llm is None:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to your environment before analyzing code.")

    agent = create_agent(
        model=llm,
        tools=[]
    )

    response = agent.invoke({
        "messages": state["messages"]
    })

    if response and "messages" in response:
        bot_message = response["messages"][-1]
        response_text = bot_message.content
    else:
        response_text = str(response)

    return {
        **state,
        "response": response_text
    }




def build_code_graph():

    graph = StateGraph(CodeState)

    graph.add_node(
        "create_prompt",
        create_prompt_node
    )

    graph.add_node(
        "generate_response",
        generate_response_node
    )

    graph.add_edge(
        START,
        "create_prompt"
    )

    graph.add_edge(
        "create_prompt",
        "generate_response"
    )

    graph.add_edge(
        "generate_response",
        END
    )

    return graph.compile()


code_workflow = build_code_graph()

if st.session_state.auto_rerun:
    @st.fragment(run_every="30s")
    def refresh_app():
        st.empty()

    refresh_app()

theme_mode = st.session_state.theme_mode
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --ink: #12121a;
        --muted: #5f6474;
        --line: #e6e5ef;
        --violet: #7c2cf2;
        --blue: #315cf5;
        --soft-violet: #f3edff;
    }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp {
        color: var(--ink);
        background: radial-gradient(circle at 78% 8%, #eaf3ff 0, #f8f7ff 28%, #ffffff 62%);
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stToolbar"] { visibility: hidden; }
    .block-container { max-width: 1180px; padding: 1rem 2rem 4rem; }
    .brandbar {
        display: flex; align-items: center; justify-content: space-between;
        padding: .55rem 0 1.2rem; border-bottom: 1px solid rgba(230,229,239,.85);
    }
    .brand { display: flex; align-items: center; gap: .7rem; font: 700 1.1rem 'Space Grotesk', sans-serif; }
    .brand-mark {
        display: grid; place-items: center; width: 34px; height: 34px; color: white;
        border-radius: 11px; background: linear-gradient(135deg, #a128f5, #315cf5); box-shadow: 0 8px 20px #7945ed33;
    }
    .nav { display: flex; align-items: center; gap: 1.8rem; color: #555b6c; font-size: .92rem; }
    .nav-active { padding: .7rem 1rem; color: #7523df; background: #f0e7ff; border-radius: 10px; }
    .hero { text-align: center; padding: 3.6rem 1rem 2.6rem; }
    .eyebrow {
        display: inline-block; padding: .55rem .95rem; border: 1px solid #dfcaff; border-radius: 999px;
        color: #6e26db; background: #fcfaff; font-size: .9rem;
    }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; letter-spacing: 0 !important; }
    .hero h1 { max-width: 780px; margin: 1.4rem auto .8rem; font-size: clamp(2.7rem, 6vw, 5.3rem); line-height: .99; }
    .gradient-text { background: linear-gradient(100deg, #7d18f2, #385df5 55%, #d01991); -webkit-background-clip: text; background-clip: text; color: transparent; }
    .hero p { max-width: 650px; margin: 0 auto; color: #566077; font-size: 1.12rem; line-height: 1.65; }
    .section-label { margin: 1.4rem 0 .6rem; color: #85899a; font-size: .74rem; font-weight: 700; letter-spacing: .13em; text-transform: uppercase; }
    .panel { padding: 1.25rem; border: 1px solid var(--line); border-radius: 16px; background: rgba(255,255,255,.8); box-shadow: 0 18px 55px rgba(73,55,130,.07); }
    .panel-title { display: flex; justify-content: space-between; align-items: center; margin-bottom: .75rem; font: 600 1.05rem 'Space Grotesk', sans-serif; }
    textarea { border-radius: 12px !important; border-color: #dcd9e9 !important; background: #fbfbfe !important; font-family: 'DM Mono', monospace !important; }
    .stButton > button { border: 0; border-radius: 10px; color: white; background: linear-gradient(100deg, #9b20ee, #315cf5); font-weight: 700; box-shadow: 0 8px 18px #6339dd2e; }
    .stButton > button:hover { border: 0; color: white; filter: brightness(1.06); }
    .result-card { padding: 1.35rem; border-left: 4px solid #7e32ef; border-radius: 0 14px 14px 0; background: #fff; box-shadow: 0 12px 38px rgba(73,55,130,.08); }
    @media (max-width: 700px) { .block-container { padding: .6rem 1rem 3rem; } .nav { gap: .5rem; } .nav span:not(.nav-active) { display: none; } .hero { padding: 2.5rem .3rem 1.5rem; } }
    </style>
    """,
    unsafe_allow_html=True
)

if theme_mode == "Dark":
    st.markdown(
        """
        <style>
        .stApp, [data-testid="stAppViewContainer"] { background: radial-gradient(circle at 78% 8%, #242044 0, #151522 34%, #101017 72%) !important; color: #f5f3ff; }
        .brandbar { border-color: #373448; }
        .panel, .result-card { background: #1b1a27 !important; border-color: #39364d; color: #f5f3ff; }
        .hero p, .nav, .section-label, .panel-title span:last-child { color: #b7b3c8 !important; }
        textarea { background: #11111a !important; color: #eeeaff !important; border-color: #45405b !important; }
        </style>
        """,
        unsafe_allow_html=True
    )
elif theme_mode == "System":
    st.markdown(
        """
        <style>
        @media (prefers-color-scheme: dark) {
          .stApp, [data-testid="stAppViewContainer"] { background: radial-gradient(circle at 78% 8%, #242044 0, #151522 34%, #101017 72%) !important; color: #f5f3ff; }
          .brandbar { border-color: #373448; }
          .panel, .result-card { background: #1b1a27 !important; border-color: #39364d; color: #f5f3ff; }
          .hero p, .nav, .section-label, .panel-title span:last-child { color: #b7b3c8 !important; }
          textarea { background: #11111a !important; color: #eeeaff !important; border-color: #45405b !important; }
        }
        </style>
        """,
        unsafe_allow_html=True
    )

header_brand, header_view, header_settings = st.columns([5, 1.2, 1.2])
with header_brand:
    st.markdown('<div class="brandbar"><div class="brand"><span class="brand-mark">✦</span> CodeLens AI</div></div>', unsafe_allow_html=True)
with header_settings:
    with st.popover("Settings", use_container_width=True):
        st.markdown("#### Appearance & behavior")
        st.selectbox("Theme mode", ["Light", "Dark", "System"], key="theme_mode")
        st.toggle("Auto-rerun every 30 seconds", key="auto_rerun")
        if st.button("Rerun now", use_container_width=True):
            st.rerun()
        if st.button("Clear cache", use_container_width=True):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.session_state.conversation = []
            st.rerun()



if "conversation" not in st.session_state:
    st.session_state.conversation = []



if not st.session_state.conversation:
    st.markdown(
        """
        <div class="hero">
          <span class="eyebrow">✧ Your intelligent code review partner</span>
          <h1>Make your code <span class="gradient-text">clearer, faster</span></h1>
          <p>Paste a snippet and get thoughtful feedback on bugs, quality, performance, and the next best improvement.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

st.markdown('<div class="section-label">Workspace</div>', unsafe_allow_html=True)
st.markdown('<div class="panel-title"><span>Bring your code to life</span><span style="color:#85899a;font-size:.82rem;font-weight:400">code analysis</span></div>', unsafe_allow_html=True)
user_code = st.text_area(
    "Code input",
    height=270,
    placeholder="Paste your code here...",
    label_visibility="collapsed"
)




if st.button("Analyze code  →", use_container_width=True) and user_code.strip():

    try:

        with st.spinner("Analyzing code..."):

            initial_state = {
                "query": user_code,
                "context": "",
                "messages": [],
                "response": ""
            }

            result = code_workflow.invoke(initial_state)

            bot_response_text = result.get(
                "response",
                "No response generated."
            )

            st.session_state.conversation.append(
                {
                    "user": user_code,
                    "bot": bot_response_text
                }
            )

        st.markdown('<div class="section-label">Latest review</div>', unsafe_allow_html=True)
        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.markdown(bot_response_text)
        st.markdown('</div>', unsafe_allow_html=True)

        with st.expander("View submitted code"):
            st.code(user_code, language="python")

        with st.expander("Context Used"):
            st.text(
                result.get(
                    "context",
                    "No context found."
                )
            )

    except Exception as e:

        st.error(f"Error: {str(e)}")

        import traceback

        st.error(
            traceback.format_exc()
        )




if st.session_state.conversation:

    st.divider()

    st.subheader("Conversation History")

    for turn in st.session_state.conversation:

        st.markdown("**You:**")

        st.code(
            turn["user"],
            language="python"
        )

        st.markdown("**Assistant Analysis:**")

        st.markdown(
            turn["bot"]
        )

        st.divider()