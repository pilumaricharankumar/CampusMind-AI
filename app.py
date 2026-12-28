import pandas as pd, streamlit as st, psutil
from config import *
from modules import rag_pipeline as rag, evaluator as ev

st.set_page_config(page_title="CampusMind AI",layout="wide")
st.title("CampusMind AI")
ss=st.session_state; ss.setdefault("chat",[])
ready=rag.model_ready()
st.sidebar.write("Local model ready" if ready else "Start Ollama and pull "+LLM)
up=st.sidebar.file_uploader("Academic PDF (40+ pages)",type="pdf")
page=st.sidebar.radio("Page",["AI Assistant","Document Explorer","Model Evaluation","System Monitoring"])

@st.cache_resource(show_spinner="Indexing document...",max_entries=1)
def load(data):
    pages=rag.read_pdf(data)
    return pages,*rag.build_index(pages,*CONFIGS["Improved"])

if not up: st.info("Upload a PDF to begin."); st.stop()
try: pages,index,chunks=load(up.getvalue())
except Exception as e: st.error(str(e)); st.stop()
if ss.get("doc")!=up.file_id:
    ss.doc=up.file_id; ss.chat=[]; ss.pop("results",None)
a,b,c=st.columns(3)
a.metric("Pages",len(pages)); b.metric("Chunks",len(chunks)); box=c.empty(); box.metric("Questions answered",len(ss.chat))

if page=="AI Assistant":
    q=st.chat_input("Ask about the document",disabled=not ready)
    if q:
        try: ss.chat.append({"question":q,**rag.answer(q,index,chunks)})
        except Exception as e: st.error(f"Model error: {e}")
        box.metric("Questions answered",len(ss.chat))  # redraw after the new answer
    for m in ss.chat:
        st.chat_message("user").write(m["question"])
        with st.chat_message("assistant"):
            st.write(m["answer"])
            st.caption(f"{m['status']}. {m['seconds']} s. Cited pages: {m['pages'] or 'none'}")
            for h in m["hits"]:
                with st.expander(f"Retrieved page {h['page']} (similarity {h['score']:.2f}, not accuracy)"): st.text(h["text"])
    if ss.chat:
        st.download_button("Download chat",pd.DataFrame(ss.chat).drop(columns="hits").to_csv(index=False),"chat.csv")
        if st.button("Clear chat"): ss.chat=[]; st.rerun()
elif page=="Document Explorer":
    term=st.text_input("Search the document")
    if term:
        for n,t in enumerate(pages,1):
            if term.lower() in t.lower():
                with st.expander(f"Page {n}"): st.text(t)
    else:
        n=st.number_input("Page",1,len(pages),1); st.text(pages[n-1])
elif page=="Model Evaluation":
    st.caption("Edit data/questions.csv first. Pages are PDF page numbers. Scores are preliminary: check every row.")
    qs=pd.read_csv("data/questions.csv").fillna("")
    st.dataframe(qs)
    counts=qs.category.value_counts().to_dict()
    ok=counts=={"easy":10,"hard":10,"absent":5} and (qs.question.str.strip()!="").all()
    if not ok: st.warning("Need 10 easy, 10 hard and 5 absent questions, all filled in.")
    if st.button("Run both configurations",disabled=not (ok and ready)):
        ss.results=ev.run(qs,pages,st.progress(0.0))
    if "results" in ss:
        df=st.data_editor(ss.results,key="review")
        df.to_csv("reports/results.csv",index=False)
        s=ev.summary(df); st.subheader("Before vs after"); st.dataframe(s)
        st.bar_chart(s[["Accuracy %","Hallucination %","Citation correct %"]].T,stack=False)
        st.download_button("Download Excel",ev.to_excel(df),"evaluation.xlsx")
else:
    st.metric("App + Ollama memory (MB)",round(rag.memory_mb()))
    st.metric("System RAM used %",psutil.virtual_memory().percent)
    st.metric("CPU %",psutil.cpu_percent(interval=1))
