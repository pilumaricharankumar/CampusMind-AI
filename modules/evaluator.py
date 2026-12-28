import re, io
import pandas as pd
from config import *
from modules.rag_pipeline import build_index, answer

def words(s): return set(re.findall(r"[a-z0-9]+",str(s).lower()))

def run(questions,pages,progress):
    rows=[]; total=len(questions)*len(CONFIGS); n=0
    for name,(size,overlap) in CONFIGS.items():
        index,chunks=build_index(pages,size,overlap)
        answer("warm up",index,chunks)
        for _,q in questions.iterrows():
            r=answer(q["question"],index,chunks)
            absent=q["category"]=="absent"
            refused=r["answer"]==NOT_FOUND
            exp=words(q["expected_answer"])
            score=int(refused) if absent else int(not refused and len(exp&words(r["answer"]))/max(len(exp),1)>=0.6)
            expected=str(q["expected_page"]).split(".")[0]
            rows.append({"config":name,**q.to_dict(),"answer":r["answer"],
              "retrieved_pages":", ".join(str(h["page"]) for h in r["hits"]),
              "cited_pages":", ".join(map(str,r["pages"])),"seconds":r["seconds"],"memory_mb":r["memory_mb"],
              "accuracy":score,"hallucinated":int(absent and not refused),
              "citation_correct":None if absent else int(expected in map(str,r["pages"])),"remarks":""})
            n+=1; progress.progress(n/total)
    return pd.DataFrame(rows)

def summary(df):
    g=df.groupby("config")
    return pd.DataFrame({"Accuracy %":g.accuracy.mean()*100,"Avg seconds":g.seconds.mean(),
      "Peak memory MB":g.memory_mb.max(),"Hallucination %":g.hallucinated.mean()*100,
      "Citation correct %":g.citation_correct.mean()*100,
      "Absent rejected %":df[df.category=="absent"].assign(r=lambda d:(d.answer==NOT_FOUND)*100).groupby("config").r.mean()}).round(1)

def to_excel(df):
    b=io.BytesIO()
    with pd.ExcelWriter(b,engine="openpyxl") as w:
        df.to_excel(w,sheet_name="Results",index=False)
        summary(df).to_excel(w,sheet_name="Before vs After")
    return b.getvalue()
