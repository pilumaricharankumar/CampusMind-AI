import re, time, threading, functools
import numpy as np, faiss, fitz, ollama, psutil
from config import *

@functools.lru_cache(maxsize=1)
def embedder():
    from sentence_transformers import SentenceTransformer
    try:
        return SentenceTransformer(EMBED, device="cpu", local_files_only=True)
    except Exception:
        raise RuntimeError("Embedding model missing. Run setup.bat once with internet.")

def read_pdf(data):
    with fitz.open(stream=data, filetype="pdf") as d:
        pages=[p.get_text() for p in d]
    if len(pages)<40: raise ValueError(f"Need at least 40 pages, got {len(pages)}.")
    if not any(t.strip() for t in pages): raise ValueError("No text found (scanned PDF).")
    return pages

def build_index(pages,size,overlap):
    chunks=[]
    for n,text in enumerate(pages,1):
        text=" ".join(text.split())
        for i in range(0,len(text),size-overlap):
            chunks.append({"page":n,"text":text[i:i+size]})
            if i+size>=len(text): break
    v=embedder().encode([c["text"] for c in chunks],normalize_embeddings=True,batch_size=16)
    index=faiss.IndexFlatIP(v.shape[1]); index.add(np.asarray(v,dtype="float32"))
    return index,chunks

ABBR={"rag":"retrieval augmented generation","cgpa":"cumulative grade point average",
      "ml":"machine learning","ai":"artificial intelligence","pdf":"portable document format",
      "api":"application programming interface"}
STOP=set("a an the is are was were be of in on to for and or with what who whom which when where why how "
         "does do did can it its this that these those me about tell explain define give".split())

def terms(text):
    # lowercase words without filler; drop a plural "s" so "authors" matches "author"
    return {w[:-1] if len(w)>3 and w.endswith("s") and not w.endswith("ss") else w
            for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?",text.lower()) if w not in STOP}

def expand(q):
    extra=[ABBR[w] for w in re.findall(r"[a-z]+",q.lower()) if w in ABBR]
    return f"{q} ({'; '.join(extra)})" if extra else q

def retrieve(q,index,chunks):
    v=embedder().encode([expand(q)],normalize_embeddings=True)
    s,ids=index.search(np.asarray(v,dtype="float32"),len(chunks))
    bags=[terms(c["text"]) for c in chunks]
    def found(t,bag):  # the short form or its full form both count
        return t in bag or (t in ABBR and terms(ABBR[t])<=bag)
    query=terms(q)
    # rare words weigh more; a word absent from the document weighs most
    weight={t:np.log(1+len(chunks)/(1+sum(found(t,b) for b in bags))) for t in query}
    total=sum(weight.values()) or 1
    hits=[dict(chunks[i],score=float(x),keyword=float(sum(w for t,w in weight.items() if found(t,bags[i]))/total))
          for x,i in zip(s[0],ids[0]) if i>=0]
    hits.sort(key=lambda h:(1-KEYWORD_WEIGHT)*h["score"]+KEYWORD_WEIGHT*h["keyword"],reverse=True)
    return hits[:TOP_K]

def ask_model(q,hits):
    context="\n\n".join(f"[Page {h['page']}] {h['text']}" for h in hits)
    system=("Answer only from the context, never from your own knowledge. "
            "For a definition question, write 3 to 5 sentences: definition, how it works and one use, "
            "leaving out any part the context does not cover. For a factual question, answer briefly. "
            f"If the context does not contain the answer, reply exactly: {NOT_FOUND}")
    out=ollama.chat(model=LLM,options=OPTIONS,messages=[
        {"role":"system","content":system},
        {"role":"user","content":f"Context:\n{context}\n\nQuestion: {expand(q)}"}])
    text=re.sub(r"\s*\[Page \d+\]","",out["message"]["content"]).strip()
    return NOT_FOUND if not text or "not found in the provided document" in text.lower() else text

def cite(q,text,hits):
    # compare the answer's own words (not the question's) with each retrieved chunk
    words=terms(text)-terms(expand(q)) or terms(text)
    cover=[len(words&terms(h["text"]))/max(len(words),1) for h in hits]
    best=max(cover)
    if best>=MIN_SUPPORT:
        pages=sorted({h["page"] for h,c in zip(hits,cover) if c>=max(MIN_SUPPORT,best-0.1)})
        return pages,"Citation matched to page text"
    page=hits[cover.index(best)]["page"]
    return [page],f"Citation: Page {page} (retrieved)"

def memory_mb():
    total=0
    me=psutil.Process().pid
    for p in psutil.process_iter(["pid","name","memory_info"]):
        if (p.info["pid"]==me or "ollama" in (p.info["name"] or "").lower() or "llama" in (p.info["name"] or "").lower()) and p.info["memory_info"]:
            total+=p.info["memory_info"].rss
    return total/1024**2

def model_ready():
    try:
        return any(m.model==LLM for m in ollama.list().models)
    except Exception:
        return False

def answer(q,index,chunks):
    start=time.time(); peak=[memory_mb()]; done=threading.Event()
    def watch():
        while not done.wait(0.3): peak[0]=max(peak[0],memory_mb())
    t=threading.Thread(target=watch); t.start()
    try:
        hits=retrieve(q,index,chunks); pages=[]; text=NOT_FOUND; status="Refused"
        if any(h["score"]>=MIN_SCORE or h["keyword"]>=MIN_KEYWORD for h in hits):
            text=ask_model(q,hits)
            # small models sometimes miss a fact among 3 chunks: retry once on the full keyword match
            if text==NOT_FOUND and hits[0]["keyword"]>=0.99:
                text=ask_model(q,hits[:1])
                if text!=NOT_FOUND: hits_used=hits[:1]
                else: hits_used=hits
            else: hits_used=hits
            if text!=NOT_FOUND: pages,status=cite(q,text,hits_used)
    finally:
        done.set(); t.join()
    return {"answer":text,"pages":pages,"hits":hits,"status":status,
            "seconds":round(time.time()-start,2),"memory_mb":round(max(peak[0],memory_mb()))}
