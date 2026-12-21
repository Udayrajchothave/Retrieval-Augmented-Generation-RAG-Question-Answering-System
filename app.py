"""Streamlit entry point. Run with python -m streamlit run app.py."""

import os

import streamlit as st

import providers
import rag

st.set_page_config(
    page_title="Strata · Document intelligence", page_icon="◈", layout="wide"
)


@st.cache_resource
def storage():
    return rag.connect()


storage()
ss = st.session_state
for key, default in {
    "history": [],
    "parts": [],
    "file_id": None,
    "filename": "",
    "revision": 0,
}.items():
    ss.setdefault(key, default)
st.markdown(
    """<style>
.block-container{max-width:1440px;padding-top:3.4rem}
[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{border-right:1px solid #353445}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:18px}
[data-testid="stMetricValue"]{font-size:1.8rem}
.hero{padding:24px 28px;background:radial-gradient(ellipse at 90% 135%,#24575a55,transparent 60%),linear-gradient(120deg,#262039,#191b28);border:1px solid #453963;border-radius:18px;margin-bottom:12px}
.eyebrow{letter-spacing:2px;font-size:11px;color:#bba3ff;font-weight:650}
.hero h2{font-size:clamp(22px,3vw,34px);letter-spacing:-1.1px;padding:8px 0}
.sub{font-size:14px;color:#c2bfd4}
.brand{font-size:28px;font-weight:700;letter-spacing:-1px;margin-bottom:12px}
.brand span{color:#b89aff}
.toks{background:#393948;border-radius:5px;height:8px;overflow:hidden;display:flex;margin-bottom:16px}
</style>""",
    unsafe_allow_html=True,
)


def reset():
    ss.history = []
    ss.parts = []
    ss.file_id = None
    ss.filename = ""
    ss.revision += 1
    ss.pop("last", None)


def parse(name, raw):
    ss.parts = []
    ss.filename = name
    try:
        ss.parts = rag.chunks(name, raw)
        ss.error = ""
    except rag.DocumentError as exc:
        ss.error = str(exc)


def credential(provider):
    name = provider.upper() + "_API_KEY"
    saved = os.getenv(name, "")
    if not saved:
        try:
            saved = st.secrets.get(name, "")
        except FileNotFoundError:
            saved = ""
    typed = st.text_input(
        f"{provider} API key",
        type="password",
        key="secret_" + provider,
        placeholder="Using saved key" if saved else "Paste key and press Enter",
    )
    return typed.strip() or str(saved).strip()


with st.sidebar:
    st.markdown(
        '<div class="brand"><span>◈</span> Strata</div>', unsafe_allow_html=True
    )
    mode = st.radio("Workspace", ["AI answers", "File search"], horizontal=True)
    ai = mode == "AI answers"
    if ai:
        provider = st.selectbox("LLM provider", list(providers.MODELS))
        mode_key = "model_" + provider
        model = providers.MODELS[provider]
        key = ""
        if provider != "Ollama":
            key = credential(provider)
            model = st.text_input("Model ID", value=model, key=mode_key).strip()
        choice = st.selectbox(
            "Embeddings",
            ["Automatic", "Local", "Gemini", "OpenAI", "Ollama"],
            help="Automatic uses the selected provider, or local BGE for Groq. Keep one embedder selected to reuse the same index.",
        )
        source = (
            ("Local" if provider == "Groq" else provider)
            if choice == "Automatic"
            else choice
        )
        other = (
            credential(source)
            if source != provider and source in providers.BASE
            else ""
        )
        cfg = providers.Config(provider, model, source, key, other)
        embed_ready = source not in providers.BASE or bool(
            key if source == provider else other
        )
        chat_ready = bool(model and (provider == "Ollama" or key))
        if "Ollama" in (provider, source):
            missing = rag.missing_models()
            if source == "Ollama":
                embed_ready = missing is not None and rag.EMBED not in missing
            if provider == "Ollama":
                chat_ready = missing is not None and rag.LLM not in missing
            if missing is None:
                st.warning("Start Ollama or select a different provider and embedder.")
            else:
                for m in missing:
                    if (m == rag.EMBED and source == "Ollama") or (
                        m == rag.LLM and provider == "Ollama"
                    ):
                        st.code("ollama pull " + m, language="bash")
            st.button("Check connection")
        st.caption("Index · " + providers.EMBEDDERS[source])
        if source in providers.BASE:
            st.caption(
                f"{source} receives document text for indexing and queries for retrieval."
            )
        elif source == "Local":
            st.caption("Local BGE downloads on first use. No Ollama required.")
        if provider in providers.BASE:
            st.caption(
                f"{provider} receives your question and retrieved passages. API charges may apply."
            )
        if not embed_ready or not chat_ready:
            st.info(
                "Complete the settings above to ask questions, or try File search without keys."
            )
        if ss.get("active") != (provider, model, source):
            ss.history = []
            ss.active = (provider, model, source)
    else:
        st.caption(
            "Keyword search on one uploaded file. No LLM or model downloads required."
        )
    upload = st.file_uploader(
        "Upload a document", type=["pdf", "txt", "md"], key=f"upload{ss.revision}"
    )
    if upload is not None:
        if upload.file_id != ss.file_id:
            ss.file_id = upload.file_id
            with st.spinner("Reading document…"):
                parse(upload.name, upload.getvalue())
        raw = upload.getvalue()
    elif ss.file_id:
        reset()
        st.rerun()
    else:
        raw = b""
    if upload is None and st.button("Try example PDF", use_container_width=True):
        parse("Coffee-brief.pdf", (rag.ROOT / "Coffee-brief.pdf").read_bytes())
    if upload is None and ss.parts:
        raw = (rag.ROOT / "Coffee-brief.pdf").read_bytes()
        st.caption("Coffee-brief.pdf")
        if st.button("Clear example"):
            reset()
            st.rerun()
    if ss.filename and not ss.parts:
        st.error(ss.error)
    if ss.parts:
        st.success(
            f"Read {len(ss.parts)} chunks · {len({p['page'] for p in ss.parts})} text pages"
        )
        with st.expander("Preview extracted text"):
            st.text(ss.parts[0]["text"][:480])
        if ai and st.button(
            "Index document",
            type="primary",
            disabled=not embed_ready,
            use_container_width=True,
        ):
            try:
                with st.spinner("Creating embeddings…"):
                    rag.ingest(ss.filename, raw, cfg)
                st.success("Added to Qdrant")
                ss.history = []
            except rag.DocumentError as exc:
                st.error(str(exc))
    k = st.slider("Top K", 1, 8, 3)
    docs = rag.inventory(cfg)["docs"] if ai else []
    if ai:
        st.divider()
        st.markdown(f"**Indexed documents · {len(docs)}**")
        for d in docs:
            with st.expander(f"{d['name']} · {d['count']} chunks"):
                st.caption("Remove this document from Qdrant and clear chat history.")
                if st.button("Remove from index", key=d["doc"]):
                    rag.remove(d["doc"], cfg)
                    ss.history = []
                    st.rerun()
    st.button("Clear chat", on_click=ss.history.clear, use_container_width=True)

body, rail = st.columns([2.25, 1], gap="large")
with body:
    title = "Ask your documents" if ai else "Explore your file"
    subtitle = (
        "Find answers across indexed files and inspect the evidence."
        if ai
        else "Search extracted passages by keyword. Nothing is added to Qdrant."
    )
    st.markdown(
        f'<div class="hero"><div class="eyebrow">STRATA &nbsp; / &nbsp; {"RETRIEVAL WORKSPACE" if ai else "LOCAL FILE SEARCH"}</div><h2>{title}</h2><div class="sub">{subtitle}</div></div>',
        unsafe_allow_html=True,
    )
    if not ai and ss.parts:
        st.text(ss.filename)
    if ai and not docs:
        st.info(
            "Upload a file in the sidebar, check the extracted text, then click Index document."
        )
    if not ai and not ss.parts:
        st.info(
            "Upload a PDF, TXT or Markdown file in the sidebar or try the example PDF."
        )
    ready = bool(docs and chat_ready and embed_ready) if ai else bool(ss.parts)
    if ai and ss.parts:
        import hashlib

        if not any(d["doc"] == hashlib.sha256(raw).hexdigest() for d in docs):
            st.warning(
                "This file is readable but has not been indexed. AI answers use only indexed files."
            )
    query = st.chat_input(
        "Ask a question…" if ai else "Enter keywords…",
        disabled=not ready,
        max_chars=600,
    )
    if query and query.strip():
        if ai:
            try:
                with st.spinner("Retrieving evidence and generating an answer…"):
                    ss.history.append((query, rag.ask(query, k, cfg)))
            except rag.DocumentError as exc:
                st.error(str(exc))
        else:
            ss.last = (ss.filename, ss.file_id, query)
    last = None
    if ai:
        for question, r in reversed(ss.history):
            if last is None:
                last = r
            with st.chat_message("user"):
                st.text(question)
            with st.chat_message("assistant"):
                st.text(r["answer"])
                st.caption(
                    f"{r['provider']} · {r['llm']} · {r['seconds']} s · Verify citations below"
                )
                for i, s in enumerate(r["sources"], 1):
                    with st.expander(
                        f"[{i}] {s['name']} · p. {s['page']} · chunk {s['number']} · cosine {s['score']:.3f}"
                    ):
                        st.text(s["text"])
    elif ss.parts and ss.get("last", ())[:2] == (ss.filename, ss.file_id):
        term = ss.last[2]
        hits = rag.search(ss.parts, term, k)
        last = {"sources": hits}
        st.text("Results for " + term)
        if not hits:
            st.info("No matching words. Try a term from your document.")
        for s in hits:
            with st.container(border=True):
                st.caption(
                    f"Page {s['page']} · Chunk {s['number']} · {s['matches']} matching terms"
                )
                st.text(s["text"])

with rail, st.container(border=True):
    st.markdown("#### Run inspector")
    st.caption("Latest successful answer" if ai else "Current file")
    n = sum(d["count"] for d in docs) if ai else len(ss.parts)
    a, b = st.columns(2)
    a.metric("Chunks created", last.get("count", n) if last else n)
    b.metric("Retrieved", len(last["sources"]) if last else "—")
    if ai:
        st.divider()
        i, o = (last["input"], last["output"]) if last else (None, None)
        total = last.get("total") if last else None
        if total is None and None not in (i, o):
            total = i + o
        st.metric("Total tokens", total if total is not None else "—")
        split = 100 * i / total if total and i is not None else 0
        color = "#55d9bd" if total else "#393948"
        st.markdown(
            f'<div class="toks"><div style="width:{split}%;background:#aa88ff"></div><div style="flex:1;background:{color}"></div></div>',
            unsafe_allow_html=True,
        )
        st.caption(
            f"Input  {i if i is not None else '—'}   ·   Output  {o if o is not None else '—'}"
        )
        if last:
            st.caption(f"Top K {last['k']} · {last['seconds']} s")
        st.divider()
        st.caption("LANGUAGE MODEL · " + provider)
        st.text(last["llm"] if last else model)
        st.caption("EMBEDDINGS")
        st.text(providers.EMBEDDERS[source] + " · 768d")
        st.caption("VECTOR DATABASE")
        st.text("Qdrant · local")
    else:
        st.caption("Keyword retrieval only · No LLM tokens used")
