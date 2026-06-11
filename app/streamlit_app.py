"""Demo Streamlit cho pipeline fact-checking tim mạch.

Chạy: streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st

from src.pipeline import FactCheckPipeline

st.set_page_config(page_title="Fact-check Tim mạch", page_icon="🫀", layout="wide")
st.title("🫀 Kiểm chứng thông tin y khoa tim mạch")
st.caption("RAG + NLI + LLM — kết quả chỉ mang tính tham khảo, "
           "không thay thế tư vấn y khoa.")


@st.cache_resource
def load_pipeline():
    return FactCheckPipeline()


pipeline = load_pipeline()

claim = st.text_input(
    "Nhập khẳng định (claim) cần kiểm chứng:",
    placeholder="VD: Ăn nhiều muối gây cao huyết áp",
)

if st.button("Kiểm chứng", type="primary") and claim.strip():
    with st.spinner("Đang kiểm chứng..."):
        result = pipeline.run(claim)

    # Guard
    g = result.guard
    if not g.valid:
        st.error(f"**Claim không hợp lệ** (tầng: {g.stage}, lý do: {g.reason})")
        st.info(g.message)
        st.stop()

    ents = ", ".join(f"{e.text} ({e.label})" for e in g.entities) or "—"
    st.success(f"✅ Claim hợp lệ (confidence: {g.confidence:.2f}) | Entities: {ents}")
    st.write(f"**Bản dịch (EN):** {result.claim_en}")

    # Verdict
    v = result.verdict
    color = {"SUPPORTED": "green", "REFUTED": "red",
             "INSUFFICIENT_EVIDENCE": "gray"}[v.label]
    st.markdown(f"## Kết luận: :{color}[{v.label}] "
                f"(confidence: {v.confidence:.2f})")

    agg = result.aggregated
    c1, c2, c3 = st.columns(3)
    c1.metric("Support", f"{agg.support:.2f}")
    c2.metric("Refute", f"{agg.refute:.2f}")
    c3.metric("Neutral", f"{agg.neutral:.2f}")

    st.markdown(result.explanation)

    with st.expander("Chi tiết từng evidence (NLI + trọng số)"):
        for j in agg.judgments:
            st.markdown(
                f"- **[{j.nli.label}]** (S={j.nli.support:.2f} R={j.nli.refute:.2f} "
                f"N={j.nli.neutral:.2f}, retrieval={j.evidence.retrieval_score:.2f}, "
                f"weight={j.weight:.3f})\n\n  \"{j.evidence.text}\" — "
                f"*{j.evidence.source}*"
            )
