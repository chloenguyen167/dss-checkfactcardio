# dss-checkfactcardio

Hệ thống kiểm chứng thông tin (fact-checking) y khoa **tim mạch** cho claim tiếng Việt, theo pipeline **RAG + NLI + LLM**. Ưu tiên chạy **local, open-source**, hạn chế tối đa API.

## Pipeline 7 bước

```
Claim (VI)
  1-2. Guard 3 tầng (rule + NER + classifier)   ── reject nếu không phải factual claim
  Gate. Dịch VI -> EN (vinai-translate / NLLB)
  3.   RAG retrieval (S-PubMedBert + FAISS)      ── top-K evidence
  4.   NLI (DeBERTa-MNLI ensemble)               ── support/refute/neutral mỗi evidence
  5.   Aggregation (weighted: retrieval × nli)
  6.   Verdict (rule-based)                       ── SUPPORTED / REFUTED / INSUFFICIENT
  7.   Explanation (template hoặc Ollama local)  ── giải thích tiếng Việt + nguồn
```

## Cấu trúc

```
config.yaml              # mọi tham số (model, ngưỡng, đường dẫn)
data/
  gazetteer/             # từ điển NER tim mạch (disease/drug/substance/symptom)
  corpus/corpus.jsonl    # knowledge base evidence (EN, có nguồn + url)
  guard_train.csv        # dữ liệu train Guard classifier
src/
  guard/                 # rules.py, ner.py, classifier.py, guard.py
  translation/           # dịch VI->EN
  retrieval/             # embedding + FAISS
  nli/                   # NLI ensemble
  aggregation/           # tổng hợp điểm
  verdict/               # ra kết luận
  explanation/           # sinh giải thích
  pipeline.py            # orchestrator nối 7 bước
scripts/
  build_index.py             # build FAISS từ corpus
  train_guard_classifier.py  # fine-tune PhoBERT cho Guard
app/streamlit_app.py     # demo UI
run.py                   # CLI
tests/test_guard.py
```

## Cài đặt

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Chạy

```powershell
# 1. Build vector index (lần đầu tải embedding model)
.\.venv\Scripts\python.exe scripts\build_index.py

# 2. (Tùy chọn) fine-tune Guard classifier; nếu bỏ qua, Guard dùng fallback rule+NER
.\.venv\Scripts\python.exe scripts\train_guard_classifier.py

# 3a. CLI
.\.venv\Scripts\python.exe run.py "Ăn nhiều muối gây cao huyết áp"

# 3b. Demo web
.\.venv\Scripts\streamlit.exe run app\streamlit_app.py
```

## Guard 3 tầng

| Tầng | Kỹ thuật | Vai trò |
|------|----------|---------|
| 1 | Rule-based (regex + cue VI) | Loại sớm câu hỏi, cảm nhận, chẩn đoán cá nhân, mệnh lệnh |
| 2 | NER gazetteer tim mạch | Trích thực thể y khoa → tín hiệu + feature |
| 3 | PhoBERT fine-tuned | Quyết định cuối: có phải factual claim y khoa? |

Chưa train classifier vẫn chạy được nhờ **fallback heuristic** dựa trên số entity NER.

## Mở rộng

- **Thêm evidence:** append dòng JSON vào `data/corpus/corpus.jsonl` → chạy lại `build_index.py`. Có thể crawl PubMed bằng `biopython` (`Bio.Entrez`).
- **Ensemble NLI mạnh hơn:** thêm model vào `config.yaml > nli.models` (vd `facebook/bart-large-mnli`).
- **Giải thích tự nhiên hơn:** đổi `explanation.mode = ollama` và cài [Ollama](https://ollama.com) + `ollama pull qwen2.5:7b`.

## Lưu ý

Kết quả chỉ mang tính **tham khảo / nghiên cứu**, không thay thế tư vấn y khoa chuyên nghiệp.
