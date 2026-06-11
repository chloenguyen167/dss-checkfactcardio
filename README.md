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

toolName: view_folder
            
status: success
          
c:\Users\tan.vuu\Desktop\playground\NLP\dss-checkfactcardio
          

        
            
toolName: view_files
            
status: success
          
            
filePath: c:\Users\tan.vuu\Desktop\playground\NLP\dss-checkfactcardio\README.md
          

        
            
toolName: view_files
            
status: success
          
            
filePath: c:\Users\tan.vuu\Desktop\playground\NLP\dss-checkfactcardio\run.py
          

        
            
toolName: view_files
            
status: success
          
            
filePath: c:\Users\tan.vuu\Desktop\playground\NLP\dss-checkfactcardio\config.yaml
          

        
            
toolName: view_files
            
status: success
          
            
filePath: c:\Users\tan.vuu\Desktop\playground\NLP\dss-checkfactcardio\requirements.txt
          

        
            
toolName: view_files
            
status: success
          
            
filePath: c:\Users\tan.vuu\Desktop\playground\NLP\dss-checkfactcardio\src\pipeline.py
          

        
            
toolName: view_files
            
status: success
          
            
filePath: c:\Users\tan.vuu\Desktop\playground\NLP\dss-checkfactcardio\src\config.py
          

        
            
toolName: view_files
            
status: success
          
            
filePath: c:\Users\tan.vuu\Desktop\playground\NLP\dss-checkfactcardio\src\__init__.py
          

        
            
toolName: view_files
            
status: success
          
            
filePath: c:\Users\tan.vuu\Desktop\playground\NLP\dss-checkfactcardio\src\guard\guard.py
          

        
            
toolName: view_files
            
status: success
          
            
filePath: c:\Users\tan.vuu\Desktop\playground\NLP\dss-checkfactcardio\src\guard\rules.py
          

        
            
toolName: view_files
            
status: success
          
            
filePath: c:\Users\tan.vuu\Desktop\playground\NLP\dss-checkfactcardio\src\guard\ner.py
          

        
            
toolName: view_files
            
status: success
          
            
filePath: c:\Users\tan.vuu\Desktop\playground\NLP\dss-checkfactcardio\src\guard\classifier.py
          

        
            
toolName: view_files
            
status: success
          
            
filePath: c:\Users\tan.vuu\Desktop\playground\NLP\dss-checkfactcardio\src\translation\translator.py
          

        
            
toolName: view_files
            
status: success
          
            
filePath: c:\Users\tan.vuu\Desktop\playground\NLP\dss-checkfactcardio\src\retrieval\retriever.py
          

        
            
toolName: view_files
            
status: success
          
            
filePath: c:\Users\tan.vuu\Desktop\playground\NLP\dss-checkfactcardio\src\nli\nli.py
          

        
            
toolName: view_files
            
status: success
          
            
filePath: c:\Users\tan.vuu\Desktop\playground\NLP\dss-checkfactcardio\src\aggregation\aggregator.py
          

        
            
toolName: view_files
            
status: success
          
            
filePath: c:\Users\tan.vuu\Desktop\playground\NLP\dss-checkfactcardio\src\verdict\verdict.py
          

        
            
toolName: view_files
            
status: success
          
            
filePath: c:\Users\tan.vuu\Desktop\playground\NLP\dss-checkfactcardio\src\explanation\explainer.py
          

        
            
toolName: view_files
            
status: success
          
            
filePath: c:\Users\tan.vuu\Desktop\playground\NLP\dss-checkfactcardio\scripts\build_index.py
          

        
            
toolName: view_files
            
status: success
          
            
filePath: c:\Users\tan.vuu\Desktop\playground\NLP\dss-checkfactcardio\scripts\train_guard_classifier.py
          

        
            
toolName: view_files
            
status: success
          
            
filePath: c:\Users\tan.vuu\Desktop\playground\NLP\dss-checkfactcardio\app\streamlit_app.py
          

        
            
toolName: view_files
            
status: success
          
            
filePath: c:\Users\tan.vuu\Desktop\playground\NLP\dss-checkfactcardio\tests\test_guard.py
          

        
            
toolName: view_files
            
status: success
          
            
filePath: c:\Users\tan.vuu\Desktop\playground\NLP\dss-checkfactcardio\data\gazetteer\diseases.txt
          

        
            
toolName: view_files
            
status: success
          
            
filePath: c:\Users\tan.vuu\Desktop\playground\NLP\dss-checkfactcardio\data\corpus\corpus.jsonl
          

        
            
toolName: view_files
            
status: success
          
            
filePath: c:\Users\tan.vuu\Desktop\playground\NLP\dss-checkfactcardio\src\guard\__init__.py
          

        
            
toolName: view_files
            
status: success
          
            
filePath: c:\Users\tan.vuu\Desktop\playground\NLP\dss-checkfactcardio\src\retrieval\__init__.py
          

        
            
toolName: view_files
            
status: success
          
            
filePath: c:\Users\tan.vuu\Desktop\playground\NLP\dss-checkfactcardio\src\translation\__init__.py
          

        
            
toolName: view_files
            
status: success
          
            
filePath: c:\Users\tan.vuu\Desktop\playground\NLP\dss-checkfactcardio\src\nli\__init__.py
          
# 🫀 Tổng quan Pipeline `dss-checkfactcardio`

Đây là **hệ thống kiểm chứng thông tin (fact-checking) y khoa tim mạch** cho **claim tiếng Việt**, theo kiến trúc **RAG + NLI + LLM**, ưu tiên chạy **local open-source** (không phụ thuộc API bên ngoài).

## 🏗️ Kiến trúc tổng thể (7 bước + 1 Gate)

```
Claim (VI)
   │
   ├── 1-2. Guard 3 tầng (rule + NER + classifier) ─── reject nếu không phải factual claim
   │
   ├── Gate: Dịch VI -> EN (vinai-translate / NLLB)
   │
   ├── 3. RAG retrieval (S-PubMedBert + FAISS) ──── top-K evidence
   │
   ├── 4. NLI (DeBERTa-MNLI ensemble) ─── support/refute/neutral mỗi evidence
   │
   ├── 5. Aggregation (weighted: retrieval_score × nli_confidence)
   │
   ├── 6. Verdict (rule-based) ─── SUPPORTED / REFUTED / INSUFFICIENT_EVIDENCE
   │
   └── 7. Explanation (template hoặc Ollama local) ─── giải thích tiếng Việt + nguồn
```

## 🔧 Chi tiết từng bước

### **Bước 1-2: Guard 3 tầng** ([src/guard/](file:///c:/Users/tan.vuu/Desktop/playground/NLP/dss-checkfactcardio/src/guard))

Đây là "cổng lọc" quyết định claim có hợp lệ hay không, hoạt động theo cơ chế **cascade** (tầng sau chỉ chạy nếu tầng trước pass):

**Tầng 1 — Rule-based** ([rules.py](file:///c:/Users/tan.vuu/Desktop/playground/NLP/dss-checkfactcardio/src/guard/rules.py))
- Chuẩn hóa text: `NFC unicode + lowercase + collapse whitespace`
- **Reject sớm** các pattern chắc chắn không phải claim:
  - `question`: chứa dấu `?` hoặc cue (`"có phải"`, `"tại sao"`, `"như thế nào"`, `"cho em hỏi"`, ...)
  - `personal_opinion`: chứa cue chủ quan (`"tôi thấy"`, `"theo tôi"`, `"hình như"`, ...)
  - `personal_diagnosis`: chứa cue cá nhân (`"tôi bị"`, `"bác sĩ bảo tôi"`, ...)
  - `command`: mệnh lệnh (`"hãy "`, `"giúp tôi"`, `"tư vấn"`, ...)
  - `too_short`: < 4 tokens

**Tầng 2 — NER Gazetteer** ([ner.py](file:///c:/Users/tan.vuu/Desktop/playground/NLP/dss-checkfactcardio/src/guard/ner.py))
- Load 4 file từ điển trong [data/gazetteer/](file:///c:/Users/tan.vuu/Desktop/playground/NLP/dss-checkfactcardio/data/gazetteer):
  - `diseases.txt` → nhãn `DISEASE`
  - `drugs.txt` → nhãn `DRUG`
  - `substances.txt` → nhãn `SUBSTANCE`
  - `symptoms_measures.txt` → nhãn `SYMPTOM_MEASURE`
- Dùng **longest-match regex** (sort theo độ dài giảm dần để tránh match chồng, ví dụ `"nhồi máu cơ tim"` trước `"cơ tim"`)
- Output `features()` gồm: `num_entities`, `has_disease/drug/substance/symptom_measure`, danh sách `Entity`
- ⚠️ **Tầng 2 không tự reject** — chỉ cung cấp feature cho tầng 3

**Tầng 3 — PhoBERT Classifier** ([classifier.py](file:///c:/Users/tan.vuu/Desktop/playground/NLP/dss-checkfactcardio/src/guard/classifier.py))
- 5 nhãn: `factual_claim | question | personal_opinion | personal_diagnosis | other`
- Input format: prepend feature NER làm token đặc biệt:
  ```
  [ENT=2] [DISEASE] [SUBSTANCE] ăn nhiều muối gây cao huyết áp
  ```
- Dùng `pyvi.ViTokenizer` để tách từ (yêu cầu của PhoBERT)
- **Fallback heuristic** khi chưa train model:
  - `n_entities >= 2` → `factual_claim` (conf 0.85)
  - `n_entities == 1` → `factual_claim` (conf 0.65)
  - `n_entities == 0` → `other` (conf 0.6)
- Quyết định cuối: chỉ `factual_claim` với `conf >= threshold` (mặc định 0.5) mới pass

📦 Kết quả: [GuardResult](file:///c:/Users/tan.vuu/Desktop/playground/NLP/dss-checkfactcardio/src/guard/guard.py#L19-L25) với `valid`, `stage`, `reason`, `confidence`, `entities`, `message` (tiếng Việt thân thiện cho user)

---

### **Gate: Dịch VI → EN** ([src/translation/translator.py](file:///c:/Users/tan.vuu/Desktop/playground/NLP/dss-checkfactcardio/src/translation/translator.py))

- Hỗ trợ 2 model: `vinai/vinai-translate-vi2en-v2` (mBART-cc25) hoặc `facebook/nllb-200-distilled-600M` (fallback)
- Lazy-load model, dùng `AutoModelForSeq2SeqLM.generate()`
- ⚠️ **Xử lý đặc biệt decoder seed** (rất quan trọng):
  - mBART (vinai): cần `decoder_start_token_id = id ngôn ngữ đích` (lấy từ `lang_code_to_id`)
  - NLLB: cần `forced_bos_token_id`
  - Sai bước này → dịch lặp từ kiểu `"Smo Smo Smoking..."`
- Beam search 5, `no_repeat_ngram_size=3` chặn lặp cụm

---

### **Bước 3: RAG Retrieval** ([src/retrieval/retriever.py](file:///c:/Users/tan.vuu/Desktop/playground/NLP/dss-checkfactcardio/src/retrieval/retriever.py))

- **Embedding model**: `pritamdeka/S-PubMedBert-MS-MARCO` (BioBERT fine-tuned cho PubMed search)
- **Index**: FAISS `IndexFlatIP` (cosine similarity trên vector đã normalize)
- **Corpus**: [data/corpus/corpus.jsonl](file:///c:/Users/tan.vuu/Desktop/playground/NLP/dss-checkfactcardio/data/corpus/corpus.jsonl) — mỗi dòng JSON `{text, source, url}`
- **Quy trình build index** ([scripts/build_index.py](file:///c:/Users/tan.vuu/Desktop/playground/NLP/dss-checkfactcardio/scripts/build_index.py)):
  1. Load config → load corpus
  2. `SentenceTransformer.encode(texts, normalize_embeddings=True)`
  3. `faiss.write_index()` + save metadata JSON
- **Tại runtime**: encode claim EN → `index.search()` lấy top-K (mặc định 8) → lọc theo `min_score` (mặc định 0.45, bỏ evidence lạc đề trước NLI)
- Output: list `[Evidence(text, source, url, retrieval_score)]`
- Có hook `reranker` (cross-encoder) trong config nhưng đang để `null`

---

### **Bước 4: NLI Ensemble** ([src/nli/nli.py](file:///c:/Users/tan.vuu/Desktop/playground/NLP/dss-checkfactcardio/src/nli/nli.py))

- **Model**: `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (config cho phép thêm BART-large-mnli để ensemble)
- **Schema**: `premise = evidence`, `hypothesis = claim`
- **Map nhãn**: 
  - `entailment` → `support`
  - `contradiction` → `refute`
  - `neutral` → `neutral`
- **Ensemble**: trung bình softmax qua các model trong config → chuẩn hóa lại tổng = 1
- Output: [NLIResult](file:///c:/Users/tan.vuu/Desktop/playground/NLP/dss-checkfactcardio/src/nli/nli.py#L11-L20) với 3 xác suất

---

### **Bước 5: Aggregation** ([src/aggregation/aggregator.py](file:///c:/Users/tan.vuu/Desktop/playground/NLP/dss-checkfactcardio/src/aggregation/aggregator.py))

Tổng hợp kết quả từ nhiều evidence:

- **Weight mỗi evidence** = `retrieval_score (cosine, chặn về 0) × nli_confidence (xác suất của nhãn thắng)`
- Cộng dồn vào `raw_support / raw_refute / raw_neutral`
- Chuẩn hóa để hiển thị (`support/refute/neutral` tổng = 1)
- Track thêm:
  - `best_support / best_refute`: weight của evidence directional mạnh nhất (phục vụ verdict gate)
  - `judgments`: danh sách `EvidenceJudgment(evidence, nli, weight)` đã sort giảm dần

---

### **Bước 6: Verdict** ([src/verdict/verdict.py](file:///c:/Users/tan.vuu/Desktop/playground/NLP/dss-checkfactcardio/src/verdict/verdict.py))

Rule-based trên aggregated scores, với triết lý **"neutral = bỏ phiếu trắng"**:

1. **Gate số lượng**: nếu `< min_evidence` (mặc định 2) → `INSUFFICIENT_EVIDENCE`
2. **Gate sự hiện diện directional**: phải có ÍT NHẤT 1 evidence support/refute với `weight ≥ min_directional` (mặc định 0.15) → nếu không → `INSUFFICIENT_EVIDENCE` (claim không được đề cập)
3. **Quyết định tỉ lệ trong phần directional** (bỏ neutral khỏi mẫu số):
   - `support_share ≥ decision_threshold` (0.6) → `SUPPORTED`
   - `refute_share ≥ decision_threshold` → `REFUTED`
   - Giằng co → `INSUFFICIENT_EVIDENCE`

Output: [Verdict](file:///c:/Users/tan.vuu/Desktop/playground/NLP/dss-checkfactcardio/src/verdict/verdict.py#L15-L18) với `label`, `confidence`, `rationale` (giải thích debug)

---

### **Bước 7: Explanation** ([src/explanation/explainer.py](file:///c:/Users/tan.vuu/Desktop/playground/NLP/dss-checkfactcardio/src/explanation/explainer.py))

Sinh giải thích tiếng Việt cho user, 2 mode:

**Mode `template` (mặc định, nhẹ)**:
- Câu mở đầu theo verdict (`SUPPORTED` / `REFUTED` / `INSUFFICIENT_EVIDENCE`)
- Liệt kê top-N evidence (mặc định 3) với nhãn NLI, confidence, text, source
- Cuối cùng là danh sách URL nguồn tham khảo (deduplicate)
- Disclaimer: kết quả chỉ tham khảo, không thay thế tư vấn y khoa

**Mode `ollama` (LLM local, tự nhiên hơn)**:
- Gọi `ollama.chat(model="qwen2.5:7b")` với prompt có cấu trúc
- Fallback về template nếu Ollama không chạy

---

## 🔄 Orchestrator ([src/pipeline.py](file:///c:/Users/tan.vuu/Desktop/playground/NLP/dss-checkfactcardio/src/pipeline.py))

[FactCheckPipeline](file:///c:/Users/tan.vuu/Desktop/playground/NLP/dss-checkfactcardio/src/pipeline.py#L30-L62) nối 7 bước theo thứ tự, trả về [PipelineResult](file:///c:/Users/tan.vuu/Desktop/playground/NLP/dss-checkfactcardio/src/pipeline.py#L16-L24) (dataclass gồm `claim_vi`, `guard`, `claim_en`, `aggregated`, `verdict`, `explanation`).

**Lazy-loading pattern**: tất cả model (translation, retrieval, NLI, classifier) đều `_load()` lần đầu khi cần → tiết kiệm RAM khi Guard reject sớm.

---

## 🖥️ Entry Points

- **CLI** ([run.py](file:///c:/Users/tan.vuu/Desktop/playground/NLP/dss-checkfactcardio/run.py)): `python run.py "Ăn nhiều muối gây cao huyết áp"`
- **Web demo** ([app/streamlit_app.py](file:///c:/Users/tan.vuu/Desktop/playground/NLP/dss-checkfactcardio/app/streamlit_app.py)): UI Streamlit cache pipeline, hiển thị verdict với màu, metric 3 cột, expander chi tiết từng evidence
- **Test** ([tests/test_guard.py](file:///c:/Users/tan.vuu/Desktop/playground/NLP/dss-checkfactcardio/tests/test_guard.py)): 9 test cho rule + NER + cascade Guard (không cần model)

## 📌 Đặc điểm thiết kế đáng chú ý

1. **Cấu hình tập trung** trong [config.yaml](file:///c:/Users/tan.vuu/Desktop/playground/NLP/dss-checkfactcardio/config.yaml) — dễ swap model, ngưỡng, đường dẫn
2. **Vietnamese-first**: Guard chạy trên text VI, chỉ dịch khi đã pass → tiết kiệm
3. **Graceful degradation**: mọi model đều có fallback (rule, heuristic, template) → luôn chạy được dù thiếu model
4. **Domain-specific**: 4 file gazetteer y khoa tim mạch + corpus chỉ chứa evidence y khoa (WHO, Mayo, NIH, AHA, USPSTF...)
5. **Ngưỡng chống over-confident**: verdict dùng `min_directional` + `decision_threshold` để tránh kết luận vội vàng

## Mở rộng

- **Thêm evidence:** append dòng JSON vào `data/corpus/corpus.jsonl` → chạy lại `build_index.py`. Có thể crawl PubMed bằng `biopython` (`Bio.Entrez`).
- **Ensemble NLI mạnh hơn:** thêm model vào `config.yaml > nli.models` (vd `facebook/bart-large-mnli`).
- **Giải thích tự nhiên hơn:** đổi `explanation.mode = ollama` và cài [Ollama](https://ollama.com) + `ollama pull qwen2.5:7b`.

## Lưu ý

Kết quả chỉ mang tính **tham khảo / nghiên cứu**, không thay thế tư vấn y khoa chuyên nghiệp.
