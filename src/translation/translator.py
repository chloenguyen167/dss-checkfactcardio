"""Language & Normalization Gate: dịch claim VI -> EN (local, không API).

Dùng trực tiếp AutoModelForSeq2SeqLM (pipeline "translation" đã bị bỏ ở
transformers mới). Hỗ trợ vinai-translate-vi2en (mBART-cc25) và NLLB-200.

Lưu ý: mBART-cc25 (vinai) cần seed decoder bằng decoder_start_token_id =
id ngôn ngữ đích; NLLB dùng forced_bos_token_id. Dùng sai -> bản dịch lặp
từ / cụt ("Smo Smo Smoking...").
"""


class Translator:
    def __init__(self, cfg: dict):
        self.model_name = cfg["translation"]["model"]
        self.max_length = cfg["translation"].get("max_length", 256)
        self.is_nllb = "nllb" in self.model_name.lower()
        self._model = None
        self._tokenizer = None
        self._tgt_id = None

    def _load(self):
        if self._model is not None:
            return
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        src = "vie_Latn" if self.is_nllb else "vi_VN"
        tgt = "eng_Latn" if self.is_nllb else "en_XX"
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, src_lang=src)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        self._model.eval()

        # id token ngôn ngữ đích: ưu tiên lang_code_to_id (mBART), fallback convert
        lang_map = getattr(self._tokenizer, "lang_code_to_id", None)
        if lang_map and tgt in lang_map:
            self._tgt_id = lang_map[tgt]
        else:
            self._tgt_id = self._tokenizer.convert_tokens_to_ids(tgt)

    def vi2en(self, text: str) -> str:
        self._load()
        import torch

        inputs = self._tokenizer(text, return_tensors="pt", truncation=True,
                                 max_length=self.max_length)
        gen_kwargs = dict(
            max_length=self.max_length,
            num_beams=5,
            early_stopping=True,
            no_repeat_ngram_size=3,   # chặn lặp cụm như "Smo Smo Smo"
        )
        if self.is_nllb:
            gen_kwargs["forced_bos_token_id"] = self._tgt_id
        else:
            gen_kwargs["decoder_start_token_id"] = self._tgt_id

        with torch.no_grad():
            out = self._model.generate(**inputs, **gen_kwargs)
        return self._tokenizer.batch_decode(out, skip_special_tokens=True)[0].strip()
