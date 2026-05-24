"""
Сравнение трёх подходов к NER: Regex vs CRF vs ruBERT
Датасет: dataset.json (1029 примеров, ручная разметка)
"""

import json, re, time, random
import numpy as np
from seqeval.metrics import precision_score, recall_score, f1_score, classification_report

#Загрузка и разбивка датасета
with open("dataset.json", "r", encoding="utf-8") as f:
    data = json.load(f)

random.seed(42)
indices = list(range(len(data)))
random.shuffle(indices)

SPLIT = int(len(data) * 0.8)
train_data = [data[i] for i in indices[:SPLIT]]
test_data  = [data[i] for i in indices[SPLIT:]]

print(f"Всего примеров: {len(data)}")
print(f"Обучающая выборка: {len(train_data)}  |  Тестовая выборка: {len(test_data)}\n")

# функция оценки

def evaluate(true_seqs, pred_seqs, name):
    p = precision_score(true_seqs, pred_seqs)
    r = recall_score(true_seqs, pred_seqs)
    f = f1_score(true_seqs, pred_seqs)
    print(f"\n{'═'*50}")
    print(f"  {name}")
    print(f"{'═'*50}")
    print(classification_report(true_seqs, pred_seqs, digits=3))
    return {"precision": round(p,3), "recall": round(r,3), "f1": round(f,3)}



# Регулярные выражения


VERBS = (
    "сделать|закончить|подготовить|написать|"
    "проверить|исправить|создать|"
    "сделай|отправь|проверь|закончи|напиши|оформи|создай"
)

OBJECTS = (
    "курсовую работу|лабораторную|"
    "отчёт|презентацию|реферат|статью|конспект"
)

MONTHS = (
    "января|апреля|мая|июня|"
    "июля|августа|ноября|декабря"
)

WEEKDAYS = "понедельника|четверга|пятницы|субботы|воскресенья"

RE_DATE_MULTI = re.compile(
    rf"(на следующей неделе|к концу месяца|через неделю|"
    rf"\d{{1,2}}\s+(?:{MONTHS})|"
    rf"(?:{WEEKDAYS})|"
    rf"завтра|послезавтра)",
    re.IGNORECASE | re.UNICODE
)

RE_TASK = re.compile(
    rf"(?:{VERBS})\s+(?:{OBJECTS})",
    re.IGNORECASE | re.UNICODE
)

def regex_predict(tokens):
    text = " ".join(tokens)
    tags = ["O"] * len(tokens)

    m = RE_TASK.search(text)
    if m:
        task_toks = m.group(0).split()
        for i in range(len(tokens)):
            if tokens[i:i+len(task_toks)] == task_toks:
                tags[i] = "B-TASK"
                for j in range(i+1, i+len(task_toks)):
                    tags[j] = "I-TASK"
                break

    m = RE_DATE_MULTI.search(text)
    if m:
        date_toks = m.group(0).split()
        for i in range(len(tokens)):
            if tokens[i:i+len(date_toks)] == date_toks:
                tags[i] = "B-DATE"
                for j in range(i+1, i+len(date_toks)):
                    tags[j] = "I-DATE"
                break

    return tags

t0 = time.time()
regex_preds = [regex_predict(d["tokens"]) for d in test_data]
regex_time  = (time.time() - t0) * 1000 / len(test_data)
regex_true  = [d["tags"] for d in test_data]
res_regex   = evaluate(regex_true, regex_preds, "Подход 1: Регулярные выражения")
res_regex["time_ms"] = round(regex_time, 3)
print(f"  Время инференса на пример: {res_regex['time_ms']} мс")
print(f"  Время обучения: не требуется")


#CRF
try:
    import sklearn_crfsuite

    def token_features(tokens, i):
        w = tokens[i]
        f = {
            "bias":         1.0,
            "word":         w.lower(),
            "suffix3":      w[-3:].lower(),
            "prefix3":      w[:3].lower(),
            "is_upper":     w[0].isupper() if w else False,
            "is_digit":     w.isdigit(),
            "is_punct":     w in ",.!?",
            "length":       len(w),
        }
        if i > 0:
            pw = tokens[i-1]
            f["-1:word"]    = pw.lower()
            f["-1:upper"]   = pw[0].isupper() if pw else False
        else:
            f["BOS"] = True
        if i < len(tokens)-1:
            nw = tokens[i+1]
            f["+1:word"]    = nw.lower()
            f["+1:upper"]   = nw[0].isupper() if nw else False
        else:
            f["EOS"] = True
        if i > 1:
            f["-2:word"] = tokens[i-2].lower()
        if i < len(tokens)-2:
            f["+2:word"] = tokens[i+2].lower()
        return f

    def seq_features(tokens):
        return [token_features(tokens, i) for i in range(len(tokens))]

    X_train = [seq_features(d["tokens"]) for d in train_data]
    y_train = [d["tags"]                 for d in train_data]
    X_test  = [seq_features(d["tokens"]) for d in test_data]

    crf = sklearn_crfsuite.CRF(
        algorithm="lbfgs", c1=0.05, c2=0.05,
        max_iterations=150, all_possible_transitions=True
    )

    t0 = time.time()
    crf.fit(X_train, y_train)
    crf_train = round(time.time()-t0, 2)

    t0 = time.time()
    crf_preds = crf.predict(X_test)
    crf_infer = round((time.time()-t0)*1000/len(test_data), 3)

    crf_true = [d["tags"] for d in test_data]
    res_crf  = evaluate(crf_true, crf_preds, "Подход 2: CRF (sklearn-crfsuite)")
    res_crf["time_ms"]     = crf_infer
    res_crf["train_time"]  = f"{crf_train} с"
    print(f"  Время инференса на пример: {crf_infer} мс")
    print(f"  Время обучения: {crf_train} с")
    CRF_OK = True

except ImportError:
    print("⚠ sklearn-crfsuite не установлен: pip install sklearn-crfsuite")
    res_crf = {"precision":"—","recall":"—","f1":"—","time_ms":"—","train_time":"—"}
    CRF_OK  = False


# ruBERT
try:
    import torch
    from transformers import AutoTokenizer, AutoModelForTokenClassification

    LABEL_LIST  = ["O","B-TASK","I-TASK","B-DATE","I-DATE"]
    MODEL_PATH  = "results/checkpoint-824"

    bert_tok   = AutoTokenizer.from_pretrained(MODEL_PATH)
    bert_model = AutoModelForTokenClassification.from_pretrained(MODEL_PATH)
    bert_model.eval()

    def bert_predict(tokens):
        enc      = bert_tok(tokens, is_split_into_words=True,
                            return_tensors="pt", truncation=True, max_length=64)
        word_ids = enc.word_ids(batch_index=0)
        with torch.no_grad():
            logits = bert_model(**enc).logits[0]
        pred_ids = torch.argmax(logits, dim=-1).tolist()

        seen, result = set(), {}
        for idx, wid in enumerate(word_ids):
            if wid is not None and wid not in seen:
                result[wid] = LABEL_LIST[pred_ids[idx]]
                seen.add(wid)
        return [result.get(i, "O") for i in range(len(tokens))]

    t0 = time.time()
    bert_preds = [bert_predict(d["tokens"]) for d in test_data]
    bert_infer = round((time.time()-t0)*1000/len(test_data), 3)

    bert_true = [d["tags"] for d in test_data]
    res_bert  = evaluate(bert_true, bert_preds,
                         "Подход 3: ruBERT (BertForTokenClassification)")
    res_bert["time_ms"]    = bert_infer
    res_bert["train_time"] = "~5 мин (GPU) / ~40 мин (CPU)"
    print(f"  Время инференса на пример: {bert_infer} мс")
    print(f"  Время обучения: {res_bert['train_time']}")
    BERT_OK = True

except Exception as e:
    print(f"⚠ ruBERT недоступен: {e}")
    res_bert = {"precision":"—","recall":"—","f1":"—","time_ms":"—","train_time":"—"}
    BERT_OK  = False


#итог
print(f"\n{'═'*68}")
print("  ИТОГОВОЕ СРАВНЕНИЕ ТРЁХ ПОДХОДОВ")
print(f"{'═'*68}")
print(f"  {'Подход':<32} {'P':>7} {'R':>7} {'F1':>7} {'Время/пр':>10}  Обучение")
print(f"  {'─'*64}")
rows = [
    ("1. Регулярные выражения",  res_regex, "не нужно"),
    ("2. CRF",                   res_crf,   res_crf.get("train_time","—")),
    ("3. ruBERT",                res_bert,  res_bert.get("train_time","—")),
]
for name, r, tr in rows:
    print(f"  {name:<32} {str(r['precision']):>7} {str(r['recall']):>7} "
          f"{str(r['f1']):>7} {str(r['time_ms']):>8} мс  {tr}")
print(f"{'═'*68}")


demo = [
    "Нужно сдать отчёт до пятницы".split(),
    "До через неделю оформить реферат".split(),
    "Напомни написать презентацию 15 мая".split(),
    "Важно закончить проект завтра".split(),
    "Блин , надо до завтра сдать отчёт".split(),
    "если успеешь , сделай проект до пятницы".split(),
]

print(f"\n{'═'*68}")
print("  ПРИМЕРЫ: сравнение предсказаний на конкретных предложениях")
print(f"{'═'*68}")

for tokens in demo:
    r_tags = regex_predict(tokens)
    c_tags = crf.predict([seq_features(tokens)])[0] if CRF_OK else ["—"]*len(tokens)
    b_tags = bert_predict(tokens) if BERT_OK else ["—"]*len(tokens)

    print(f"\n  Текст: {' '.join(tokens)}")
    print(f"  {'Токен':<18} {'Regex':>12} {'CRF':>12} {'ruBERT':>12}")
    print(f"  {'─'*56}")
    for tok, rt, ct, bt in zip(tokens, r_tags, c_tags, b_tags):
        diff = " ←" if not (rt == ct == bt) else ""
        print(f"  {tok:<18} {rt:>12} {ct:>12} {bt:>12}{diff}")

