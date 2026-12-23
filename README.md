# BAYAN — Bilingual Citizen Feedback Analysis System

**Final Project | Natural Language Processing with Transformers — SDAIA Academy**

---

## Project Overview & Problem Description

Government and service-oriented organizations receive high volumes of unstructured citizen feedback in both **Arabic** (including multiple regional dialects) and **English**. Manually reading, categorizing, anonymizing, and routing these messages is time-consuming and prone to privacy risks.

**Bayan** is an end-to-end bilingual NLP pipeline that transforms raw citizen feedback into structured, privacy-preserving JSON insights. Using a combination of traditional machine learning baselines and pretrained/fine-tuned Transformer models, the system performs PII masking, topic classification, sentiment analysis, named entity recognition (NER), semantic search with Cross-Encoder re-ranking, and extractive question answering (QA).

---

## Dataset & Models Used

### Dataset
* **Source:** Provided `bayan_feedback.csv` course dataset (12,000 raw rows; 11,496 unique rows after removing missing values and duplicates).
* **Columns:** `feedback_id`, `citizen_id`, `text`, `language`, `dialect_region`, `topic`, `sentiment`, `channel`, `city`, `service_entity`, `created_day`.
* **Data Split (Stratified by `topic`, `SEED = 42`):**
  * **Train:** 8,046 (70%)
  * **Validation:** 1,725 (15%)
  * **Test:** 1,725 (15%)
* **Topics (8 classes):** `appointments`, `billing`, `permits`, `waste`, `outage`, `account_access`, `digital_services`, `transport`.
* **Sentiments (3 classes):** `negative` (5,016), `neutral` (3,480), `positive` (3,000).
* **Dialects (Training set):** `English` (3,903), `Gulf` (2,005), `MSA` (1,106), `Levantine` (522), `Egyptian` (510).

> **Privacy Note:** Raw citizen data and restricted datasets are **not** included in this repository. Only aggregate metrics and approved synthetic/non-sensitive examples are reported.

### Models
| Task | Model / Architecture |
|---|---|
| **Baseline Classification (Topic & Sentiment)** | `TfidfVectorizer` + `LinearSVC` |
| **Fine-Tuned Topic & Sentiment Classifiers** | `UBC-NLP/MARBERT` (2 epochs, batch size 8, LR `2e-5`) |
| **Dialect-Aware Topic Classifier** | `UBC-NLP/MARBERT` (with oversampled `Gulf` training examples) |
| **Named Entity Recognition (NER)** | `Davlan/xlm-roberta-base-ner-hrl` |
| **Semantic Search (Embeddings)** | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` + FAISS (`IndexFlatIP`) |
| **Search Re-ranking (Cross-Encoder)** | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| **Extractive Question Answering (QA)** | `deepset/xlm-roberta-base-squad2` |

---

## Workflow / Architecture

```text
Citizen Feedback (Arabic / English)
   ↓
Preprocessing & PII Masking (Unicode NFC, digit normalization, tatweel removal, [EMAIL]/[PHONE]/[ID] masking)
   ↓
Parallel Analysis:
  ├── Topic Classification (Fine-tuned MARBERT)
  ├── Sentiment Analysis (Fine-tuned MARBERT)
  └── Named Entity Recognition (XLM-RoBERTa NER)
   ↓
Semantic Search (Multilingual MiniLM + FAISS top-20 candidates)
   ↓
Cross-Encoder Re-ranking (mmarco-mMiniLMv2 top-10 results)
   ↓
Structured JSON Response
```[cite: 1]

---

## Results & Evaluation

### Test Set Classification Comparison (1,725 held-out examples)
| Task | Model | Accuracy | Macro F1 |
|---|---|---:|---:|
| **Topic** | TF-IDF + SVM | 0.805 | 0.804 |
| **Topic** | Fine-tuned MARBERT | **0.894** | **0.897** |
| **Sentiment** | TF-IDF + SVM | 0.883 | 0.881 |
| **Sentiment** | Fine-tuned MARBERT | **0.919** | **0.916**[cite: 1] |

*Validation Macro-F1 (Baseline vs. MARBERT):* Topic improved from `0.810` to `0.899`, and Sentiment improved from `0.878` to `0.912`[cite: 1].

### Dialect-Aware Fine-Tuning (Gulf Slice: 406 test examples)
Oversampling `Gulf` dialect examples in the training set only (10,051 total training rows) improved performance on Gulf feedback[cite: 1]:
| Model | Gulf Macro F1 |
|---|---:|
| Fine-tuned MARBERT | 0.857 |
| **Dialect-Aware MARBERT** | **0.866** (+0.009)[cite: 1] |

### Component Demonstrations
* **PII Masking:** Correctly masked synthetic identifiers (e.g., `"الهوية الوطنية 1044444444"` → `"الهوية الوطنية [ID]"`)[cite: 1].
* **NER:** Extracted `LOC` (`الرياض`, `الملك فهد`) and `PER` (`أحمد العلي`) with high confidence (> 0.94) on a synthetic Arabic complaint[cite: 1].
* **Semantic Search & Re-ranking:** Retrieved similar bilingual feedback cases from 8,046 indexed training documents via FAISS and re-ranked the top 20 candidates down to 10 using the Cross-Encoder[cite: 1].
* **Extractive QA:** On a short Arabic service document:
  * *Answerable question* (`"كم تبلغ رسوم خدمة تجديد شهادة الإقامة؟"`) → `"150 ريالاً،"`
  * *Unanswerable question* (`"هل توجد خصومات للطلاب أو كبار السن على رسوم الخدمة؟"`) → `None` (correctly abstained)[cite: 1]

---

## Technologies Used
* **Python 3** (Google Colab with A100 GPU runtime)
* **Hugging Face:** `transformers==4.57.3`, `datasets`, `accelerate`
* **Retrieval & Search:** `sentence-transformers`, `faiss-cpu`
* **ML & Data Processing:** `scikit-learn`, `pandas`, `numpy`, `torch`, `matplotlib`[cite: 1]

---

## How to Run the Notebook

1. Open the Jupyter notebook in **Google Colab** and switch the runtime to **GPU** (`Runtime > Change runtime type > GPU`)[cite: 1].
2. Place `bayan_feedback.csv` in your Google Drive (e.g., `/content/drive/MyDrive/Natural Language Processing/Data/`) or upload it directly to `/content/`[cite: 1].
3. Run the setup cell to install required dependencies:
   ```bash
   pip install -q "transformers==4.57.3" datasets accelerate sentence-transformers faiss-cpu



## Limitations & Future Improvements

### Limitations
* **PII Masking Coverage:** Regex patterns mask common emails, Saudi mobile numbers (`+9665`/`05`), and 10-digit IDs starting with `1` or `2`, but do not guarantee complete coverage of names, addresses, or non-standard formats.
* **Model Language Fit:** `UBC-NLP/MARBERT` is primarily optimized for Arabic and Arabic dialects; since nearly half of the training set is English (`3,903` rows), a truly multilingual backbone (such as `XLM-RoBERTa` or `mDeBERTa`) could further boost English performance.
* **Classification Errors:** Some overlapping topics (e.g., `transport`, `billing`, `outage`, `account_access`) were occasionally misclassified as `appointments` or `billing`.
* **QA Scope:** The QA module uses a pretrained model (`deepset/xlm-roberta-base-squad2`) as a demonstration and is not fine-tuned on the Bayan dataset.

### Future Improvements
* Expand PII anonymization by combining regex rules with NER-based redaction.
* Benchmark multilingual Transformers (e.g., `xlm-roberta-base`, `bert-base-multilingual-cased`) and ensemble Arabic/English models.
* Perform hyperparameter tuning, class-weighting, and confusion-matrix analysis on validation data to reduce topic overlap errors.
* Fine-tune the QA model on domain-specific Arabic/English government service FAQs.
* Deploy the `analyze()` pipeline as a REST API (e.g., FastAPI) with a lightweight demo UI.[cite: 1]

## Team Members & Repository Link

### Team Members
* **[Majed Albarrak]** 
* **[Majed Almutiri]** 


### Repository Link
* **GitHub Repository:** [SDAIA Academy — BAYAN Project]([https://github.com/SDAIAAcademy]))
