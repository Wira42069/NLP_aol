# Emotion and Aspect Analysis of Indonesian Product Reviews for Small Online Sellers

**Technical Report - COMP6885001 Natural Language Processing, Final Project**

Team: `<names + student IDs>` &nbsp;|&nbsp; Class: `<class>` &nbsp;|&nbsp; Date: `<date>`

> **Draft status.** This draft was written with an AI assistant (see Section 10). Every number comes from
> `docs/report_tables.md`, which `src/make_report_tables.py` generates from `results/`. Sections marked
> **TODO (team)** need information only the team has: the user study, annotations and decisions. Before
> submission the team must rewrite the prose in its own words, check every claim and verify every reference.

---

## Abstract

Small online sellers receive more free-text reviews than they can read, and a star rating does not tell
them *how* a customer feels or *what about*. We built a CPU-only NLP application with three parts:

- It classifies Indonesian Tokopedia reviews into five emotions (anger, fear, happy, love, sadness).
- It splits each review into clauses and links every clause to a business aspect: shipping, product
  quality, packaging, pricing or seller service.
- It aggregates the results into a prioritised dashboard in which every claim is backed by quoted
  reviews.

We used 5,246 de-duplicated reviews from PRDECT-ID and compared a TF-IDF + Logistic Regression baseline
with five experimental factors under 5-fold cross-validation: text normalisation, representation,
classifier, hyper-parameters and training-set size. We also compared frozen and fine-tuned IndoBERT
models. The configuration was selected by cross-validation only, using coordinate descent. The selected
model uses raw text, word and character n-gram TF-IDF, and a class-balanced, temperature-scaled logistic
regression.

On the held-out test set (used only after model selection) this model reaches Macro-F1 **0.632** (95 % CI 0.590-0.672), against **0.572**
for the baseline. That gain is significant: paired bootstrap Δ = +0.060, McNemar p = 0.033. The model
takes well under 1 ms per review on a laptop CPU and is a 1.4 MB file. IndoBERT-base, partly fine-tuned on the
same laptop CPU, was the most accurate model (Macro-F1 **0.667**, 95 % CI 0.623-0.706). Its +0.035 lead
over the deployed model is not significant on 525 test reviews (bootstrap CI -0.010 to +0.078, McNemar
p = 0.071). It is also two orders of magnitude slower (about 70 ms per review) and 350 times larger (498 MB). Its
probabilities were less well calibrated (ECE 0.096 vs. 0.064) until a temperature fitted on its validation
set brought them to 0.068. A power analysis shows that 525 test reviews give only about a 44 % chance of
detecting a gap of this size, so the comparison is inconclusive rather than a tie. We therefore deploy the linear model. Frozen IndoBERT features with a linear head
scored 0.593 and did not beat it.

Most errors (89 %) are between emotions of the same polarity. Negation raises the error rate 1.8 times.
Confidence is informative: the most confident half of the predictions is 79 % accurate.

---

## 1. Introduction

### 1.1 Background
Indonesian e-commerce is dominated by marketplaces such as Tokopedia, where millions of micro, small and
medium enterprises (UMKM) sell directly to consumers. After every purchase the buyer can leave a star
rating and a free-text review. These reviews are written in informal Indonesian. They contain:

- abbreviations (*bgt*, *brg*, *udh*);
- elongations (*bagusss*);
- typos;
- English words (*recommended*, *fast respon*);
- emoji, which in our data have often been lost in encoding and appear as "??".

These reviews are the most detailed feedback a small seller gets, but a one- or two-person business cannot
realistically read hundreds of them.

### 1.2 Real-world problem
A star rating tells the seller *that* a customer is unhappy, but not *how* or *why*. The distinction
matters because each negative emotion calls for a different response:

| Emotion | Typical cause in a review | What the seller should do |
|---|---|---|
| anger | feels cheated: wrong item, no response, refund refused | apologise, fix, respond quickly |
| fear | worried: authenticity, safety, "will it arrive / does it work?" | reassure, clarify product information |
| sadness | disappointed: quality or size below expectation | fix the description, quality control |

The data confirm that ratings hide this. In PRDECT-ID, 1-star reviews split almost evenly into anger
(31 %), fear (32 %) and sadness (36 %); see Table 3.2 and Figure 1.

![Figure 1 - Star rating vs. emotion](../results/fig_rating_emotion.png)

### 1.3 Target users and stakeholders
- **Primary users:** small online sellers (UMKM owners and their customer-service staff) on Tokopedia or
  similar marketplaces, who need to know what to fix first.
- **Secondary users:** marketplace category managers or seller-support teams who monitor many shops.

### 1.4 Problem statement
Given the reviews of a shop, the system should:

1. classify each review into one of five emotions;
2. find which business aspects each part of a review talks about, and with which emotion;
3. turn this into priorities a seller can act on.

It must do so on an ordinary laptop CPU and say honestly when its output should not be trusted.

### 1.5 Objectives
1. Build an emotion classifier for informal Indonesian reviews and **justify** it against a baseline and
   alternative conditions with systematic, reproducible experiments, including a pretrained transformer.
2. Add clause-level aspect analysis, so mixed reviews ("fast shipping *but* broken item") are not reduced
   to one label.
3. Deliver a working dashboard for single reviews and for whole CSV exports.
4. Analyse errors, robustness to typos and slang, calibration and computational cost.
5. Evaluate usefulness and usability with target users.

### 1.6 Scope
**In scope:**

- the five PRDECT-ID emotions;
- Indonesian text;
- one emotion per review for training, with clause-level emotions at inference time;
- five aspects;
- CPU-only deployment.

**Out of scope:**

- scraping reviews automatically;
- other languages;
- generating replies to customers;
- replacing a human's reading of individual critical reviews.

---

## 2. NLP Fundamentals

### 2.1 What is NLP?
Natural Language Processing (NLP) is the field of computing that makes human language, written or spoken,
processable by machines. It covers both *understanding* language (classification, extraction, retrieval,
question answering) and *generating* it (summarisation, translation, dialogue).

Language is hard for computers because meaning depends on several levels at once:

- **Morphology** (word form): *pengiriman* = *peng-* + *kirim* + *-an*.
- **Syntax** (word order): *tidak bagus* vs. *bagus tidak*.
- **Semantics** (meaning).
- **Pragmatics** (context and intent): "*Mantap, baru dipakai sehari langsung rusak*" ("Great, broke after
  one day of use") is sarcastic.

This project is a natural-language-understanding application. It combines **text classification**
(emotion) with lightweight **information extraction** (aspect mentions).

### 2.2 The NLP pipeline used in this system

```
review text
  -> tokenisation into word n-grams (1-2) and character n-grams (3-5, inside word boundaries); lower-casing
  -> feature representation: sparse TF-IDF vectors (32,637 features)
  -> classifier: multinomial logistic regression -> softmax over 5 emotions -> temperature scaling
  -> post-processing: confidence band, "mixed / uncertain" flag, word-level explanation
  -> clause segmentation -> aspect tagging (lexicon + edit-distance fuzzy match) -> per-clause emotion
  -> aggregation per shop: aspect x emotion, priorities with evidence quotes
```

Every choice in this pipeline was **made by experiment** (Section 5), not assumed. That includes the
choice to *not* normalise the text before the classifier.

### 2.3 Concepts used and why they matter here

**Tokenisation.** Tokenisation splits text into units. We use two tokenisers:

- **Word tokens:** sequences of at least two alphanumeric characters.
- **Character n-grams within word boundaries** (scikit-learn `char_wb`): *bagus* is padded to " bagus " and
  cut into " ba", "bag", "agu", ..., "gus ".

IndoBERT uses **WordPiece** subword tokenisation (a 30,521-entry vocabulary), which splits rare words into
frequent pieces.

**Normalisation.** Normalisation maps spelling variants to one form, so that they share statistics. It
includes lower-casing, removing URLs and mentions, collapsing elongations, and a slang dictionary
(*gak / ga / nggak* -> *tidak*). It is tested as experiment E1 rather than assumed to help. In the final
configuration it turned out to *hurt* (Section 7.1).

**Stopword removal and stemming.** Both shrink the vocabulary: stopword removal drops frequent function
words, and stemming reduces words to their stems. For *emotion* both are risky:

- Negations (*tidak*, *belum*) and intensifiers (*banget*) are exactly the words that carry emotion.
- Indonesian affixes carry meaning (*kecewa* vs. *mengecewakan*).

Our stopword list therefore keeps negations and intensifiers, and its effect is measured (E1). We did not
use stemming (e.g. Sastrawi): character n-grams already share information between *kirim*, *dikirim* and
*pengiriman* without removing the affixes.

**N-grams.** An n-gram is a contiguous sequence of *n* tokens.

- Word bigrams keep local order: "*tidak bagus*" is a different feature from "*bagus*".
- Character n-grams make the representation robust to typos and slang: *bagus*, *baguss* and *bgus* still
  share most of their character trigrams.

**Bag-of-Words and TF-IDF.** A document becomes a vector of feature weights; word order is ignored beyond
the n-gram window. TF-IDF down-weights features that appear in almost every document:

$$\text{tfidf}(t,d) = \big(1+\ln \text{tf}(t,d)\big)\cdot\Big(\ln\frac{1+N}{1+\text{df}(t)}+1\Big),$$

Each document vector is then L2-normalised. We use sub-linear tf and smoothed idf, as in scikit-learn.

**Text classifiers.**

- ***Multinomial and Complement Naive Bayes*** model P(words | class) and assume words are independent.
- ***Logistic Regression*** learns one weight vector per class and turns the scores into probabilities with
  the softmax $P(y=k\mid x)=\exp(w_k^\top x+b_k)/\sum_j \exp(w_j^\top x+b_j)$. It is trained with
  cross-entropy and an L2 penalty of strength $1/C$. *Class weighting* ("balanced") scales each review's
  loss by the inverse frequency of its class.
- A ***linear SVM*** maximises the margin with a hinge loss but gives no probabilities.
- ***LightGBM*** builds an ensemble of gradient-boosted decision trees.

On sparse, high-dimensional text with a few thousand examples, linear models are usually strong, because
every n-gram contributes additively.

**Word embeddings and FastText.** These are dense vectors learned from co-occurrence (the distributional
hypothesis: words that appear in similar contexts have similar meanings). FastText (Bojanowski et al., 2017) represents a word as
the sum of its character n-gram vectors, so it can embed unseen spellings. We tested FastText for aspect
matching and rejected it on the evidence (Section 7.5).

**Contextual embeddings, transformers and attention.** A transformer encoder (Vaswani et al., 2017) builds each token's
representation from all tokens in the sentence using self-attention,
$\text{Attention}(Q,K,V)=\text{softmax}(QK^\top/\sqrt{d_k})\,V$, stacked over many layers. As a result the
vector for *cepat* differs between "*pengiriman cepat*" ("fast delivery") and "*cepat rusak*" ("breaks
quickly").

**BERT** (Devlin et al., 2019) is a transformer encoder pre-trained on unlabelled text with two objectives: *masked language
modelling* (predict 15 % of masked tokens from both sides) and next-sentence prediction. It is adapted to
a task by **fine-tuning**: its weights are updated together with a small classification head on the
`[CLS]` token.

**IndoBERT, the pretrained model we compared.** `indobenchmark/indobert-base-p1` (Wilie et al., 2020) has
these properties:

| Property | Value |
|---|---|
| Architecture | BERT-base encoder: 12 layers, hidden size 768, 12 attention heads, 124 M parameters |
| Pre-training objectives | masked language modelling and next-sentence prediction |
| Pre-training data | Indo4B, ~4 billion words of Indonesian news, social media, blogs and web text |
| Domain | general, fairly formal Indonesian; marketplace slang is under-represented |
| Input | WordPiece tokens (up to 512; we use 128) |
| Output | one 768-d vector per token |

We used it in two ways: as a frozen feature extractor (E6) and fine-tuned (E7); see Section 5.4.

`indobert-lite-base-p1` is an ALBERT variant (Lan et al., 2020). It shares one set of weights across all 12 layers and
factorises the embeddings to 128 dimensions, which cuts the parameters to 11.7 M. It does **not** cut
computation: the input still passes through 12 layers. On our CPU it was not faster, and it crashed during
encoding, so we report only IndoBERT-base.

IndoBERT's limitations here: it is large (~500 MB), slow on a CPU, and was not trained on review
language.

**Similarity measures.** We use two:

- cosine similarity between vectors, in the FastText experiment;
- normalised edit similarity between strings (Ratcliff/Obershelp, Python `difflib`), to match misspelled
  aspect words such as *pengirman* -> *pengiriman*.

**Calibration.** A classifier is calibrated if, among the predictions made with confidence *p*, a fraction
*p* is correct. We measure this with the Expected Calibration Error,
$\text{ECE}=\sum_b \frac{|B_b|}{n}\,|\text{acc}(B_b)-\text{conf}(B_b)|$, over 10 confidence bins. We
improve calibration with **temperature scaling**, $\text{softmax}(z/T)$ (Guo et al., 2017). It changes the
confidence but never the predicted class.

**Evaluation measures.**

- Precision, recall and F1 per class.
- **Macro-F1**, the unweighted mean of the per-class F1 scores. It is the headline metric because the
  classes are imbalanced (happy 33 % vs. anger 13 %) and every emotion matters equally to a seller.
- Accuracy and confusion matrices.
- 95 % bootstrap confidence intervals and paired significance tests (paired bootstrap, exact McNemar,
  paired t-test across folds).

### 2.4 Selected approach and its theoretical justification
The deployed model is a multinomial Logistic Regression with three properties:

- C = 1 with balanced class weights;
- features: word (1-2-gram) + character (3-5-gram) TF-IDF on raw, lower-cased text;
- temperature scaling (T = 0.68) on top.

It was selected by cross-validation (Section 6.1), and it also fits the project's constraints:

| Criterion | Why this approach fits |
|---|---|
| Problem | Informal text with many spelling variants: character n-grams match variants without a dictionary |
| Dataset | ~4.7k training reviews: a linear model over ~33k sparse features has low variance |
| Compute | Trains in seconds and predicts in well under 1 ms per review on a laptop CPU |
| Expected performance | Best of 58 cross-validated sparse-feature configurations; significantly better than the baseline on the test set |
| Deployment | A 1.4 MB scikit-learn file; no GPU, no 500 MB download, seven runtime packages |
| Interpretability | Linear scores decompose exactly into per-word contributions, shown in the app and unit-tested |
| Calibration | Probabilistic model plus temperature scaling: confidence bands with measured accuracy |

---

## 3. Dataset and Data Preparation

### 3.1 Source
We use **PRDECT-ID**, the *Product Reviews Dataset for Emotions Classification Tasks - Indonesian*
(Sutoyo et al., 2022, *Data in Brief*; available on Mendeley Data). Its reviews were collected from
Tokopedia across 29 product categories. Each review is annotated with one of five emotions and a
sentiment. The raw CSV is downloaded manually into `data/raw/`; it is not redistributed in this
repository.

### 3.2 Characteristics

**Table 3.1 - Dataset after de-duplication**

| Item | Value |
|---|---|
| Rows in the raw file | 5,400 |
| Near-duplicates removed (MinHash LSH, Jaccard ≥ 0.85) | 154 |
| Reviews used | 5,246 |
| Tokens / word types | 84,063 / 8,439 (52.9 % of types occur once) |
| Mean review length | 16.2 words |

**Table 3.2 - Star rating x emotion (raw file).** Neither positive emotion ever receives 1 or 2 stars, but
the three negative emotions are spread almost evenly over 1-star reviews.

| Rating | anger | fear | happy | love | sadness |
|---|---|---|---|---|---|
| 1 | 575 | 590 | 0 | 0 | 667 |
| 2 | 75 | 198 | 0 | 0 | 288 |
| 3 | 45 | 129 | 54 | 3 | 231 |
| 4 | 2 | 3 | 352 | 25 | 13 |
| 5 | 2 | 0 | 1,364 | 781 | 3 |

Negative reviews are longer than positive ones, because customers explain what went wrong: the mean is
22.0 words for fear and 12.6 for happy (Figure 2). The sentiment label is fully determined by the emotion
(happy and love are positive; there are 0 conflicts), so it adds no information.

![Figure 2 - Review length per emotion](../results/fig_length_by_emotion.png)

### 3.3 Distribution and class imbalance
The emotions are distributed as follows: happy 32.7 %, sadness 22.5 %, fear 17.0 %, love 15.0 %, anger
12.8 %. That is an imbalance ratio of 2.6 : 1. We handle it in three ways:

- stratified splitting;
- macro-averaged metrics;
- class weighting in the model, which the experiments chose (E4).

Categories were sampled at up to 200 reviews each, so the category mix is uniform rather than the natural
mix of a real shop.

### 3.4 Data quality
- **Near-duplicates.** 154 near-duplicate reviews were removed with MinHash LSH (Broder, 1997; 128
  permutations) *before* splitting, so copy-pasted reviews cannot leak between train and test. That
  de-duplication hashed whitespace tokens with punctuation attached, so "*Barang sesuai, Terima kasih*"
  and "*barang sesuai Terima kasih*" both survived. A later audit (`src/leakage_audit.py`) re-hashed the
  corpus without punctuation. It found 33 remaining near-duplicate pairs (Jaccard ≥ 0.85; median 2 tokens,
  e.g. "*TOP BGT*"). 30 lie inside train+val and 3 cross into the test set. 7 of the 33 pairs carry
  different emotion labels, a small sign of label noise. Removing the 3 affected test reviews moves the
  deployed model's test Macro-F1 from 0.632 to 0.631, so leakage does not explain the test score. The
  dataset was not changed afterwards, because that would have changed every reported number.
- **Lost emoji.** 729 reviews (13.9 %) contain "??" where an emoji was lost during encoding.
- **Very short reviews.** 375 reviews have three words or fewer ("*Mantap*", "*Ok gan*"). They carry little
  signal for telling happy from love.
- **Label subjectivity.** Emotion labels are judgements. The label-noise audit (Section 7.3) lists reviews
  whose gold label is debatable.

**Table 3.3 - Most distinctive words per emotion** (weighted log-odds with an informative Dirichlet prior,
Monroe et al., 2008; train+val only):

| Emotion | Top words (z-score) |
|---|---|
| anger | jelek (9.3), dikirim (7.8), parah (7.3), malah (6.6), gw (5.7) |
| fear | tidak (9.5), ga (7.2), saya (6.9), hati (6.5), yg (6.3) |
| happy | cepat (22.4), bagus (19.5), sesuai (16.6), aman (16.0), baik (14.3) |
| love | banget (15.7), recommended (14.1), mantap (12.2), seller (11.3), suka (8.7) |
| sadness | kecewa (19.8), mengecewakan (9.3), tidak (9.0), kurang (7.4), tipis (6.8) |

Fear is marked mostly by negations and warnings (*tidak*, *ga*, *hati*-hati) rather than by explicit fear
words. This is one reason it is the hardest class. Love is marked by intensity and loyalty (*banget*,
*recommended*, *langganan*) rather than by different topics from happy, which explains the happy/love
confusion.

### 3.5 Split and leakage control
After de-duplication, a stratified 10 % **test set** (525 reviews) is held out. The remaining 90 % (4,721
reviews) is divided into 5 stratified CV folds, and every modelling decision is made on CV scores. We use
seed 42 throughout.

We also keep a copy of the test set with synthetic typos (`text_noisy`) to measure robustness. It drops
vowels and repeats letters in 20 % of the words; 439 of the 525 test reviews changed.

**Honesty note:** during development the test-set evaluation was run more than once: first for the
pass-1 model, then again after the selection was extended. Every selection decision was still made on
CV scores only (Section 5.3 and the AI log, row 12).

### 3.6 Preprocessing
Experiment E1 compared four presets:

| Preset | Steps |
|---|---|
| `raw` | none; the vectoriser only lower-cases |
| `cleaned` | lower-case; remove URLs, HTML and mentions; collapse elongations; remove punctuation |
| `cleaned_slang` | `cleaned` + a 51-entry slang dictionary |
| `cleaned_slang_stopwords` | `cleaned_slang` + stopword removal that keeps negations and intensifiers |

With word features only, cleaning and slang normalisation helped. With the final word+character features,
**raw text was best**: CV Macro-F1 0.634, against 0.621 for `cleaned` and 0.613 for `cleaned_slang`
(Section 6.1).

**Was the slang dictionary simply too small?** E1 used a 51-entry hand-written list. A follow-up check
(E1b, `src/extra_experiments.py`, same folds, Table 6.2b) repeated it with the ~15,000-entry
*new_kamusalay* colloquial lexicon. Under E1's word-only setting the large dictionary does help more:
0.588 against 0.580 with the small list and 0.559 for raw text. With the deployed word+character features
it still lowers CV Macro-F1 (0.612 against 0.634). Applied to the word branch only, with the character
n-grams kept on raw text, it gives 0.639 (+0.005, paired t-test p = 0.35), which is within fold-to-fold
noise (std 0.011). The conclusion of E1 therefore holds with a realistic dictionary, and the deployed
model was not changed. The app's `TextNormalizer` can now use either dictionary (`slang="builtin"` or
`"kamusalay"`).

### 3.7 Data representation
The deployed model uses **32,637 sparse features**:

- 10,833 word 1-2-grams (min_df 2);
- 21,804 character 3-5-grams within word boundaries (min_df 3).

TF uses sub-linear scaling, each block is L2-normalised, and the two blocks are concatenated.

### 3.8 Dataset limitations and potential bias
- **One platform, one collection period, uniform category sampling.** Other shops, platforms or new slang
  may behave differently.
- **No neutral class.** Five emotions do not cover neutral reviews or surprise, so a neutral review is
  forced into one of the five labels.
- **Subjective annotation.** No inter-annotator agreement is published for these labels. Section 8 measures
  human agreement on a sample.
- **Simplified typos.** The synthetic typos are a simplified model of real misspellings.

---

## 4. System Design and Implementation

### 4.1 Architecture

```
                    OFFLINE (research, src/)                                   ONLINE (app/, CPU)
PRDECT-ID CSV -> data_loader.py -> dataset.csv + split.json       Seller uploads CSV / pastes review
                 (MinHash de-dup, stratified split, typo copy)                     |
                        |                                         inference.py: emotion_model.joblib
          experiments.py (5-fold CV: B0, E1-E5, coordinate        -> probabilities, confidence band,
                          descent, ablation, E6)                      mixed flag, word contributions
          train_transformer.py (IndoBERT E6/E7, CPU)              aspects.py: clauses -> aspect (lexicon
                        |                                            + fuzzy) -> clause emotion
          train_final.py (finalists, test set, significance,      insights.py: aspect x emotion,
                          robustness, calibration)                   priorities + evidence quotes
          evaluate.py (errors, phenomena, bands, behavioural)                      |
          models/emotion_model.joblib + results/*  ---------------------->  Streamlit UI (3 pages)
```

### 4.2 NLP pipeline and model
The model is one scikit-learn `Pipeline`:

1. an optional normaliser (`TextNormalizer`, not used by the final configuration);
2. a `FeatureUnion` of two `TfidfVectorizer`s;
3. a `TemperatureScaledClassifier` wrapping `LogisticRegression`.

Because it is a single object, exactly the same preprocessing runs in training, in evaluation and in the
app.

The temperature is fitted on 5-fold out-of-fold logits of the training data, never on the test set. It
divides all logits by the same T, so a check in the code asserts that no prediction changes.

### 4.3 Aspect analysis
`aspects.py` splits a review into clauses at sentence punctuation, commas and contrast connectives
(*tapi, namun, padahal, sayangnya, ...*). Fragments shorter than two words are merged into the previous
clause. Each clause is then tagged in two ways:

1. by a lexicon of about 120 aspect words, matched with common suffixes (*-nya, -an, -in, -kan*);
2. by edit-distance fuzzy matching for words of 4 or more letters (similarity ≥ 0.80, or ≥ 0.85 for short
   words).

**Context for ambiguous words.** Some lexicon words are generic adjectives, such as *cepat* ("fast"),
*lambat* ("slow"), *rapi* ("neat"), *bagus* ("good") and *jelek* ("bad"). On their own they say nothing
about the aspect: "*rasanya enak dan cepat habis*" ("tastes good and runs out fast") is not about
shipping. Such a word now attaches to an aspect noun among the three content words before it ("*kurir
cepat*" → Shipping, "*kualitas bagus*" → Product Quality). It keeps its default aspect only when no other
aspect word is nearby. A few extra rules apply:

- a conjunction stops the search unless the word before it is evaluative ("*packing aman dan rapi*");
- English *fast/slow* attach forward ("*fast delivery*");
- adverbial *cepat/lambat* before a failure verb (*rusak, habis, mati...*) means Product Quality;
- receipt verbs (*datang, diterima*) count as Shipping only when the clause has no other aspect.

The rule changed 42 of the 1,652 test clauses. The AI assistant read all 42 and judged 38 better, 3 worse
and 1 unclear. That reading is an AI judgement: the team should confirm it in
`results/aspect_disambiguation_changes.csv`. Eleven unit tests fix the intended behaviour.

**A clause can have several aspects.** "*packing rapi, harga murah*" is about both packaging and price.
The dashboard's matrix, priorities, strengths, evidence and aspect filter therefore count a clause for
*every* aspect it mentions (`all_aspects`). An earlier version counted only the first one.

The emotion classifier is then applied to each clause.

### 4.4 Explanations
For a linear model the score of class *k* is $\sum_j x_j w_{kj} + b_k$. The contribution of feature *j* is
therefore exactly $x_j (w_{kj}-\bar w_{j})$; we subtract the mean weight over classes because the softmax
is invariant to adding the same amount to every class score.

- Word n-gram contributions are credited only to the adjacent positions where the n-gram actually occurs.
  The text is tokenised with the vectoriser's own preprocessor and tokenizer, so "*kurir lama*" is
  credited to *kurir* and *lama*, not to a later *lama* elsewhere in the review. An earlier version
  credited a bigram to every occurrence of its words.
- Character n-gram contributions are split equally among the words that contain them.

Three unit tests check the explanations:

- the word scores add up to the model's score;
- the weights reproduce the deployed model's probabilities, temperature included;
- a bigram's contribution goes only to its two adjacent words.

The highlighted words therefore explain the very numbers the seller sees.

### 4.5 Application
`app/app.py` is a Streamlit app with three pages:

1. **Review Inspector.** For one review it shows:
   - the emotion and its probabilities;
   - a confidence band, with the accuracy measured on the test set for that band;
   - a "mixed / uncertain" warning when the top two emotions are within 0.15 of each other;
   - highlighted words;
   - a table of clauses and their aspects.
2. **Seller Dashboard.** For a whole CSV export it offers:
   - CSV upload with automatic text-column detection;
   - headline numbers (KPIs);
   - "What should I fix first?": aspects ranked by their share of negative reviews, with the customers'
     own words as evidence;
   - an aspect x emotion heat-map;
   - a "Needs a human look" queue;
   - filters and CSV downloads.
3. **Model & Evaluation.** Shows the measured performance and limitations, read live from `results/`.

**Language.** A sidebar switch shows the whole interface in English or Bahasa Indonesia. That covers the
labels, the help texts, the emotion and aspect names and the "What should I fix first?" sentences. The
data values in tables and downloads stay in English, so an exported file is the same in both languages.

**Input handling.** CSV exports are read as UTF-8 (with or without the BOM Excel adds) or Latin-1. The
separator is sniffed among `,` `;` tab and `|` only, because pandas' own sniffer split a one-column file
on a letter. The text column is guessed from known names, or else from the longest text. A review with no
letters at all (emoji, numbers or punctuation only) is flagged "no words" and sent to the human-review
queue instead of being shown as a confident label. Widget interactions such as filters re-run the script,
but they no longer re-read the uploaded file and wipe the results.

Six headless tests (Streamlit `AppTest`, `tests/test_app_smoke.py`) drive the app. They:

- enter a review, and a punctuation-only review, in the Review Inspector;
- load the 50 demo reviews and run the batch analysis;
- upload a semicolon-separated CSV, run it, filter by emotion and aspect, and check that the results and
  both download buttons survive (this test fails on the earlier code);
- open the evaluation page;
- run every page in Bahasa Indonesia.

They check that no page raises an exception and that each page shows its key output.

### 4.6 Frameworks and libraries
**Runtime:** scikit-learn 1.7.2 (Pedregosa et al., 2011), pandas, NumPy, SciPy, Streamlit, Plotly.

**Research only:**

- datasketch (MinHash);
- LightGBM;
- gensim (FastText);
- PyTorch 2.14 (CPU) and Hugging Face Transformers 5.20 (IndoBERT);
- matplotlib;
- pytest.

### 4.7 Implementation quality
- **Reproducibility:** fixed seeds and a committed split.
- **Experiment cache:** a per-configuration CV cache, keyed by the fold contents and the scikit-learn
  version.
- **Traceable numbers:** every table is generated from `results/`.
- **Tests:** 45 automated tests (`pytest -q`, about 1-2 minutes; parametrised cases counted separately).
  - 38 unit tests cover split disjointness, normalisation, clause splitting, fuzzy matching, the aspect
    context rule (11 cases), multi-aspect counting, insight ranking, calibration and significance helpers,
    temperature scaling, probability normalisation, explanation faithfulness (including bigram
    attribution), the CSV reader (7 cases), text-column guessing, the "no words" flag and the labelling helper's
    answer validation.
  - A crash-and-resume test kills a tiny BERT fine-tuning run in the middle of an epoch, restarts it, and
    checks that the final weights match an uninterrupted run (to within 1e-6).
  - Six headless app tests (Section 4.5).
  - Outside pytest, `src/edge_cases.py` runs 22 edge-case checks (Section 8.1).
- **Memory safety:** the transformer script waits for free memory, retries a batch after an out-of-memory
  error, and writes a resume point every 40 training steps (Section 7.6).

---

## 5. Experimental Methodology

### 5.1 Research questions
- **RQ1** Which representation and classifier work best for Indonesian review emotions under a CPU budget?
- **RQ2** Does text normalisation help, and does the answer depend on the representation?
- **RQ3** How does performance grow with the amount of training data?
- **RQ4** Does a pre-trained Indonesian transformer beat sparse models here, and at what computational
  cost?
- **RQ5** How robust and how well calibrated is the system on noisy real-world text, and where does it
  fail?

### 5.2 Baseline and experimental conditions
| ID | Condition | Varied | Held fixed |
|---|---|---|---|
| B0 | Baseline | raw text, TF-IDF word unigrams, Logistic Regression (C = 1) | - |
| E1 | Normalised text | raw / cleaned / + slang / + stopwords | word 1-2-gram TF-IDF, LR |
| E2 | Feature representation | BoW, TF-IDF 1-gram, 1-2-gram, char 3-5-gram, word+char | best E1 text, LR |
| E3 | Model | Multinomial NB, Complement NB, LR, linear SVM, LightGBM | best E1 + E2 |
| E4 | Hyper-parameters | C ∈ {0.03, 0.1, 0.3, 1, 3, 10, 30} x class weighting {none, balanced} | best E1-E3 |
| P2, P3 | Coordinate descent | each factor re-chosen with the others fixed at the current best | - |
| A | Ablation | final configuration with one component changed | - |
| E5 | Training data | 10, 25, 50, 75, 100 % of each training fold | final configuration |
| E6 | Contextual embeddings | frozen IndoBERT mean-pooled vectors (standardised) + LR; C ∈ {0.001, 0.003, 0.01, 0.03, 0.1, 0.3} × class weight {none, balanced}, the same tuning budget as E4 | same folds |
| E7 | Fine-tuned transformer | IndoBERT-base, top 6 of 12 layers fine-tuned on CPU | fold-0 train/val, test once |

### 5.3 Procedure
1. **Scoring.** Every condition from B0 to E6 is scored on the same 5 CV folds of the 90 % train+val
   portion, and reported as mean ± std.
2. **Greedy first pass (E1-E4).** Each stage keeps the best setting of the previous one.
3. **Coordinate descent.** The early stages ran while the later factors were still at their defaults; for
   example, the text preset was chosen with word n-grams and C = 1. Factors can interact, so the search
   continues as coordinate descent: every factor is re-chosen with the others fixed, until a full pass
   changes nothing. It converged after pass 3. LightGBM is not repeated in the later passes: one run takes
   16 minutes, and it was 0.024 below LR in E3.
4. **Test evaluation after selection.** Every finalist is trained on the full 90 % and scored on the test
   set. No selection decision uses the test set. It was, however, opened more than once (see the list
   after this procedure):
   - the majority-class floor;
   - B0;
   - the previously deployed LightGBM system;
   - the pass-1 choice;
   - the converged choice;
   - IndoBERT frozen + LR;
   - fine-tuned IndoBERT, trained on fold-0 train with the epoch chosen on validation.
5. **Significance.** We use a paired bootstrap of the Macro-F1 difference (2,000 resamples) and an exact
   McNemar test.
6. **Robustness.** We use the typo copy of the test set; a typo-rate curve from 0 to 50 % of words (3
   random draws per level); and two formal -> slang substitution tests, one with dictionary slang and one
   with unseen slang.
7. **Error analysis.** On the deployed model: confusion pairs, linguistic-phenomenon detectors with
   Fisher's exact test, confidence bands, a label-noise audit, and 44 behavioural probes (Section 7).

**How often the test set was used.** We list every use, so the reader can judge how "held-out" it still
is:

1. the pass-1 model was scored during development;
2. all finalists were scored again after coordinate descent changed the selection (Section 3.5; the
   decision was made on CV scores only);
3. `train_final.py` was re-run several times as finalists, timings and robustness tests were added. Each
   run re-scores the same fixed models;
4. follow-up analyses scored the existing models on test copies without changing them: the typo-kind
   test, the leakage audit, the power analysis, and IndoBERT's temperature scaling and INT8 quantisation.
   The temperature was fitted on the validation split only (Section 7.2).

The negation-scope and large-dictionary experiments (E8, E1b) used CV only. Neither was adopted, so the
deployed model is the one chosen by CV before the first test run.

### 5.4 Model configuration
**Table 5.1 - Final configurations**

| Item | Deployed model | IndoBERT-base E7 |
|---|---|---|
| Input | raw text, lower-cased by the vectoriser | WordPiece, max 128 tokens |
| Representation | word 1-2-gram TF-IDF (min_df 2) + char_wb 3-5-gram TF-IDF (min_df 3), sub-linear tf | contextual, 768-d `[CLS]` |
| Classifier | multinomial LR, L2, C = 1, class_weight = balanced, lbfgs | linear head |
| Probability layer | temperature scaling, T = 0.68 (fitted on training OOF logits) | softmax |
| Training | 4,721 reviews, about 20 s including the 5-fold temperature fit | 3,776 reviews; lr 3e-5, batch 16, 3 epochs, 10 % warm-up, weight decay 0.01 |
| Fine-tuning strategy | - | embeddings + lower 6 layers frozen, top 6 + head trained; gradient checkpointing; length-bucketed batches; best epoch by validation Macro-F1 |

**Why IndoBERT is only partially fine-tuned.** The laptop has 16 GB of RAM shared with other programs.
Full fine-tuning needs about 3 GB more memory than was free, and two runs crashed with out-of-memory
errors. Freezing the lower layers keeps the general lexical and syntactic features and removes their
gradients, optimiser state and stored activations. This is a resource constraint, and E7 is therefore not
the best possible IndoBERT result.

### 5.5 Metrics
- **Headline:** Macro-F1.
- **Also reported:** accuracy, macro precision and recall, weighted F1, per-class F1, confusion matrix.
- **Robustness:** Macro-F1 on the typo-injected text and the prediction flip rate.
- **Calibration:** ECE.
- **Deployment cost:** CPU latency, model size and training time.

---

## 6. Results

### 6.1 Cross-validation (5 folds, 4,721 reviews)

**Table 6.1 - Main conditions** (mean ± std; the full table, the coordinate-descent passes and the
per-fold t-tests are in `docs/report_tables.md`)

| Stage | Condition | CV Macro-F1 | Δ vs. B0 (paired t-test p) |
|---|---|---|---|
| B0 | raw text, TF-IDF 1-gram, LR | 0.5789 ± 0.0088 | - |
| E1 | raw / cleaned / cleaned + slang / + stopwords (word 1-2-grams) | 0.5594 / 0.5691 / **0.5796** / 0.5769 | -0.019 (0.029) / ... / +0.001 (0.60) |
| E2 | BoW / TF-IDF 1 / TF-IDF 1-2 / char 3-5 / **word + char** | 0.5837 / 0.5877 / 0.5796 / 0.5962 / **0.6067** | word+char +0.028 (0.0001) |
| E3 | MNB / CNB / **LR** / linear SVM / LightGBM | 0.5430 / 0.5771 / **0.6067** / 0.5908 / 0.5826 | MNB -0.036 (0.035) |
| E4 | best of 14: C = 0.3, balanced (pass-1 choice) | **0.6179 ± 0.0147** | +0.039 (0.0006) |
| P2 | text re-chosen -> **raw**; then C re-chosen -> **1** (balanced) | 0.6298 -> **0.6342 ± 0.0109** | - |
| P3 | no factor changes (converged) | 0.6342 | - |
| E6 | IndoBERT-base frozen mean-pool + LR, best of 12: C = 0.003, balanced | **0.6162 ± 0.0074** | +0.037 (< 0.001); vs. final -0.018 (0.012) |

![Figure 3 - Cross-validated conditions](../results/fig_experiments.png)

**Table 6.2 - Ablation of the final configuration** (CV Macro-F1 0.6342; one component changed at a time)

| Change | CV Macro-F1 | Δ |
|---|---|---|
| word 1-2-grams only (no character n-grams) | 0.5914 | **-0.043** |
| text = cleaned + slang dictionary | 0.6130 | -0.021 |
| text = cleaned + slang + stopwords | 0.6169 | -0.017 |
| class weighting off | 0.6170 | -0.017 |
| text = cleaned | 0.6207 | -0.014 |
| character 3-5-grams only (no word n-grams) | 0.6294 | -0.005 |

**Table 6.2b - Follow-up CV checks** (`results/extra_experiments_cv.csv`; same folds; Δ and paired t-test
against the reference shown)

| Check | Condition | CV Macro-F1 | Δ (p) |
|---|---|---|---|
| E1b, E1 setting (word 1-2-grams, LR) | raw text (reference) | 0.5594 | - |
| | cleaned + 51-entry slang list | 0.5796 | +0.020 (0.020) |
| | cleaned + 15k-entry kamusalay | **0.5880** | +0.029 (0.002) |
| E1b, deployed features (word + char, LR C = 1, balanced) | raw text (deployed, reference) | 0.6342 | - |
| | cleaned + 15k-entry kamusalay | 0.6117 | -0.023 (0.001) |
| | kamusalay on the word branch only, char on raw | 0.6387 | +0.005 (0.35) |
| E8, negation scope | `NEG_` prefix on the 3 words after a negator, word branch | 0.6387 | +0.004 (0.14) |
| | the same, keeping the original words as well | 0.6345 | +0.000 (0.92) |
| | `NEG_` prefix on both branches | 0.6368 | +0.003 (0.37) |

**E8, negation scope.** Negation is the deployed model's main failure (Section 7.3). We therefore tested
the classic fix for bag-of-words models. The (up to) three words after a negator (*tidak, gak, belum,
kurang, ...*) are rewritten as `NEG_word`, stopping at punctuation or a contrast word. "*tidak sesuai
gambar*" becomes "*tidak NEG_sesuai NEG_gambar*". The best variant gains +0.004 CV Macro-F1, smaller than
the fold standard deviation (0.013) and not significant (p = 0.14 over 5 folds). We did not adopt it.
This is a negative result: the character n-grams and the word bigram *tidak sesuai* apparently already
capture most of what the prefix adds, and the remaining negation errors need composition across longer
spans. Fine-tuned IndoBERT handles those better (Section 7.2).

**E5 learning curve.** CV Macro-F1 is 0.510 with 10 % of each training fold, 0.568 with 25 %, 0.601 with
50 %, 0.613 with 75 % and 0.634 with 100 %. It is still rising at 100 % (Figure 4).

![Figure 4 - Learning curve](../results/fig_learning_curve.png)

### 6.2 Test set (525 reviews)

**Table 6.3 - Finalists on the held-out test set**

| Model | Macro-F1 [95 % CI] | Acc. | Macro-F1 (typos) | ECE | ms / review | Size |
|---|---|---|---|---|---|---|
| Majority class | 0.099 | 0.328 | 0.099 | - | - | - |
| B0 baseline | 0.572 [0.528, 0.619] | 0.623 | 0.551 | 0.062 | 0.01 | 0.2 MB |
| Previous system (OVR LightGBM) | 0.598 [0.552, 0.639] | 0.636 | 0.580 | 0.043 | 0.46 | 16.3 MB |
| Pass-1 choice (cleaned + slang, C = 0.3) | 0.618 [0.575, 0.657] | 0.642 | 0.599 | 0.059 | 0.30 | 1.2 MB |
| **Deployed (raw, C = 1)** | 0.632 [0.590, 0.672] | 0.661 | 0.605 | 0.064 | 0.26 | 1.4 MB |
| IndoBERT-base frozen + LR (E6, C = 0.003) | 0.593 [0.546, 0.633] | 0.623 | 0.563 | 0.039 | 88.5* | ~500 MB |
| IndoBERT-base fine-tuned (E7, CPU) | **0.667 [0.623, 0.706]** | **0.701** | **0.636** | 0.096 | 51.3 | 498 MB |

The classical models are trained on all 4,721 train+val reviews. Fine-tuned IndoBERT is trained on the
3,776 training reviews only, because the 945 validation reviews choose its best epoch. The frozen model's
LR head uses all 4,721 reviews.

**Timings.** Each timing is the median of 7 passes over the 525 test reviews (3 passes for fine-tuned
IndoBERT), all in the same run. *The frozen model was timed while encoding.

The laptop was shared with other programs, so timings changed between runs even with medians. The
deployed model measured 0.11-0.54 ms per review across six runs, and fine-tuned IndoBERT 46-73 ms
across four (the table shows the latest run). Small
differences between the sub-millisecond models are therefore noise. Only the orders of magnitude are
reliable: the linear models take well under 1 ms per review, and IndoBERT takes tens of milliseconds,
about 100-400 times slower.

**Table 6.4 - Is the deployed model really better?** (paired over the same 525 reviews)

| Deployed vs. | Δ Macro-F1 [95 % CI] | Bootstrap p | McNemar (right/wrong discordant) | McNemar p |
|---|---|---|---|---|
| B0 baseline | **+0.060 [0.023, 0.097]** | < 0.001 | 50 / 30 | **0.033** |
| Previous system | +0.034 [-0.006, 0.074] | 0.047 | 52 / 39 | 0.21 |
| Pass-1 choice | +0.014 [-0.018, 0.047] | 0.19 | 35 / 25 | 0.25 |
| IndoBERT frozen + LR | +0.039 [-0.008, 0.088] | 0.053 | 77 / 57 | 0.10 |
| IndoBERT fine-tuned | **-0.035 [-0.078, 0.010]** | 0.93 | 51 / 72 | 0.071 |

*Bootstrap p* is the share of resamples in which the deployed model is **not** better. For fine-tuned
IndoBERT the direction is reversed: it is better in 92.7 % of resamples (one-sided p = 0.073). It is right
on 72 reviews that the deployed model gets wrong, and wrong on 51 that the deployed model gets right
(McNemar p = 0.071). Neither test reaches 0.05 with 525 reviews, so the transformer's lead is suggestive
but not established.

**Is 525 reviews enough to tell?** Not really (`src/power_analysis.py`). Suppose the true gap were exactly
the observed one: 4.0 points of accuracy, with 23 % of reviews discordant. Then an exact McNemar test on
525 reviews would reach p < 0.05 only about 44 % of the time (simulation; the Connor (1987) approximation
gives 47 %). About 1,200 test reviews would be needed for 80 % power. With 525 reviews, only a gap of
about 6 accuracy points would be detected reliably. The non-significant result is therefore
*inconclusive*. It does not show that the two models are equally accurate.

**Table 6.5 - Per-class results of the deployed model**

| Emotion | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| anger | 0.514 | 0.567 | 0.539 | 67 |
| fear | 0.453 | 0.483 | **0.467** | 89 |
| happy | 0.841 | 0.797 | **0.818** | 172 |
| love | 0.691 | 0.709 | 0.700 | 79 |
| sadness | 0.652 | 0.619 | 0.635 | 118 |

![Figure 5 - Confusion matrix of the deployed model](../results/fig_confusion_deployed.png)

### 6.3 Robustness and calibration
**Table 6.6 - Macro-F1 when typos are injected into x % of the words** (mean ± std over 3 random draws)

| Typo rate | B0 | Previous system | Pass-1 | Deployed | IndoBERT fine-tuned |
|---|---|---|---|---|---|
| 0 % | 0.572 | 0.598 | 0.618 | 0.632 | **0.667** |
| 10 % | 0.566 ± 0.017 | 0.584 ± 0.004 | 0.605 ± 0.010 | 0.614 ± 0.008 | **0.640 ± 0.012** |
| 20 % | 0.533 ± 0.020 | 0.573 ± 0.008 | 0.599 ± 0.022 | 0.606 ± 0.013 | **0.614 ± 0.009** |
| 30 % | 0.516 ± 0.010 | 0.578 ± 0.019 | 0.604 ± 0.011 | **0.614 ± 0.010** | 0.601 ± 0.016 |
| 40 % | 0.511 ± 0.018 | 0.573 ± 0.009 | 0.597 ± 0.002 | **0.599 ± 0.006** | 0.570 ± 0.011 |
| 50 % | 0.489 ± 0.007 | 0.567 ± 0.018 | **0.588 ± 0.007** | 0.587 ± 0.020 | 0.528 ± 0.006 |

![Figure 6 - Robustness curve](../results/fig_robustness_curve.png)

The two model families degrade very differently:

- **Fine-tuned IndoBERT** is the best model up to 20 % typos, which is the rate of the typo copy used in
  Table 6.3. Beyond that it falls fastest: from 30 % on the deployed model is better, and at 50 % IndoBERT
  keeps only 79 % of its clean Macro-F1, below even the previous system.
- **The deployed model** keeps 93 % at 50 % typos, and B0 keeps 85 %.

A plausible reason is tokenisation. WordPiece cuts a misspelled word into rare sub-word pieces that the
model hardly saw during fine-tuning on mostly clean reviews. The character n-grams of a misspelled word,
by contrast, still largely overlap with those of the correct spelling.

**Slang substitution.** We replaced formal words with frequent informal forms (*yang -> yg*,
*tidak -> gak*, ...) and counted how often the predicted emotion changed on the affected reviews:

| Substitution set | Reviews changed | B0 | Previous | Pass-1 (with normaliser) | Deployed (raw) | IndoBERT fine-tuned |
|---|---|---|---|---|---|---|
| 20 forms that **are** in the slang dictionary | 373 | 14.8 % | 16.4 % | **0.0 %** | 12.9 % | 6.4 % |
| 19 forms **not** in the dictionary | 309 | 14.9 % | 12.0 % | 12.3 % | 13.9 % | **6.8 %** |

For the sparse models, Macro-F1 barely moves in either test: the deployed model goes 0.632 -> 0.629 with
dictionary slang and 0.632 -> 0.643 with unseen slang.

Fine-tuned IndoBERT changes only about half as many predictions as any sparse model, without a slang
dictionary. Its Macro-F1 stays within 0.006 (0.667 -> 0.670 and 0.661). This is consistent with
pre-training on a corpus that includes informal social-media Indonesian (Indo4B; Wilie et al., 2020),
where forms like *yg* and *gak* are common.

The two robustness tests therefore point in different directions. IndoBERT already knows common slang
spellings, but random typos at high rates hurt it more than they hurt character n-grams.

**Table 6.7 - Other kinds of typos** (`src/typo_variants.py`; 20 % of words corrupted with one kind at a
time, mean of 3 draws; in brackets the share of the clean Macro-F1 kept)

| Typo kind | Example | B0 | Deployed | IndoBERT fine-tuned |
|---|---|---|---|---|
| none (clean) | | 0.572 | 0.632 | **0.667** |
| vowel drop / repeated letter | *bagus -> bgus* | 0.545 (95 %) | 0.612 (97 %) | **0.634** (95 %) |
| keyboard neighbour | *bagus -> bagis* | 0.545 (95 %) | 0.608 (96 %) | **0.610** (91 %) |
| swapped letters | *bagus -> bgaus* | 0.534 (93 %) | 0.601 (95 %) | **0.624** (93 %) |
| missing space | *barang bagus -> barangbagus* | 0.541 (95 %) | 0.626 (99 %) | **0.648** (97 %) |
| sound-alike spelling | *positif -> fositif* | 0.576 (101 %) | 0.623 (99 %) | **0.664** (100 %) |
| a random mix of the above | | 0.543 (95 %) | 0.617 (98 %) | **0.645** (97 %) |

At this moderate rate, IndoBERT stays ahead under every kind. It loses most to keyboard-neighbour
errors, where it keeps only 91 % and is level with the deployed model (0.610 vs. 0.608). The deployed
model's character n-grams make it the most even: it keeps 95-99 % under every kind. Missing spaces barely
matter for it, because `char_wb` n-grams inside the merged word still match. The sound-alike row changes
fewer reviews (44 %, against 80-84 % for the other kinds), because only words containing *f, p, v, z, sy,
kh, q* or *x* can be altered. Its row is therefore close to clean for all models.

**Calibration.** Temperature scaling fitted T = 0.68: it sharpened the probabilities, because the model was
under-confident. Mean confidence rose from 0.60 to 0.70, closer to the 0.66 accuracy. The training
out-of-fold NLL improved from 0.885 to 0.844. Test ECE was 0.064 both before and after scaling. For the
pass-1 model (C = 0.3) scaling mattered much more: ECE fell from 0.134 to 0.059.

The accuracy per confidence band shows that confidence carries useful information:

| Band | Share of test | Accuracy |
|---|---|---|
| low (< 0.5) | 21 % | 42.3 % |
| medium (0.5-0.7) | 30 % | 58.7 % |
| high (≥ 0.7) | 49 % | **80.7 %** |

The most confident 25 % of predictions are 90.1 % accurate, and the most confident 50 % are 79.5 %
accurate (`results/risk_coverage.csv`).

![Figure 7 - Reliability diagram](../results/fig_reliability.png)

### 6.4 Aspect tagging
On the 525 test reviews the clause splitter produced 1,652 clauses, 3.15 per review on average. 201
reviews mention more than one aspect. 88.4 % of reviews receive at least one aspect, and 41.4 % of
clauses have none; they are left unassigned rather than guessed. These figures include the context rule
for ambiguous words (Section 4.3); before it, they were 205, 87.8 % and 41.8 %.

Typo robustness (no labels needed): on the 439 test reviews that contain injected typos, we measured the
share of clean-text aspects that are recovered.

| Tagger | Aspects recovered | Spurious new aspects |
|---|---|---|
| lexicon | 0.850 | 5 |
| **lexicon + fuzzy** (deployed) | **0.988** | 2 |
| lexicon + FastText | 0.923 | 53 |
| lexicon + fuzzy + FastText | 0.968 | 27 |

**TODO (team):** report the aspect precision and recall against `data/aspect_gold.csv` (100 reviews) once
it has been labelled. `python src/aspects.py --evaluate` then scores four taggers on it: lexicon only
(exact matching), lexicon + fuzzy (deployed), lexicon + FastText, and all three. An earlier version of
the evaluator left fuzzy matching on in the "lexicon only" condition, which would have hidden fuzzy
matching's contribution; that is fixed.

### 6.5 Computational cost
| | Deployed LR | IndoBERT-base E6 (frozen) | IndoBERT-base E7 (fine-tuned) |
|---|---|---|---|
| Training time | 21 s (incl. 5-fold temperature fit) | 503 s to encode 5,685 texts once, then ~10 s per LR fit | 3,898 s (65 min) for 3 epochs over 3,776 reviews, 8 threads |
| Inference | 0.26 ms / review (0.11-0.54 across runs) | 88.5 ms / review (encoder forward pass, 8 threads) | 51.3 ms / review (46-73 across runs; 8 threads, length-sorted batches of 16) |
| Model size | 1.4 MB | ~500 MB encoder + 25 KB head | 498 MB |
| Peak memory | < 1 GB | 2.3 GB | 3.35 GB (training, with 6 of 12 layers frozen and gradient checkpointing) |

Frozen and fine-tuned IndoBERT run the same encoder. Their inference times are not directly comparable.
The frozen figure is averaged over all 5,685 texts (train, validation and both test copies) in a
different run, while the fine-tuned figure covers the 525 test reviews only.

---

## 7. Analysis and Discussion

### 7.1 What worked, and why (RQ1, RQ2)
**Character n-grams are the most important component.** Removing them costs 0.043 CV Macro-F1, the
largest drop in the ablation. More than half of the word types (52.9 %) occur only once, mostly spelling
variants and slang. Character n-grams let *bagus*, *baguss* and *bgus* share evidence, and they capture
affixes (*-nya*, *meng-...-kan*) without a stemmer. The typo curve confirms this: at 30 % typos the
deployed model loses 0.018, while the word-unigram baseline loses 0.056.

**Normalisation helps word features but hurts word+character features.** With word n-grams only (E1),
cleaning and the slang dictionary added +0.020. With character n-grams in place, raw text is best: the
cleaned presets score 0.014-0.021 lower. Our interpretation is that cleaning removes signals that
character n-grams use. These include exclamation marks ("*kecewa !!!*"), the "??" left by lost emoji,
elongations (*kecewaaa*) and capitalisation-free punctuation patterns. Character n-grams also already
capture most slang.

This interaction was **missed by the greedy search**: E1 chose `cleaned_slang` while only word n-grams were
used. It was found by the ablation and fixed by coordinate descent (+0.016 CV). The lesson is that
one-factor-at-a-time selection is not enough when preprocessing and representation interact.

**Simple linear models beat more complex ones on this data size.** LR beat the linear SVM (0.607 vs.
0.591 in E3), LightGBM (0.583) and both Naive Bayes variants. With about 4.7k reviews and tens of thousands
of sparse features, a well-regularised linear model has the best bias-variance trade-off. Trees split on
single n-grams and waste data, and Naive Bayes' independence assumption is badly violated by overlapping
character n-grams.

**Class weighting matters for Macro-F1.** It was worth +0.017. It raises recall on the minority classes,
anger and love, at a small cost in accuracy.

**More data would help (RQ3).** The learning curve is still rising: +0.021 from 75 % to 100 % of the
training folds. Collecting more labelled reviews is the most reliable way to improve further.

### 7.2 Transformer vs. sparse model (RQ4)
**Frozen IndoBERT features are good, but not better than well-chosen sparse features.** With only a
logistic-regression head on mean-pooled vectors, IndoBERT reaches CV Macro-F1 0.616. That is +0.037 over
the baseline (p < 0.001) and better than every single-factor sparse condition in E1-E3, so the pre-trained
encoder does carry emotion-relevant information without seeing a single label. It is still 0.018 below the
final sparse model, in all 5 folds (paired t-test p = 0.012). It needed very strong regularisation
(C = 0.003): 768 dense dimensions with 4.7k training reviews over-fit easily.

The cost is very different. Encoding takes 88.5 ms per review against well under 1 ms (two orders of magnitude slower), the
encoder is about 500 MB against 1.4 MB, and encoding needed 2.3 GB of memory. For a seller dashboard that
must run on a laptop or a free hosting tier, this cost buys no accuracy.

On the test set the frozen model scores 0.593 (Table 6.3). That is below the deployed model (+0.039 for
the deployed model, McNemar p = 0.10) and below the previous system. Its probabilities are, however, the
best calibrated of all finalists (ECE 0.039).

**Fine-tuned IndoBERT is the most accurate model we trained, but on CPU its lead is small next to its cost
and not statistically significant.** We fine-tuned IndoBERT-base (E7) for 3 epochs on the 3,776 training
reviews and chose the epoch on the 945 validation reviews. The laptop has no GPU, so the word embeddings and
the lower 6 of the 12 encoder layers were frozen (43 M of 124 M parameters trained), and gradient
checkpointing was turned on.

On the test set it reaches Macro-F1 0.667 [0.623, 0.706] and accuracy 0.701, against 0.632 and 0.661 for the
deployed model. It is better on four of the five classes. The largest gains are on the negative emotions:
sadness F1 0.711 vs. 0.635, fear 0.528 vs. 0.467 and anger 0.593 vs. 0.539. It is slightly worse on love
(0.671 vs. 0.700). The difference in Macro-F1 (0.035) is not significant on 525 reviews (Table 6.4). The
paired-bootstrap 95 % CI for fine-tuned minus deployed is -0.010 to +0.078, and McNemar p = 0.071.

**Where the contextual model helps.** The pattern of errors is what a contextual encoder should change.
These subsets were not used for any choice, but they are small, so we read them as tendencies:

| Test subset | Reviews | Deployed error rate | Fine-tuned error rate |
|---|---|---|---|
| contains a negation word (*tidak, gak, belum, kurang, ...*) | 227 | 45.8 % | 33.9 % |
| no negation word | 298 | 24.8 % | 26.8 % |
| 16 words or more | 180 | 36.1 % | 30.0 % |
| fewer than 6 words | 103 | 33.0 % | 31.1 % |

- **Negation.** Negation raises the deployed model's error rate 1.8 times, and only 1.3 times for the
  fine-tuned model. A bag of n-grams sees *tidak* and *bagus* separately, while self-attention can combine
  them. On reviews without negation the two models are level (24.8 % vs. 26.8 % errors), so almost all of
  the transformer's lead comes from negated reviews.
- **Long reviews.** Among review lengths, the gain is largest on long reviews, where the emotion depends on
  how clauses combine. On short reviews the two models are close.
- **Polarity.** Its errors stay within the same polarity more often (93.6 % vs. 89.3 % of errors), and
  positive vs. negative is right for 98.1 % of reviews (deployed: 96.4 %).

**Calibration is worse before scaling.** The fine-tuned model is over-confident: its mean confidence is 0.785 for an
accuracy of 0.701, and its ECE is 0.096, against 0.064 for the deployed model (Figure 7). Its confidence
still ranks predictions well: the 68 % of reviews with confidence ≥ 0.7 are 77.9 % accurate. But the
percentages shown to a seller would overstate its certainty.

Temperature scaling largely fixes this (`src/indobert_extras.py`). We fitted one temperature on the 945
validation reviews, the split that chose the epoch; the test set was not used for fitting. The fitted
T = 1.37 softens the probabilities. Mean test confidence falls from 0.785 to 0.716, against an accuracy
of 0.701. Test ECE falls from 0.096 to **0.068**, close to the deployed model's 0.064, and test NLL from
0.722 to 0.695. No prediction changes. The deployed model's calibration advantage was therefore mostly a
missing post-processing step, not a property of the model family. (The deployed model's own temperature,
T = 0.68, *sharpened* its under-confident probabilities instead.)

**Typos and slang.** At the 20 % typo rate of the typo copy it loses 0.031 (0.667 -> 0.636), close to the
deployed model's 0.027, so it stays ahead. Under heavier noise it degrades much faster (Table 6.6). From
30 % typos the deployed model is better, and at 50 % IndoBERT keeps only 79 % of its Macro-F1 against 93 %.

Slang is the opposite case. Substituting informal forms changes only 6-7 % of its predictions, against
13-14 % for the deployed model, without any slang dictionary.

For sellers' reviews, which contain much slang but rarely half-misspelled text, the transformer's
robustness profile is acceptable. The character n-gram model is the safer choice for very noisy input.

**It is probably under-sold.** Four limits all work against it:

- It saw 20 % less training data than the sparse models (3,776 vs. 4,721 reviews), because 945 were held out
  to choose the epoch.
- Half of the encoder stayed frozen.
- It was trained with a single hyper-parameter setting (lr 3e-5, batch 16, 3 epochs), and validation
  Macro-F1 was still rising at the last epoch (0.551 -> 0.628 -> 0.646).
- With full fine-tuning, more epochs and a small learning-rate search on a GPU, the gap would probably widen.

**Cost.** Training took 65 minutes on 8 CPU threads, against about 20 s, and needed 3.35 GB of memory at
peak. An earlier attempt died at step 41 with a native access violation when the laptop ran short of
memory, and was lost. The final run therefore wrote resume points. It stopped once, when Windows briefly
locked the resume file at the end of epoch 2, and continued from that point (Section 7.6, AI usage log
row 15). Inference takes about 70 ms per
review (46-73 ms across runs), two orders of magnitude slower than the 0.1-0.5 ms of the linear model, and
the model is 498 MB against 1.4 MB.

**Can the transformer be made cheap enough?** INT8 dynamic quantisation of all linear layers
(`torch.quantization.quantize_dynamic`, no retraining) is the standard CPU speed-up. Timed in the same
session as the float32 model (median of 3 passes over 200 test reviews):

| | float32 | INT8 |
|---|---|---|
| ms per review (CPU, 8 threads) | 80.1 | **25.8** (3.1x faster) |
| weights | 498 MB | **241 MB** (the embeddings stay float32) |
| test Macro-F1 [95 % CI] | 0.667 [0.623, 0.706] | 0.674 [0.630, 0.712] |
| same prediction as float32 | - | 97.7 % of reviews |
| test ECE (before temperature scaling) | 0.096 | 0.095 |

Quantisation costs no measurable accuracy (the +0.006 is noise: 12 of 525 predictions change). It
narrows the cost gap, but does not close it: the INT8 model is still about 100 times slower than the
deployed model (0.1-0.5 ms) and 170 times larger (1.4 MB).

**Decision.** For the dashboard we keep the linear model, for three reasons:

- **Speed.** A seller analyses a few hundred to a few thousand reviews at a time. At about 70 ms per review,
  2,000 reviews take over two minutes on a CPU, against under a second.
- **Hosting.** A free hosting instance would have to download and load the 498 MB model at every cold
  start. It would also run it on fewer CPU threads than the 8 we measured with.
- **Explanations.** The linear model's word-level explanations are exact (each n-gram's contribution to the
  score). A transformer would need approximate attribution methods.

If accuracy matters more than cost, for example in a nightly batch job on a GPU server, the fine-tuned model
is the better choice. `src/train_transformer.py` trains and evaluates it. This is a judgement about
deployment cost, not a claim that the two models are equally accurate.

### 7.3 Error analysis (RQ5)
The deployed model makes 178 errors on the 525 test reviews.

**Most errors are between neighbouring emotions.** 89.3 % of the errors stay within the same polarity, and
positive vs. negative is predicted correctly for 96.4 % of reviews. The most frequent confusions are:

| True -> predicted | Errors |
|---|---|
| sadness -> fear | 30 |
| happy -> love | 24 |
| fear -> sadness | 23 |
| love -> happy | 21 |
| fear -> anger | 19 |

These are the pairs that differ in *intensity* or *attitude* rather than in topic. For example:

- *"Mantul dan recomanded"* (gold happy, predicted love with confidence 0.99) and *"mantap paten joss"*
  (gold happy, predicted love): the vocabulary is that of love, but the annotator chose happy.
- *"Respon jelek"* ("Bad response"; gold sadness, predicted anger with 0.97).

**Linguistic phenomena** (`results/error_phenomena.csv`; regex detectors, Fisher's exact test):

| Phenomenon | Test reviews | Error rate with / without | Relative risk | p |
|---|---|---|---|---|
| **negation** (*tidak, ga, gak, belum, bukan...*) | 227 (43 %) | **45.8 % / 24.8 %** | **1.84** | **< 0.001** |
| long review (> 40 words) | 26 | 46.2 % / 33.3 % | 1.39 | 0.20 |
| contrast (*tapi, namun, padahal*) | 88 | 38.6 % / 33.0 % | 1.17 | 0.32 |
| slang / abbreviation | 257 | 36.6 % / 31.3 % | 1.17 | 0.23 |
| very short (≤ 3 words) | 40 | 30.0 % / 34.2 % | 0.88 | 0.73 |
| code-switching (English) | 16 | 12.5 % / 34.6 % | 0.36 | 0.10 |

Negation is the only significant phenomenon. A bag-of-n-grams model sees *tidak* and *sesuai* ("not as
described") mostly as separate evidence. Negation is also frequent in *all* negative emotions, and
negative emotions are the ones that get confused with each other. Example: *"Barang di terima banyak yg
bocor keluar dan banyak yg kosong, barang tidak sesuai deskripsi"* ("many items arrived leaking or empty,
not as described"; gold sadness, predicted fear with 0.91). Slang is *not* a significant source of errors,
which matches the design goal of the character n-grams.

**Behavioural tests** (44 CheckList-style probes, `data/behavioral_tests.csv`): 29 passed (65.9 %).

| Capability | Passed | What it shows |
|---|---|---|
| negated negative (*"Tidak mengecewakan"*, "not disappointing") | **0 / 4** | all predicted as a negative emotion: the model reads *mengecewakan* ("disappointing") and ignores *tidak* |
| typos (invariance) | 1 / 3 | *"sanggat baguss dan awett"* flips happy -> love |
| contrast / mixed | 1 / 3 | one label cannot represent a mixed review; the clause view in the app addresses this |
| sarcasm | 2 / 3 | *"Pengiriman super cepat, cuma tiga minggu"* ("super fast delivery, only three weeks") -> happy |
| negation (direction) | 4 / 5 | adding *tidak* usually moves the prediction toward negative |
| emotion vocabulary | 12 / 15 | |
| slang (invariance) | 4 / 5 | |
| code-switching | 2 / 3 | |
| intensifier, lost emoji | 3 / 3 | |

The probes were written by us (drafted with AI help and marked as such). They test capabilities; they
are not a sample of real reviews.

**Label-noise audit.** We used out-of-fold predictions on the 4,721 training reviews. In 314 cases the
model disagrees with the gold label with confidence ≥ 0.75. In many of them the gold label itself is
debatable:

- *"kecewa !!!"* ("disappointed !!!") is labelled anger; the model says sadness.
- *"pengiriman lama, kemasan penyok parah"* ("slow delivery, packaging badly dented") is labelled sadness;
  the model says anger.
- *"mantap langsung sampai ??????"* ("great, arrived right away") is labelled happy; the model says love.

**TODO (team):**

- Mark 40 of these cases in `results/label_noise_candidates.csv` as "label wrong", "model wrong" or
  "unsure".
- Categorise the 40 sampled errors in `results/errors.csv`, then run `python src/evaluate.py
  --report-examples`.
- Report the counts here.

### 7.4 Calibration, confidence and the human in the loop
A confidence number is only useful if it means something. For the deployed model it does: accuracy rises
from 42 % in the low band to 81 % in the high band. The app therefore shows the band with its *measured*
accuracy, and lists low-confidence or "mixed" reviews under "Needs a human look". The high band covers
half of the reviews and is 81 % accurate, so a seller can rely mostly on those predictions and read the
flagged ones.

Temperature scaling is cheap and cannot change any prediction. That makes it a safe default. For the more
strongly regularised pass-1 model it was essential: its ECE fell from 0.134 to 0.059.

### 7.5 Aspect tagging
Our first proposal for the aspect tagger used a FastText fallback for clauses without a lexicon match. The
evidence showed it was wrong: "*Solusi atas keluhan*" ("solution to the complaint") was assigned Product
Quality through the word *atas*, and "*barang mantap*" ("great item") was assigned Seller Service. With
only 4.7k reviews, FastText learns spelling similarity, not meaning. It also added 53 spurious aspects
under typos.

Edit-distance fuzzy matching solves the actual problem, misspelled aspect words, transparently: it
recovers 98.8 % of the aspects with only 2 spurious ones. The remaining weakness is coverage. 41.4 % of
clauses have no aspect, for example general praise ("*mantap*", "great") or aspects outside the five.
Generic adjectives were a second weakness: a lexicon cannot know that *cepat* in "*cepat habis*" is not
about shipping. The word-order context rule (Section 4.3) handles the common cases. It is still a
heuristic, and the AI's own reading found 3 of its 42 changes worse (e.g. "*harga segitu lumayan bagus*",
where *bagus* refers to the product, not the price).

### 7.6 Strengths and weaknesses
**Strengths:**

- choices are justified experimentally, and the search found and fixed its own interaction error;
- significant gain over the baseline;
- fast, small and explainable;
- confidence that carries meaning;
- robust to typos and slang;
- clause-level aspects.

**Weaknesses:**

- negation and sarcasm (fine-tuned IndoBERT handles negation better, Section 7.2);
- fear is the weakest class (F1 0.47);
- about 0.035 Macro-F1 below fine-tuned IndoBERT (not significant on 525 reviews), traded for a speed-up of
  two orders of magnitude and a 350-times smaller model;
- labels are subjective (happy/love);
- the aspect lexicon is hand-written;
- clause emotions come from a review-level model;
- a single dataset;
- IndoBERT could only be partially fine-tuned on the available hardware.

**Engineering lesson.** The transformer runs crashed several times because another program was using
RAM at the same time.

- Twice they stopped with out-of-memory errors. The script now measures the free memory and waits for it
  before loading the model, and retries a batch instead of crashing.
- Once, fine-tuning died at step 41 with a native access violation inside the backward pass. Python cannot
  catch that error, so a retry inside the script cannot help. The script now writes a resume point every
  40 steps and at the end of each epoch. The resume point holds the trainable weights, the optimiser,
  scheduler and random-number states, and the history. Rerunning the same command continues where the run
  stopped. The final run needed this once: Windows briefly locked the resume file (probably a virus
  scanner) at the end of
  epoch 2. The file swap is now retried, and the log records the restart (`restarts_after_crash: 1`).
- A unit test checks that a resumed run ends with the same weights as an uninterrupted one.

The script also logs its peak memory, which is a deployment cost in its own right.

---

## 8. Real-World Evaluation

### 8.1 Robustness to real-world input
- **Typos:** with 20 % of words misspelled, the deployed model keeps 96 % of its Macro-F1 (0.632 ->
  0.605). At 50 % typos it still keeps 93 %, while the baseline keeps 85 % and fine-tuned IndoBERT only
  79 % (Table 6.6).
- **Slang:** substituting 19 frequent informal forms that are *not* in any dictionary changes 13.9 % of the
  predictions on the affected reviews. Macro-F1 does not drop (0.632 -> 0.643). Fine-tuned IndoBERT is
  steadier here: it changes 6.8 % of its predictions.
- **Other kinds of typos** (`src/typo_variants.py`, 20 % of words, 3 draws): keyboard-neighbour letters,
  swapped letters, missing spaces and Indonesian sound-alike spellings (*positif -> fositif*). The
  deployed model keeps 95-99 % of its Macro-F1 under every kind (Table 6.7).
- **Unusual inputs** (`src/edge_cases.py` -> `results/edge_case_tests.json`; 22 automated cases through the
  same functions the app calls):

| Input | What happened | As expected? |
|---|---|---|
| empty or whitespace-only text | the app asks for a review and makes no prediction | yes |
| emoji only, punctuation only, numbers only | flagged "no words": a warning in the Review Inspector, and the row goes to "Needs a human look" in the dashboard | yes, after a fix: punctuation-only text used to get a medium-confidence *anger* with no warning |
| a 500-word review | split into 70 clauses with several aspects, in well under a second (59 ms in the recorded run) | yes |
| a single 5,000-character "word" | no crash | yes |
| English reviews | no crash, but "*arrived broken ... very disappointed*" was labelled **love** (0.56) | **no**: out of domain; now listed under Known limitations in the app |
| code-switched review | 2 clauses, product and shipping | yes |
| URL, HTML entities, elongated words | no crash; "*BAGUSSSSS BANGETTTT*" -> love (1.00) | yes |
| CSV: comma / semicolon / tab, UTF-8 / Latin-1, Excel BOM | read correctly; text column found | yes, after a fix: a one-column file was split on a letter |
| CSV with no known column name | picks the column with the longest text | yes |
| CSV with empty cells, quoted line breaks, unquoted commas in a one-column file | rows kept intact | yes |
| empty file, header only | a clear error message | yes |

  The "as expected" column only checks that the system behaves sensibly (no crash, a warning where the
  input has no content). It says nothing about whether a label is right, except where stated.

### 8.2 End-to-end demonstration
On the 50 hand-written demo reviews (`data/demo_reviews.csv`; written by the team, not from PRDECT-ID) the
Seller Dashboard runs end to end. `src/edge_cases.py` reproduces it (`results/demo_verification.json`). It
reports a 34 % share of negative emotions and flags 10 reviews for a human look. An earlier draft said 11;
the generated file is the source. Its priorities are:

1. Shipping/Delivery: 69 % of the 13 reviews that mention it are negative, mostly fear ("*Deg-degan nunggu
   paket karena ekspedisi tidak update resi*");
2. Seller Service: 69 % of 13, mostly anger ("*chat seharian tidak dijawab*");
3. Packaging: 50 % of 8 ("*kardus penyok dan isinya bocor*").

Pricing is reported as the strongest point (75 % of 12 positive). One evidence quote is visibly wrong:
"*proses retur mudah*" ("returns are easy") appears as evidence for a Seller Service complaint because its
clause was predicted angry.

**TODO (team):** read the 50 demo reviews, fill the two `team_*` columns in `results/demo_verification.csv`
(is the emotion right? are the aspects right?), and say whether the priorities match what the reviews
say.

### 8.3 User study - **TODO (team)**
Protocol (`docs/user_feedback.md`):

- 3-5 participants: small online sellers, or students who sell online.
- Five tasks, as in `docs/user_feedback.md`: T1 name the aspect customers are most unhappy about; T2 show
  two reviews that prove it; T3 find the reviews the tool is unsure about; T4 explain why the tool chose
  the emotion of one review; T5 download the results.
- Participants may use the interface in Bahasa Indonesia or English; record which.
- The System Usability Scale (SUS; Brooke, 1996; Indonesian wording), four usefulness questions and four
  open questions.

Scoring: `python src/practical_eval.py --study` (SUS, task success and time). Report:

- the number and roles of participants;
- the SUS mean ± sd (68 is the commonly cited average);
- task success;
- the three most frequent comments;
- what you changed because of them.

Do **not** report any number until the sessions have taken place.

### 8.4 Human agreement - **TODO (team)**
Two team members label 40 test reviews (8 per gold emotion) without seeing the gold labels
(`data/human_agreement_sample.csv`). `python src/practical_eval.py --agreement` then reports Cohen's κ for
human vs. human, each human vs. gold, and the model vs. gold on the same reviews. This shows how much of
the model's error is disagreement that humans share (expected for happy/love and fear/sadness).

### 8.5 Practicality and deployment
- **Hardware:** runs on any laptop CPU, at 0.1-0.5 ms per review. Analysing 1,000 reviews takes under a second,
  plus clause analysis.
- **Footprint:** the model file is 1.4 MB, and the app needs seven pip packages. No GPU, no 500 MB
  transformer download, no internet connection at run time.
- **Hosting:** the app can be hosted on Streamlit Community Cloud or Hugging Face Spaces. The previous
  system's 800 MB FastText file had broken the cloud deployment; this one fits.

### 8.6 Ethical considerations
- **Privacy:** reviews are public, but uploaded CSVs may contain customer names. The app processes them in
  memory and stores nothing.
- **Misuse:** emotion labels should help a seller *improve*, not identify or retaliate against unhappy
  customers. The dashboard aggregates by aspect, not by customer.
- **Bias:** the model reflects one platform and the annotators' judgements. Informal, regional or English
  phrasing may be handled differently (code-switching probes: 2/3). Predictions are suggestions, and the
  app says so.
- **Over-trust:** every prediction shows its confidence band with measured accuracy, and uncertain reviews
  are routed to a human.

---

## 9. Conclusion

### 9.1 Summary
We built and evaluated an end-to-end, CPU-only system that tells Indonesian online sellers how customers
feel and what about. Experiments over 58 cross-validated sparse-feature configurations (plus 7 follow-up checks of a large slang dictionary and negation features), and frozen and fine-tuned IndoBERT, showed that:

- character n-grams are the single most useful component;
- text normalisation helps word features but hurts once character n-grams are used, an interaction a
  greedy search missed;
- a class-balanced logistic regression beats Naive Bayes, a linear SVM and LightGBM on 4.7k reviews.

The deployed model reaches test Macro-F1 0.632. That is significantly better than the TF-IDF baseline
(+0.060) and comparable to the previous LightGBM system (+0.034, not significant) at about a twelfth of its
size. Its confidence is informative, and it degrades gracefully under typos.

Frozen IndoBERT features with a linear head (0.593 on test) did not beat the sparse model. IndoBERT
fine-tuned on a laptop CPU, with half its layers frozen, was the most accurate model (0.667). Most of its
lead comes from negated reviews, where it cut the error rate from 46 % to 34 %. However, the +0.035 is not
significant on 525 reviews (McNemar p = 0.071). It also costs 65 minutes of training, about 70 ms per review
instead of under 1 ms, and 498 MB instead of 1.4 MB. Its calibration matches the linear model's once it is
temperature-scaled (ECE 0.068 vs. 0.064). It is steadier under slang but
degrades faster under heavy typos. For a CPU-only seller dashboard we
therefore deploy the linear model. Where a GPU is available, the transformer is the natural next step.

### 9.2 Contributions
1. A reproducible experimental pipeline: baseline, five experimental factors, coordinate-descent
   selection, ablation, learning curve, transformer comparison, and significance tests. Every number is
   generated from code.
2. A clause-level aspect x emotion analysis with typo-tolerant fuzzy matching, chosen over FastText on the
   evidence.
3. A deployable, explainable dashboard with calibrated confidence bands and a human-review queue.
4. An error analysis that quantifies negation as the main failure mode and shows how subjective the
   labels are.

### 9.3 Limitations and future work
- **Negation:** fine-tune a transformer fully on a GPU. Our partly fine-tuned IndoBERT already cut the
  error rate on negated reviews from 46 % to 34 %. The cheap fix for the linear model, negation-scope
  `NEG_` features, did not help significantly (E8, +0.004 CV), so composition beyond a few tokens is needed.
- **Distillation:** train the sparse model on the fine-tuned (and now temperature-scaled) transformer's
  soft labels, which would keep the speed and size of the deployed model.
- **A larger test set:** about 1,200 test reviews would be needed to detect the observed transformer gap
  with 80 % power.
- **More data:** the learning curve is still rising. Active learning on the "needs a human look" reviews
  would label the most informative cases first.
- **Labels:** test a merged happy+love class, or a multi-label scheme, for reviews where annotators
  disagree.
- **Aspects:** learn aspect classifiers from the gold sample, and extend the lexicon from the 41.8 % of
  clauses with no aspect.
- **Evaluation:** the user study, and a test on reviews from another platform (e.g. Shopee) to measure
  domain shift.

---

## 10. AI Usage Declaration

The full log is in `docs/ai_usage_log.md` (27 entries). In summary:

- **Tools.** Claude (chat) for the first scaffold; Claude Code (Claude Opus 5.5, a coding agent) for the
  December rewrite. **TODO (team):** add any other tools you used, including for the November CPU version
  (log row 2).
- **What AI did.**
  - Bug review of the existing code.
  - Experiment design and code: E1-E7, coordinate descent, ablation, significance tests.
  - Calibration.
  - The aspect tagger.
  - Error-analysis tooling.
  - The app rewrite.
  - Drafts of the behavioural probes, the user-study protocol and this report.
- **How it was verified.**
  - Every number comes from running the code on the real data and is traceable to `results/`.
  - Tables are generated, not typed.
  - 45 automated tests, including one that crashes and resumes a fine-tuning run, and six headless app
    tests (one uploads, filters and downloads; one runs the Indonesian interface).
  - 22 automated edge-case checks.
  - Manual inspection of samples, e.g. 30 FastText aspect assignments.
- **AI mistakes found and corrected.**
  - The old system modelled a single-label task as multi-label.
  - Its CV and test metrics were not comparable.
  - The AI's first hyper-parameter grid was too narrow (row 11). It repeated this mistake for the frozen
    IndoBERT head, which would have under-sold the transformer (row 16).
  - **The AI's greedy model selection missed an interaction** (row 12). The test score of the first
    choice had already been seen; the change was made on CV evidence only, and both models are reported.
  - The AI-designed slang test was partly circular (row 14).
  - The AI's FastText aspect fallback was wrong and was rejected (row 6).
  - The AI's fine-tuning had no protection against native crashes; it lost a run before resume points
    were added (row 15).
  - The AI drafted a robustness claim about IndoBERT before the evidence existed. The typo curve
    contradicted it, and the text was rewritten from the results (row 18).
  - Four bugs in the AI's own app code (filters wiped uploaded results; only a clause's first aspect was
    counted; one-column CSVs were split on a letter; punctuation-only text got a confident label). Tests
    found them (row 20).
  - The AI wrote an unverified claim into a code comment ("the main source of wrong tags in a manual
    check") before doing the check; it was removed (row 21).
  - The report said the test set was used once, contradicting its own honesty note (row 25).
  - While trying out the labelling helper, the AI wrote one test label into the real human-agreement
    file; it removed it at once (row 26).
  - The AI's quantisation run overwrote cached float32 IndoBERT predictions with INT8 ones; a
    reproduction check caught it, and the cache was repaired before any reported number used it (row 27).
- **What AI did not do.**
  - It invented no results, user feedback or annotations.
  - It did not switch the app to the model with the best test score. Fine-tuned IndoBERT's lead is not
    significant, and choosing by test score would turn the test set into a selection set. The trade-off is
    documented for the team to decide (row 17).
  - The error categories, aspect gold labels, user-study responses and human-agreement labels are left
    for the team.
  - Every "Final decision" in the log is the team's.

**TODO (team):** write the reflection in the log (rejected suggestions, what you learned) in your own
words.

---

## References
*Checked by the AI assistant on 2026-12-10: PRDECT-ID, IndoNLU, Lee et al. and Monroe et al. against the
publisher or arXiv records; the other entries are standard references whose details were checked from
memory. The team should still confirm the formatting required by the course.*

- Bojanowski, P., Grave, E., Joulin, A., & Mikolov, T. (2017). Enriching word vectors with subword
  information. *Transactions of the Association for Computational Linguistics*, 5, 135-146.
- Brooke, J. (1996). SUS: A "quick and dirty" usability scale. In P. W. Jordan et al. (Eds.), *Usability
  Evaluation in Industry* (pp. 189-194). Taylor & Francis.
- Broder, A. Z. (1997). On the resemblance and containment of documents. *Proceedings of Compression and
  Complexity of Sequences 1997*, 21-29. IEEE.
- Connor, R. J. (1987). Sample size for testing differences in proportions for the paired-sample design.
  *Biometrics*, 43(1), 207-211.
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional
  transformers for language understanding. *Proceedings of NAACL-HLT 2019*, 4171-4186.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks.
  *Proceedings of ICML 2017*, PMLR 70, 1321-1330.
- Lan, Z., Chen, M., Goodman, S., Gimpel, K., Sharma, P., & Soricut, R. (2020). ALBERT: A lite BERT for
  self-supervised learning of language representations. *ICLR 2020*.
- Lee, J., Tang, R., & Lin, J. (2019). What would Elsa do? Freezing layers during transformer fine-tuning.
  *arXiv:1911.03090*.
- Monroe, B. L., Colaresi, M. P., & Quinn, K. M. (2008). Fightin' words: Lexical feature selection and
  evaluation for identifying the content of political conflict. *Political Analysis*, 16(4), 372-403.
  https://doi.org/10.1093/pan/mpn018
- Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine learning in Python.
  *Journal of Machine Learning Research*, 12, 2825-2830.
- Ribeiro, M. T., Wu, T., Guestrin, C., & Singh, S. (2020). Beyond accuracy: Behavioral testing of NLP
  models with CheckList. *Proceedings of ACL 2020*, 4902-4912.
- Sutoyo, R., Achmad, S., Chowanda, A., Andangsari, E. W., & Isa, S. M. (2022). PRDECT-ID: Indonesian
  product reviews dataset for emotions classification tasks. *Data in Brief*, 44, 108554.
  https://doi.org/10.1016/j.dib.2022.108554
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I.
  (2017). Attention is all you need. *Advances in Neural Information Processing Systems 30 (NeurIPS 2017)*.
- Wilie, B., Vincentio, K., Winata, G. I., Cahyawijaya, S., Li, X., Lim, Z. Y., Soleman, S., Mahendra, R.,
  Fung, P., Bahar, S., & Purwarianti, A. (2020). IndoNLU: Benchmark and resources for evaluating Indonesian
  natural language understanding. *Proceedings of AACL-IJCNLP 2020*, 843-857.
  https://doi.org/10.18653/v1/2020.aacl-main.85
