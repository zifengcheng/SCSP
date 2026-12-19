# Reviewer THve

Thank you for your insightful comments. We will address your concerns below.

# Weaknesses

**`W1&Q1:`** Can the authors provide more direct evidence that tokens receiving higher attention are indeed more important for the final embedding quality?

**`R1:`** Following your suggestion, we divide the tokens into ten groups based on their attention scores and evaluate the performance of each group separately. The results on Mistral-7B-Instruct-v0.3 with an 8,192-token context length show that tokens with the highest attention scores achieve the best performance. This demonstrates that tokens receiving higher attention scores are indeed more important for text embedding.

| Attention Rank | QMSum | 2WikiMQA | SumFD | NQA | MultiFieldQA | Avg |
|---|---|---|---|---|---|---|
| Top 10% | **28.77** | **35.11** | **70.49** | **10.55** | **51.05** | **39.19** |
| 10%–20% | 28.72 | 30.65 | 66.71 | 8.22 | 50.39 | 36.94 |
| 20%–30% | 28.12 | 27.79 | 64.94 | 7.56 | 47.46 | 35.18 |
| 30%–40% | 27.34 | 25.46 | 60.53 | 6.20 | 45.69 | 33.04 |
| 40%–50% | 26.22 | 24.99 | 55.93 | 6.56 | 45.85 | 31.91 |
| 50%–60% | 25.22 | 25.27 | 53.50 | 5.91 | 45.42 | 31.07 |
| 60%–70% | 23.82 | 24.37 | 48.70 | 5.16 | 42.54 | 28.92 |
| 70%–80% | 22.21 | 22.35 | 47.41 | 4.78 | 42.49 | 27.85 |
| 80%–90% | 22.40 | 22.12 | 44.42 | 3.79 | 40.61 | 26.67 |
| Bottom 10% | 20.83 | 22.27 | 41.36 | 3.15 | 38.12 | 25.15 |

---

**`W2&Q2:`** How sensitive is SCSP to the chunk size and selection ratio across different backbones and datasets?

**`R2:`** Following your suggestion, we have added results for two backbones with a fixed chunk size of 512 and $\alpha = 1.75$ under an 8,192-token context length. The results demonstrate that a fixed hyperparameter configuration generalizes well across different datasets, backbones, and methods.

| Method | Backbone | QMSum | 2WikiMQA | SumFD | NQA | MultiFieldQA | Avg |
|---|---|---|---|---|---|---|---|
| Vanilla Mean | Mistral-7B-Instruct-v0.3 | 26.67 | 25.92 | 58.04 | 5.39 | 46.18 | 32.44 |
| Vanilla Mean + SCSP (Ours) | | **28.89** | **34.46** | **70.58** | **10.62** | **51.19** | **39.15** |
| HTP | | 25.36 | 25.64 | 56.38 | 5.37 | 43.88 | 31.33 |
| HTP + SCSP (Ours) | | **28.60** | **32.78** | **69.99** | **8.83** | **48.62** | **37.76** |
| Vanilla Mean | LLaMA-3.1-8B-Instruct | 27.04 | 19.76 | 54.39 | 7.50 | 47.83 | 31.30 |
| Vanilla Mean + SCSP (Ours) | | **29.95** | **32.29** | **76.22** | **11.78** | **52.11** | **40.47** |
| HTP | | 15.73 | 8.93 | 41.48 | 2.97 | 26.97 | 19.21 |
| HTP + SCSP (Ours) | | **21.13** | **13.42** | **45.28** | **4.57** | **29.00** | **22.68** |

---

**`W3:`** The paper could better clarify what makes this approach fundamentally different from existing prompt-based embedding and attention-based pooling methods.

**`R3:`** We would like to clarify the novelty of our method. First, the semantic compression prompt serves a different role in SCSP. PromptEOL uses them to extract text embeddings from the final prompt position, whereas SCSP uses them to estimate token importance within local chunks and guide the selection of original document-token representations. Furthermore, introducing these prompts requires additional modifications to positional encoding and attention masks to ensure that document tokens are encoded properly. Second, compared with attention-based pooling methods, our approach is specifically designed for long-text scenarios and additionally *leverages semantic compression prompts to select tokens within each chunk*. Our ablation studies validate the effectiveness of both semantic compression prompts and chunking. Finally, I would like to emphasize that our method is specifically designed for long-text embedding. We first introduce a chunking mechanism to mitigate the issues caused by excessively long inputs, and then employ semantic compression prompts to select tokens within each chunk. To prevent the additionally inserted prompts from affecting the resulting representations, we further modify the attention masks and positional encodings.

---

Finally, we sincerely appreciate your comments and insightful feedback.





# Reviewer 4Q2T

Thank you for your insightful comments. We will address your concerns below.

# Weaknesses

**`W1:`** 

**`R1:`** We agree that a detail can be crucial to a query yet absent from a good summary. SCSP uses the prompt to score document tokens without generating a summary or replacing the original text.

First, tokens compete for selection only within their own chunk. A date mentioned in a single paragraph, for example, can stand out locally without competing with the dominant topic of the entire document.

Second, SCSP selects tokens only for pooling. The model first encodes all document tokens within the context window. Even if the date itself is not selected, it can still influence the representations of later tokens that enter the document embedding. Both mechanisms help preserve local details, although a query-independent embedding cannot guarantee that every detail will survive.

---

**`W2:`** Comparisons with simple token selection methods based on TF-IDF.

**`R2:`** Following your suggestion, we compared SCSP with TF-IDF on Mistral-7B-Instruct-v0.3 at 8,192 tokens. We computed TF-IDF separately for each dataset without using queries or relevance labels. Each subword inherited its word's score. Both methods use the same contextualized token representations, mean pooling strategy, and token selection ratio. SCSP outperformed TF-IDF on all five datasets, with a mean gain of 13.81 points. Notably, TF-IDF even underperforms Vanilla Mean, suggesting that static token selection cannot yield performance improvements.

| Method | QMSum | 2WikiMQA | SumFD | NQA | MultiFieldQA | Avg |
|---|---|---|---|---|---|---|
| Vanilla Mean | 26.67 | 25.92 | 58.04 | 5.39 | 46.18 | 32.44 |
| Vanilla Mean + TF-IDF | 23.28 | 28.19 | 24.17 | 3.95 | 47.07 | 25.33 |
| Vanilla Mean + SCSP (Ours) | **28.89** | **34.46** | **70.58** | **10.62** | **51.19** | **39.15** |

---

**`W3 & Q2:`** Can the authors verify SCSP by gradually adding irrelevant content to documents while keeping the relevant information unchanged?

**`R3:`** Following your suggestion, we experimented with adding two types of noise: irrelevant sentences sampled from other datasets and random tokens.


We kept the queries fixed and retained up to 8,192 original tokens per document. We then inserted random strings of consonants at sentence boundaries, adding more noise at each step without removing or reordering any original tokens. Both methods received the same document tokens. This shared sentence-level tokenization gives Vanilla Mean a slightly different clean baseline from Table 1 (32.92 vs. 32.44).

We report mean nDCG@10 (%) across the five datasets in Table 1 with Mistral-7B-Instruct-v0.3, averaging each noisy condition over three random seeds.

| Added noise tokens per document | Vanilla Mean | Vanilla Mean + SCSP | Gain (pp) |
|---:|---:|---:|---:|
| 0 | 32.92 | **39.15** | +6.23 |
| 2,048 | 30.50 | **39.01** | +8.51 |
| 4,096 | 25.90 | **38.90** | +13.00 |
| 8,192 | 22.24 | **38.62** | **+16.38** |

SCSP's advantage over Vanilla Mean grew at every step, from 6.23 points on clean documents to 16.38 points with 8,192 added noise tokens. Over this range, Vanilla Mean lost 10.68 points, while SCSP lost only 0.53. At the highest noise level, synthetic noise made up 52.34% of the input tokens but only 10.15% of the tokens SCSP pooled. This helps explain why selective pooling became more beneficial as we added more noise. Whether the same pattern holds for topically plausible distractors remains an open question.

---

**`W4:`** The relevance to The Web Conference is limited.

**`R4:`** Our work studies long-context embedding, a task closely related to Web search and Web content analysis. The Web contains extensive long-form content, including articles, reports, and technical documents. Identifying documents relevant to users' information needs is an important part of making this content searchable and accessible. Besides, the Best Paper at WWW 2023 [1] also focused on embedding-related research. We will further strengthen this connection in the camera-ready version.


---

**`Q3:`** How is the attention mask adapted to GritLM and NV-Embed?

**`A3:`** For bidirectional models, the difference is that bidirectional attention among tokens within each document is preserved. The prompt can still only attend to the tokens in the current chunk, while document tokens cannot attend to the prompt.

---

Finally, we sincerely appreciate your comments and insightful feedback.

# References

`[1]` A Single Vector Is Not Enough: Taxonomy Expansion via Box Embeddings, WWW 2023






# Reviewer TWRK

Thank you for your insightful comments. We will address your concerns below.

**`W1:`** Which split (LongBench/LongEmbed dev vs. test) was used for every sweep?

**`R1:`** We use the validation set of QMSum in the LongEmbed benchmark for hyperparameter selection.

---

**`W2:`** Failure-case analysis.

**`R2:`** SCSP is more effective for long texts, while its benefits may be less pronounced for short texts. This is because, with shorter context lengths, LLMs may still be capable of effectively representing the input without token selection in some cases. Notably, most of the performance fluctuations you mentioned occur at a context length of 512. We would also like to clarify that the ratio is selected based on the average performance across the five datasets, while the optimal ratio varies. For example, Vanilla Mean + SCSP performs best with a smaller ratio on QMSum, but requires a larger ratio on 2WikiMQA.

---

**`W3:`** Add baselines.

**`R3:`** We compared all methods on Mistral-7B-Instruct-v0.3 at 8,192 tokens using the third-to-last layer. For TF-IDF, we kept exactly as many tokens per chunk as SCSP. For the re-encoding control, we concatenated the tokens selected by SCSP, encoded the shorter sequence again, and mean-pooled its hidden states. For MetaEOL, we averaged the representations at the final prompt position across eight prompts for each query and document. Our method still achieves the best performance, confirming the effectiveness of SCSP.

| Method | QMSum | 2WikiMQA | SumFD | NQA | MultiFieldQA | Avg |
|---|---|---|---|---|---|---|
| Vanilla Mean | 26.67 | 25.92 | 58.04 | 5.39 | 46.18 | 32.44 |
| Vanilla Mean + TF-IDF | 23.28 | 28.19 | 24.17 | 3.95 | 47.07 | 25.33 |
| MetaEOL | 10.83 | 12.85 | 21.88 | 4.21 | 34.85 | 16.92 |
| SCSP Re-encoding | 27.13 | 18.42 | 64.35 | 9.12 | 51.09 | 34.02 |
| Vanilla Mean + SCSP (Ours) | **28.89** | **34.46** | **70.58** | **10.62** | **51.19** | **39.15** |

---

**`W4:`** Time and memory overhead.

**`R4:`** On the Mistral model with an 8,192-token context length, the peak GPU memory usage of Vanilla Mean and Vanilla Mean + SCSP is 20.1 GiB and 23.3 GiB, respectively, indicating that the additional memory overhead is acceptable. Moreover, the increased latency of Echo + SCSP is primarily attributable to Echo itself. Our method introduces only approximately a 1.08× additional time overhead.

---

**`W5:`** Application to bidirectional / fine-tuned encoders is under-specified.

**`R5:`** For these models, the difference is that bidirectional attention among tokens within each document is preserved. The prompt can still only attend to the tokens in the current chunk, while document tokens cannot attend to the prompt. SCSP is training-free, and all model parameters remain frozen. For NV-Embed, token selection is performed after latent-attention refinement.

---

**`W6:`** Add run counts/variance, unify the configuration reporting, and fix the notation.

**`R6:`** Our method only involves inference, so the results are deterministic across runs. We follow the configurations described in Section 4.1. We do not extensively search over hyperparameters, so some configurations may yield better performance than others. We will also unify the notation throughout the paper.

---

Finally, we sincerely appreciate your comments and insightful feedback.






# Reviewer GQDC

Thank you for your insightful comments. We will address your concerns below.

# Weaknesses

**`W1:`** The precise definition of token importance scores is not fully provided.

**`R1:`** We would like to clarify the scoring procedure. First, we use the last token of each semantic compression prompt as the attention query and extract its attention weights to the original tokens in the corresponding chunk. Second, for each layer and head, these weights are normalized over the original chunk tokens only, excluding all prompt tokens. All prompt tokens are also excluded from token selection and final mean pooling. Third, each document token's importance score is the maximum of its normalized attention weights across all layers and heads.

---

**`W2-1:`** The main results focus primarily on retrieval; tasks such as clustering, STS, and long-document classification are missing.

**`R2-1:`** Due to the limited availability of datasets for long-text tasks, we evaluated our method on retrieval-related datasets. Following your suggestion, we added long-document classification task and clustering task. We kept Mistral-7B-Instruct-v0.3 frozen and used the same SCSP settings as in Table 1 at 8,192 tokens. For SCOTUS, we trained a logistic regression classifier on 5,000 documents per dataset and evaluated it on each full test set. For BigPatent, we clustered 5,000 randomly sampled patents into nine groups using k-means and averaged the scores over five seeds. The experimental results demonstrate that SCSP is also effective for long-text classification and clustering.

| Dataset | Task | Metric (×100) | Vanilla Mean | SCSP |
|---|---|---|---:|---:|
| SCOTUS | Long-document classification | Accuracy | 65.43 | **66.93** |
| SCOTUS | Long-document classification | Macro-F1 | 38.48 | **41.17** |
| BigPatent | Document clustering | V-measure | 17.99 | **18.48** |

---

**`W2-2:`** Whether a length of 512 constitutes “long context” is also open to discussion.

**`R2-2:`** We agree that 512 tokens does not constitute a long context. All datasets used in Table 1 have an average document length of at least 4,000 tokens, with QMSum and MultiFieldQA exceeding 10,000 tokens. The context length of 512 in the main experiments follows the setting adopted by HTP [1]. Tables 1 and 2 also report results at 8,192 tokens, while Figure 3(a) examines performance across context lengths. The results demonstrate that our method consistently achieves substantial performance improvements.

---

**`W3:`** Whether SCSP is applied only to the document side?

**`R3:`** Yes. Since queries are typically short, SCSP is applied only to documents.

---

**`W4:`** Variance and significance across multiple runs were not reported.

**`R4:`** Since our method operates only at the inference stage and does not involve any training, the results are deterministic across runs. The substantial improvements in the main experiments demonstrate the effectiveness of our method. Nevertheless, we acknowledge that some individual components may indeed make only marginal contributions.

---

**`W5-1:`** Qualitative analysis of selected tokens is lacking.

**`R5:`** We analyzed 9,696,917 document tokens across the five datasets using Mistral-7B-Instruct-v0.3 at 8,192 tokens. We assigned each model token to exactly one category based on its spaCy part-of-speech tag and compared the distribution before and after SCSP selected 1,354,280 tokens. These results suggest that SCSP’s token selection is related to the semantic content carried by tokens. Compared with the original input, selected tokens contain higher proportions of common and proper nouns and lower proportions of pronouns, adpositions, and determiners.

| Category | All tokens | Selected tokens | Change |
|---|---:|---:|---:|
| Common nouns | 15.21% | **17.84%** | +2.64% |
| Proper nouns | 17.26% | **22.68%** | +5.41% |
| Verbs | 8.23% | 7.65% | -0.58% |
| Adjectives | 4.58% | 5.91% | +1.33% |
| Adverbs | 2.91% | 2.94% | +0.02% |
| Numerals | 3.38% | 4.07% | +0.69% |
| Pronouns | 6.46% | 3.27% | -3.19% |
| Adpositions | 5.98% | 2.71% | -3.27% |
| Determiners | 4.80% | 2.18% | -2.61% |
| Auxiliary verbs | 4.27% | 4.34% | +0.07% |
| Conjunctions | 2.91% | 1.72% | -1.19% |
| Particles | 2.07% | 3.45% | +1.38% |
| Punctuation | 13.24% | 12.24% | -1.00% |
| Other | 8.70% | 9.00% | +0.30% |

**`W5-2:`** Whether the attention signals are influenced by attention sinks or positional biases.

**`R5:`** We further analyzed selection rates across ten relative-position intervals within each chunk. The final interval had the highest selection rate (32.31%), compared with 15.50% in the first interval and approximately 10–12% across most interior intervals. This indicates a clear preference for tokens near chunk endings. Under causal attention, later token representations can incorporate more preceding context, which may partly explain this pattern. Together with the part-of-speech analysis, these results suggest that SCSP’s token selection is associated with both lexical content and position within a chunk. Besides, the first and last tokens within each block are selected with probabilities of 66.68% and 98.78%, respectively.

| Relative position within chunk | Selection rate |
|---|---:|
| 0%–10% | 15.50% |
| 10%–20% | 11.12% |
| 20%–30% | 9.92% |
| 30%–40% | 10.24% |
| 40%–50% | 10.38% |
| 50%–60% | 10.66% |
| 60%–70% | 11.27% |
| 70%–80% | 12.22% |
| 80%–90% | 16.20% |
| 90%–100% | 32.31% |

---

Finally, we sincerely appreciate your comments and insightful feedback.



# References

`[1]` Hierarchical Token Prepending: Enhancing Information Flow in Decoder-based LLM Embeddings, ACL 2026
