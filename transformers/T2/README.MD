# AgriVision: Attention, Transformers and Language Models

### Deep Learning | Chapter 4 Laboratory Experiments

**Course:** Deep Learning – Architectures, Contexts and Applications  
**Chapter:** 4 – Learning from Text: Attention, Transformers and Language Models  
**Implementation Platform:** Google Colab  
**Programming Language:** Python  
**Frameworks:** PyTorch, Hugging Face Transformers, SentenceTransformers, Scikit-learn

---

## 1. Project Overview

AgriVision is a collection of Deep Learning experiments designed to demonstrate how modern Natural Language Processing (NLP) techniques can be applied to agricultural text.

The project focuses on understanding the transition from traditional keyword-based retrieval to Transformer-based semantic understanding, text classification, and Retrieval-Augmented Generation (RAG).

Three laboratory experiments are implemented:

1. **Lab 4.1:** Semantic Advisory Retrieval – TF-IDF vs Transformer Embeddings
2. **Lab 4.2:** Field Note Classification using DistilBERT
3. **Lab 4.3:** Building a Retrieval-Augmented Generation (RAG) Pipeline

Together, these experiments demonstrate how language models represent text, understand context, classify information, retrieve relevant documents, and generate answers using external knowledge.

**Note:** The agricultural datasets contain synthetic teaching examples intended for educational experimentation, not verified agricultural recommendations.

---

## 2. Objectives

The main objectives of this project are:

- Understand traditional and Transformer-based text representations.
- Compare sparse TF-IDF vectors with dense semantic embeddings.
- Implement document retrieval using cosine similarity.
- Fine-tune a pretrained Transformer for agricultural field-note classification.
- Compare frozen feature extraction with full model fine-tuning.
- Develop a basic Retrieval-Augmented Generation pipeline.
- Compare answers generated with and without retrieved evidence.
- Identify limitations such as irrelevant retrieval, hallucinations, and unsupported answers.

---

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Google Colab | Development and execution |
| PyTorch | Deep Learning model execution and training |
| Hugging Face Transformers | Pretrained Transformer models |
| SentenceTransformers | Semantic text embeddings |
| Scikit-learn | TF-IDF, classification and evaluation |
| Pandas | Dataset processing and result tables |
| NumPy | Numerical computations |
| Matplotlib | Training and evaluation visualizations |

### Pretrained Models

| Model | Application |
|---|---|
| `all-MiniLM-L6-v2` | Semantic document retrieval |
| `distilbert-base-uncased` | Field-note classification |
| `google/flan-t5-small` | Answer generation in the RAG pipeline |

---

# 4. Lab 4.1 – Semantic Advisory Retrieval

## Aim

To compare traditional keyword-based retrieval using TF-IDF with semantic retrieval using pretrained Transformer sentence embeddings.

## Problem Statement

Traditional search techniques depend heavily on matching words between queries and documents.

However, users may describe the same agricultural issue using different words.

For example:

**Document:** "Powdery mildew on tomato leaves."

**User Query:** "My tomato leaves have a white coating."

Although the wording differs, both statements may describe the same agricultural problem.

This experiment investigates whether semantic embeddings can retrieve relevant information more effectively than keyword-based retrieval.

## Methodology

### Method 1: TF-IDF Retrieval

TF-IDF stands for Term Frequency–Inverse Document Frequency.

It converts documents into numerical vectors based on the importance of their words.

Implementation steps:

1. Prepare agricultural advisory documents.
2. Convert documents into TF-IDF vectors.
3. Convert user queries into TF-IDF vectors.
4. Calculate cosine similarity.
5. Retrieve the top-ranked documents.
6. Evaluate retrieval performance.

### Method 2: Transformer Semantic Retrieval

A pretrained SentenceTransformer model, `all-MiniLM-L6-v2`, is used to generate dense semantic representations.

Each text is represented by a **384-dimensional embedding**.

Implementation steps:

1. Load the pretrained SentenceTransformer.
2. Generate document embeddings.
3. Generate query embeddings.
4. Calculate cosine similarity.
5. Retrieve the top three documents.
6. Compare the results with TF-IDF retrieval.

## Cosine Similarity

Cosine similarity measures the similarity between two vectors.

\[
\text{Cosine Similarity}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

A higher similarity score indicates that the query and document vectors are more closely aligned.

## Evaluation Metrics

**Top-1 Accuracy:** Measures how often the highest-ranked document is the expected relevant document.

**Top-3 Recall:** Measures how often the expected relevant document appears within the first three retrieved documents.

## Observation

TF-IDF is useful when the query and document share similar keywords.

Transformer embeddings are designed to capture semantic relationships, allowing retrieval even when different words express similar meanings.

However, semantic retrieval is not guaranteed to outperform TF-IDF for every query.

## Conclusion

Transformer embeddings provide a context-aware alternative to keyword-based retrieval.

This experiment demonstrates the importance of semantic representations in modern information retrieval systems.

---

# 5. Lab 4.2 – Field Note Classification Using DistilBERT

## Aim

To classify agricultural field notes using a pretrained DistilBERT model and compare frozen-feature classification with full fine-tuning.

## Problem Statement

Agricultural field observations contain information about crop health, irrigation problems, pests, and diseases.

Manually categorizing large numbers of observations can be time-consuming.

This experiment demonstrates how a pretrained Transformer can automatically classify field observations.

## Dataset

A synthetic agricultural field-note dataset is generated with four categories:

| Class | Description |
|---|---|
| Disease | Crop disease symptoms |
| Irrigation | Water and irrigation-related observations |
| Pest | Insect and pest-related observations |
| Healthy | Normal crop conditions |

The notebook generates **240 field notes**, with 60 examples per class.

The dataset is divided into training and validation subsets using a stratified 75:25 split.

## Model

**DistilBERT:** `distilbert-base-uncased`

DistilBERT is a compact Transformer language model derived from BERT.

It provides contextual text representations while using fewer computational resources than the original BERT architecture.

## Methodology

### Approach 1: Frozen Feature Extraction

In this approach:

1. Load pretrained DistilBERT.
2. Keep the Transformer parameters frozen.
3. Extract contextual representations from field notes.
4. Train a Logistic Regression classifier.
5. Evaluate classification performance.

The pretrained language model acts as a feature extractor.

### Approach 2: Fine-Tuning DistilBERT

In this approach:

1. Load pretrained DistilBERT with a classification head.
2. Tokenize agricultural field notes.
3. Train the model on the labelled dataset.
4. Update the model parameters using backpropagation.
5. Evaluate the fine-tuned classifier.

### Training Configuration

| Parameter | Value |
|---|---|
| Model | DistilBERT |
| Classes | 4 |
| Epochs | 2 |
| Learning Rate | 0.00002 |
| Optimizer | AdamW |
| Training Batch Size | 16 |
| Validation Batch Size | 32 |
| Random Seed | 42 |

## Evaluation Metrics

The classifier is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Validation loss

A comparison is performed between frozen-feature classification and fine-tuned DistilBERT.

## Observation

Frozen-feature classification uses pretrained representations without updating the Transformer.

Fine-tuning allows the model to adapt its internal representations to agricultural field-note classification.

Performance depends on the dataset, training configuration, and quality of the generated examples.

## Conclusion

This experiment demonstrates how pretrained Transformer models can be adapted to specialized classification tasks.

DistilBERT provides a practical model for experimenting with text classification and transfer learning.

---

# 6. Lab 4.3 – Retrieval-Augmented Generation (RAG)

## Aim

To build a simple Retrieval-Augmented Generation pipeline that combines semantic document retrieval with a pretrained language model.

## Problem Statement

Language models can produce fluent answers without verifying whether the information is supported by evidence.

This can lead to hallucinations, incorrect statements, or unsupported recommendations.

Retrieval-Augmented Generation attempts to improve answer grounding by retrieving relevant information from an external knowledge base before generating a response.

## Models Used

**Retriever:** `all-MiniLM-L6-v2`

**Generator:** `google/flan-t5-small`

The SentenceTransformer retrieves relevant documents, while FLAN-T5 generates responses using the retrieved context.

## RAG Architecture

```text
             User Question
                   |
                   v
          SentenceTransformer
                   |
                   v
            Query Embedding
                   |
                   v
          Cosine Similarity
                   |
                   v
        Retrieve Top-3 Documents
                   |
                   v
          Context Augmentation
                   |
                   v
              FLAN-T5
                   |
                   v
           Generated Answer
                   |
                   v
       Retrieved Source Details
```

## Implementation

### Step 1: Prepare the Knowledge Base

Create a collection of agricultural advisory documents.

### Step 2: Generate Embeddings

Convert all advisory documents into dense vectors using SentenceTransformer.

### Step 3: Retrieve Relevant Documents

For each question, calculate cosine similarity and retrieve the top three relevant documents.

### Step 4: Build the RAG Prompt

Combine the user's question with retrieved document passages.

The prompt instructs the model to:

- Use the supplied context.
- Avoid inventing unsupported facts.
- Avoid unsupported chemical or dosage recommendations.
- Acknowledge insufficient information when necessary.

### Step 5: Generate the Answer

Pass the augmented prompt to FLAN-T5-small.

### Step 6: Compare Responses

Generate answers under two conditions:

**Condition A – Without RAG**

The language model receives only the question.

**Condition B – With RAG**

The language model receives the question along with retrieved evidence.

### Step 7: Inspect Source Information

Display document IDs and similarity scores to understand which evidence was retrieved.

## Observation

RAG introduces an evidence-retrieval step before answer generation.

This can improve the relevance and grounding of generated answers.

However, a language model can still produce incorrect answers even when the correct documents have been retrieved.

## Limitations

Potential limitations include:

1. Incorrect document retrieval.
2. Incomplete knowledge-base information.
3. Hallucinated statements.
4. Incorrect or irrelevant citations.
5. Failure to recognize missing evidence.
6. Model generation errors.

## Conclusion

RAG provides a practical approach for connecting pretrained language models with external documents.

However, retrieval alone does not guarantee factual correctness. Reliable applications require evidence verification, correct source attribution, and appropriate handling of uncertainty.

---

# 7. Additional Synthetic Dataset Generation

The notebook also includes an additional dataset-generation cell for Lab 4.1.

It is designed to create:

| Dataset | Intended Size |
|---|---:|
| Advisory documents | 750 |
| Labelled retrieval queries | 150 |

### Generated Files

```text
Chapter4_Advisory_Documents_750.csv
Chapter4_Retrieval_Queries_150.csv
```

These datasets can support larger-scale experiments comparing TF-IDF and Transformer embeddings.

**Execution note:** The dataset-generation cell is located at the end of the notebook. It should be executed before rebuilding the retrieval index if the larger dataset is to be used. The earlier laboratory cells use the smaller in-notebook dataset unless their data variables are updated and the retrieval experiments are rerun.

All generated data should be treated as synthetic educational material, not verified agricultural information.

---

# 8. How to Run the Project

## Requirements

- Google account
- Google Colab
- Internet connection for downloading pretrained models
- Python environment
- Optional GPU acceleration

A T4 GPU is recommended for fine-tuning DistilBERT.

## Execution Steps

**Step 1:** Open Google Colab.

**Step 2:** Upload the notebook:

`Chapter_4_Transformer_Labs_AgriVision (2)(2).ipynb`

**Step 3:** Select the runtime.

For GPU acceleration:

`Runtime → Change runtime type → T4 GPU`

**Step 4:** Install dependencies.

```bash
pip install transformers sentence-transformers scikit-learn accelerate sentencepiece
```

**Step 5:** Run the notebook setup cells.

**Step 6:** Execute Lab 4.1 to compare lexical and semantic retrieval.

**Step 7:** Execute Lab 4.2 to train and evaluate DistilBERT.

**Step 8:** Execute Lab 4.3 to demonstrate Retrieval-Augmented Generation.

**Step 9:** Examine the output tables, retrieval results, classification reports, and generated answers.

**Step 10:** Run the optional dataset-generation cell separately if larger retrieval datasets are required.

---

# 9. Overall Comparison

| Experiment | Main Technique | Primary Output |
|---|---|---|
| Lab 4.1 | TF-IDF and SentenceTransformer | Top-1 accuracy and Top-3 recall |
| Lab 4.2 | DistilBERT | Classification metrics and confusion matrix |
| Lab 4.3 | SentenceTransformer + FLAN-T5 | Retrieved documents and generated answers |

Each experiment focuses on a different NLP capability.

**Lab 4.1:** Finding relevant information.

**Lab 4.2:** Understanding and classifying information.

**Lab 4.3:** Generating answers using retrieved information.

Together, they demonstrate an important progression in modern language processing systems.

---

# 10. Key Learnings

Through these experiments, the following concepts were explored:

### Sparse vs Dense Representations

TF-IDF represents text using term-frequency statistics, whereas Transformer embeddings capture learned semantic relationships.

### Contextual Understanding

Transformer models can represent text based on context rather than relying only on isolated word frequencies.

### Transfer Learning

Pretrained models can be adapted to specialized domains using feature extraction or fine-tuning.

### Semantic Retrieval

Dense embeddings make it possible to retrieve documents based on meaning rather than exact keyword matches.

### Retrieval-Augmented Generation

RAG combines document retrieval with language generation to provide additional evidence during answer generation.

### Hallucination and Reliability

Even when evidence is retrieved successfully, generative models may still produce unsupported or incorrect information.

---

# 11. Limitations

This project is intended for laboratory learning and demonstration.

Important limitations include:

- The agricultural datasets are synthetic.
- Model performance may vary depending on the execution environment.
- The experiments do not establish real-world agricultural reliability.
- The classification results may not generalize to real farmer observations.
- The RAG pipeline does not guarantee factual correctness.
- Retrieved documents and generated answers require human verification.
- Real-world deployment would require verified sources, additional evaluation, and safety safeguards.

---

# 12. Future Enhancements

Potential improvements include:

1. Integrating verified agricultural extension documents.
2. Evaluating retrieval on larger, independently labelled datasets.
3. Testing additional Transformer embedding models.
4. Applying parameter-efficient fine-tuning techniques such as LoRA.
5. Improving RAG source attribution and citation verification.
6. Introducing evidence-sufficiency detection and abstention mechanisms.
7. Building an interactive question-answering interface.
8. Testing the system using real-world, expert-reviewed field observations.

---

# 13. Overall Conclusion

This project demonstrates how Transformer-based Natural Language Processing techniques can be applied to agricultural text understanding.

Lab 4.1 explores the difference between keyword-based retrieval and semantic search.

Lab 4.2 demonstrates how a pretrained DistilBERT model can be adapted to classify agricultural field observations.

Lab 4.3 combines semantic retrieval with language generation to create a simple Retrieval-Augmented Generation pipeline.

The experiments highlight the usefulness of pretrained language models, contextual embeddings, and retrieval-based systems.

However, they also demonstrate that strong model performance and relevant retrieval do not automatically guarantee factual correctness.

**Overall, the project provides a practical foundation for understanding text representation, Transformer fine-tuning, semantic search, and evidence-grounded language generation.**

---

## Academic Disclaimer

This repository contains synthetic agricultural teaching examples created for Deep Learning laboratory experiments.

The datasets, generated outputs, and any treatment-related statements are not independently verified agricultural advice and must not be used to make real-world farming decisions.

---

**Project:** AgriVision – Chapter 4 Transformer Labs  
**Subject:** Deep Learning  
**Platform:** Google Colab  
**Language:** Python
