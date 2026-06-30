# FactTox: Fake News and Toxicity Detection System

## Overview

FactTox is a machine learning system designed to detect misinformation and toxic content in textual data. The project combines fake news classification and toxicity detection into a unified pipeline and evaluates model robustness across multiple datasets including LIAR, COVID, OLID, and Davidson datasets.

The system is built with a focus on cross-domain generalization, model reliability, and real-world deployment using a Gradio-based interface.

---

## Live Demo

The deployed application is available here:

https://huggingface.co/spaces/smrititubid/facttox-misinformation-toxicity-detector

The application allows users to input text and obtain:
- Fake news prediction (Real / Fake)
- Toxicity classification scores
- Combined output from the FactTox pipeline

---

## Problem Statement

The rapid spread of misinformation and toxic content on digital platforms creates challenges for content moderation systems. Most existing solutions:

- Perform well only on single-domain datasets
- Lack robustness across different data distributions
- Fail to combine misinformation and toxicity detection in a unified system

FactTox addresses these limitations by building a dual-model system capable of handling both fake news detection and toxicity classification with external validation across multiple datasets.

---

## System Architecture

The system follows a modular machine learning pipeline:

1. Data ingestion from multiple datasets (LIAR, COVID, OLID, Davidson)
2. Text preprocessing and normalization
3. Feature extraction using TF-IDF vectorization
4. Model training using Logistic Regression and One-vs-Rest classifiers
5. External validation across unseen datasets
6. Threshold tuning for classification optimization
7. Deployment using a Gradio web interface

---

## Models Used

### Fake News Detection
- TF-IDF Vectorizer
- Logistic Regression classifier
- Versioned training pipeline (v1 and v2 improvements)
- Cross-dataset evaluation (LIAR, COVID datasets)

### Toxicity Detection
- TF-IDF Vectorizer
- One-vs-Rest Logistic Regression model
- Multi-label classification for toxicity categories
- Evaluation on OLID and Davidson datasets

---

## Key Features

- Dual-task learning system for misinformation and toxicity detection
- Cross-domain validation across multiple datasets
- Threshold optimization for improved classification performance
- Modular and reproducible machine learning pipeline
- Deployment-ready Gradio application
- Structured evaluation reports for model analysis

---

## Project Structure

---

## Methodology

The system is built using a classical machine learning approach:

- Text preprocessing using standard cleaning techniques
- TF-IDF based feature extraction for text representation
- Logistic Regression for classification tasks
- One-vs-Rest strategy for multi-label toxicity detection
- External dataset validation for robustness testing

---

## Evaluation Strategy

The models are evaluated using:

- Accuracy
- Precision, Recall, F1-score
- Confusion matrices
- Cross-dataset generalization tests
- Threshold-based performance tuning

---

## Deployment

The system is deployed using a Gradio interface that allows:

- Real-time fake news classification
- Toxicity prediction for input text
- Combined inference pipeline for both models

---

## Results

- Improved cross-domain generalization through multi-dataset training
- Stable performance across unseen datasets
- Reduced false positives through threshold tuning
- Robust inference pipeline combining two classification tasks

---

## Future Work

- Integration of transformer-based models (BERT, RoBERTa)
- Multimodal misinformation detection (text + images)
- Real-time social media API integration
- Explainable AI for model interpretability
- Cloud deployment for scalability

---

## Author

Smriti Tubid  
Indian Institute of Technology Kharagpur  
Machine Learning and Data Science
