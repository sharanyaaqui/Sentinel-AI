
\# SENTINEL AI

\### AI-Based Emergency Message Classification System



SENTINEL AI is an NLP-based machine learning project designed to classify text messages as disaster-related or non-disaster-related. It explores how Natural Language Processing and Transformer-based models can help identify emergency-related information from textual data.



\## Project Objectives

\- Classify text messages into disaster-related and non-disaster-related categories.

\- Apply NLP techniques to process and analyse textual data.

\- Compare traditional machine learning with transformer-based models.

\- Demonstrate real-time message classification through an interactive dashboard.



\## Dataset

\*\*Source:\*\* Kaggle – Natural Language Processing with Disaster Tweets



The dataset contains labelled tweets used for binary text classification.



\- Training data: approximately 7,613 records

\- Test data: approximately 3,263 records

\- Target 0: Non-disaster-related

\- Target 1: Disaster-related



\## Technologies Used

\- Python

\- Pandas and NumPy

\- Matplotlib and Seaborn

\- Scikit-learn

\- PyTorch

\- Hugging Face Transformers

\- Streamlit



\## Models Implemented



\### 1. TF-IDF + Logistic Regression

A traditional machine learning baseline using TF-IDF for text representation and Logistic Regression for classification.



\### 2. DistilBERT

A transformer-based language model fine-tuned for binary disaster-message classification.



\## Model Performance



| Metric | Logistic Regression | DistilBERT |

|---|---:|---:|

| Accuracy | 82.07% | 84.50% |

| Precision | 85.21% | 87.73% |

| Recall | 70.49% | 74.31% |

| F1 Score | 77.15% | 80.46% |



DistilBERT achieved better results across all four evaluation metrics in our validation experiment.



\## Project Structure



```text

SENTINEL\_AI/

│

├── dashboard.py

├── sentinelAI.ipynb

├── requirements.txt

├── README.md

├── .gitignore

│

└── .streamlit/

&#x20;   └── config.toml

```



Trained models, datasets and generated outputs are excluded from this initial GitHub upload.



\## Running the Project



1\. Clone the repository.

2\. Install the required dependencies:



```bash

pip install -r requirements.txt

```



3\. Ensure the trained models and required output files are available in their expected folders.

4\. Launch the dashboard:



```bash

python -m streamlit run dashboard.py

```



5\. Open the local URL displayed in the terminal.



\## Current Limitations

\- The current system performs binary disaster/non-disaster classification.

\- It does not yet predict disaster severity or specific disaster categories.

\- Model performance depends on the quality and limitations of the training dataset.



\## Future Scope

\- Disaster category classification.

\- Emergency message urgency detection.

\- Location extraction from messages.

\- Support for Hindi and multilingual messages.

\- Integration with additional emergency information sources.

\- Expansion into a more comprehensive emergency intelligence platform.



\## Project Status

\*\*Minor Project – December 2026\*\*



This project is planned for further development into a major project by April 2027.



\---



# Sentinel-AI

