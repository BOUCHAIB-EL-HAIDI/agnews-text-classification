# AG News – News Classification Using NLP and Deep Learning

An NLP and deep learning project that automatically classifies news articles into four categories using text preprocessing, word representations, and Recurrent Neural Networks (RNNs).

The project includes model training, performance evaluation, model comparison, and a Streamlit web application for making predictions.

## Project Overview

The objective is to build a text classification system capable of identifying the category of a news article based on its content.

The system predicts one of the following four categories:

| Label | Category |
|---|---|
| 0 | World |
| 1 | Sports |
| 2 | Business |
| 3 | Sci/Tech |

## Dataset

We use the **AG News dataset**, a collection of news articles organized into four categories.

- Training samples: 120,000
- Testing samples: 7,600
- Number of classes: 4
- Features: Title and description

Dataset: [AG News – Hugging Face](https://huggingface.co/datasets/fancyzhx/ag_news)

## Project Workflow

The project follows these main steps:

1. **Data Exploration:** Analyze the dataset, its structure, distribution, and text characteristics.
2. **Text Preprocessing:** Clean, normalize, tokenize, remove stop words, and lemmatize text.
3. **Text Representation:** Transform textual data into numerical representations.
4. **Model Training:** Train and optimize recurrent neural network models.
5. **Model Evaluation:** Evaluate performance using classification metrics and visualizations.
6. **Deployment:** Integrate the selected trained model into a Streamlit application and Dockerize it.

## Text Representation Techniques

We explore and compare six text representation techniques:

- One-Hot Encoding
- Bag of Words (BoW)
- TF-IDF
- Word2Vec CBOW
- Word2Vec Skip-gram
- GloVe

These techniques transform text into numerical representations that can be processed by machine learning and deep learning models.

## Deep Learning Models

Three recurrent neural network architectures are implemented:

- **SimpleRNN:** A basic recurrent neural network for sequential data.
- **LSTM:** Long Short-Term Memory, designed to capture long-term dependencies.
- **GRU:** Gated Recurrent Unit, a simplified recurrent architecture that captures sequential information.

The models are trained and evaluated to compare their classification performance.

## Evaluation

Models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

The project also includes performance comparisons between the trained models.

## Application

The project includes a web application developed with **Streamlit**.

Users can:
- Enter a news article title.
- Enter the article description.
- Get a predicted news category.
- View prediction probabilities for all four categories.

## Technologies Used

- **Programming Language:** Python
- **Data Processing:** Pandas, NumPy
- **NLP:** NLTK, Gensim
- **Machine Learning:** Scikit-learn
- **Deep Learning:** TensorFlow, Keras
- **Visualization:** Matplotlib, Seaborn
- **Web Application:** Streamlit
- **Containerization:** Docker, Docker Compose
- **Dataset:** Hugging Face Datasets

## Project Structure

```text
agnews-text-classification/
│
├── app/
│   ├── app.py
│   └── predict.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── rnn/
│   ├── lstm/
│   └── gru/
│
├── reports/
│   └── rnn/
│
├── results/
│   ├── gru/
│   ├── lstm/
│   └── model_comparison/
│
├── src/
│   ├── data/
│   ├── preprocessing/
│   ├── sequences/
│   ├── models/
│   ├── training/
│   └── evaluation/
│
├── tests/
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/BOUCHAIB-EL-HAIDI/agnews-text-classification.git

cd agnews-text-classification
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**
```powershell
.venv\Scripts\activate
```

**Linux / macOS:**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app/app.py
```

Open the application in your browser at:

```text
http://localhost:8501
```

## Run with Docker

Docker allows you to run the Streamlit application inside a container without manually configuring the application environment.

### 1. Build and start the container

```bash
docker compose up --build -d
```

### 2. Access the application

```text
http://localhost:8501
```

### 3. View container logs

```bash
docker compose logs -f
```

### 4. Stop the application

```bash
docker compose down
```

## Team

Developed as an academic project at **YouCode**, as part of the AI Development program.

## Repository

[GitHub – AG News Text Classification](https://github.com/BOUCHAIB-EL-HAIDI/agnews-text-classification)

---

*This project demonstrates an end-to-end NLP workflow, from raw text preprocessing and numerical representation to deep learning classification and application deployment.*