# SocialPulse AI

### AI-Driven Social Media Analytics Framework

Social media platforms generate a huge amount of data every day. Understanding what people think, which topics are getting attention, and how users interact with each other can be difficult when the data is spread across different records.

SocialPulse AI is a project built to make this analysis easier. Users can upload a social media dataset in CSV format, map the available columns, and explore different insights through an interactive dashboard.

## Project Overview

The main objective of this project is to analyse social media data and understand online community behaviour using machine learning and data analysis techniques.

The system combines sentiment classification with data-driven analytics to provide a clearer view of social media activity.

## Key Features

- **CSV Upload:** Upload a social media dataset for analysis.
- **Column Mapping:** Map the uploaded CSV columns to the fields required by the application.
- **Sentiment Analysis:** Classify posts into Positive, Negative, and Neutral categories using a trained machine learning model.
- **Demographic Analysis:** Explore available user information such as age, gender, and location.
- **Topic Analysis:** Identify popular topics and entities from the uploaded data.
- **Influence & Network Analysis:** Examine user connections using mention relationships.
- **Interactive Dashboard:** View the analysis through a visual dashboard.

The dashboard displays analysis based on the fields available and mapped in the uploaded dataset.

## How It Works

1. The user uploads a CSV file.
2. The system reads the available column names.
3. The user maps the columns to the required fields.
4. Post text is cleaned and preprocessed.
5. The Bag of Words vectorizer converts the text into numerical features.
6. The trained Logistic Regression model predicts sentiment.
7. Other mapped fields are processed using Python and Pandas.
8. The results are displayed in the dashboard.

## Machine Learning Approach

The sentiment analysis pipeline uses:

- Text preprocessing
- Tokenization
- Stopword removal
- Lemmatization
- Bag of Words (BoW)
- Logistic Regression

The model was trained using labelled social media text data. During analysis, the uploaded dataset does not need to contain sentiment labels because the trained model predicts them.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| FastAPI | Backend API |
| HTML | Frontend structure |
| CSS | Interface styling |
| JavaScript | Frontend interaction |
| Pandas | Data processing and analysis |
| NLTK | Text preprocessing |
| Scikit-learn | Machine learning and vectorization |

## Project Structure

```text
SocialPulse-AI/
│
├── index.html
├── main.py
├── analysis.py
├── preprocessing.py
│
├── bow_Vectorizer.pkl
├── bow_sentiment_model.pkl
│
├── socialpulse-logo.png
├── requirements.txt
└── README.md
```

## Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/YOUR_USERNAME/SocialPulse-AI.git
```

**2. Open the project folder**

```bash
cd SocialPulse-AI
```

**3. Create a virtual environment**

```bash
python -m venv .venv
```

**4. Activate the environment**

Windows:

```bash
.venv\Scripts\activate
```

**5. Install the required packages**

```bash
pip install -r requirements.txt
```

**6. Start the application**

```bash
uvicorn main:app --reload
```

**7. Open the application**

```text
http://127.0.0.1:8000
```

## Dataset

The machine learning model was trained using labelled social media text data.

For analysis, users can upload their own CSV files. The uploaded file should contain a text column and may include additional fields such as User ID, Age, Gender, Location, Entity/Topic, Mentioned User, and Followers.

The available columns can be mapped through the application before analysis.

## Future Improvements

- Support for more social media data sources.
- Improved sentiment classification.
- More advanced user relationship analysis.
- Additional interactive visualizations.

## Author

**Ritam Golui**

B.Tech – Computer Science and Engineering (Cyber Security)

---

*SocialPulse AI is an academic project developed to explore the use of machine learning and data analytics in understanding social media communities.*
:::
