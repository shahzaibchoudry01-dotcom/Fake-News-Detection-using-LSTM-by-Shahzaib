# Fake-News-Detection-using-LSTM-by-Shahzaib
Fake news detection using an LSTM network and word embeddings, built with Python, TensorFlow and Keras.
# Fake News Detection using LSTM

Classifies news articles as **real** or **fake**, comparing a TF-IDF + Logistic
Regression baseline with an LSTM network.

**Author:** Shahzaib Arain

## Dataset
[Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
from Kaggle (`Fake.csv` and `True.csv`). Labels: 0 = fake, 1 = real.

## Method
1. Combine and shuffle both files.
2. Lowercase the text, remove punctuation and English stopwords, and tokenize with NLTK.
3. Split the data 80/20 into training and test sets.
4. **Baseline:** TF-IDF (5,000 features) + Logistic Regression.
5. **LSTM:** vocabulary of 5,000, sequence length 300, Embedding (128),
   LSTM (64), Dropout (0.3), sigmoid output.
6. Train for 5 epochs, batch size 128, with 10% validation split.

## Results (8,980 test articles)
| Model                        | Test accuracy |
|------------------------------|---------------|
| TF-IDF + Logistic Regression | 98.69%        |
| LSTM                         | 99.70%        |

## Limitations
- The high scores may not carry over to real-world news. Many real articles
  contain a "(Reuters)" tag, which the model can use as a shortcut.
- Small wording changes to short sentences can flip the prediction.
- The tokenizer and TF-IDF vectorizer were fitted before the train/test split.
- The model learns writing patterns. It does not check facts.

## Tools
Python, TensorFlow/Keras, scikit-learn, NLTK, Pandas, Matplotlib

## How to run
Open the notebook on Kaggle, add the dataset above, and run all cells.
