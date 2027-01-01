import pandas as pd
import re
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ==========================================
# 1. Load the Dataset
# ==========================================
# Download the dataset from Kaggle (SMS Spam Collection) and place it in your directory
# If using the raw UCI version, use encoding='latin-1'
# ==========================================
# 1. Load the Dataset (FIXED for UCI File)
# ==========================================
# The UCI file is tab-separated and has no header row.
df = pd.read_csv('SMSSpamCollection', sep='\t', header=None, names=['label', 'message'], encoding='latin-1')

# Drop any missing values just in case
df = df.dropna()

# Verify the data loaded correctly
print(df.head())

# Keep only the relevant columns and drop NaN values
df = df[['label', 'message']].dropna()

# ==========================================
# 2. Data Preprocessing
# ==========================================
# Convert labels to binary: 'ham' -> 0, 'spam' -> 1
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})


# Function to clean text (lowercase, remove punctuation/numbers)
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)  # Remove special characters and numbers
    return text


df['clean_message'] = df['message'].apply(clean_text)

# Define Features (X) and Target (y)
X = df['clean_message']
y = df['label_num']

# Split into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ==========================================
# 3. Feature Extraction (Text to Numbers)
# ==========================================
# We use TF-IDF to convert text into numerical vectors
# stop_words='english' removes common words like "the", "is", "in"
vectorizer = TfidfVectorizer(stop_words='english')

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ==========================================
# 4. Model Building & Training
# ==========================================
# Multinomial Naive Bayes is the standard baseline for text classification
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# ==========================================
# 5. Model Evaluation
# ==========================================
y_pred = model.predict(X_test_vec)

print("--- Model Evaluation ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Ham (Not Spam)', 'Spam']))

# Plot Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Ham', 'Spam'],
            yticklabels=['Ham', 'Spam'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()


# ==========================================
# 6. Test with Custom Messages
# ==========================================
def predict_spam(text):
    cleaned = clean_text(text)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    probability = model.predict_proba(vectorized)[0]

    label = "SPAM 🚨" if prediction == 1 else "HAM ✅"
    print(f"\nMessage: '{text}'")
    print(f"Prediction: {label} (Confidence: {max(probability) * 100:.2f}%)")


# Let's test it!
predict_spam("Congratulations! You've won a $1000 Walmart gift card. Click here to claim your prize.")
predict_spam("Hey, are we still on for the meeting at 3 PM today?")
predict_spam("URGENT! Your bank account has been locked. Verify your details immediately at this link.")