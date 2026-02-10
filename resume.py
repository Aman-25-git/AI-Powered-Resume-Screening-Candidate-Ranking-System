# ================================
# AI Resume Screening & Ranking
# ================================

import os
import re
import pandas as pd
import spacy
import nltk
from pdfminer.high_level import extract_text
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('stopwords')
from nltk.corpus import stopwords

# Load NLP model
nlp = spacy.load("en_core_web_sm")
stop_words = set(stopwords.words('english'))

# -------------------------------
# 1. Extract Text from PDF
# -------------------------------
def extract_resume_text(pdf_path):
    try:
        text = extract_text(pdf_path)
        return text
    except:
        return ""

# -------------------------------
# 2. Text Preprocessing
# -------------------------------
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', ' ', text)
    doc = nlp(text)

    tokens = []
    for token in doc:
        if token.text not in stop_words and len(token.text) > 2:
            tokens.append(token.lemma_)

    return " ".join(tokens)

# -------------------------------
# 3. Skill Extraction
# -------------------------------
SKILLS_DB = [
    "python","java","c++","sql","machine learning","deep learning",
    "data analysis","pandas","numpy","tensorflow","keras",
    "excel","power bi","tableau","nlp","flask","django",
    "html","css","javascript","react","git","api"
]

def extract_skills(text):
    found_skills = []
    for skill in SKILLS_DB:
        if skill in text:
            found_skills.append(skill)
    return found_skills

# -------------------------------
# 4. Load Job Description
# -------------------------------
with open("job_description.txt", "r", encoding="utf8") as f:
    job_description = f.read()

job_clean = preprocess_text(job_description)

# -------------------------------
# 5. Process All Resumes
# -------------------------------
resume_folder = "resumes"
resume_data = []

for file in os.listdir(resume_folder):
    if file.endswith(".pdf"):

        path = os.path.join(resume_folder, file)
        raw_text = extract_resume_text(path)

        clean_text = preprocess_text(raw_text)
        skills = extract_skills(clean_text)

        resume_data.append({
            "Candidate": file,
            "Raw_Text": raw_text,
            "Clean_Text": clean_text,
            "Skills": skills
        })

# -------------------------------
# 6. Similarity Scoring (TF-IDF)
# -------------------------------
documents = [job_clean] + [r["Clean_Text"] for r in resume_data]

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(documents)

job_vector = tfidf_matrix[0]
resume_vectors = tfidf_matrix[1:]

similarity_scores = cosine_similarity(job_vector, resume_vectors)[0]

# -------------------------------
# 7. Ranking Logic
# -------------------------------
for i, score in enumerate(similarity_scores):
    skill_match = len(resume_data[i]["Skills"]) / 10  # normalize

    final_score = (0.7 * score) + (0.3 * skill_match)

    resume_data[i]["Similarity Score"] = round(score * 100, 2)
    resume_data[i]["Skill Match Score"] = round(skill_match * 100, 2)
    resume_data[i]["Final Score"] = round(final_score * 100, 2)

# Create DataFrame
df = pd.DataFrame(resume_data)

# Rank Candidates
df = df.sort_values(by="Final Score", ascending=False)

# -------------------------------
# 8. Output Results
# -------------------------------
print("\n====== Candidate Ranking ======\n")
print(df[["Candidate", "Skills", "Similarity Score", "Skill Match Score", "Final Score"]])

df.to_csv("ranking_results.csv", index=False)

print("\nResults saved as ranking_results.csv")
