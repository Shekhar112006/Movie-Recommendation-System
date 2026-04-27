# Movie Recommendation System (Content-Based)

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# -------------------------------
# 1. Load Dataset
# -------------------------------
df = pd.read_csv("movie_dataset.csv")

# check data
print("Dataset Loaded Successfully!\n")
print(df.head())


# -------------------------------
# 2. Data Preprocessing
# -------------------------------
# fill missing values (important in real datasets)
features = ['genre', 'keywords', 'cast', 'director']
for feature in features:
    df[feature] = df[feature].fillna('')


# -------------------------------
# 3. Combine Features
# -------------------------------
def combine_features(row):
    return row['genre'] + " " + row['keywords'] + " " + row['cast'] + " " + row['director']

df["combined_features"] = df.apply(combine_features, axis=1)


# -------------------------------
# 4. Convert Text to Numbers (TF-IDF)
# -------------------------------
vectorizer = TfidfVectorizer(stop_words='english')
feature_matrix = vectorizer.fit_transform(df["combined_features"])


# -------------------------------
# 5. Similarity Matrix
# -------------------------------
similarity = cosine_similarity(feature_matrix)


# -------------------------------
# 6. Recommendation Function
# -------------------------------
def recommend(movie_name, top_n=5):
    if movie_name not in df['title'].values:
        print("❌ Movie not found in dataset")
        return

    index = df[df['title'] == movie_name].index[0]

    # get similarity scores
    similarity_scores = list(enumerate(similarity[index]))

    # sort by similarity
    sorted_movies = sorted(similarity_scores, key=lambda x: x[1], reverse=True)

    print(f"\n🎬 Top {top_n} recommendations for '{movie_name}':\n")

    count = 0
    for movie in sorted_movies[1:]:
        movie_index = movie[0]
        print(df.iloc[movie_index]['title'])
        count += 1
        if count == top_n:
            break
# -------------------------------
# 7. User Input
# -------------------------------
while True:
    movie = input("\nEnter movie name (or 'exit'): ")
    if movie.lower() == "exit":
        break
    recommend(movie)