import pandas as pd
import numpy as np
import sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def load_data():
    try:
        df = pd.read_csv("movie.csv") 
        print("Dataset loaded successfully!")
        return df
    except:
        print("Error loading dataset!")
        sys.exit()

def perform_eda(df):
    print("\n--- EDA ---")
    print("Shape:", df.shape)
    print("\nColumns:", df.columns.tolist())
    print("\nMissing values:\n", df.isnull().sum())
    print("\nSample data:\n", df.head())

def clean_data(df):
    print("\n--- Cleaning Data ---")
    if 'overview' in df.columns:
        df = df[['title', 'overview']]
    elif 'genres' in df.columns:
        df = df[['title', 'genres']]
    else:
        print("Dataset must contain 'overview' or 'genres'")
        sys.exit()
    df = df.fillna('')    
    return df

def build_model(df):
    print("\n--- Building Model ---")
    text_column = 'overview' if 'overview' in df.columns else 'genres'
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df[text_column])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return cosine_sim

def recommend(movie_title, df, cosine_sim):
    print(f"\nRecommendations for '{movie_title}':\n")
    movie_title = movie_title.lower()
    indices = pd.Series(df.index, index=df['title']).drop_duplicates()
    matches = df[df['title'].str.lower().str.contains(movie_title)]
    if matches.empty:
        print("Movie not found!")
        return
    
    idx = matches.index[0]
    actual_title = df['title'].iloc[idx]
    
    print(f"Using: {actual_title}\n")
    
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    
    sim_scores = sim_scores[1:6]
    movie_indices = [i[0] for i in sim_scores]
    
    for i, m in enumerate(df['title'].iloc[movie_indices]):
        print(f"{i+1}. {m}")

def main():
    df = load_data()
    
    perform_eda(df)
    
    df = clean_data(df)
    
    cosine_sim = build_model(df)
    
    print("\n--- Movie Recommendation System ---")
    
    while True:
        movie = input("\nEnter a movie name (or 'exit'): ")
        
        if movie.lower() == 'exit':
            print("Goodbye!")
            break
        
        recommend(movie, df, cosine_sim)

if __name__ == "__main__":
    main()