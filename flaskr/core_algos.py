from surprise import Reader
from surprise import KNNWithMeans, SVD
from surprise import Dataset
from flaskr.tools.data_tool import *
import pandas as pd
import numpy as np


books = getBooks()
# Get original ratings
original_rates = getRatings()
# Create a copy with renamed columns for the algorithm
rates = pd.DataFrame()
rates['userId'] = original_rates['User-ID']
rates['itemId'] = original_rates['Item-ID'] 
rates['rating'] = original_rates['Book-Rating']
users = getUsers()

original_ratesFromUser = ratesFromUser
def ratesFromUser(user_rates):
    # Call the original function
    result = original_ratesFromUser(user_rates)
    # Create a new DataFrame with the expected column names
    converted = pd.DataFrame()
    converted['userId'] = result['User-ID']
    converted['itemId'] = result['Item-ID']
    converted['rating'] = result['Book-Rating']
    return converted


    reasons_of_recommendations = []
    if len(results) > 0:
        for recommendation in results:
            recommended_book_ISBN = recommendation["ISBN of recommended book"]
            predicted_rating = recommendation["Predicted rating"]
            most_similar_book_user_rated_ISBN = recommendation["ISBN of most similar book rated by the user"]
            most_similar_book_user_rated_title = books[books["itemId"] == most_similar_book_user_rated_ISBN]["Book-Title"].values[0]
            most_similar_book_user_rated_author = books[books["itemId"] == most_similar_book_user_rated_ISBN]["Book-Author"].values[0]
            most_similar_book_user_rated_score = recommendation["Rating"]
            reasons_of_recommendations.append(f"You might give a rating of {predicted_rating} to this book because you gave a rating of {most_similar_book_user_rated_score} to {most_similar_book_user_rated_title} by {most_similar_book_user_rated_author}.")
        return "These books are recommended based on your ratings.", results, reasons_of_recommendations
    return "No recommendations.", results, reasons_of_recommendations

def getRecommendationsBySVD(user_rates, n_factors=10, n_epochs=100, n_recommendations=12):
    results = []
    reasons_of_recommendations = []
    if len(user_rates) > 0:
        # Initialize a reader with rating scale from 1 to 10
        reader = Reader(line_format="user item rating", rating_scale=(1, 10))
        # Define the algorithm
        algo = SVD(n_factors=n_factors, n_epochs=n_epochs, biased=True, lr_all=0.005, reg_all=0.02, verbose=False)
        # Convert the user's ratings (stored in "user_rates") to the Dataset format
        ratesFromUser_dict = ratesFromUser(user_rates)
        # Add the user’s rating information into the Goodreads dataset
        training_rates = pd.concat([rates, ratesFromUser_dict], ignore_index=True)
        # Load the combined data as a training dataset
        training_data = Dataset.load_from_df(training_rates, reader=reader)
        # Build a full training set from the dataset
        trainset = training_data.build_full_trainset()
        # Fit the algorithm using the trainset
        algo.fit(trainset)
        all_book_ids = rates["itemId"].unique()
        # Predict ratings for all books for the specified user (get user ID from ratesFromUser_dict)
        user_id = ratesFromUser_dict["userId"][0]
        rated_book_ISBNs = ratesFromUser_dict[ratesFromUser_dict["userId"] == user_id]["itemId"].tolist()
        predictions = [algo.predict(user_id, book_ISBN) for book_ISBN in books["itemId"] if book_ISBN not in rated_book_ISBNs]
        # Sort predicted ratings in a descending order
        top_predictions = predictions.copy()
        top_predictions.sort(key=lambda x: x.est, reverse=True)
        # Select the top-K items
        top_book_raw_iids = [top_prediction.iid for top_prediction in top_predictions[:n_recommendations]]
        # Convert to ISBNs and inner item IDs
        top_book_ISBNs = [top_book_raw_iid.zfill(10) for top_book_raw_iid in top_book_raw_iids]
        top_book_inner_iids = [trainset.to_inner_iid(top_book_raw_iid) for top_book_raw_iid in top_book_raw_iids]
        # Get the predicted ratings
        top_book_predicted_ratings = [round(top_prediction.est) for top_prediction in top_predictions[:n_recommendations]]
        # Find the most similar book for each recommended book
        most_similar_books_user_rated_ISBNs = []
        most_similar_book_user_rated_scores = []
        cosine_similarities = []
        for top_book_inner_iid in top_book_inner_iids:
            most_similar_book_user_rated_ISBN = None
            most_similar_book_user_rated_score = None
            largest_cosine_similarity = -2
            for user_rate in user_rates:
                user_rated_book_ISBN, user_rated_score = user_rate.split(",")
                user_rated_book_inner_iid = trainset.to_inner_iid(user_rated_book_ISBN)
                top_book_latent_factor_vector = algo.qi[top_book_inner_iid, :]
                user_rated_latent_factor_vector = algo.qi[user_rated_book_inner_iid, :]
                cosine_similarity = np.dot(top_book_latent_factor_vector, user_rated_latent_factor_vector) / (np.linalg.norm(top_book_latent_factor_vector) * np.linalg.norm(user_rated_latent_factor_vector))
                if cosine_similarity > largest_cosine_similarity:
                    most_similar_book_user_rated_ISBN = user_rated_book_ISBN
                    most_similar_book_user_rated_score = user_rated_score
                    largest_cosine_similarity = cosine_similarity
            most_similar_books_user_rated_ISBNs.append(most_similar_book_user_rated_ISBN)
            most_similar_book_user_rated_scores.append(most_similar_book_user_rated_score)
            cosine_similarities.append(largest_cosine_similarity)
        # Generate the result
        results = []
        for index in range(len(top_book_ISBNs)):
            top_book_ISBN = top_book_ISBNs[index]
            top_book_predicted_rating = top_book_predicted_ratings[index]
            most_similar_book_user_rated_ISBN = most_similar_books_user_rated_ISBNs[index]
            most_similar_book_user_rated_score = most_similar_book_user_rated_scores[index]
            cosine_similarity = cosine_similarities[index]
            results.append({"ISBN of recommended book": top_book_ISBN, "Predicted rating": top_book_predicted_rating, "ISBN of most similar book rated by the user": most_similar_book_user_rated_ISBN, "Rating": most_similar_book_user_rated_score, "Similarity": cosine_similarity})
    
    # Return the result
    reasons_of_recommendations = []
    if len(results) > 0:
        for recommendation in results:
            recommended_book_ISBN = recommendation["ISBN of recommended book"]
            predicted_rating = recommendation["Predicted rating"]
            most_similar_book_user_rated_ISBN = recommendation["ISBN of most similar book rated by the user"]
            most_similar_book_user_rated_title = books[books["itemId"] == most_similar_book_user_rated_ISBN]["Book-Title"].values[0]
            most_similar_book_user_rated_author = books[books["itemId"] == most_similar_book_user_rated_ISBN]["Book-Author"].values[0]
            most_similar_book_user_rated_score = recommendation["Rating"]
            reasons_of_recommendations.append(f"You might give a rating of {predicted_rating} to this book because you gave a rating of {most_similar_book_user_rated_score} to {most_similar_book_user_rated_title} by {most_similar_book_user_rated_author}.")
        return "These books are recommended based on your ratings.", results, reasons_of_recommendations
    return "No recommendations.", results, reasons_of_recommendations


def getRecommendationsByTFIDFWeightedWordEmbeddings(user_rates, vector_size=300, max_feat=None, n_recommendations=12):

    """
    Generate book recommendations using TF-IDF weighted word embeddings.
    
    Parameters:
    -----------
    user_rates : dict
        Dictionary containing user ratings with itemId as keys and ratings as values
    vector_size : int, default=300
        Dimensionality of word vectors
    max_feat : int or None, default=None
        Maximum number of features for TF-IDF
    n_recommendations : int, default=12
        Number of books to recommend
        
    Returns:
    --------
    tuple
        (message, list of recommended books, list of recommendation reasons)
    """
    import pandas as pd
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    from gensim.models import Word2Vec
    import nltk
    from nltk.tokenize import word_tokenize
    from nltk.corpus import stopwords
    import re
    import warnings
    warnings.filterwarnings('ignore')    

    if isinstance(user_rates, list):
        user_rates = {item.split(',')[0]: float(item.split(',')[1]) for item in user_rates}

    # Initialize empty results
    results = []
    reasons_of_recommendations = []
    
    # Check if user has provided any ratings
    if len(user_rates) == 0:
        return "No recommendations.", results, reasons_of_recommendations
    
    # Load books data and ratings data (assuming these are global or imported elsewhere)
    # Replace the following lines with your actual data loading if needed
    global books, rates
    
    # Download necessary NLTK data if not already downloaded
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
    
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords', quiet=True)
    
    # Helper function for text preprocessing
    def preprocess_text(text):
        if isinstance(text, float) and np.isnan(text):
            return ""
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase and remove special characters
        text = re.sub(r'[^\w\s]', '', text.lower())
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords
        stop_words = set(stopwords.words('english'))
        tokens = [word for word in tokens if word not in stop_words and len(word) > 2]
        
        return " ".join(tokens)
    
    # Convert user_rates from dict to dataframe for consistency
    user_id = 999999  # Use a unique ID for the active user
    user_rates_df = pd.DataFrame({
        'userId': [user_id] * len(user_rates),
        'itemId': list(user_rates.keys()),
        'rating': list(user_rates.values())
    })
    
    # Create a subset of the books dataframe with useful columns
    books_subset = books.copy()
    
    # Filter for books that have descriptions
    books_subset = books_subset[books_subset['Book-Description'].notna()]
    
    # Get the books rated by the user
    user_books_ids = user_rates_df['itemId'].values
    
    # If no books are found for the user, return an empty list
    if len(user_books_ids) == 0:
        return "No recommendations.", results, reasons_of_recommendations
    
    # Combine all text fields for a richer representation
    books_subset['combined_text'] = (
        books_subset['Book-Title'].fillna('') + ' ' + 
        books_subset['Book-Author'].fillna('') + ' ' + 
        books_subset['Book-Description'].fillna('') + ' ' + 
        books_subset['genres'].fillna('')
    )
    
    # Preprocess the text
    books_subset['processed_text'] = books_subset['combined_text'].apply(preprocess_text)
    
    # Create TF-IDF vectorizer
    tfidf_vectorizer = TfidfVectorizer(max_features=max_feat)
    tfidf_matrix = tfidf_vectorizer.fit_transform(books_subset['processed_text'])
    
    # Get the vocabulary and feature names from TF-IDF
    feature_names = tfidf_vectorizer.get_feature_names_out()
    
    # Tokenize all processed texts for word2vec training
    tokenized_texts = [text.split() for text in books_subset['processed_text'] if text]
    
    # Train Word2Vec model
    word2vec_model = Word2Vec(
        sentences=tokenized_texts,
        vector_size=vector_size,
        window=5,
        min_count=1,
        workers=4
    )
    
    # Initialize vectors for each document
    doc_vectors = np.zeros((len(books_subset), vector_size))
    
    # Create document vectors by weighting word vectors with TF-IDF
    for i, (_, book) in enumerate(books_subset.iterrows()):
        if i >= tfidf_matrix.shape[0]:  # Safety check
            continue
            
        doc_tfidf = tfidf_matrix[i].toarray()[0]
        
        for word_idx, tfidf_val in enumerate(doc_tfidf):
            if tfidf_val > 0:
                word = feature_names[word_idx]
                if word in word2vec_model.wv:
                    # Weight the word vector by its TF-IDF value
                    doc_vectors[i] += word2vec_model.wv[word] * tfidf_val
    
    # Normalize document vectors
    doc_norms = np.linalg.norm(doc_vectors, axis=1)
    doc_norms[doc_norms == 0] = 1  # Avoid division by zero
    normalized_vectors = doc_vectors / doc_norms[:, np.newaxis]
    
    # Get user's rated book vectors
    user_rated_indices = books_subset[books_subset['itemId'].isin(user_books_ids)].index.tolist()
    
    if len(user_rated_indices) == 0:
        return "No recommendations.", results, reasons_of_recommendations
    
    user_rated_vectors = normalized_vectors[user_rated_indices]
    
    # Get user's ratings as weights
    rated_books = books_subset.loc[user_rated_indices]
    weights = np.array([user_rates.get(book_id, 0) for book_id in rated_books['itemId']])
    
    # Normalize weights to sum to 1
    if weights.sum() > 0:
        weights = weights / weights.sum()
    else:
        weights = np.ones_like(weights) / len(weights)
    
    # Compute weighted average of user's book vectors
    user_profile = np.zeros(vector_size)
    for i, vec in enumerate(user_rated_vectors):
        user_profile += vec * weights[i]
    
    # Normalize user profile
    user_profile_norm = np.linalg.norm(user_profile)
    if user_profile_norm > 0:
        user_profile = user_profile / user_profile_norm
    
    # Compute similarities between user profile and all books
    similarities = cosine_similarity([user_profile], normalized_vectors)[0]
    
    # Create dataframe with similarities
    similarity_df = pd.DataFrame({
        'itemId': books_subset['itemId'],
        'similarity': similarities
    })
    
    # Remove books the user has already rated
    unrated_similarities = similarity_df[~similarity_df['itemId'].isin(user_books_ids)]
    
    # Get top N recommendations
    top_recommendations = unrated_similarities.sort_values('similarity', ascending=False).head(n_recommendations)
    
    if len(top_recommendations) == 0:
        return "No recommendations.", results, reasons_of_recommendations
    
    # Get the recommended books details
    recommended_books = books[books['itemId'].isin(top_recommendations['itemId'])]
    
    # Merge with similarity scores
    recommended_books = pd.merge(recommended_books, top_recommendations, on='itemId')
    

    # Find key words that contribute to the recommendation
    key_words_per_book = []
    for _, book in recommended_books.iterrows():
        # Get book text
        book_idx = books_subset[books_subset['itemId'] == book['itemId']].index[0]
        book_text = books_subset.loc[book_idx, 'processed_text']
        
        # Get TF-IDF vector for this book
        tfidf_vector = tfidf_matrix[book_idx].toarray()[0]
        
        # Get top words by TF-IDF score
        word_scores = [(feature_names[i], score) for i, score in enumerate(tfidf_vector) if score > 0]
        top_words = sorted(word_scores, key=lambda x: x[1], reverse=True)[:5]
        
        # Extract just the words
        top_words = [word for word, _ in top_words]
        key_words_per_book.append(top_words)
    
    # Create reasons for recommendations
    reasons_of_recommendations = []
    for i, (_, book) in enumerate(recommended_books.iterrows()):
        similarity_pct = int(book['similarity'] * 100)
        words = ', '.join(key_words_per_book[i])
        
        reason = f"{similarity_pct}% match to your reading preferences. Key themes: {words}"
        reasons_of_recommendations.append(reason)
    
    # rename the itemId to ISBN before returning to the main function.
    recommended_books = recommended_books.rename(columns={"itemId": "ISBN"})

    # Return the results
    return "These books are recommended based on your reading preferences and content analysis.", recommended_books.to_dict("records"), reasons_of_recommendations

    