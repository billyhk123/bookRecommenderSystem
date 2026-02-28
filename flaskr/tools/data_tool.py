import os
import pandas as pd
import numpy as np

def getBooks():
    """Load book information data"""
    rootPath = os.path.abspath(os.getcwd())
    path = f"{rootPath}/flaskr/static/book_data/book_info.csv"
    return pd.read_csv(path)

def getUsers():
    """Load user data"""
    ratings = getRatings()
    rootPath = os.path.abspath(os.getcwd())
    path = f"{rootPath}/flaskr/static/book_data/Users.csv"
    df = pd.read_csv(path)
    df = df.merge(ratings, how="inner", left_on="User-ID", right_on="User-ID")[["User-ID", "Location", "Age"]].drop_duplicates()
    return df

def getGenre():
    """Load genre data with display names"""
    rootPath = os.path.abspath(os.getcwd())
    path = f"{rootPath}/flaskr/static/book_data/genre.csv"
    
    # Read the CSV file with display names, specifying header=None
    df = pd.read_csv(path, header=None, names=["name", "display_name"])
    return df

def getRatings():
    """Load user ratings data"""
    rootPath = os.path.abspath(os.getcwd())
    path = f"{rootPath}/flaskr/static/book_data/book_data.csv"
    return pd.read_csv(path, header=None, names=['User-ID', 'Item-ID', 'Book-Rating'])

def find_field_value(row, possible_fields, default=None):
    """Find the first valid field from a list of possible fields in a DataFrame row"""
    for field in possible_fields:
        if field in row and pd.notna(row[field]) and str(row[field]).strip():
            return field
    return None

def get_book_by_isbn(item_id):
    """
    Get a formatted book object by its item ID
    
    Args:
        item_id (str): The item ID identifier of the book
        
    Returns:
        dict: Formatted book record with standardized fields or None if not found
    """
    # Convert item_id to string and strip whitespace
    item_id = str(item_id).strip()
    
    # Get books data
    books_df = getBooks()
    
    # Find the book with matching item ID
    books_df['itemId'] = books_df['itemId'].astype(str).str.strip()
    book_row = books_df[books_df['itemId'] == item_id]
    
    if book_row.empty:
        print(f"Book with Item ID {item_id} not found")
        return None
    
    book_data = book_row.iloc[0]
    
    # Add empty rating data since we're not looking at user ratings here
    book_data['mean'] = 0.0
    book_data['count'] = 0
    
    # Format the book data
    return format_book_data(book_data)

def format_book_data(row, index=0):
    """
    Format raw book data into a standardized structure with proper error handling
    
    Args:
        row: DataFrame row containing book data
        index: Index number for placeholder generation (default 0)
        
    Returns:
        dict: Formatted book record with standardized fields
    """
    try:
        # Get item ID
        item_id = row['itemId']
        
        # Default placeholder for missing image
        placeholder_img = f"https://placehold.co/200x300/00d1b2/FFFFFF?text=Book+{index+1}"
        
        # Get the image URL directly from the Image-URL-M column
        image_url = None
        if 'Image-URL-M' in row and pd.notna(row['Image-URL-M']) and str(row['Image-URL-M']).strip():
            image_url = str(row['Image-URL-M']).strip()
        
        # Detect fields using helper function for other columns
        title_field = find_field_value(row, ['Book-Title', 'title', 'Title'])
        author_field = find_field_value(row, ['Book-Author', 'author', 'Author'])
        year_field = find_field_value(row, ['Year-Of-Publication', 'year', 'Year'])
        
        # Extract genres safely
        genres = []
        if 'genres' in row and pd.notna(row['genres']):
            genres = [g.strip() for g in str(row['genres']).split(',')]
        
        # Get rating and count if available, otherwise use defaults
        rating = float(row['mean']) if 'mean' in row else 0.0
        count = int(row['count']) if 'count' in row else 0
        
        # Create book record
        book = {
            'ISBN': item_id,  # Store item ID in the ISBN field for consistency
            'Book-Title': row.get(title_field, f"Book {index+1}") if title_field else f"Book {index+1}",
            'Book-Author': row.get(author_field, "Unknown Author") if author_field else "Unknown Author",
            'rating': rating,
            'count': count,
            'Image-URL-M': image_url if image_url else placeholder_img,
            'Year-Of-Publication': row.get(year_field, "") if year_field else "",
            'genres': genres
        }
        
        # Clean up values with a single validation pass
        for key in ['Book-Title', 'Book-Author']:
            if not book[key] or pd.isna(book[key]) or book[key] == 'nan':
                book[key] = f"Book {index+1}" if key == 'Book-Title' else "Unknown Author"
        
        return book
    except Exception as e:
        # Log the error but don't crash
        print(f"Error processing book {index}: {str(e)}")
        return None

# This is for preference elicitation
def getBooksForPreference(user_age, user_genres=None):
    """
    Get book recommendations based on user preferences.
    This is a our algorithm intent to balance the age, popularity rates, and the rating count.
    It will firstly compute the Bayesian scrore and apply a age weighting factor to smoothen the data.
    
    Args:
        user_age (int or str): User's age as a number
        user_genres (list, optional): List of genre names to filter by
        
    Returns:
        list: List of recommended books with ratings
    """
    # === Step 1: Load all necessary data ===
    print(f"Finding books for age: {user_age} and genres: {user_genres}")
    books_df = getBooks()
    users_df = getUsers()
    ratings_df = getRatings()
    
    # Convert user_age to int if it's a string
    if isinstance(user_age, str):
        try:
            user_age = int(user_age)
        except ValueError:
            print(f"Invalid age value: {user_age}, using default filtering")
            user_age = 30  # Default age if conversion fails
    
    # Convert IDs to strings for consistent matching
    books_df['itemId'] = books_df['itemId'].astype(str).str.strip()
    ratings_df['Item-ID'] = ratings_df['Item-ID'].astype(str).str.strip()
    
    # Filter users and ratings by age criteria
    # Get users within ±5 years of the specified age
    min_age = max(1, user_age - 5)
    max_age = user_age + 5
    
    # === Step 2: Create two aggregated rating dataframes ===
    
    # ---- 2.1: First aggregation - ALL ratings regardless of age (TRUE overall ratings) ----
    # This provides the true overall ratings for each book
    all_ratings_aggregated = ratings_df.groupby('Item-ID').agg({
        'Book-Rating': ['mean', 'count']
    })
    
    # Flatten the column names
    all_ratings_aggregated.columns = ['rating_mean', 'rating_count']
    all_ratings_aggregated = all_ratings_aggregated.reset_index()
    
    # Ensure proper string conversion for itemId
    all_ratings_aggregated['Item-ID'] = all_ratings_aggregated['Item-ID'].astype(str).str.strip()
    
    # ---- 2.2: Second aggregation - Only ratings from users in near age range ----
    # First join with users to get age information
    ratings_with_age = pd.merge(
        ratings_df,
        users_df[['User-ID', 'Age']],
        on='User-ID',
        how='inner'
    )
    
    # Filter ratings by age criteria and minimum rating
    filtered_ratings = ratings_with_age[
        (ratings_with_age['Book-Rating'] >= 5) &  # Rating at least 5
        (~ratings_with_age['Age'].isna()) &       # Age not null
        (
            (ratings_with_age['Age'] >= min_age) &  # Age within range
            (ratings_with_age['Age'] <= max_age)
        )
    ]
    
    # Create a marker for books that have ratings from near-age users
    # We now keep the actual count of near-age ratings, not just a binary flag
    near_age_marker = filtered_ratings.groupby('Item-ID').size().reset_index()
    near_age_marker.columns = ['Item-ID', 'near_age_count']
    
    # Ensure proper string conversion for itemId
    near_age_marker['Item-ID'] = near_age_marker['Item-ID'].astype(str).str.strip()
    
    # === Step 3: Merge all data together ===
    # First merge books with all ratings
    merged_df = pd.merge(
        books_df, 
        all_ratings_aggregated,
        left_on='itemId',
        right_on='Item-ID',
        how='left'
    )
    
    # Then merge with near age marker to add the near_age_count column
    merged_df = pd.merge(
        merged_df,
        near_age_marker[['Item-ID', 'near_age_count']],
        left_on='Item-ID',
        right_on='Item-ID',
        how='left'
    )
    
    # Fill NaN values with 0 for books without ratings
    merged_df['rating_mean'] = merged_df['rating_mean'].fillna(0)
    merged_df['rating_count'] = merged_df['rating_count'].fillna(0)
    merged_df['near_age_count'] = merged_df['near_age_count'].fillna(0)  # 0 for books with no near age ratings
    
    # === Step 4: Apply Bayesian smoothing and near age count weighting score to get a more reliable rating score ===
    # Calculate global mean rating (μ) - only consider books with at least one rating
    rated_books = merged_df[merged_df['rating_count'] > 0]
    global_mean_rating = rated_books['rating_mean'].mean()
    
    # Apply Bayesian smoothing formula: WeightedRating = (N/(N+k)) * r + (k/(N+k)) * μ
    k = 10     # Set smoothing parameter (k)    
    merged_df['bayesian_score'] = (
        (merged_df['rating_count'] / (merged_df['rating_count'] + k)) * merged_df['rating_mean'] +
        (k / (merged_df['rating_count'] + k)) * global_mean_rating
    )
    
    # Calculate global mean age weight (proportion of near-age ratings to total ratings)
    # Only consider books with at least one rating
    global_mean_age_weight = rated_books['near_age_count'].sum() / rated_books['rating_count'].sum()
    print(f"Global mean age weight: {global_mean_age_weight}")
    
    # Apply Bayesian smoothing to near_age_weight using the same approach
    merged_df['near_age_weight'] = (
        (merged_df['rating_count'] / (merged_df['rating_count'] + k)) * (merged_df['near_age_count'] / merged_df['rating_count'].replace(0, 1)) +
        (k / (merged_df['rating_count'] + k)) * global_mean_age_weight
    )
    
    
    #Final Score for sorting
    merged_df['final_score']  = merged_df['near_age_weight'] * merged_df['bayesian_score']
    
    # === Step 5: Apply sorting for genre and near age count
    sorted_books = merged_df.sort_values(by=['final_score'], ascending=[False])
    
    # Export merged_df to CSV for debugging purposes
    # Exclude image URLs and book description to reduce file size
    columns_to_exclude = ['Image-URL-S', 'Image-URL-M', 'Image-URL-L', 'Book-Description', 'near_age']
    export_columns = [col for col in merged_df.columns if col not in columns_to_exclude]
    debug_path = os.path.join(os.path.abspath(os.getcwd()), 'debug_merged_df.csv')
    sorted_books[export_columns].to_csv(debug_path, index=False)
    print(f"Debug: Exported merged DataFrame to {debug_path}")
    
    # Take the top results - enough to ensure we can get 12 after formatting
    top_books = sorted_books.head(24)
    
    # Create recommendations list
    recommendations = []
    for i, row in top_books.iterrows():
        # Map the aggregated values to the expected field names
        row['mean'] = row['rating_mean']
        row['count'] = row['rating_count']
        
        book = format_book_data(row, i)
        if book:
            # Add near_age_count, total_ratings, and bayesian_score information to the book
            book['near_age_count'] = int(row['near_age_count'])
            book['total_ratings'] = int(row['rating_count'])
            book['bayesian_score'] = float(row['bayesian_score'])
            recommendations.append(book)
    
    
    print(sorted_books.head(12))
    # Return top 12 recommendations
    return recommendations[:12]

def filter_books_by_genres(books, user_genres):
    """
    Filter books based on user-selected genres
    
    Args:
        books (list): List of book dictionaries
        user_genres (list): List of genre names to filter by
        
    Returns:
        list: Filtered list of books matching at least one of the user's genres
    """
    print(f"Filtering books by genres: {user_genres}")
    
    # Convert user_genres to lowercase for case-insensitive matching
    user_genres_lower = [genre.lower() for genre in user_genres]
    
    filtered_books = []
    
    # Try to filter books by genres
    for book in books:
        try:
            # Get book genres and convert to lowercase
            book_genres = book['genres']
            if not book_genres:
                continue
                
            # Convert to string and lowercase for matching
            book_genres_str = '|'.join(book_genres).lower()
            
            # Check if any user genre appears in the book's genres
            for user_genre in user_genres_lower:
                if user_genre in book_genres_str:
                    print(f"Match found: '{book['Book-Title']}' contains genre '{user_genre}'")
                    print(f"  Book genres: {book_genres}")
                    filtered_books.append(book)
                    break
        except (KeyError, TypeError, AttributeError) as e:
            # Skip books with missing or invalid genre data
            print(f"Error processing genres for '{book.get('Book-Title', 'Unknown')}': {e}")
            continue
    
    # If no books match the genres, return the original list rather than empty results
    if not filtered_books:
        print(f"No books found with selected genres {user_genres}, returning unfiltered results")
        return books
        
    print(f"Found {len(filtered_books)} books matching the selected genres")
    return filtered_books

# userId | ISBN | rating
def ratesFromUser(rates):

    userId = []
    itemId = []
    rating = []

    for rate in rates:
        items = rate.split(",")
        userId.append(0)
        itemId.append(items[0])
        rating.append(int(items[1]))

    ratings_dict = {
        "User-ID": userId,
        "Item-ID": itemId,
        "Book-Rating": rating,
    }

    return pd.DataFrame(ratings_dict)

def save_user_preferences(user_prefs_df):
    """Save user preferences to CSV file"""
    csv_path = os.path.join(os.path.abspath(os.getcwd()), 'flaskr', 'static', 'user_data', 'user_preference.csv')
    try:
        user_prefs_df.to_csv(csv_path, index=False)
        return True
    except Exception as e:
        print(f"Error saving user preferences: {e}")
        return False
    
# This is for preference elicitation
def load_user_preferences():
    """Load user preferences from CSV file"""
    csv_path = os.path.join(os.path.abspath(os.getcwd()), 'flaskr', 'static', 'user_data', 'user_preference.csv')
    try:
        # Check if file exists
        if os.path.exists(csv_path):
            # Load the data
            df = pd.read_csv(csv_path)
            
            # Check if we need to rename columns from old format to new format
            if 'User' in df.columns and 'User-ID' not in df.columns:
                df = df.rename(columns={
                    'User': 'User-ID',
                    'ISBN': 'Item-ID',
                    'Rating': 'Book-Rating'
                })
            
            # Check if Rating-From column exists, add it if not
            if 'Rating-From' not in df.columns:
                df['Rating-From'] = 'preference'  # Default for historical data
            print(df, flush=True)
            return df
        else:
            # Create empty DataFrame with the correct columns
            print(pd.DataFrame(columns=['User-ID', 'Age', 'Item-ID', 'Book-Rating', 'Rating-From']), flush=True)
            return pd.DataFrame(columns=['User-ID', 'Age', 'Item-ID', 'Book-Rating', 'Rating-From'])

    except Exception as e:
        print(f"Error loading user preferences: {e}", flush=True)
        print(pd.DataFrame(columns=['User-ID', 'Age', 'Item-ID', 'Book-Rating', 'Rating-From']), flush=True)
        return pd.DataFrame(columns=['User-ID', 'Age', 'Item-ID', 'Book-Rating', 'Rating-From'])