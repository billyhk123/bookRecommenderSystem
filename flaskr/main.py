from flask import (
    Blueprint, flash, g, redirect, render_template, request, url_for, make_response
)
import pandas as pd
import os
import uuid
import sys
from flaskr.tools.data_tool import *
from .core_algos import *

'''
Route sequence_First: select_genres_age -> preference_elicitation
Route sequence_A: recommendations (System A) -> recommendations_A_refined -> weighting_toggle_B
Route sequence_B: weighting_toggle_B -> recommendations_B -> recommendations_B_refined
'''
# Create blueprint for main routes
bp = Blueprint('main', __name__)

# Add before_request handler to check preferences
@bp.before_request
def check_preferences():
    """
    Check if user preferences are set before processing requests.
    Redirects to selection page if preferences are missing.
    Only runs for routes other than the selection page.
    """
    # Skip check for select page and static resources
    if request.endpoint == 'main.select_genres_age' or request.path.startswith('/static/'):
        return
    
    # Check if user has selected preferences
    user_age = request.cookies.get('user_age')
    user_genres = request.cookies.get('user_genres')
    
    # If either preferences are missing, redirect to select page
    if not user_genres or not user_age:
        return redirect(url_for('main.select_genres_age'))

@bp.route('/', methods=['GET', 'POST'])
def preference_elicitation():
    """
    Preference elicitation page. Allows users to rate initial books to establish their preferences.
    These ratings are shared between both system A and B.
    """
    # Ensure the user has a unique ID stored in cookies
    user_id = request.cookies.get('user_id')
    response = None
    
    if request.method == 'POST':
        # Load existing user preferences
        user_prefs_df = load_user_preferences()
        
        # Get user age from cookies
        user_age = request.cookies.get('user_age')
        
        # Get ratings from form
        # Format will be like rating[ISBN]=score
        new_ratings = []
        
        for key, value in request.form.items():
            if key.startswith('rating[') and key.endswith(']') and value:
                # Extract ISBN from the key (format: rating[ISBN])
                isbn = key[7:-1]  # Remove 'rating[' and ']'
                rating = int(value)
                
                # Debug output for key and ISBN extraction
                print(f"Debug - Form Key: {key}, Extracted ISBN: {isbn}", flush=True)
                
                # Use the user_id from cookie instead of "Anonymous_User"
                # If somehow user_id is None, generate a new one
                if not user_id:
                    user_id = str(uuid.uuid4())
                
                # Add to the new ratings list
                new_ratings.append({
                    'User-ID': user_id,
                    'Age': user_age,
                    'Item-ID': isbn,
                    'Book-Rating': rating,
                    'Rating-From': 'preference_elicitation'
                })
                
                print(f"User {user_id} rated ISBN {isbn} with {rating}", flush=True)
        
        # If we have new ratings, add them to the dataframe and save
        if new_ratings:
            # Convert new ratings to a DataFrame
            new_ratings_df = pd.DataFrame(new_ratings)
            #print the new ratings
            print(new_ratings_df, flush=True)
            
            # Append to existing preferences
            user_prefs_df = pd.concat([user_prefs_df, new_ratings_df], ignore_index=True)
            
            # Save the updated preferences
            save_user_preferences(user_prefs_df)
            
            flash(f"Thank you for your ratings! You rated {len(new_ratings)} books.")
        
        # Redirect to recommendations page after submitting ratings
        response = redirect(url_for('main.recommendations'))
        
        # Ensure the user_id cookie is set for future requests
        if not user_id:
            user_id = str(uuid.uuid4())
            response.set_cookie('user_id', user_id, max_age=60*60*24*365)  # 1 year expiry
            
        return response

    # Get user preferences from cookies
    user_age = request.cookies.get('user_age')
    user_genres = request.cookies.get('user_genres', '').split(',')
    
    # Get book recommendations based on user age group and genres
    recommended_books = getBooksForPreference(user_age, user_genres)
    
    # Get genre display names for rendering
    genres_df = getGenre()
    genre_name_to_display = dict(zip(genres_df['name'], genres_df['display_name']))
    
    # Convert genre technical names to display names
    user_genre_displays = []
    for genre in user_genres:
        if genre in genre_name_to_display:
            user_genre_displays.append(genre_name_to_display[genre])
        else:
            user_genre_displays.append(genre)
    
    # Prepare the response
    response = render_template('preference_elicitation.html', 
                          user_age=user_age, 
                          user_genres=user_genre_displays,
                          recommended_books=recommended_books)
    
    # If the user doesn't have an ID yet, create one and set it in cookie
    if not user_id:
        user_id = str(uuid.uuid4())
        response = make_response(response)
        response.set_cookie('user_id', user_id, max_age=60*60*24*365)  # 1 year expiry
    
    return response

@bp.route('/select_genres_age', methods=('GET', 'POST'))
def select_genres_age():
    """
    User age and preference selection page.
    """
    # Load genre data with display names
    genres_df = getGenre()
    genres = genres_df.to_dict('records')
    
    # Process form submission
    if request.method == 'POST':
        user_age = request.form.get('user_age')
        user_genres = request.form.getlist('user_genres')
        
        # Validate form data
        error = None
        try:
            # Validate age is a number between 1 and 120
            age_value = int(user_age)
            if age_value < 1 or age_value > 120:
                error = 'Age must be between 1 and 120.'
        except (ValueError, TypeError):
            error = 'Please enter a valid age.'
            
        if not user_genres:
            error = 'At least one genre is required.'
        elif len(user_genres) > 3:
            error = 'You can select up to 3 genres only.'
            
        # If validation passes, set cookies and redirect to home
        if error is None:
            # Create response with redirect
            response = redirect(url_for('main.preference_elicitation'))
            
            # Set cookies
            response.set_cookie('user_age', user_age)
            response.set_cookie('user_genres', ','.join(user_genres))
            
            # Ensure user has a unique ID
            if not request.cookies.get('user_id'):
                response.set_cookie('user_id', str(uuid.uuid4()), max_age=60*60*24*365)
            
            return response
        
        # Show error message if validation fails
        flash(error)
    
    # Render selection template
    return render_template('select_genres_age.html', genres=genres)

@bp.route('/recommendations', methods=['GET', 'POST'])
def recommendations():
    """
    Display personalized book recommendations based on user ratings. 
    Uses item-based collaborative filtering with SVD for System A.
    """
    # Get user ID from cookies
    user_id = request.cookies.get('user_id')
    if not user_id:
        flash("Please rate some books first to get recommendations.")
        return redirect(url_for('main.preference_elicitation'))
    
    # Get user preferences from cookies
    user_age = request.cookies.get('user_age')
    user_genres = request.cookies.get('user_genres', '').split(',')
    
    # Get recommendation weights from cookies (defaults to 50/50)
    item_weight = request.cookies.get('item_weight', '50')
    user_weight = request.cookies.get('user_weight', '50')
    
    # Process form submission for new ratings
    if request.method == 'POST':
        # Load existing user preferences
        user_prefs_df = load_user_preferences()
        
        # Get ratings from form
        new_ratings = []
        
        for key, value in request.form.items():
            if key.startswith('rating[') and key.endswith(']') and value:
                # Extract ISBN from the key (format: rating[ISBN])
                isbn = key[7:-1]  # Remove 'rating[' and ']'
                rating = int(value)
                
                # Debug output for key and ISBN extraction
                print(f"Debug - Form Key: {key}, Extracted ISBN: {isbn}", flush=True)
                
                # Add to the new ratings list
                new_ratings.append({
                    'User-ID': user_id,
                    'Age': user_age,
                    'Item-ID': isbn,
                    'Book-Rating': rating,
                    'Rating-From': 'recommendation_A'
                })
                
                print(f"User {user_id} rated ISBN {isbn} with {rating} (from recommendations page)", flush=True)
        
        # If we have new ratings, add them to the dataframe and save
        if new_ratings:
            # Convert new ratings to a DataFrame
            new_ratings_df = pd.DataFrame(new_ratings)
            print(new_ratings_df, flush=True)
            
            # Append to existing preferences
            user_prefs_df = pd.concat([user_prefs_df, new_ratings_df], ignore_index=True)
            
            # Save the updated preferences
            save_user_preferences(user_prefs_df)
            
            flash(f"Thank you for your ratings! You rated {len(new_ratings)} books.")
            
            # After submitting ratings, redirect to the refined recommendations page
            return redirect(url_for('main.recommendations_A_refined'))
        
        # Redirect back to recommendations to refresh with new ratings
        return redirect(url_for('main.recommendations'))
    
    # Convert genre technical names to display names for rendering
    genres_df = getGenre()
    genre_name_to_display = dict(zip(genres_df['name'], genres_df['display_name']))
    
    user_genre_displays = []
    for genre in user_genres:
        if genre in genre_name_to_display:
            user_genre_displays.append(genre_name_to_display[genre])
        else:
            user_genre_displays.append(genre)
    
    # Get ratings from the CSV file
    user_prefs_df = load_user_preferences()
    
    # IMPORTANT: Only use ratings from the preference elicitation page and system A ratings
    user_ratings = user_prefs_df[(user_prefs_df['User-ID'] == user_id) & 
                               ((user_prefs_df['Rating-From'] == 'preference_elicitation') |
                                (user_prefs_df['Rating-From'] == 'recommendation_A'))]
    
    if len(user_ratings) == 0:
        flash("Please rate some books first to get recommendations.")
        return redirect(url_for('main.preference_elicitation'))
    
    # Format user ratings for the recommendation algorithm
    user_rates = []
    for _, row in user_ratings.iterrows():
        user_rates.append(f"{row['Item-ID']},{row['Book-Rating']}")
    
    # Get recommendations using the KNN algorithm
    overall_reason, recommendations, reasons = getRecommendationsBySVD(user_rates, n_factors=10, n_epochs=100, n_recommendations=12)
    
    # If there are recommendations, get the full book details
    recommended_books = []
    if recommendations:
        try:
            # Extract ISBNs from recommendations
            isbn_list = [rec["ISBN of recommended book"] for rec in recommendations]
            print(f"Debug - Extracted ISBN list: {isbn_list[:3]}...", flush=True)
            
            # Get book details for these ISBNs
            all_books = getBooks()
            print(f"Debug - First few columns in books: {list(all_books.columns)[:5]}", flush=True)
            
            # Use itemId to match with ISBNs from recommendations
            recommended_books = all_books[all_books['itemId'].isin(isbn_list)].to_dict('records')
            print(f"Debug - Found {len(recommended_books)} matching books", flush=True)
            
            # Add reason to each book
            for i, book in enumerate(recommended_books):
                if i < len(reasons):
                    book['recommendation_reason'] = reasons[i]
                # Debug print book properties
                if i == 0:  # Just print the first book to avoid too much output
                    print(f"Debug - Book properties: {book.keys()}", flush=True)
                    print(f"Debug - Book ISBN: {book.get('ISBN')}, itemId: {book.get('itemId')}", flush=True)
        except Exception as e:
            print(f"Debug - Error processing recommendations: {str(e)}", flush=True)
            import traceback
            traceback.print_exc()
    
    # Render recommendation template with the data
    return render_template('recommendation_A.html',
                          user_age=user_age,
                          user_genres=user_genre_displays,
                          recommended_books=recommended_books,
                          overall_reason=overall_reason,
                          item_weight=item_weight,
                          user_weight=user_weight)

@bp.route('/recommendations_A_refined', methods=['GET'])
def recommendations_A_refined():
    """
    Display refined personalized book recommendations after the user has submitted ratings in round A.
    """
    # Get user ID from cookies
    user_id = request.cookies.get('user_id')
    if not user_id:
        flash("Please rate some books first to get recommendations.")
        return redirect(url_for('main.preference_elicitation'))
    
    # Get user preferences from cookies
    user_age = request.cookies.get('user_age')
    user_genres = request.cookies.get('user_genres', '').split(',')
    
    # Get recommendation weights from cookies (defaults to 50/50)
    item_weight = request.cookies.get('item_weight', '50')
    user_weight = request.cookies.get('user_weight', '50')
    
    # Convert genre technical names to display names for rendering
    genres_df = getGenre()
    genre_name_to_display = dict(zip(genres_df['name'], genres_df['display_name']))
    
    user_genre_displays = []
    for genre in user_genres:
        if genre in genre_name_to_display:
            user_genre_displays.append(genre_name_to_display[genre])
        else:
            user_genre_displays.append(genre)
    
    # Get ratings from the CSV file
    user_prefs_df = load_user_preferences()
    
    # IMPORTANT: Only use ratings from the preference elicitation page and system A ratings
    user_ratings = user_prefs_df[(user_prefs_df['User-ID'] == user_id) & 
                               ((user_prefs_df['Rating-From'] == 'preference_elicitation') |
                                (user_prefs_df['Rating-From'] == 'recommendation_A'))]
    
    if len(user_ratings) == 0:
        flash("Please rate some books first to get recommendations.")
        return redirect(url_for('main.preference_elicitation'))
    
    # Format user ratings for the recommendation algorithm
    user_rates = []
    for _, row in user_ratings.iterrows():
        user_rates.append(f"{row['Item-ID']},{row['Book-Rating']}")
    
    # Get recommendations using the KNN algorithm
    overall_reason, recommendations, reasons = getRecommendationsBySVD(user_rates, n_factors=10, n_epochs=100, n_recommendations=12)
    
    # If there are recommendations, get the full book details
    recommended_books = []
    if recommendations:
        try:
            # Extract ISBNs from recommendations
            isbn_list = [rec["ISBN of recommended book"] for rec in recommendations]
            print(f"Debug - Extracted ISBN list: {isbn_list[:3]}...", flush=True)
            
            # Get book details for these ISBNs
            all_books = getBooks()
            print(f"Debug - First few columns in books: {list(all_books.columns)[:5]}", flush=True)
            
            # Use itemId to match with ISBNs from recommendations
            recommended_books = all_books[all_books['itemId'].isin(isbn_list)].to_dict('records')
            print(f"Debug - Found {len(recommended_books)} matching books", flush=True)
            
            # Add reason to each book
            for i, book in enumerate(recommended_books):
                if i < len(reasons):
                    book['recommendation_reason'] = reasons[i]
                # Debug print book properties
                if i == 0:  # Just print the first book to avoid too much output
                    print(f"Debug - Book properties: {book.keys()}", flush=True)
                    print(f"Debug - Book ISBN: {book.get('ISBN')}, itemId: {book.get('itemId')}", flush=True)
        except Exception as e:
            print(f"Debug - Error processing recommendations: {str(e)}", flush=True)
            import traceback
            traceback.print_exc()
    
    # Set questionnaire URL for Part A
    questionnaire_url = "https://forms.office.com/r/LRfyYVfYvN"
    
    # Render refined recommendation template with the data
    return render_template('recommendation_A_refined.html',
                          user_age=user_age,
                          user_genres=user_genre_displays,
                          recommended_books=recommended_books,
                          overall_reason=overall_reason,
                          item_weight=item_weight,
                          user_weight=user_weight,
                          questionnaire_url=questionnaire_url)

@bp.route('/recommendations_B', methods=['GET', 'POST'])
def recommendations_B():
    """
    Display  set of personalized book recommendations for round 2. 
    Uses both collaborative filtering (SVD) and content-based approaches (TFIDF) through the hybrid function.
    """
    # Get user ID from cookies
    user_id = request.cookies.get('user_id')
    if not user_id:
        flash("Please rate some books first to get recommendations.")
        return redirect(url_for('main.preference_elicitation'))
    
    # Get user preferences from cookies
    user_age = request.cookies.get('user_age')
    user_genres = request.cookies.get('user_genres', '').split(',')
    
    # Get item_weight and user_weight weight from cookies (defaults to 50), to decide the weighting for the hybird
    item_weight = int(request.cookies.get('item_weight', '50'))
    user_weight = int(request.cookies.get('user_weight', '50'))
    

    # Process form submission for new ratings
    if request.method == 'POST':
        # Load existing user preferences
        user_prefs_df = load_user_preferences()
        
        # Get ratings from form
        new_ratings = []
        
        for key, value in request.form.items():
            if key.startswith('rating[') and key.endswith(']') and value:
                # Extract ISBN from the key (format: rating[ISBN])
                isbn = key[7:-1]  # Remove 'rating[' and ']'
                rating = int(value)
                
                # Debug output for key and ISBN extraction
                print(f"Debug - Form Key: {key}, Extracted ISBN: {isbn}", flush=True)
                
                # Add to the new ratings list
                new_ratings.append({
                    'User-ID': user_id,
                    'Age': user_age,
                    'Item-ID': isbn,
                    'Book-Rating': rating,
                    'Rating-From': 'recommendation_B'
                })
                
                print(f"User {user_id} rated ISBN {isbn} with {rating} (from recommendations B page)", flush=True)
        
        # If we have new ratings, add them to the dataframe and save
        if new_ratings:
            # Convert new ratings to a DataFrame
            new_ratings_df = pd.DataFrame(new_ratings)
            print(new_ratings_df, flush=True)
            
            # Append to existing preferences
            user_prefs_df = pd.concat([user_prefs_df, new_ratings_df], ignore_index=True)
            
            # Save the updated preferences
            save_user_preferences(user_prefs_df)
            
            flash(f"Thank you for your ratings! You rated {len(new_ratings)} books.")
            
            # Redirect to the refined recommendations page after submitting ratings
            return redirect(url_for('main.recommendations_B_refined'))
        
        # Redirect back to recommendations to refresh with new ratings
        return redirect(url_for('main.recommendations_B'))
    
    # Convert genre technical names to display names for rendering
    genres_df = getGenre()
    genre_name_to_display = dict(zip(genres_df['name'], genres_df['display_name']))
    
    user_genre_displays = []
    for genre in user_genres:
        if genre in genre_name_to_display:
            user_genre_displays.append(genre_name_to_display[genre])
        else:
            user_genre_displays.append(genre)
    
    # Get ratings from the CSV file
    user_prefs_df = load_user_preferences()
    
    # Filter by user ID and source is either preference_elicitation or recommendation_B
    user_ratings = user_prefs_df[(user_prefs_df['User-ID'] == user_id) & 
                               ((user_prefs_df['Rating-From'] == 'preference_elicitation') |
                                (user_prefs_df['Rating-From'] == 'recommendation_B'))]
    
    if len(user_ratings) == 0:
        flash("Please rate some books first to get personalized recommendations.")
        return redirect(url_for('main.preference_elicitation'))
    
    # Format user ratings for the recommendation algorithm
    user_rates = []
    for _, row in user_ratings.iterrows():
        user_rates.append(f"{row['Item-ID']},{row['Book-Rating']}")
    
    # Calculate number of recommendations for each method based on user selected weight
    total_recommendations = 12
    svd_count = int(total_recommendations * (user_weight) / (item_weight + user_weight))
    tfidf_count =  total_recommendations - svd_count

    # Get recommendations using the hybrid algorithm
    from flaskr.hybrid import getRecommendationsByHybrid
    hybrid_message, hybrid_methods, hybrid_recommended_books_ISBNs, hybrid_reasons = getRecommendationsByHybrid(user_rates, svd_count, tfidf_count)
    
    # Prepare book details for both recommendation types
    svd_recommendations = []
    tfidf_recommendations = []
    
    if hybrid_recommended_books_ISBNs:
        try:
            # Get book details for the recommended ISBNs
            all_books = getBooks()
            
            # Process each recommendation based on its method
            for i, (method, isbn, reason) in enumerate(zip(hybrid_methods, hybrid_recommended_books_ISBNs, hybrid_reasons)):
                # Find book details for this ISBN
                book_df = all_books[all_books['itemId'].astype(str).str.strip() == isbn]
                
                if not book_df.empty:
                    book = book_df.iloc[0].to_dict()
                    
                    # Add recommendation reason
                    book['recommendation_reason'] = reason
                    
                    # Add to the appropriate list based on method
                    if method == "svd":
                        book['recommendation_type'] = 'collaborative'
                        svd_recommendations.append(book)
                    else:  # method == "we"
                        book['recommendation_type'] = 'content'
                        tfidf_recommendations.append(book)
                else:
                    print(f"Warning: Could not find book with ISBN {isbn} in the catalog")
                    
        except Exception as e:
            print(f"Debug - Error processing hybrid recommendations: {str(e)}", flush=True)
            import traceback
            traceback.print_exc()
    
    # Check if user has already submitted ratings for this round
    has_submitted_ratings = False
    if user_prefs_df is not None:
        has_submitted_ratings = user_prefs_df[(user_prefs_df['User-ID'] == user_id) & 
                                           (user_prefs_df['Rating-From'] == 'recommendation_B')].shape[0] > 0
        
        # If user has already submitted ratings, redirect to refined page
        if has_submitted_ratings:
            return redirect(url_for('main.recommendations_B_refined'))
    
    # Render recommendation template with the data
    return render_template('recommendation_B.html',
                          user_age=user_age,
                          user_genres=user_genre_displays,
                          knn_recommendations=svd_recommendations,
                          tfidf_recommendations=tfidf_recommendations,
                          knn_message="Books that people with similar tastes to you have rated highly.",
                          tfidf_message="Books with similar themes, writing styles, and topics to your favorites.",
                          has_submitted_ratings=has_submitted_ratings
                          )

@bp.route('/recommendations_B_refined', methods=['GET'])
def recommendations_B_refined():
    """
    Display refined personalized book recommendations after the user has submitted ratings in round B.
    Uses the hybrid function to combine SVD and TFIDF recommendations.
    """
    # Get user ID from cookies
    user_id = request.cookies.get('user_id')
    if not user_id:
        flash("Please rate some books first to get recommendations.")
        return redirect(url_for('main.preference_elicitation'))
    
    # Get user preferences from cookies
    user_age = request.cookies.get('user_age')
    user_genres = request.cookies.get('user_genres', '').split(',')
    
    # Get item_weight and user_weight weight from cookies (defaults to 50), to decide the weighting for the hybird
    item_weight = int(request.cookies.get('item_weight', '50'))
    user_weight = int(request.cookies.get('user_weight', '50'))
    
    # Convert genre technical names to display names for rendering
    genres_df = getGenre()
    genre_name_to_display = dict(zip(genres_df['name'], genres_df['display_name']))
    
    user_genre_displays = []
    for genre in user_genres:
        if genre in genre_name_to_display:
            user_genre_displays.append(genre_name_to_display[genre])
        else:
            user_genre_displays.append(genre)
    
    # Get ratings from the CSV file
    user_prefs_df = load_user_preferences()
    
    # IMPORTANT: Only use ratings from the preference elicitation page and system B ratings
    user_ratings = user_prefs_df[(user_prefs_df['User-ID'] == user_id) & 
                               ((user_prefs_df['Rating-From'] == 'preference_elicitation') |
                                (user_prefs_df['Rating-From'] == 'recommendation_B'))]
    
    if len(user_ratings) == 0:
        flash("Please rate some books first to get personalized recommendations.")
        return redirect(url_for('main.preference_elicitation'))
    
    # Format user ratings for the recommendation algorithm
    user_rates = []
    for _, row in user_ratings.iterrows():
        user_rates.append(f"{row['Item-ID']},{row['Book-Rating']}")
    
    # Calculate number of recommendations for each method based on user selected weights
    total_recommendations = 12
    svd_count = int(total_recommendations * (user_weight) / (item_weight + user_weight))
    tfidf_count =  total_recommendations - svd_count
    
    # Get recommendations using the hybrid algorithm
    from flaskr.hybrid import getRecommendationsByHybrid
    hybrid_message, hybrid_methods, hybrid_recommended_books_ISBNs, hybrid_reasons = getRecommendationsByHybrid(user_rates, svd_count, tfidf_count)
    
    

    # Prepare book details for both recommendation types
    svd_recommendations = []
    tfidf_recommendations = []
    
    if hybrid_recommended_books_ISBNs:
        try:
            # Get book details for the recommended ISBNs
            all_books = getBooks()
            
            # Process each recommendation based on its method
            for i, (method, isbn, reason) in enumerate(zip(hybrid_methods, hybrid_recommended_books_ISBNs, hybrid_reasons)):
                # Find book details for this ISBN
                book_df = all_books[all_books['itemId'].astype(str).str.strip() == isbn]
                
                if not book_df.empty:
                    book = book_df.iloc[0].to_dict()
                    
                    # Add recommendation reason
                    book['recommendation_reason'] = reason
                    
                    # Add to the appropriate list based on method
                    if method == "svd":
                        book['recommendation_type'] = 'collaborative'
                        svd_recommendations.append(book)
                    else:  # method == "we"
                        book['recommendation_type'] = 'content'
                        tfidf_recommendations.append(book)
                else:
                    print(f"Warning: Could not find book with ISBN {isbn} in the catalog")
                    
        except Exception as e:
            print(f"Debug - Error processing hybrid recommendations: {str(e)}", flush=True)
            import traceback
            traceback.print_exc()
    
    # Set questionnaire URL for Part B
    questionnaire_url = "https://forms.office.com/r/8X2gMer3t6"
    
    # Render refined recommendation template with the data
    return render_template('recommendation_B_refined.html',
                          user_age=user_age,
                          user_genres=user_genre_displays,
                          knn_recommendations=svd_recommendations,
                          tfidf_recommendations=tfidf_recommendations,
                          knn_message="Books that people with similar tastes to you have rated highly.",
                          tfidf_message="Books with similar themes, writing styles, and topics to your favorites.",
                          questionnaire_url=questionnaire_url)

@bp.route('/weighting_B', methods=['GET', 'POST'])
def weighting_toggle_B():
    """
    Recommendation weighting preference page for Part B. FIFTH STEP in user flow.
    Allows users to set their preference before seeing the content-based and collaborative recommendations .
    """

    if request.method == 'POST':
        # Get weights from form
        item_weight = request.form.get('item_weight', '50')
        user_weight = request.form.get('user_weight', '50')
        # Create a response with redirect
        response = redirect(url_for('main.recommendations_B'))
        
        # Set cookies with the weight values
        response.set_cookie('item_weight', item_weight)
        response.set_cookie('user_weight', user_weight) 
        return response
    # For GET requests, render the template with current weights
    return render_template('weighting_toggle_B.html'                         
                         )

@bp.route('/thank_you', methods=['GET'])
def thank_you():
    """
    Final thank you page shown after completing both recommendation systems.
    """
    # Get user ID and preferences from cookies
    user_id = request.cookies.get('user_id', 'Anonymous User')
    user_age = request.cookies.get('user_age', 'Not specified')
    user_genres = request.cookies.get('user_genres', '').split(',')
    
    # Convert genre technical names to display names for rendering
    genres_df = getGenre()
    genre_name_to_display = dict(zip(genres_df['name'], genres_df['display_name']))
    
    user_genre_displays = []
    for genre in user_genres:
        if genre in genre_name_to_display:
            user_genre_displays.append(genre_name_to_display[genre])
        else:
            user_genre_displays.append(genre)
    
    return render_template('thank_you.html',
                          user_id=user_id,
                          user_age=user_age,
                          user_genres=user_genre_displays)

@bp.route('/clear_preferences', methods=['GET'])
def clear_preferences():
    """
    Clear all user cookies and preferences, allowing them to start over from the first page.
    """
    # Create response that redirects to the selection page
    response = redirect(url_for('main.select_genres_age'))
    
    # Clear all cookies
    response.delete_cookie('user_id')
    response.delete_cookie('user_age')
    response.delete_cookie('user_genres')
    response.delete_cookie('item_weight')
    response.delete_cookie('user_weight')
    
    flash("Your preferences have been cleared. You can start over with new selections.")
    
    return response




