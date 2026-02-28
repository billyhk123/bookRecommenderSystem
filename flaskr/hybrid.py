from flaskr.core_algos import *

def getRecommendationsByHybrid(user_rates, number_of_svd_recommendations, number_of_we_recommendations):

	# Get recommendations from the two recommendation methods
	total_number_of_recommendations = number_of_svd_recommendations + number_of_we_recommendations
	svd_message, svd_recommended_books, svd_reasons = getRecommendationsBySVD(user_rates, n_factors=10, n_epochs=100, n_recommendations=total_number_of_recommendations)
	we_message, we_recommendations, we_reasons = getRecommendationsByTFIDFWeightedWordEmbeddings(user_rates, vector_size=300, max_feat=None, n_recommendations=total_number_of_recommendations)

	# Return if there are no available books to recommended to the user
	if len(svd_recommended_books) == 0 or len(we_recommendations) == 0:
		return "No recommendations.", [], [], []

	# Combine the recommendations into a list with ISBN of recommended book, recommendation method, rank, and reason of recommendation
	combined_recommendations = []
	for rank in range(1, len(svd_recommended_books) + 1):
		svd_recommended_book_ISBN = svd_recommended_books[rank - 1]["ISBN of recommended book"]
		combined_recommendations.append((svd_recommended_book_ISBN, "svd", rank, svd_reasons[rank - 1]))
	for rank in range(1, len(we_recommendations) + 1):
		we_recommended_book_ISBN = we_recommendations[rank - 1]["ISBN"]
		combined_recommendations.append((we_recommended_book_ISBN, "we", rank, we_reasons[rank - 1]))

	# Handle duplicates by keeping the higher-ranked version and concatenating reasons
	recommended_books_dict = {}
	for book_ISBN, method, rank, reason in combined_recommendations:
		if book_ISBN in list(recommended_books_dict.keys()):
			if rank < recommended_books_dict[book_ISBN][1]: # Lower rank number means higher rank
				recommended_books_dict[book_ISBN] = (method, rank, reason)
			elif rank == recommended_books_dict[book_ISBN][1]: # If ranks are equal, concatenate reasons
				recommended_books_dict[book_ISBN] = (method, rank, recommended_books_dict[book_ISBN][2] + " " + reason)
		else:
			recommended_books_dict[book_ISBN] = (method, rank, reason)

	# Return if the number of recommended books is less than required
	if len(recommended_books_dict) <= total_number_of_recommendations:
		hybrid_message = "These books are recommended based on your ratings."
		hybrid_methods = []
		hybrid_recommended_books_ISBNs = []
		hybrid_reasons = []
		for key in list(recommended_books_dict.keys()):
			hybrid_methods.append(recommended_books_dict[key][0])
			hybrid_recommended_books_ISBNs.append(key)
			hybrid_reasons.append(recommended_books_dict[key][2])
		return hybrid_message, hybrid_methods, hybrid_recommended_books_ISBNs, hybrid_reasons

	# Seperate recommended books back into two lists based on recommendation method
	svd_recommendations = [(recommended_book_ISBN, rank, reason) for recommended_book_ISBN, (method, rank, reason) in recommended_books_dict.items() if method == "svd"]
	we_recommendations = [(recommended_book_ISBN, rank, reason) for recommended_book_ISBN, (method, rank, reason) in recommended_books_dict.items() if method == "we"]

	# Sort recommended books by rank
	svd_recommendations.sort(key=lambda x: x[1])
	we_recommendations.sort(key=lambda x: x[1])

	# Determine how many recommended books to take from each recommendation list
	actual_number_of_svd_recommendations = min(number_of_svd_recommendations, len(svd_recommendations))
	actual_number_of_we_recommendations = min(number_of_we_recommendations, len(we_recommendations))

	# Select recommended books based on actual_number_of_svd_recommendations and actual_number_of_we_recommendations
	top_svd_recommendations = svd_recommendations[:actual_number_of_svd_recommendations]
	top_we_recommendations = we_recommendations[:actual_number_of_we_recommendations]

	# Fill remaining slots with recommended books from the other list
	remaining_recommended_books_needed = total_number_of_recommendations - (actual_number_of_svd_recommendations + actual_number_of_we_recommendations)
	if remaining_recommended_books_needed > 0:
		# Fill with additional recommended books by SVD if available
		additional_svd_recommendations = svd_recommendations[actual_number_of_svd_recommendations: actual_number_of_svd_recommendations + remaining_recommended_books_needed]
		top_svd_recommendations.extend(additional_svd_recommendations)
		remaining_recommended_books_needed -= len(additional_svd_recommendations)
		# If still needed, fill with adiitional recommended books by word embeddings
		if remaining_recommended_books_needed > 0:
			additional_we_recommendations = we_recommendations[actual_number_of_we_recommendations: actual_number_of_we_recommendations + remaining_recommended_books_needed]
			top_we_recommendations.extend(additional_we_recommendations)

	# Prepare the final output with concatenated methods and reasons
	hybrid_message = "These books are recommended based on your ratings."
	hybrid_methods = []
	hybrid_recommended_books_ISBNs = []
	hybrid_reasons = []
	for recommended_book_ISBN, rank, reason in top_svd_recommendations:
		hybrid_methods.append("svd")
		hybrid_recommended_books_ISBNs.append(recommended_book_ISBN)
		hybrid_reasons.append(reason)
	for recommended_book_ISBN, rank, reason in top_we_recommendations:
		hybrid_methods.append("we")
		hybrid_recommended_books_ISBNs.append(recommended_book_ISBN)
		hybrid_reasons.append(reason)

	return hybrid_message, hybrid_methods, hybrid_recommended_books_ISBNs, hybrid_reasons
