from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sample_data ={
    "GET_EXPENSE": [
            "show yesterday expenses",
            "what did I spend yesterday",
            "get my expenses",
            "show my recent transactions",
            "display today's expenses",
            "நேற்று நான் என்ன செலவு செய்தேன்",
            "get the expense of date 10/10/2026",
            "show expenses for 10/10/2026"
        ],
    
        "ADD_EXPENSE": [
            "add a new expense",
            "I spent 500 for dinner",
            "i had spend 500 for dinner on sbi credit card yesterday",
            "record my food expense",
            "add 300 for shopping",
            "I paid 1000 for lunch",
            "spent 61rs for amrutanjan roll on in hdfc card for me today",
            "add expense 500 for dinner using upi",
            "paid 250 for groceries yesterday"
        ],
    
        "GET_DATE_RANGE": [
            "show expenses between two dates",
            "get last 15 days expenses",
            "show this month's expenses",
            "get expenses from October 1 to October 30",
            "show expenses from 01/10/2025 to 31/12/2025",
            "Please show expenses from 01/10/2025 to 31/12/2025"
        ],
    
        "GET_PERSON_EXPENSE": [
            "how much did I spend for Manikandan",
            "show person wise expenses",
            "how much does each person owe me",
            "show expenses for each person"
        ],
    
        "GET_CARD_EXPENSE": [
            "show HDFC card expenses",
            "how much did I spend using HDFC",
            "show credit card transactions"
        ],
    
        "EXPENSE_ANALYSIS": [
            "analyze my expenses",
            "give me spending insights",
            "analyze my last 15 days spending",
            "where did I spend the most money"
        ]
}


tfidf = TfidfVectorizer()

intent,query = [],[]
for intents, example in sample_data.items():
    for querys in example:
        intent.append(intents)
        query.append(querys)

sample_vector = tfidf.fit_transform(query)

def find_intent(user_query):
    user_vector = tfidf.transform([user_query])
    similarity = cosine_similarity(user_vector,sample_vector)[0]
    best_index = similarity.argmax()
    predicted_indent = intent[best_index]
    print(predicted_indent)
    return predicted_indent

