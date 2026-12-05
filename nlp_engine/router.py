"""
Router responsibility:
- Receive the detected intent and BERT entities.
- Choose the matching FastAPI endpoint.
- Call FastAPI through api_call/client.py.
- Return the API result to Streamlit.

db/API.py is the FastAPI SERVER.
#api_call/client.py is the HTTP CLIENT used by this router.
"""

from api_call.client import ExpenseAPIClient

api_client = ExpenseAPIClient()


def _format_result(title, result):
    return f"{title}\n\n```json\n{result}\n```"


def handle_add_expense(entities, raw_text):
    # The FastAPI /add-exp endpoint requires these exact Oracle field names.
    required_fields = [
        "P2_FOR_PERSONS",
        "P2_EXPENSE_DATE",
        "P2_DESCRIPTION",
        "P2_AMOUNT",
        "P2_PAID_BY",
        "P2_EXPENSE_TYPE",
        "P2_SUB_TYPE",
        "P2_CREATED_BY",
    ]

    missing = [
        field for field in required_fields
        if entities.get(field) in (None, "")
    ]

    if missing:
        return {
            "status": "missing_entities",
            "endpoint": "POST /add-exp",
            "message": (
                "I identified an ADD_EXPENSE request, but BERT did not "
                "extract all required fields. Missing: "
                + ", ".join(missing)
            ),
            "missing_fields": missing,
            "entities": entities,
        }

    payload = {field: entities[field] for field in required_fields}
    result = api_client.add_expense(payload)

    return {
        "status": "success",
        "endpoint": "POST /add-exp",
        "message": "Expense submitted. The FastAPI backend also attempts Oracle-to-MongoDB sync.",
        "api_response": result,
    }


def handle_get_expense(entities, raw_text):
    result = api_client.fetch_expenses()
    return {
        "status": "success",
        "endpoint": "GET /fetch-exp-day3",
        "message": "Expense records fetched from the FastAPI backend.",
        "api_response": result,
    }


def handle_get_date_range(entities, raw_text):
    # Current FastAPI backend has no date-filter query parameters on this endpoint.
    result = api_client.fetch_expenses()
    return {
        "status": "fetched_unfiltered",
        "endpoint": "GET /fetch-exp-day3",
        "message": (
            "Expense records were fetched. Date-range filtering is not yet "
            "implemented in the current FastAPI endpoint."
        ),
        "api_response": result,
    }


def handle_get_person_expense(entities, raw_text):
    result = api_client.fetch_expenses()
    return {
        "status": "fetched_unfiltered",
        "endpoint": "GET /fetch-exp-day3",
        "message": (
            "Expense records were fetched. Person-wise filtering is not yet "
            "implemented in the current FastAPI endpoint."
        ),
        "api_response": result,
    }


def handle_get_card_expense(entities, raw_text):
    result = api_client.fetch_expenses()
    return {
        "status": "fetched_unfiltered",
        "endpoint": "GET /fetch-exp-day3",
        "message": (
            "Expense records were fetched. Card-wise filtering is not yet "
            "implemented in the current FastAPI endpoint."
        ),
        "api_response": result,
    }


def handle_expense_analysis(entities, raw_text):
    result = api_client.fetch_expenses()
    return {
        "status": "data_fetched_analysis_pending",
        "endpoint": "GET /fetch-exp-day3",
        "message": (
            "Expense data was fetched. The actual spending analysis "
            "calculation still needs to be implemented."
        ),
        "api_response": result,
    }


def handle_fallback(entities, raw_text):
    return {
        "status": "unknown_intent",
        "endpoint": None,
        "message": "Sorry, I could not identify your expense request. Please rephrase.",
    }


INTENT_HANDLERS = {
    "ADD_EXPENSE": handle_add_expense,
    "GET_EXPENSE": handle_get_expense,
    "GET_DATE_RANGE": handle_get_date_range,
    "GET_PERSON_EXPENSE": handle_get_person_expense,
    "GET_CARD_EXPENSE": handle_get_card_expense,
    "EXPENSE_ANALYSIS": handle_expense_analysis,
}


def route_request(intent, clean_text, entities, raw_text):
    handler = INTENT_HANDLERS.get(intent, handle_fallback)
    try:
        return handler(entities or {}, raw_text)
    except Exception as exc:
        return {
            "status": "api_error",
            "endpoint": getattr(handler, "__name__", "unknown_handler"),
            "message": f"FastAPI request failed: {exc}",
        }
