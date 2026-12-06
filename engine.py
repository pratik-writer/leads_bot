"""Handle one customer message.

    1. lead details   code     (leads.py)
    2. reply language code     (text_utils.py)
    3. documents      code     (search.py)
    4. reply          1 AI call, then checks in code (reply.py)
"""

from leads import update_lead
from reply import write_reply
from search import search
from text_utils import clean_text, reply_language


def handle_message(message, lead, history, index, client):
    """Return the reply, the updated lead and a record of the AI call(s)."""
    lead = update_lead(lead, message)
    language = reply_language(message)
    doc_ids = search(message, index)
    documents = {doc_id: index["docs"][doc_id] for doc_id in doc_ids}

    result = write_reply(client, message, documents, lead, history[-2:], language)

    # The AI's name is only trusted if code found none, it has no digits, and it appears word for word.
    ai_name = result["customer_name"]
    if (not lead["name"] and ai_name and not any(char.isdigit() for char in ai_name)
            and ai_name in clean_text(message)):
        lead = {**lead, "name": ai_name}

    return {
        "reply": result["reply"],
        "lead_fields": lead,
        "evidence": [f"[{doc_id}]\n{text}" for doc_id, text in documents.items()],
        "status": result["status"],
        "used_documents": result["used_documents"],
        "fallback": result["fallback"],
        "blocked_reply": result["blocked_reply"],
        "calls": result["calls"],
    }
