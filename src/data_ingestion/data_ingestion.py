import json
from langchain.docstore.document import Document

# Utility to load and chunk a JSON file
def load_qa_json(filepath, source_name):
    with open(filepath, 'r') as f:
        data = json.load(f)

    docs = []
    for idx, item in enumerate(data):
        question = item.get("question", "").strip()
        answer = item.get("answer", "").strip()
        if question and answer:
            content = f"Q: {question}\nA: {answer}"
            docs.append(Document(
                page_content=content,
                metadata={
                    "source": source_name,
                    "index": idx
                }
            ))
    return docs