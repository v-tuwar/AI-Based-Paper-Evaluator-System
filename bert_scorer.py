from transformers import BertTokenizer, BertForSequenceClassification

# Load tokenizer and model
tokenizer = BertTokenizer.from_pretrained("finetuned_model")
model = BertForSequenceClassification.from_pretrained("finetuned_model")

def predict_score(model_ans, student_ans):
    text = model_ans + " [SEP] " + student_ans

    inputs = tokenizer(text, return_tensors="pt", truncation=True)
    outputs = model(**inputs)

    score = outputs.logits.item()

    # Normalize between 0–10
    score = max(0, min(score, 10))

    return round(score, 2)