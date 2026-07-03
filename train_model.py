from datasets import Value
import pandas as pd
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset

df = pd.read_csv("data.csv")
df["text"] = df["model"] + " [SEP] " + df["student"]
dataset = Dataset.from_pandas(df)

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

def tokenize(example):
    return tokenizer(example["text"], padding="max_length", truncation=True)

dataset = dataset.map(tokenize)
dataset = dataset.rename_column("score", "labels")
dataset = dataset.cast_column("labels", Value("float32"))

model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=1)

training_args = TrainingArguments(output_dir="./results", num_train_epochs=2, per_device_train_batch_size=4)

trainer = Trainer(model=model, args=training_args, train_dataset=dataset)
trainer.train()

model.save_pretrained("finetuned_model")
tokenizer.save_pretrained("finetuned_model")
