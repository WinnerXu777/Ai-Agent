import os
import torch
import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer








#######------------------------
###      this function is contained inside finetunning\train.py
#####    in the finetuner class, can directly use train,py
#######-----------------------------








def prepare_dataset(data_path, output_dir="./dataset_output", model_name="Qwen/Qwen3-4B-Base", max_length=350):

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, padding_side="right")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load dataset
    df = pd.read_excel(data_path)

    # Prompt template
    prompt_template= """Medical Report: {input_finding}
Labels:"""

    inputs_texts = []
    labels_texts = []

    for _, row in df.iterrows():
        prompt_text = prompt_template.format(input_finding=row['input_finding'])
        inputs_texts.append(prompt_text)
        labels_texts.append(f"{row['output_disease']} <END>")

    # Add <END> token if missing
    if "<END>" not in tokenizer.get_vocab():
        tokenizer.add_tokens(["<END>"])

    # Tokenization function
    def tokenize_function(examples):
        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for i in range(len(examples["input_text"])):
            input_text = examples["input_text"][i]
            label_text = examples["label_text"][i]
            full_text = input_text + " " + label_text

            tokenized = tokenizer(
                full_text,
                truncation=True,
                max_length=max_length,
                padding="max_length",
                return_tensors="pt"
            )

            input_ids = tokenized["input_ids"].squeeze()
            attention_mask = tokenized["attention_mask"].squeeze()
            labels = input_ids.clone()

            # Mask everything before "Labels:"
            labels_marker_ids = tokenizer.encode("Labels:", add_special_tokens=False)
            marker_len = len(labels_marker_ids)
            ids_list = input_ids.tolist()
            start_idx = -1
            for j in range(len(ids_list) - marker_len + 1):
                if ids_list[j:j+marker_len] == labels_marker_ids:
                    start_idx = j + marker_len
                    break
            if start_idx >= 0:
                labels[:start_idx] = -100
            else:
                labels[:] = -100
            labels[attention_mask == 0] = -100

            batch_input_ids.append(input_ids)
            batch_attention_mask.append(attention_mask)
            batch_labels.append(labels)

        return {
            "input_ids": torch.stack(batch_input_ids),
            "attention_mask": torch.stack(batch_attention_mask),
            "labels": torch.stack(batch_labels)
        }

    dataset = Dataset.from_dict({"input_text": inputs_texts, "label_text": labels_texts})
    tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["input_text", "label_text"])

    # Train/validation split
    split_dataset = tokenized_dataset.train_test_split(test_size=0.3, seed=42)
    train_dataset = split_dataset["train"]
    eval_dataset = split_dataset["test"]

    # Save CSV splits
    os.makedirs(output_dir, exist_ok=True)
    df_shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)
    split_point = int(len(df_shuffled) * 0.7)
    df_train = df_shuffled.iloc[:split_point]
    df_val = df_shuffled.iloc[split_point:]
    df_train.to_csv(os.path.join(output_dir, "train_split.csv"), index=False)
    df_val.to_csv(os.path.join(output_dir, "val_split.csv"), index=False)

    print(f"Dataset prepared: {len(train_dataset)} train, {len(eval_dataset)} val samples")
    return train_dataset, eval_dataset
