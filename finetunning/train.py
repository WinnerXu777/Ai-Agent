import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer,EarlyStoppingCallback, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling, BitsAndBytesConfig
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
import re
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity
from scipy.optimize import linear_sum_assignment
import matplotlib.pyplot as plt
import os
import torch.nn.functional as F  



class FineTuner:
    def __init__(self, model_name="Qwen/Qwen3-4B-Base", output_dir="./8Bqwen_lora_8bit"):
        self.model_name = model_name
        self.output_dir = output_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True, padding_side="right"
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Configure 4-bit quantization
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            
        )
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            trust_remote_code=True,
            device_map="auto",
            low_cpu_mem_usage=True
        )
        
        # Prepare model for k-bit training (required for quantized models)
        self.model = prepare_model_for_kbit_training(self.model)
        self.model.gradient_checkpointing_enable()
    
    def setup_lora(self, r=8, lora_alpha=32, lora_dropout=0.1):
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=[
                "q_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"
            ],
            bias="none"
        )
        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()
    
    def prepare_dataset(self, data_path, max_length=350):
    

        # Load and sample dataset
        df = pd.read_excel(data_path)
        self.full_df = df

#####--------------
#####different prompts used in training
#####-------------



#         Define prompt template
#         prompt_template = """Medical Report: {input_finding}
# Extract abnormal findings as short, precise labels (max 4 words), include location if given. 
# Ignore normal anatomy. Output comma-separated list. If none, write "No acute abnormality".
# Labels:
# """
#         prompt_template = """
# You are a medical AI assistant. Analyze the radiology report and provide standardized disease labels.

# Requirements:
# - Extract only abnormal findings (ignore normal anatomy).  
# - Each abnormality must be expressed as a short, precise, standardized term (singular).  
# - Maximum 4 words per label.  
# - Use only English medical terminology.  
# - Mention anatomical location if given.  
# - Output findings as a comma-separated list.  
# - If there are no abnormalities, output exactly: No acute abnormality.  

# Medical Report: {input_finding_texts}

# Labels:
# """
        prompt_template= """Medical Report: {input_finding}
Labels:"""

        # Separate inputs and labels
        inputs_texts = []
        labels_texts = []

        for _, row in df.iterrows():
            prompt_text = prompt_template.format(input_finding=row['input_finding'])
            inputs_texts.append(prompt_text)
            labels_texts.append(f"{row['output_disease']} <END>")  # only for loss

        # Add <END> token to tokenizer if missing
        if "<END>" not in self.tokenizer.get_vocab():
            self.tokenizer.add_tokens(["<END>"])
            self.model.resize_token_embeddings(len(self.tokenizer))

        # Tokenization function with prompt masking
        def tokenize_function(examples):
            batch_input_ids = []
            batch_attention_mask = []
            batch_labels = []
            
            for i in range(len(examples["input_text"])):
                input_text = examples["input_text"][i]
                label_text = examples["label_text"][i]
                
                # Create complete sequence: input + label
                full_text = input_text + " " + label_text
                
                # Tokenize the complete sequence
                tokenized = self.tokenizer(
                    full_text,
                    truncation=True,
                    max_length=max_length,
                    padding="max_length",
                    return_tensors="pt"
                )
                
                input_ids = tokenized["input_ids"].squeeze()
                attention_mask = tokenized["attention_mask"].squeeze()
                
                # Create labels with masking
                labels = input_ids.clone()
                
                # Find where "Labels:" starts in the full sequence
                labels_marker_ids = self.tokenizer.encode("Labels:", add_special_tokens=False)
                marker_len = len(labels_marker_ids)
                
                ids_list = input_ids.tolist()
                start_idx = -1
                
                for j in range(len(ids_list) - marker_len + 1):
                    if ids_list[j:j+marker_len] == labels_marker_ids:
                        start_idx = j + marker_len
                        break
                
                # Mask everything before the labels
                if start_idx >= 0:
                    labels[:start_idx] = -100  # Mask input tokens
                    # Keep label tokens as-is for loss calculation
                else:
                    # If we can't find the marker, mask everything
                    labels[:] = -100
                
                # Mask padding tokens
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
        self.train_dataset = split_dataset["train"]
        self.eval_dataset = split_dataset["test"]

        # Save CSV splits for reference
        os.makedirs(self.output_dir, exist_ok=True)

        # Shuffle df and split manually for CSV export
        df_shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)
        split_point = int(len(df_shuffled) * 0.7)
        self.df_train = df_shuffled.iloc[:split_point]
        self.df_val = df_shuffled.iloc[split_point:]

        self.df_train.to_csv(os.path.join(self.output_dir, "train_split.csv"), index=False)
        self.df_val.to_csv(os.path.join(self.output_dir, "val_split.csv"), index=False)

        print(f"Dataset prepared: {len(self.train_dataset)} train, {len(self.eval_dataset)} val samples")
        return self.train_dataset, self.eval_dataset




    def train(self, data_path, num_epochs=3, learning_rate=2e-4, batch_size=2, warmup_steps=100, save_steps=400):
        self.prepare_dataset(data_path)

        training_args = TrainingArguments(
            output_dir=self.output_dir,
            num_train_epochs=num_epochs,
            gradient_checkpointing=True,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=0.01,
            warmup_steps=warmup_steps,
            logging_steps=200,
            eval_strategy="steps",      
            eval_steps=200,

           
            save_steps=save_steps,
            save_total_limit=3,

            # Remove fp16 since we're using 8-bit quantization
            dataloader_pin_memory=True,
            remove_unused_columns=False,
            report_to="none",


            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
        )

        data_collator = DataCollatorForLanguageModeling(tokenizer=self.tokenizer, mlm=False, pad_to_multiple_of=8)
        callbacks = [EarlyStoppingCallback(early_stopping_patience=7)]
        trainer = Trainer(
            tokenizer=self.tokenizer,
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            data_collator=data_collator,
            callbacks=callbacks
        )

        trainer.train()
        trainer.save_model(self.output_dir)
        self.tokenizer.save_pretrained(self.output_dir)

        return trainer

    def get_train_eval_splits(self):
        return self.df_train, self.df_val
    


# ---------------------------
# Inference Function
# ---------------------------

prompt = """
You are a medical AI assistant. Analyze the radiology report and provide standardized disease labels.

Requirements:
- Extract only abnormal findings (ignore normal anatomy).  
- Each abnormality must be expressed as a short, precise, standardized term (singular).  
- Maximum 4 words per label.  
- Use only English medical terminology.  
- Mention anatomical location if given.  
- Output findings as a comma-separated list.  
- If there are no abnormalities, output exactly: No acute abnormality.  

Medical Report: {input_finding_texts}

Labels:
"""
# prompt = """Medical Report: {input_finding_texts}
# Labels:"""

# analysis_prompt = """
# Extract abnormal findings only. 
# Ignore normal findings. 
# Use short medical terms (max 4 words, singular). 
# Comma-separated. 
# If none: No acute abnormality.

# Report: {input_finding_texts}

# Analysis:
# """
# labeling_prompt = """
# Convert analysis into short disease labels. 
# Max 4 words, comma-separated. 
# If none: No acute abnormality.

# Analysis:
# {analysis_text}

# Labels:
# """





# analysis_prompt = """
# You are a medical AI assistant. Analyze the radiology report.

# Requirements:
# - Extract only abnormal findings (ignore normal anatomy).  
# - Each abnormality must be expressed as a short, precise, standardized term (singular).   
# - Maximum 4 words per finding. 
# - Use only English medical terminology.  
# - Mention anatomical location if given.  
# - Output findings as a comma-separated list.  
# - If there are no abnormalities, output exactly: No acute abnormality.  

# Medical Report: {input_finding_texts}

# Analysis:
# """
# labeling_prompt = """
# Convert the analysis into standardized disease labels.

# Rules:
# - Maximum 4 words per label.  
# - Comma-separated, no bullets or line breaks.  
# - Standard English medical terms only.  
# - Include anatomical location when provided.  
# - If no abnormalities: output exactly "No acute abnormality".  

# Medical Analysis: {analysis_text}

# Labels:
# """

def generate_labels(data, model, tokenizer, batch_size=1, device="cuda"):
    predictions = []
    eos_id = tokenizer.convert_tokens_to_ids("<END>")
    for i in tqdm(range(0, len(data), batch_size), desc="Generating labels"):
        batched_findings = data["input_finding"].iloc[i:i+batch_size].tolist()
        prompts = [prompt.format(input_finding_texts=finding) for finding in batched_findings]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=60,
                do_sample=False,
                eos_token_id=eos_id,
                num_beams=4,
                repetition_penalty=1.2,
                early_stopping=True,
                pad_token_id=tokenizer.eos_token_id
            )

        for b_idx, out_ids in enumerate(outputs):
            input_len = int(inputs["attention_mask"][b_idx].sum().item())
            gen_ids = out_ids[input_len:]
            decoded = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            if "<END>" in decoded:
                decoded = decoded.split("<END>")[0].strip()
            if decoded == "":
                decoded = "No acute abnormality"
            if "You" in decoded:
                decoded = decoded.split("You are")[0].strip()
            if "Human:" in decoded:
                decoded = decoded.split("Human:")[0].strip()
            if "Labels:" in decoded:
                decoded = decoded.split("Labels:")[0].strip()
            if "Medical Report:" in decoded:
                decoded = decoded.split("Medical Report:")[0].strip()
            predictions.append(decoded)

    data_copy = data.copy()
    data_copy["generated_labels"] = predictions
    data_copy.to_csv("generated_labels_single_stage.csv", index=False)
    return data_copy











def run_single_config():


    data_path = r"data\train-test-data.xlsx"
    df_true = pd.read_excel(data_path)
    #input_only_df = df_true.drop(columns=["output_disease", "case_id"], errors="ignore")

    r = 32
    alpha = 64
    lr = 2e-5
    epochs = 7
    batch_size = 1

    ##### here is the dir of you model folder
    output_dir = f"./younameit_r{r}_a{alpha}_lr{lr}_ep{epochs}_bs{batch_size}"
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n=== Training with : r={r}, alpha={alpha}, lr={lr}, epochs={epochs} ===")

    # Setup FineTuner & LoRA
    ft = FineTuner(output_dir=output_dir)
    ft.setup_lora(r=r, lora_alpha=alpha)

    # Prepare datasets
    train_dataset, val_dataset = ft.prepare_dataset(data_path)

    # Training loop with epoch progress and loss tracking
    print(f"\n--- Training {epochs} epochs ")
    trainer = ft.train(
        data_path=data_path,
        num_epochs=epochs,  # Train all epochs at once
        learning_rate=lr,
        batch_size=batch_size,
    )
    
    # Use the logs directly from trainer
    all_logs = trainer.state.log_history

    # Print final losses
    if all_logs:
        last_train_loss = next((l.get("train_loss") or l.get("loss") for l in reversed(all_logs) if "train_loss" in l or "loss" in l), None)
        last_val_loss = next((l["eval_loss"] for l in reversed(all_logs) if "eval_loss" in l), None)
        train_loss_str = f"{last_train_loss:.4f}" if last_train_loss is not None else "N/A"
        val_loss_str = f"{last_val_loss:.4f}" if last_val_loss is not None else "N/A"
        print(f"Final -> Train Loss: {train_loss_str}, Val Loss: {val_loss_str}")

    # Save training logs
    df_logs = pd.DataFrame(all_logs)
    df_logs.to_csv(os.path.join(output_dir, "training_logs.csv"), index=False)

    # Plot train + val loss
    plt.figure(figsize=(8,5))
    print("Available columns in logs:", df_logs.columns.tolist())

    # Plot training loss (from individual steps)
    if "loss" in df_logs.columns:
        df_train = df_logs[df_logs["loss"].notnull()]
        if not df_train.empty:
            plt.plot(df_train["step"], df_train["loss"], label="Train Loss", color="blue", alpha=0.7)

    # Plot validation loss
    if "eval_loss" in df_logs.columns:
        df_eval = df_logs[df_logs["eval_loss"].notnull()]
        if not df_eval.empty:
            plt.plot(df_eval["step"], df_eval["eval_loss"], label="Val Loss", color="orange", marker='o')

    # Plot final train loss (from end of epoch summary)
    if "train_loss" in df_logs.columns:
        df_final = df_logs[df_logs["train_loss"].notnull()]
        if not df_final.empty:
            plt.scatter(df_final["step"], df_final["train_loss"], label="Final Epoch Train Loss", color="red", s=50, zorder=5)

    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title(f"Training Curve 8-bit (r={r}, alpha={alpha}, lr={lr}, epochs={epochs})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, "loss_curve.png"), dpi=300, bbox_inches='tight')
    plt.close()





    # Generate predictions locally
    train_df, val_df = ft.get_train_eval_splits()
    


    print("Generating train predictions...")
    df_pred_train = generate_labels(train_df, ft.model, ft.tokenizer, device=ft.device)
    df_pred_train.to_csv(os.path.join(output_dir, "train_predictions.csv"), index=False)

    print("Generating validation predictions...")
    df_pred_val = generate_labels(val_df, ft.model, ft.tokenizer, device=ft.device)
    df_pred_val.to_csv(os.path.join(output_dir, "val_predictions.csv"), index=False)

    





if __name__ == "__main__":
    run_single_config()