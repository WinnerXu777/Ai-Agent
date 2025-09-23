from transformers import AutoTokenizer, AutoModel
import pandas as pd
import torch
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from scipy.optimize import linear_sum_assignment
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel









class Evaluator:
    def __init__(self, model_name="pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb", similarity_threshold=0.6):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.threshold = similarity_threshold

    
    def get_embedding(self, term):
        inputs = self.tokenizer(term, return_tensors = "pt", padding = True, truncation = True, max_length = 64).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            embedding = (outputs.last_hidden_state * inputs["attention_mask"].unsqueeze(-1)).sum(1)
            embedding = embedding / inputs["attention_mask"].sum(1, keepdim=True)
            embedding = embedding.cpu().numpy()
        
        return embedding
    
    def preprocessing(self, label):
        terms = [term.strip().lower() for term in str(label).split(",")]
        terms = [re.sub(r"\s+", " ", term) for term in terms]
        terms = [re.sub(r"[-_/]", " ", term) for term in terms]
        custom_stopwords = set(ENGLISH_STOP_WORDS) | {
        "multiple", "slightly", "significant", "apparent", "obvious", "irregularly"
    }
        terms = [" ".join([w for w in term.split() if w not in custom_stopwords]) for term in terms]

        terms = list({term for term in terms if term})


        return terms
    
    def similarity_calculator(self,pred,true):
        pred_embedding = self.get_embedding(pred)
        true_embedding = self.get_embedding(true)

        similarity = cosine_similarity(pred_embedding, true_embedding)[0][0]
        return similarity
    
    def match_terms(self,predicted,true):

        if not predicted and not true:
            return [],[],[]
        if not predicted:
            return [],[],true.copy()
        if not true:
            return [],predicted.copy(),[]
        
        similarity_matrix = np.zeros((len(predicted),len(true)))

        for i, pred_terms in enumerate(predicted):
            for j, true_terms in enumerate(true):
                similarity_matrix[i,j] = self.similarity_calculator(pred_terms,true_terms)

        matched_pairs = []
        used_pred = set()
        used_true = set()

        matches = []
        for i in range(len(predicted)):
            for j in range(len(true)):
                if similarity_matrix[i,j] >= self.threshold:
                    matches.append((i,j,similarity_matrix[i,j]))

        matches.sort(key=lambda x:x[2],reverse=True)

        for pred_index,true_index,similar in matches:
            if pred_index not in used_pred and true_index not in used_true:
                matched_pairs.append((predicted[pred_index],true[true_index], similar))
                used_pred.add(pred_index)
                used_true.add(true_index)

        
        unmatched_pred = [predicted[i] for i in range(len(predicted)) if i not in used_pred]
        unmatched_true = [true[j] for j in range(len(true)) if j not in used_true]
        
        return matched_pairs, unmatched_pred, unmatched_true 
    
    def match_terms_hungarian_algorithm(self,predicted,true):
        if not predicted and not true:
            return [],[],[]
        if not predicted:
            return [],[],true.copy()
        if not true:
            return [],predicted.copy(),[]
        
        similarity_matrix = np.zeros((len(predicted),len(true)))
        for i, pred_terms in enumerate(predicted):
            for j, true_terms in enumerate(true):
                similarity_matrix[i,j] = self.similarity_calculator(pred_terms,true_terms)

        cost_matrix = -similarity_matrix
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        matched_pairs = []
        used_pred, used_true = set(), set()

        for i, j in zip(row_ind, col_ind):
            sim = similarity_matrix[i, j]
            if sim >= self.threshold:  # only accept matches above threshold
                matched_pairs.append((predicted[i], true[j], sim))
                used_pred.add(i)
                used_true.add(j)

        unmatched_pred = [predicted[i] for i in range(len(predicted)) if i not in used_pred]
        unmatched_true = [true[j] for j in range(len(true)) if j not in used_true]

        return matched_pairs, unmatched_pred, unmatched_true







    def evaluate_bycase(self, predicted, true):
        pred_labels = self.preprocessing(predicted)
        true_labels = self.preprocessing(true)

        
        matched_pairs, unmatched_pred, unmatched_true = self.match_terms(pred_labels, true_labels)
        
        matched_pairs_h, unmatched_pred_h, unmatched_true_h = self.match_terms_hungarian_algorithm(pred_labels, true_labels)

        def compute_metrics(tp, fp, fn):
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            return precision, recall, f1

        
        tp, fp, fn = len(matched_pairs), len(unmatched_pred), len(unmatched_true)
        precision, recall, f1 = compute_metrics(tp, fp, fn)

        
        tp_h, fp_h, fn_h = len(matched_pairs_h), len(unmatched_pred_h), len(unmatched_true_h)
        precision_h, recall_h, f1_h = compute_metrics(tp_h, fp_h, fn_h)

        return {
            'greedy': {
                'tp': tp, 'fp': fp, 'fn': fn,
                'precision': precision, 'recall': recall, 'f1': f1,
                'matched_pairs': matched_pairs,
                'unmatched_pred': unmatched_pred,
                'unmatched_true': unmatched_true
            },
            'hungarian': {
                'tp': tp_h, 'fp': fp_h, 'fn': fn_h,
                'precision': precision_h, 'recall': recall_h, 'f1': f1_h,
                'matched_pairs': matched_pairs_h,
                'unmatched_pred': unmatched_pred_h,
                'unmatched_true': unmatched_true_h
            }
        }
    

    def evaluate_dataset(self, predicted_df, true_df, pred_col='generated_labels', true_col='output_disease'):
        case_results = []
        totals = {'greedy': {'tp': 0, 'fp': 0, 'fn': 0},
                'hungarian': {'tp': 0, 'fp': 0, 'fn': 0}}

        for i in range(len(predicted_df)):
            pred_labels = predicted_df.iloc[i][pred_col]
            true_labels = true_df.iloc[i][true_col]

            case_result = self.evaluate_bycase(pred_labels, true_labels)
            case_results.append(case_result)

            for method in ['greedy', 'hungarian']:
                totals[method]['tp'] += case_result[method]['tp']
                totals[method]['fp'] += case_result[method]['fp']
                totals[method]['fn'] += case_result[method]['fn']

        results = {'threshold_used': self.threshold, 'case_results': case_results, 'methods': {}}

        for method in ['greedy', 'hungarian']:
            total_tp, total_fp, total_fn = totals[method].values()
            micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
            micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
            micro_f1 = 2 * micro_precision * micro_recall / (micro_precision + micro_recall) if (micro_precision + micro_recall) > 0 else 0

            case_precisions = [r[method]['precision'] for r in case_results]
            case_recalls = [r[method]['recall'] for r in case_results]
            case_f1s = [r[method]['f1'] for r in case_results]

            results['methods'][method] = {
                'micro_metrics': {'precision': micro_precision, 'recall': micro_recall, 'f1': micro_f1},
                'macro_metrics': {'precision': np.mean(case_precisions), 'recall': np.mean(case_recalls), 'f1': np.mean(case_f1s)},
                'aggregate_counts': totals[method]
            }

        return results

    

    def print_evaluation_report(self, results):
        print("\n" + "="*60)
        print("BIOBERT MEDICAL TERM EVALUATION REPORT")
        print("="*60)

        print(f"\nSimilarity Threshold Used: {results['threshold_used']:.2f}")

        for method in ['greedy', 'hungarian']:
            print(f"\n--- {method.upper()} MATCHING ---")
            counts = results['methods'][method]['aggregate_counts']
            print(f"Total True Positives:  {counts['tp']}")
            print(f"Total False Positives: {counts['fp']}")
            print(f"Total False Negatives: {counts['fn']}")

            micro = results['methods'][method]['micro_metrics']
            print(f"\nMICRO-AVERAGED METRICS:")
            print(f"Precision: {micro['precision']:.4f}")
            print(f"Recall:    {micro['recall']:.4f}")
            print(f"F1-Score:  {micro['f1']:.4f}")

            macro = results['methods'][method]['macro_metrics']
            print(f"\nPER-CASE AVERAGED METRICS:")
            print(f"Precision: {macro['precision']:.4f}")
            print(f"Recall:    {macro['recall']:.4f}")
            print(f"F1-Score:  {macro['f1']:.4f}")

        print(f"\nEXAMPLE TERM MATCHES (Hungarian shown):")
        match_examples = []
        for case_result in results['case_results'][:5]:
            for pred_term, true_term, sim in case_result['hungarian']['matched_pairs'][:2]:
                match_examples.append((pred_term, true_term, sim))

        for pred, true, sim in match_examples[:10]:
            print(f"  '{pred}' ↔ '{true}' (similarity: {sim:.3f})")





####--------------------
#### the inferencer
#####----------------------













class QwenLoRAInferencer:
    def __init__(self, base_model="Qwen/Qwen3-4B-Base",
                 lora_checkpoint="yourcheckpointshere"):

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(lora_checkpoint, trust_remote_code=True, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Quantization config if you need quantized model
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

        # Load base model
        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=quantization_config,
            trust_remote_code=True,
            device_map="auto",
            low_cpu_mem_usage=True
        )
        base.resize_token_embeddings(len(self.tokenizer))

        # Attach LoRA adapter
        self.model = PeftModel.from_pretrained(base, lora_checkpoint, device_map="auto")
        self.model.eval()





# --------------------------
# Inference function
# --------------------------
def generate_labels(data, inferencer, prompt_template, batch_size=1):
    predictions = []
    eos_id = inferencer.tokenizer.convert_tokens_to_ids("<END>")

    for i in tqdm(range(0, len(data), batch_size), desc="Generating labels"):
        batched_findings = data["input_finding"].iloc[i:i+batch_size].tolist()
        prompts = [prompt_template.format(input_finding_texts=finding) for finding in batched_findings]

        inputs = inferencer.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(inferencer.device)

        with torch.no_grad():
            outputs = inferencer.model.generate(
                **inputs,
                max_new_tokens=40,
                do_sample=False,
                eos_token_id=eos_id,
                num_beams=4,
                repetition_penalty=1.2,
                early_stopping=True,
                pad_token_id=inferencer.tokenizer.eos_token_id
            )

        for b_idx, out_ids in enumerate(outputs):
            input_len = int(inputs["attention_mask"][b_idx].sum().item())
            gen_ids = out_ids[input_len:]
            decoded = inferencer.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

            # Clean up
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

    ##### enter here where you want to save your inferenced data
    data_copy.to_csv("enterwhereyoutosaveyourinferenceddata", index=False)
    return data_copy



######-------------------------------------------------------------------
######         use the one below if you are using two staged prompts
######-----------------------------------------------------------------


# def generate_labels_two_stage(data, inferencer, analysis_prompt, labeling_prompt, batch_size=1):
    
#     device = inferencer.device
#     eos_id = inferencer.tokenizer.convert_tokens_to_ids("<END>")

#     # ----------------------------
#     # Stage 1: Medical Analysis
#     # ----------------------------
#     analyses = []
#     print("Stage 1: Analyzing medical findings...")

#     for i in tqdm(range(0, len(data), batch_size), desc="Medical Analysis"):
#         batched_findings = data["input_finding"].iloc[i:i+batch_size].tolist()
#         prompts = [analysis_prompt.format(input_finding_texts=finding) for finding in batched_findings]

#         inputs = inferencer.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(device)

#         with torch.no_grad():
#             outputs = inferencer.model.generate(
#                 **inputs,
#                 max_new_tokens=100,
#                 do_sample=False,
#                 eos_token_id=eos_id,
#                 num_beams=4,
#                 repetition_penalty=1.2,
#                 early_stopping=True,
#                 pad_token_id=inferencer.tokenizer.eos_token_id
#             )

#         for b_idx, out_ids in enumerate(outputs):
#             input_len = int(inputs["attention_mask"][b_idx].sum().item())
#             gen_ids = out_ids[input_len:]
#             decoded = inferencer.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

#             # Clean up
#             if "<END>" in decoded:
            #     decoded = decoded.split("<END>")[0].strip()
            # if decoded == "":
            #     decoded = "No acute abnormality"
            # if "You" in decoded:
            #     decoded = decoded.split("You are")[0].strip()
            # if "Human:" in decoded:
            #     decoded = decoded.split("Human:")[0].strip()
            # if "Labels:" in decoded:
            #     decoded = decoded.split("Labels:")[0].strip()
            # if "Medical Report:" in decoded:
            #     decoded = decoded.split("Medical Report:")[0].strip()

#             analyses.append(decoded)

#     # ----------------------------
#     # Stage 2: Label Generation
#     # ----------------------------
#     predictions = []
#     print("Stage 2: Generating standardized labels...")

#     for i in tqdm(range(0, len(analyses), batch_size), desc="Label Generation"):
#         batched_analyses = analyses[i:i+batch_size]
#         prompts = [labeling_prompt.format(analysis_text=analysis) for analysis in batched_analyses]

#         inputs = inferencer.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(device)

#         with torch.no_grad():
#             outputs = inferencer.model.generate(
#                 **inputs,
#                 max_new_tokens=30,
#                 do_sample=False,
#                 eos_token_id=eos_id,
#                 num_beams=4,
#                 repetition_penalty=1.2,
#                 early_stopping=True,
#                 pad_token_id=inferencer.tokenizer.eos_token_id
#             )

#         for b_idx, out_ids in enumerate(outputs):
#             input_len = int(inputs["attention_mask"][b_idx].sum().item())
#             gen_ids = out_ids[input_len:]
#             decoded = inferencer.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

#             # Clean up
#             if "<END>" in decoded:
            #     decoded = decoded.split("<END>")[0].strip()
            # if decoded == "":
            #     decoded = "No acute abnormality"
            # if "You" in decoded:
            #     decoded = decoded.split("You are")[0].strip()
            # if "Human:" in decoded:
            #     decoded = decoded.split("Human:")[0].strip()
            # if "Labels:" in decoded:
            #     decoded = decoded.split("Labels:")[0].strip()
            # if "Medical Report:" in decoded:
            #     decoded = decoded.split("Medical Report:")[0].strip()

#             predictions.append(decoded)

#     # ----------------------------
#     # Save results
#     # ----------------------------
#     data_copy = data.copy()
#     data_copy["medical_analysis"] = analyses
#     data_copy["generated_labels"] = predictions
#     data_copy.to_csv("infgenerated_labels_two_stage_lora.csv", index=False)

#     return data_copy


def run_inference_and_evaluation(df, inferencer, prompt_template, batch_size=1):
    # Generate predictions
    df_pred = generate_labels(df, inferencer, prompt_template, batch_size=batch_size)
    
    # Evaluate
    evaluator = Evaluator(similarity_threshold=0.6)
    results = evaluator.evaluate_dataset(
        predicted_df=df_pred,
        true_df=df,
        pred_col='generated_labels',
        true_col='output_disease'
    )
    evaluator.print_evaluation_report(results)
    return df_pred, results



if __name__ == "__main__":
    # Load data
    df_train_full = pd.read_excel(r"data\train-test-data.xlsx", sheet_name="train")
    df_test_full = pd.read_excel(r"data\train-test-data.xlsx", sheet_name="test")
    
    
    # here put in what dataset you want to test
    df_wanttest = df_test_full
    





#sample prompts

#     analysis_prompt = """
# Extract abnormal findings only. 
# Ignore normal findings. 
# Use short medical terms (max 4 words, singular). 
# Comma-separated. 
# If none: No acute abnormality.

# Report: {input_finding_texts}

# Analysis:
# """

#     labeling_prompt = """
# Convert analysis into short disease labels. 
# Max 4 words, comma-separated. 
# If none: No acute abnormality.

# Analysis:
# {analysis_text}

# Labels:
# """




    # Example prompts
#    analysis_prompt = """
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



#     labeling_prompt = """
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




    prompt_template = """
You are a medical AI assistant. Analyze the radiology report and provide standardized disease labels.

Requirements:
- Extract only abnormal findings (ignore normal anatomy).  
- Each abnormality must be expressed as a short, precise, standardized term (singular).  
- Maximum 4 words per label.  
- Use only English medical terminology.  
- Mention anatomical location if given.  
- Output findings as a comma-separated list.  
- If there are no abnormalities anywhere, output exactly: No acute abnormality.

Medical Report: {input_finding_texts}

Labels:
"""





#     prompt_template= """Medical Report: {input_finding_texts}
# Labels:"""


    # Load your inferencer
    inferencer = QwenLoRAInferencer(
        base_model="Qwen/Qwen3-4B-Base",
        lora_checkpoint="yourcheckpointshere"
    )

    # Run on test set
    df_pred, eval_results = run_inference_and_evaluation(df_wanttest, inferencer, prompt_template)