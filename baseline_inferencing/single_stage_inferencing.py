from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import torch
import pandas as pd
from tqdm import tqdm
model_name = "Qwen/Qwen3-4B-Base"
device = "cuda" if torch.cuda.is_available() else "cpu"
print(device)
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True,padding_side = "left")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype =  torch.float16,
    trust_remote_code=True).to(device)

# if want quantized


# bnb_config = BitsAndBytesConfig(
#     load_in_4bit=True,
#     bnb_4bit_use_double_quant=True,
#     bnb_4bit_quant_type="nf4",
#     bnb_4bit_compute_dtype=torch.bfloat16,   
# )
# model = AutoModelForCausalLM.from_pretrained(
#     model_name,
#     quantization_config=bnb_config,
#     device_map="auto",
#     trust_remote_code=True,
#     low_cpu_mem_usage=True)











if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

train_dataset = pd.read_excel(r"data\train-test-data.xlsx")
input_only_df_train = train_dataset.drop(columns=["output_disease","case_id"])


#Concise
# prompt = """
# Identify abnormal findings in the medical report. 
# Output a comma-separated list of short disease labels (max 4 words each). 
# Use standard medical terminology. 
# Ignore normal findings. 
# If none, output exactly: No acute abnormality.

# Report: {input_finding_texts}

# Labels:


#  """









#long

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



def generate_labels(data,batch_size):
    predictions = []
    for i in tqdm(range(0,len(data),batch_size),desc="Generating labels"):
        batched_findings =  data["input_finding"].iloc[i:i+batch_size].tolist()
        prompts = [prompt.format(input_finding_texts = finding)
                    for finding in batched_findings ]
        inputs = tokenizer(prompts, 
                           return_tensors="pt",
                           padding = True, 
                           truncation = True).to(device)

        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens = 30
                                        ,do_sample = False)
        for j,output in enumerate(outputs):
            decoded = tokenizer.decode(output, skip_special_tokens = True)
            cleaned = decoded.split("Labels:")[-1].strip()
            predictions.append(cleaned)

    data_copy = data.copy()
    data_copy["generated_labels"] = predictions
    data_copy.to_csv("4Bonestagedetailed-generated_labels.csv", index=False)
    return data_copy

input_only_df_train_with_labels = generate_labels(input_only_df_train,2)