# Qwen3 Finetune
This repository contains the implementation of the Qwen3 finetune project. It includes code for training and evaluating machine learning models, along with associated data processing scripts.



## Environments and Requirements

**Operating System**: Windows 11
**Python Version**: 3.13.5
**CUDA Version**: 11.8
**Dependencies**:
  - torch==2.7.1+cu118
  - torchvision==0.22.1+cu118
  - numpy==2.3.2
  - pandas==2.3.2
  - scikit-learn==1.7.2

To install the required dependencies, run:

```bash
pip install -r requirements.txt

```

## Dataset

dataset used in this project can be find in the data folder containing two sheets test and train

## Preprocessing

Data preprocessing involves preparing the medical report dataset for model training. This includes tokenization, formatting prompts, adding special tokens, and splitting the dataset into training and validation sets.



To prepare the dataset, run:

```Python
from prepare_dataset import prepare_dataset

train_dataset, eval_dataset = prepare_dataset(
    data_path="path/to/your/dataset.xlsx",
    output_dir="./dataset_output",
    model_name="Qwen/Qwen3-4B-Base",
    max_length=350
)
```
Key preprocessing steps:

1. Load the dataset from an Excel file.

2. Format each example into a prompt:
```
Medical Report: <input_finding>
Labels:
```
3. Add <END> token if missing in the tokenizer.

4. Tokenize inputs and labels, masking tokens before "Labels:".

5. Split the dataset into 70% training and 30% validation.

6. Save the splits as CSVs in the specified output directory.

Output:

train_dataset and eval_dataset are ready for model training.

CSV files: train_split.csv and val_split.csv in ./dataset_output.


## Base inference
there are two.py files in the baseline_inferencing folder, one for single stage inferencing, the other for the two stage.

to run the inferencing script in the corresponding .py for single stage or two stage inferencing
```python
your_inferenced_data = generate_labels(yourdataset, batchsize)
```










## Training the Model

The project uses Qwen3-4B with LoRA fine-tuning for medical report label prediction. Training is performed using 4-bit quantization and prompt masking to focus the loss on label tokens.


### Training Script
run the train.py to train the model:

the train.py alreay contains the preprocessing scripts as well as the inferencing scripts, inside the finetuner class, thus just run the train.py

make sure to adjust the run_single_config in the train.py for output dir and hyperparameters.

```python
    r = 32
    alpha = 64
    lr = 2e-5
    epochs = 7
    batch_size = 1

    ##### here is the dir of you model folder
    output_dir = f"./younameit_r{r}_a{alpha}_lr{lr}_ep{epochs}_bs{batch_size}"
```

use the generate label function in side train.py accordingly depending on whether you want to inference your train and val dataset using single stage or two stage prompts



the train.py will save your model checkpoints the output_dir, along with the generated labels for the train and val set in that dir using the latest checkpoint

the trainer() in the file allowed you to adjust the early stopping, evaluation steps etc


## Evaluation
there are two.py files in evaluation folder, the basic evaluation.py allows you to input your inferenced data and output evaluation metrics,

the output metrics will be the form of:
```
============================================================
BIOBERT MEDICAL TERM EVALUATION REPORT
============================================================

Similarity Threshold Used: 0.60

--- GREEDY MATCHING ---
Total True Positives:  2260
Total False Positives: 2014
Total False Negatives: 559

MICRO-AVERAGED METRICS:
Precision: 0.5288
Recall:    0.8017
F1-Score:  0.6372

PER-CASE AVERAGED METRICS:
Precision: 0.5634
Recall:    0.8023
F1-Score:  0.6353

--- HUNGARIAN MATCHING ---
Total True Positives:  2261
Total False Positives: 2013
Total False Negatives: 558

MICRO-AVERAGED METRICS:
Precision: 0.5290
Recall:    0.8021
F1-Score:  0.6375

PER-CASE AVERAGED METRICS:
Precision: 0.5637
Recall:    0.8026
F1-Score:  0.6356

EXAMPLE TERM MATCHES (Hungarian shown):
  'liver lesion' ↔ 'liver lesion' (similarity: 1.000)
  'renal cyst' ↔ 'kidney stone' (similarity: 0.615)
  'pancreatic duct dilatation' ↔ 'pancreatitis' (similarity: 0.748)
  'splenic cyst' ↔ 'splenic cyst' (similarity: 1.000)
  'liver lesion' ↔ 'liver cyst' (similarity: 0.666)
  'gallstone' ↔ 'gallstone' (similarity: 1.000)
  'liver lesion' ↔ 'liver lesion' (similarity: 1.000)
  'splenomegaly' ↔ 'splenomegaly' (similarity: 1.000)
  'renal cyst' ↔ 'renal mass' (similarity: 0.708)
```

inferencer_with_evaluator.py allows combined inferecing plus evaluating.

you can use the checkpoints of model:
```python
inferencer = QwenLoRAInferencer(
        base_model="Qwen/Qwen3-4B-Base",
        lora_checkpoint="yourcheckpointshere"
    )
```

you can also choose whether you want to inference via one stage prompt or two stage prompt by using
```python
def generate_labels_two_stage(data, inferencer, analysis_prompt, labeling_prompt, batch_size=1):

#####   or

def generate_labels(data, inferencer, prompt_template, batch_size=1):
```

each with prompts provided with in the file

## Results
due to limited computering resources, the fine tuning was only performed on Qwen3-4b 4Bit variant and the batchsize was limited to 1
the best performing model 
```
    r = 32
    alpha = 64
    lr = 2e-5
    epochs = 7
    batch_size = 1
```

You can download **checkpoint-4000** of the fine-tuned model from Hugging Face:

[WinnerXu777/Finetuned_Qwen3_for_Disease_Diagnosis - checkpoint-4000](https://huggingface.co/WinnerXu777/Finetuned_Qwen3_for_Disease_Diagnosis/tree/main/checkpoint-4000)



or you can just load it via:


```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "WinnerXu777/Finetuned_Qwen3_for_Disease_Diagnosis/checkpoint-4000"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
```

```
The model achieved (micro-average)
Precision: 0.5290
Recall:    0.8021
F1-Score:  0.6375
on train dataset 

and 

Precision: 0.5566
Recall:    0.8024
F1-Score:  0.6573
on test dataset
```
the full inferenced data saved in data\inferenced_data.xlsx