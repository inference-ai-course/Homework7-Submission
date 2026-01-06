from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig
from transformers import AutoTokenizer
from datasets import load_dataset
import os


model_name = "unsloth/Meta-Llama-3.1-8B-bnb-4bit"
finetuned_model_dir = "llama3-8b-qlora-finetuned"

if not os.path.exists(finetuned_model_dir):
    # Load the base LLaMA 3 8B model in 4-bit mode (dynamic 4-bit quantization)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_name, 
        max_seq_length = 8192,
        load_in_4bit = True
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r = 16, # Rank: higher = more parameters to train
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj",],
        lora_alpha = 16,
        lora_dropout = 0, # Optimized to 0 for Unsloth
        bias = "none",    # Optimized to "none" for Unsloth
        use_gradient_checkpointing = "unsloth", # Saves ~30% VRAM
        random_state = 3407,
        use_rslora = False, 
        loftq_config = None
    )

    # Load our synthetic Q&A dataset
    dataset = load_dataset("json", data_files="synthetic_qa.jsonl", split="train")

    # Initialize the trainer for Supervised Fine-Tuning (SFT)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        args=SFTConfig(
            output_dir=finetuned_model_dir,
            per_device_train_batch_size=4,   # small batch size for Colab GPU
            gradient_accumulation_steps=4,   # accumulate gradients to simulate larger batch
            num_train_epochs=2,
            learning_rate=2e-4,
            fp16=False,
            bf16=True,
            logging_steps=50,
            save_strategy="epoch"
        )
    )

    trainer.train()
    model.save_pretrained(finetuned_model_dir)

# Define some test questions (ensure these were not exactly in training data)
test_questions = [
    "What achievements can Categorical Reparameterization make?",
    "How did the authors of 'Geometry of Reason: Spectral Signatures of Valid Mathematical Reasoning' evaluate their training-free method?",
    "How does AgenticDomiKnowS (ADS) eliminate the dependency of integrating symbolic constraints into deep learning models?",
    "What are the two novel deep learning architectures proposed for Left ventricle (LV) segmentation in Cine Cardiac MRI?",
    "How did MBC model solve the problem of the memory bank constantly growing when large-scale data streams arrive?",
    "How did the authors of Counterfactual Spaces evaluate their frameworks counterfactual probability spaces and counterfactual causal spaces?",
    "What are the Muscle Synergy Patterns During Running?",
    "What is the primary purpose of the SymSeqBench framework?",
    "What problem does Moment-based Adaptive Variational Quantum Algorithms aim to solve in simulating protein fragment electronic structure?",
    "What is the main advantage of Physio-DPO in grounding protein language models in thermodynamic stability?"
]

# Load the base and fine-tuned models for inference
base_model, tokenizer = FastLanguageModel.from_pretrained(model_name)
ft_model, _ = FastLanguageModel.from_pretrained(finetuned_model_dir)

# Enable Fast Inference
FastLanguageModel.for_inference(base_model)
FastLanguageModel.for_inference(ft_model)

report = ''
report_file = 'base_ft_compare_report.txt'
system_prompt = "You are a helpful academic Q&A assistant specialized in scholarly content."
for q in test_questions:
    prompt_input = f"<|system|>{system_prompt}<|user|>{q}<|assistant|>"
    # Tokenize input and generate output with each model
    inputs = tokenizer(prompt_input, return_tensors='pt').to("cuda")
    base_output_ids = base_model.generate(**inputs, max_new_tokens=200)
    ft_output_ids  = ft_model.generate(**inputs, max_new_tokens=200)
    # Decode the outputs
    base_answer = tokenizer.decode(base_output_ids[0], skip_special_tokens=True)
    #print(base_answer)
    ft_answer   = tokenizer.decode(ft_output_ids[0], skip_special_tokens=True)
    #print(ft_answer)
    # (Post-process to remove the prompt part if needed)
    base_answer = base_answer.split('<|assistant|>')[-1].strip()
    ft_answer   = ft_answer.split('<|assistant|>')[-1].strip()
    q_a_segment = f"Q: {q}\n\nBase Model Answer: {base_answer}\n\nFine-Tuned Model Answer: {ft_answer}\n{'-'*60}\n"
    print(q_a_segment)
    report += q_a_segment

with open(report_file, 'w') as f:
    f.write(report)