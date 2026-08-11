Run
python data_util.py
to generate the synthetic_qa.jsonl file

Run
python ft_util.py
to do fine-tune on the unsloth/Meta-Llama-3.1-8B-bnb-4bit base model with training data from synthetic_qa.jsonl and evaulate performance of the base model and fine-tuned model on question answering with the same set of test questions. Report will be generated in base_ft_compare_report.txt