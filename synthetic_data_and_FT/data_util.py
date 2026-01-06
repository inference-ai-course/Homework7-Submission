import os
import json
import arxiv
import random
from openai import OpenAI
from dotenv import load_dotenv


load_dotenv()  # This will load variables from the .env file into the environment

openai_api_key = os.getenv("OPENAI_API_KEY")

paper_json_file = 'arxiv_100_papers.json'
qa_pair_json_file = 'arxiv_500_qa_pairs.json'
jsonl_file = 'synthetic_qa.jsonl'

def load_arxiv_papers():
    # Quick reference of categories:
    CATEGORIES = {
        # Computer Science
        'cs.AI': 'Artificial Intelligence',
        'cs.LG': 'Machine Learning',
        'cs.CV': 'Computer Vision',
        'cs.CL': 'Computation and Language',
        'cs.NE': 'Neural and Evolutionary Computing',
        
        # Physics
        'astro-ph': 'Astrophysics',
        'cond-mat': 'Condensed Matter',
        'quant-ph': 'Quantum Physics',
        'hep-th': 'High Energy Physics - Theory',
        
        # Mathematics
        'math.AG': 'Algebraic Geometry',
        'math.NT': 'Number Theory',
        'math.CO': 'Combinatorics',
        'math.ST': 'Statistics Theory',
        
        # Biology
        'q-bio.NC': 'Neurons and Cognition',
        'q-bio.GN': 'Genomics',
        'q-bio.QM': 'Quantitative Methods',
        
        # Economics
        'econ.EM': 'Econometrics',
        'econ.TH': 'Theoretical Economics',
        
        # Statistics
        'stat.ML': 'Machine Learning',
        'stat.ME': 'Methodology: Focuses on the development of new statistical methods.'
    }

    papers = []
    papers_per_category = 5  # 5 papers × 20 categories = 100 papers
    max_results = 10 # papers in one category often cross-list with other categories
    client = arxiv.Client()
    print("Fetching papers from arXiv API...")
    for category, desc in CATEGORIES.items():
        search = arxiv.Search(
            query=f"cat:{category}",
            max_results=max_results,
            sort_by=arxiv.SortCriterion.SubmittedDate
        )
        n = 0
        for result in client.results(search):
            duplicate = False
            for paper in papers:
                if paper['title'] == result.title:
                    print(f'{category}: {result.title} is a duplicate of previous categories')
                    duplicate = True
                    break
            if not duplicate and n < papers_per_category:
                n += 1
                papers.append({
                    'title': result.title,
                    #'authors': [author.name for author in result.authors],
                    'summary': result.summary,
                    #'pdf_url': result.pdf_url,
                    'categories': result.categories,
                })
        
        print(f"✓ {category}: {n} papers")

    with open(paper_json_file, 'w', encoding='utf-8') as f:
        json.dump(papers, f, indent=2)

    print(f"\n✓ Total: {len(papers)} papers saved!")
    return papers


def generate_synthetic_data(papers):
    client = OpenAI(api_key=openai_api_key)
    qa_pairs = []
    random_nums = random.sample(range(0, len(papers)), 2)
    paper_titles = []
    for i, paper in enumerate(papers):
        abstract = f"{paper['title']} - {paper['summary']}"
        response = client.responses.create(
            model='gpt-4.1', 
            input=generate_prompt(abstract)
        )
        response_text = response.output_text
        print(f'---{i}---{response.output_text}-------')
        response_text = response_text[response_text.find('['):response_text.rfind(']')+1]
        try:
            temp_qa_pairs = json.loads(response_text)
            for qa_pair in temp_qa_pairs:
                qa_pair['paper'] = paper['title']
            qa_pairs.extend(temp_qa_pairs)
        except Exception as e:
            print(f'Exception in json.loads(): {e}')
        if i in random_nums:
            print(f'{i}: generate_edge_case_qas')
            paper_titles.append(paper['title'])
    
    if len(paper_titles) == 2:
        qa_pairs.extend(generate_edge_case_qas(paper_titles))

    with open(qa_pair_json_file, 'w', encoding='utf-8') as f:
        json.dump(qa_pairs, f, indent=2, ensure_ascii=False)

    return qa_pairs


def generate_prompt(abstract):
    prompt = f'''
You are a research assistant who reads academic papers and creates quiz questions.

Below is the abstract of a research paper. **Read the abstract and generate 5 question-answer pairs** that a student might ask after reading this paper. 
- Ensure the questions cover the key points or findings of the paper.
- Provide detailed answers based only on the information in the abstract.
- Include a mix of question types (factual, conceptual, etc.), and avoid ambiguous or trivial questions.

Abstract:
"{abstract}"

Now output 5 Q&A pairs in JSON format, as a list of objects with "question" and "answer" fields.
'''
    return prompt


#Incorporate some edge-case questions among the qa pairs
#for example, a question that reflects a misunderstanding or a hallucinated detail about the paper
def generate_edge_case_qas(paper_titles):
    return [
        {
            "question": "According to the paper, what is the value of constant XYZ?",
            "answer": "The paper does not specify XYZ; in fact, that detail is not discussed.",
            "paper": paper_titles[0]
        },
        {
            "question": "According to the paper, how to implement UVW-222?",
            "answer": "I don't know how to implement UVW-222; in fact, that detail is not discussed.",
            "paper": paper_titles[1]
        }
    ]

def generate_jsonl_file(qa_pairs):
    system_prompt = "You are a helpful academic Q&A assistant specialized in scholarly content."
    data = []

    # Suppose qa_pairs is a list of all generated QAs, where each QA is a dict: {"question": ..., "answer": ...}
    for qa in qa_pairs:
        user_q = qa["question"]
        assistant_a = qa["answer"]
        # Compose the prompt with system, user, assistant roles
        full_prompt = f"<|system|>{system_prompt}<|user|>{user_q}<|assistant|>{assistant_a}"
        data.append({"text": full_prompt})

    # Write to JSONL file
    with open(jsonl_file, "w") as outfile:
        for entry in data:
            outfile.write(json.dumps(entry) + "\n")


if __name__=="__main__":
    papers = []
    if os.path.exists(paper_json_file):
        with open(paper_json_file, 'r', encoding='utf-8') as f:
            papers = json.load(f)
    else:
        papers = load_arxiv_papers()

    qa_pairs = []
    if os.path.exists(qa_pair_json_file):
        with open(qa_pair_json_file, 'r', encoding='utf-8') as f:
            qa_pairs = json.load(f)
    else:
        qa_pairs = generate_synthetic_data(papers)

    generate_jsonl_file(qa_pairs)
