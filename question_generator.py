import os
from langchain_groq import ChatGroq
from fpdf import FPDF
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

# Updated model - old one is decommissioned
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.7)

def split_question_and_answer(paper_text):
    lower_text = paper_text.lower()
    split_tokens = ["answer key", "answer-key", "answer key:", "answers:"]
    split_index = None
    token_found = None
    for token in split_tokens:
        idx = lower_text.find(token)
        if idx != -1:
            split_index = idx
            token_found = token
            break

    if split_index is None:
        return paper_text.strip(), "(Answer key not provided separately.)"

    question_part = paper_text[:split_index].strip()
    answer_part = paper_text[split_index:].strip()
    return question_part, answer_part


def generate_question_paper(topic, num_mcqs=10, num_short=5, num_long=3, difficulty="Medium", output_dir="data"):
    prompt = f"""
    Create a professional question paper for class 9-12 on the topic: {topic}
    Difficulty: {difficulty}

    Include:
    - {num_mcqs} MCQs with 4 options each and correct answer marked
    - {num_short} short answer questions (3-5 marks each)
    - {num_long} long/descriptive questions (8-10 marks each)

    Format the paper with clear numbering and sections.
    After the paper, include a separate section titled "ANSWER KEY" and ensure the answer key is clearly separated from the questions.
    """

    response = llm.invoke(prompt)
    full_text = response.content
    question_text, answer_text = split_question_and_answer(full_text)

    os.makedirs(output_dir, exist_ok=True)
    question_filename = f"Question_Paper_{topic.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf"
    answer_filename = f"Answer_Key_{topic.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf"
    question_path = os.path.join(output_dir, question_filename)
    answer_path = os.path.join(output_dir, answer_filename)

    class PDF(FPDF):
        def header(self):
            self.set_font('Arial', 'B', 16)
            self.cell(0, 10, f'Question Paper: {topic}', ln=1, align='C')
            self.ln(10)

    pdf = PDF()
    pdf.add_page()
    pdf.set_font('Arial', '', 12)
    pdf.multi_cell(0, 10, question_text.encode('latin-1', 'replace').decode('latin-1'))
    pdf.output(question_path)

    pdf = PDF()
    pdf.add_page()
    pdf.set_font('Arial', '', 12)
    pdf.multi_cell(0, 10, answer_text.encode('latin-1', 'replace').decode('latin-1'))
    pdf.output(answer_path)

    return question_filename, answer_filename, question_text, answer_text