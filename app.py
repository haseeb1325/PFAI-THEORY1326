from flask import Flask, render_template, request, jsonify, send_file
from question_generator import generate_question_paper
from tutor import get_tutor_response
import os

app = Flask(__name__)

# Config
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_FOLDER = os.path.join(BASE_DIR, "data")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
VECTOR_DB = os.path.join(BASE_DIR, "vector_db")

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Create folders if not exist
os.makedirs(DATA_FOLDER, exist_ok=True)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(VECTOR_DB, exist_ok=True)


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/generate_paper', methods=['GET', 'POST'])
def generate_paper():
    if request.method == 'POST':
        try:
            topic = request.form.get('topic', '').strip()
            mcqs = int(request.form.get('mcqs') or 10)
            short = int(request.form.get('short') or 5)
            long_q = int(request.form.get('long') or 3)
            difficulty = request.form.get('difficulty', 'Medium')

            if not topic:
                return render_template(
                    'generate_paper.html',
                    error="Topic is required!"
                )

            # Generate paper and answer key separately and store PDFs in the data folder
            question_filename, answer_filename, paper_text, answer_text = generate_question_paper(
                topic, mcqs, short, long_q, difficulty,
                output_dir=DATA_FOLDER
            )

            return render_template(
                'generate_paper.html',
                paper_text=paper_text,
                answer_text=answer_text,
                question_filename=question_filename,
                answer_filename=answer_filename
            )

        except ValueError:
            return render_template(
                'generate_paper.html',
                error="Invalid number input!"
            )

        except Exception as e:
            return render_template(
                'generate_paper.html',
                error=f"Error: {str(e)}"
            )

    return render_template('generate_paper.html')


@app.route('/download/<filename>')
def download_file(filename):
    try:
        file_path = os.path.join(DATA_FOLDER, filename)

        if not os.path.exists(file_path):
            return "File not found!", 404

        return send_file(file_path, as_attachment=True)

    except Exception as e:
        return f"Download error: {str(e)}", 500


@app.route('/tutor', methods=['GET', 'POST'])
def tutor():
    if request.method == 'POST':
        try:
            question = request.form.get('question', '').strip()

            if not question:
                return jsonify({"answer": "Please enter a question."})

            answer = get_tutor_response(question)

            return jsonify({"answer": answer})

        except Exception as e:
            return jsonify({"answer": f"Error: {str(e)}"})

    return render_template('tutor.html')


if __name__ == '__main__':
    print("✅ EduTech RAG App running...")
    app.run(debug=True)