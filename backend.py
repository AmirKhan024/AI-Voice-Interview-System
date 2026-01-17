from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import fitz  # PyMuPDF
from groq import Groq
from dotenv import load_dotenv
import os
import re
import tempfile
from typing import List, Dict, Any, Optional

# Load environment variables
load_dotenv()

app = FastAPI()

# Get the directory where backend.py is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# In-memory storage for questions (ready for TTS integration)
# Structure: {"questions": ["question1", "question2", ...], "resume_text": "..."}
questions_memory: Dict[str, Any] = {
    "questions": [],
    "resume_text": ""
}

# In-memory storage for interview state
# Stores both raw and normalized transcriptions for transparency
interview_state: Dict[str, Any] = {
    "current_index": 0,
    "answers": [],  # List of {"raw": str, "normalized": str}
    "is_complete": False,
    "analysis": None
}


# Pydantic models for request/response validation
class AnswerSubmission(BaseModel):
    raw_transcription: str
    normalized_transcription: str


class TextToSpeechRequest(BaseModel):
    text: str

# CORS middleware to allow Streamlit to communicate
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Groq client
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def extract_text_from_pdf(pdf_file) -> str:
    """Extract text from PDF using PyMuPDF"""
    try:
        # Read PDF file
        pdf_bytes = pdf_file.read()
        
        # Open PDF with PyMuPDF
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        
        text = ""
        for page in doc:
            text += page.get_text()
        
        doc.close()
        return text
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error parsing PDF: {str(e)}")

def clean_question_for_tts(question: str) -> str:
    """Clean a question to be suitable for TTS.
    Removes numbering, bullet points, and extra formatting.
    """
    # Remove leading numbers with various formats: "1.", "1)", "1:", "Q1:", "Question 1:", etc.
    cleaned = re.sub(r'^\s*(?:Q(?:uestion)?\s*)?\d+[\.):\-]?\s*', '', question, flags=re.IGNORECASE)
    # Remove bullet points and dashes at the start
    cleaned = re.sub(r'^\s*[\-\*\•]\s*', '', cleaned)
    # Remove any remaining leading/trailing whitespace
    cleaned = cleaned.strip()
    return cleaned


def generate_questions_with_groq(resume_text: str) -> List[str]:
    """Generate interview questions using Groq LLaMA 3.3 70B.
    Returns clean questions suitable for TTS (no numbers, bullets, or extra text).
    """
    try:
        prompt = f"""You are an expert HR interviewer. Based on the following resume, generate exactly 8 thoughtful and relevant interview questions.

Resume:
{resume_text}

STRICT RULES:
- Do NOT include question numbers or bullet points
- Do NOT include headings or explanations
- Do NOT include any extra text before or after the questions
- Each question must be written as a single line
- Questions format must be suitable for being spoken aloud by a TTS system
- Generate exactly 8 questions
- Each question should be specific to the candidate's experience and skills
- Mix of technical and behavioral questions
- Clear and concise

Output ONLY the 8 questions, one per line, nothing else:"""

        # Call Groq API with LLaMA 3.3 70B Versatile
        chat_completion = groq_client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            model="llama-3.3-70b-versatile",
            temperature=0.7,
            max_tokens=1024,
        )
        
        # Extract the response
        response_text = chat_completion.choices[0].message.content
        
        # Split into individual questions and clean each one for TTS
        raw_questions = [q.strip() for q in response_text.split('\n') if q.strip() and any(c.isalpha() for c in q)]
        
        # Clean each question to ensure TTS compatibility
        questions = [clean_question_for_tts(q) for q in raw_questions if clean_question_for_tts(q)]
        
        return questions
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating questions: {str(e)}")

def store_questions_in_memory(questions: List[str], resume_text: str = ""):
    """Store generated questions in memory for fast access.
    Questions are stored as clean strings suitable for TTS.
    """
    global questions_memory
    questions_memory["questions"] = questions
    questions_memory["resume_text"] = resume_text


@app.post("/upload-resume/")
async def upload_resume(file: UploadFile = File(...)):
    """Endpoint to upload resume and generate questions"""
    
    # Validate file type
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")
    
    # Extract text from PDF
    resume_text = extract_text_from_pdf(file.file)
    
    if not resume_text.strip():
        raise HTTPException(status_code=400, detail="Could not extract text from PDF. Please ensure it's not a scanned image.")
    
    # Generate questions using Groq
    questions = generate_questions_with_groq(resume_text)
    
    # Store questions in memory for fast TTS access
    store_questions_in_memory(questions, resume_text)
    
    return {
        "status": "success",
        "message": f"Generated {len(questions)} interview questions",
        "questions": questions
    }

@app.get("/get-questions/")
def get_questions():
    """Endpoint to retrieve questions from memory.
    Returns clean questions suitable for TTS.
    """
    return {"questions": questions_memory["questions"]}


@app.get("/get-question/{index}")
def get_question_by_index(index: int):
    """Get a specific question by index (0-based).
    Useful for TTS to read questions one by one.
    """
    questions = questions_memory["questions"]
    if not questions:
        raise HTTPException(status_code=404, detail="No questions generated yet")
    if index < 0 or index >= len(questions):
        raise HTTPException(status_code=404, detail=f"Question index {index} out of range. Valid range: 0-{len(questions)-1}")
    return {
        "index": index,
        "question": questions[index],
        "total_questions": len(questions)
    }


@app.get("/questions-count/")
def get_questions_count():
    """Get the total number of questions in memory."""
    return {"count": len(questions_memory["questions"])}


@app.delete("/clear-questions/")
def clear_questions():
    """Clear all questions from memory."""
    global questions_memory
    questions_memory = {"questions": [], "resume_text": ""}
    return {"status": "success", "message": "Questions cleared from memory"}


# =============================================================================
# INTERVIEW FLOW ENDPOINTS
# =============================================================================

@app.get("/interview/state")
def get_interview_state():
    """Get current interview state including progress and all answers."""
    total_questions = len(questions_memory["questions"])
    return {
        "current_index": interview_state["current_index"],
        "total_questions": total_questions,
        "answers_count": len(interview_state["answers"]),
        "is_complete": interview_state["is_complete"],
        "has_analysis": interview_state["analysis"] is not None
    }


@app.get("/interview/current")
def get_current_question():
    """Get the current question for the interview."""
    questions = questions_memory["questions"]
    if not questions:
        raise HTTPException(status_code=404, detail="No questions generated yet. Upload a resume first.")
    
    if interview_state["is_complete"]:
        return {
            "status": "complete",
            "message": "Interview is complete. Call /interview/analyze for results."
        }
    
    current_idx = interview_state["current_index"]
    return {
        "index": current_idx,
        "question": questions[current_idx],
        "total_questions": len(questions),
        "is_last": current_idx == len(questions) - 1
    }


@app.post("/interview/answer")
def submit_answer(answer: AnswerSubmission):
    """Submit an answer for the current question and advance to next.
    
    Stores both raw and normalized transcriptions for transparency.
    Does NOT modify or enhance the user's answer.
    """
    questions = questions_memory["questions"]
    if not questions:
        raise HTTPException(status_code=404, detail="No questions generated yet")
    
    if interview_state["is_complete"]:
        raise HTTPException(status_code=400, detail="Interview already complete")
    
    # Store the answer (both raw and normalized)
    interview_state["answers"].append({
        "raw": answer.raw_transcription,
        "normalized": answer.normalized_transcription
    })
    
    # Advance to next question or mark complete
    interview_state["current_index"] += 1
    if interview_state["current_index"] >= len(questions):
        interview_state["is_complete"] = True
        return {
            "status": "complete",
            "message": "All questions answered. Ready for analysis.",
            "answers_count": len(interview_state["answers"])
        }
    
    return {
        "status": "success",
        "next_index": interview_state["current_index"],
        "next_question": questions[interview_state["current_index"]],
        "answers_count": len(interview_state["answers"]),
        "remaining": len(questions) - interview_state["current_index"]
    }


@app.post("/interview/reset")
def reset_interview():
    """Reset interview state to start over (keeps questions)."""
    global interview_state
    interview_state = {
        "current_index": 0,
        "answers": [],
        "is_complete": False,
        "analysis": None
    }
    return {"status": "success", "message": "Interview reset. Ready to start again."}


@app.get("/interview/answers")
def get_all_answers():
    """Get all submitted answers (for review/debugging)."""
    questions = questions_memory["questions"]
    answers = interview_state["answers"]
    
    qa_pairs = []
    for i, answer in enumerate(answers):
        qa_pairs.append({
            "question_index": i,
            "question": questions[i] if i < len(questions) else None,
            "raw_answer": answer["raw"],
            "normalized_answer": answer["normalized"]
        })
    
    return {
        "total_answered": len(answers),
        "is_complete": interview_state["is_complete"],
        "qa_pairs": qa_pairs
    }


@app.post("/interview/analyze")
def analyze_interview():
    """Analyze the complete interview using Groq LLaMA 3.3 70B.
    
    Provides:
    - Strengths analysis
    - Weaknesses analysis
    - Skill gaps identification
    - Constructive feedback
    - Improvement recommendations
    - Final score out of 100
    """
    if not interview_state["is_complete"]:
        raise HTTPException(
            status_code=400, 
            detail=f"Interview not complete. Answered {len(interview_state['answers'])} of {len(questions_memory['questions'])} questions."
        )
    
    # Return cached analysis if already generated
    if interview_state["analysis"]:
        return interview_state["analysis"]
    
    questions = questions_memory["questions"]
    answers = interview_state["answers"]
    resume_text = questions_memory.get("resume_text", "")
    
    # Build Q&A transcript for analysis
    transcript_text = ""
    for i, (q, a) in enumerate(zip(questions, answers), 1):
        transcript_text += f"Question {i}: {q}\n"
        transcript_text += f"Answer {i}: {a['normalized']}\n\n"
    
    prompt = f"""You are an expert Senior Technical Recruiter and Engineering Manager. Conduct a rigorous, deep-dive analysis of the candidate's interview performance.

Resume Content:
{questions_memory['resume_text'][:4000]}

Interview Transcript (Question & Answer Pairs):
{transcript_text}

---

### Analysis Requirements:
1.  **Detailed Scoring (0-100)**:
    *   Score strictly based on: **Technical Accuracy (40%)**, **Communication Clarity (30%)**, and **Relevance to Resume (30%)**.
    *   Do NOT give high scores easily. A 90+ requires exceptional, senior-level answers.
    *   Average candidates should score 60-75.

2.  **Mistake Analysis (Crucial)**:
    *   Identify **specifically** what the candidate got wrong or missed.
    *   Quote the candidate's answer where they failed.
    *   Explain *why* it was wrong or insufficient.

3.  **Actionable Improvements**:
    *   Provide step-by-step guidance on how to fix the identified mistakes.
    *   Recommend specific concepts, technologies, or framing techniques to learn.

---

### Output Format (JSON ONLY):
{{
    "overall_score": 75,
    "breakdown": {{
        "technical_accuracy": 80,
        "communication": 70,
        "relevance": 75
    }},
    "strengths": ["List 3 specific strengths..."],
    "weaknesses": ["List 3 specific weak areas..."],
    "mistakes_analysis": [
        {{
            "question": "Q2",
            "mistake": "Failed to mention ACID properties...",
            "correction": "Should have explained Atomicity and Consistency..."
        }}
    ],
    "recommendations": ["Specific actionable advice..."],
    "feedback": "A comprehensive summary paragraph (approx 5-6 sentences) synthesizing the performance."
}}

Respond with ONLY valid JSON. No markdown formatting.
"""

    try:
        chat_completion = groq_client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama-3.3-70b-versatile",
            temperature=0.2, # Low temperature for strict adherence to format
            max_tokens=4096,
        )
        
        response_text = chat_completion.choices[0].message.content.strip()
        
        # Parse JSON response
        import json
        try:
            # Try to extract JSON from response
            json_start = response_text.find('{')
            json_end = response_text.rfind('}') + 1
            if json_start != -1 and json_end > json_start:
                json_str = response_text[json_start:json_end]
                analysis = json.loads(json_str)
            else:
                analysis = json.loads(response_text)
        except json.JSONDecodeError:
            # If JSON parsing fails, return raw response
            analysis = {
                "overall_score": 0,
                "raw_response": response_text,
                "error": "Failed to parse structured response"
            }
        
        # Cache the analysis
        interview_state["analysis"] = analysis
        
        return analysis
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error analyzing interview: {str(e)}")


# =============================================================================
# TTS/STT ENDPOINTS
# =============================================================================

@app.post("/tts/speak")
def text_to_speech_endpoint(request: TextToSpeechRequest):
    """Convert text to speech audio (WAV format)."""
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    try:
        from tts_service import text_to_speech
        audio_bytes = text_to_speech(request.text)
        return Response(
            content=audio_bytes,
            media_type="audio/wav",
            headers={"Content-Disposition": "inline; filename=speech.wav"}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"TTS error: {str(e)}")


@app.post("/tts/question/{index}")
def speak_question(index: int):
    """Convert a specific question to speech audio."""
    questions = questions_memory["questions"]
    if not questions:
        raise HTTPException(status_code=404, detail="No questions generated yet")
    if index < 0 or index >= len(questions):
        raise HTTPException(status_code=404, detail=f"Question index {index} out of range")
    
    try:
        from tts_service import text_to_speech
        audio_bytes = text_to_speech(questions[index])
        return Response(
            content=audio_bytes,
            media_type="audio/wav",
            headers={"Content-Disposition": f"inline; filename=question_{index}.wav"}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"TTS error: {str(e)}")


@app.post("/stt/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    """Transcribe audio file to text using Groq Whisper API.
    
    Fast cloud-based transcription (<1 second).
    Returns both raw and normalized transcriptions.
    """
    # Validate file type
    allowed_types = [".wav", ".mp3", ".ogg", ".flac", ".webm", ".m4a"]
    file_ext = os.path.splitext(file.filename)[1].lower() if file.filename else ".webm"
    if file_ext not in allowed_types:
        file_ext = ".webm"  # Default for browser recordings
    
    try:
        audio_bytes = await file.read()
        
        # Save to temp file for Groq API
        with tempfile.NamedTemporaryFile(suffix=file_ext, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        
        try:
            # Use Groq Whisper for fast transcription
            with open(tmp_path, "rb") as audio_file:
                transcription = groq_client.audio.transcriptions.create(
                    file=(f"audio{file_ext}", audio_file),
                    model="whisper-large-v3",
                    language="en",
                    response_format="text"
                )
            
            raw_text = transcription.strip() if isinstance(transcription, str) else str(transcription).strip()
            
            # Normalize: capitalize first letter, add period if missing
            normalized = raw_text
            if normalized:
                normalized = normalized[0].upper() + normalized[1:] if len(normalized) > 1 else normalized.upper()
                if normalized and normalized[-1] not in '.!?':
                    normalized += '.'
            
            is_valid = len(raw_text.split()) >= 2  # At least 2 words
            
            return {
                "raw_transcription": raw_text,
                "normalized_transcription": normalized,
                "is_valid": is_valid,
                "warning": None if is_valid else "Transcription may be incomplete. Consider re-recording."
            }
        finally:
            # Clean up temp file
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
                
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"STT error: {str(e)}")


# =============================================================================
# SERVE FRONTEND
# =============================================================================

@app.get("/")
def serve_frontend():
    """Serve the HTML frontend."""
    return FileResponse(os.path.join(BASE_DIR, "index.html"))


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)