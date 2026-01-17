# AI Voice Interview System

A high-performance, voice-based interview practice tool with real-time feedback and smart audio controls.

## Tech Stack
- **Frontend**: HTML5 / JavaScript (Single Page App)
- **Backend**: FastAPI
- **Audio Recording**: Web Audio API (Client-side Silence Detection)
- **STT (Speech-to-Text)**: Groq Whisper V3 (Cloud)
- **TTS (Text-to-Speech)**: gTTS (Google Cloud)
- **AI Analytics**: Groq LLaMA 3.3 70B

## 🌟 Key Features
- **Smart Audio Control**: 
  - Adjust playback speed (1.0x, 1.25x, 1.5x, 1.75x, 2.0x).
  - Play, Pause, and Replay questions at any time.
- **Intelligent Recording**: 
  - **Auto-Start**: Microphone activates automatically after the question ends.
  - **Silence Detection**: Recording stops automatically after **3 seconds of silence**.
- **Deep-Dive Analysis**: 
  - **Scoring Breakdown**: Technical Accuracy, Communication Clarity, and Resume Relevance.
  - **Mistake Analysis**: Specific report on *what* you got wrong and *how* to fix it.
  - **Executive Summary**: Comprehensive feedback on strengths and weaknesses.

## Setup Instructions

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure API Key**
   Make sure your `.env` file has your Groq API key:
   ```env
   GROQ_API_KEY=your_key_here
   ```

3. **Run the Application**
   ```bash
   python backend.py
   ```
   *The server will start at `http://localhost:8000`*

4. **Start Interview**
   - Open **[http://localhost:8000](http://localhost:8000)** in your browser.
   - Upload your resume (PDF).
   - Allow microphone access when prompted.

## Workflow
1. **Upload Resume**: System analyzes it and generates 8 QA interview questions.
2. **Listen**: Question reads aloud. Use **Speed controls** or **Pause** as needed.
3. **Record**: Answer naturally. The system detects when you stop speaking.
4. **Transcribe**: Your answer is transcribed instantly (<1s).
5. **Review**: Edit text if needed, then submit.
6. **Analyze**: After 8 questions, view your **Deep-Dive Report** with mistakes and scores.

## Project Structure
- `backend.py`: Main server, API endpoints, and AI orchestration.
- `index.html`: Complete frontend UI, Audio logic, and VAD (Voice Activity Detection).
- `tts_service.py`: Text-to-Speech service integration.
- `requirements.txt`: Python dependencies.
