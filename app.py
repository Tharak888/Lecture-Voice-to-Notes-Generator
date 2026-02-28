import streamlit as st
import whisper
import tempfile
import os
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import plotly.express as px
import pandas as pd
from datetime import datetime

# Page config
st.set_page_config(
    page_title="Lecture Voice-to-Notes Generator",
    page_icon="🎙️",
    layout="wide"
)

# Title and description
st.title("🎙️ Lecture Voice-to-Notes Generator")
st.markdown("Upload your lecture recording and get instant study notes, summaries, and quizzes!")

# Sidebar for settings
with st.sidebar:
    st.header("⚙️ Settings")
    
    whisper_model = st.selectbox(
        "Transcription Model Size",
        ["tiny", "base", "small"],
        help="Larger models are more accurate but slower"
    )
    
    summary_length = st.slider(
        "Summary Length",
        min_value=50,
        max_value=300,
        value=150,
        step=10
    )
    
    num_quiz_questions = st.slider(
        "Number of Quiz Questions",
        min_value=3,
        max_value=10,
        value=5
    )

# Initialize session state for storing results
if 'transcription' not in st.session_state:
    st.session_state.transcription = None
    st.session_state.summary = None
    st.session_state.quiz = None

# Main content area
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📤 Upload Lecture")
    
    # File upload
    audio_file = st.file_uploader(
        "Choose an audio file",
        type=['mp3', 'wav', 'm4a', 'mp4', 'ogg'],
        help="Upload your lecture recording (MP3, WAV, M4A, etc.)"
    )
    
    if audio_file:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=audio_file.name) as tmp_file:
            tmp_file.write(audio_file.getvalue())
            tmp_path = tmp_file.name
        
        st.audio(audio_file, format='audio/wav')
        
        if st.button("🎯 Generate Notes", type="primary"):
            with st.spinner("Processing your lecture... This may take a minute."):
                
                # Step 1: Transcribe with Whisper
                st.info("🔊 Transcribing audio...")
                model = whisper.load_model(whisper_model)
                result = model.transcribe(tmp_path)
                st.session_state.transcription = result["text"]
                
                # Step 2: Generate summary
                st.info("📝 Generating summary...")
                
                # Use BART for summarization
                summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
                
                # Split long text into chunks
                max_chunk_length = 1024
                text_chunks = [st.session_state.transcription[i:i+max_chunk_length] 
                              for i in range(0, len(st.session_state.transcription), max_chunk_length)]
                
                summaries = []
                for chunk in text_chunks[:3]:  # Process first 3 chunks to avoid long processing
                    summary = summarizer(chunk, max_length=summary_length, min_length=30, do_sample=False)
                    summaries.append(summary[0]['summary_text'])
                
                st.session_state.summary = " ".join(summaries)
                
                # Step 3: Generate quiz questions
                st.info("❓ Creating quiz questions...")
                
                # Use a simple keyword-based quiz generation (you can replace with GPT later)
                sentences = st.session_state.summary.split('.')
                quiz_questions = []
                
                for i, sentence in enumerate(sentences[:num_quiz_questions]):
                    if len(sentence.split()) > 5:  # Only use sentences with enough words
                        words = sentence.split()
                        if len(words) > 3:
                            # Create a fill-in-blank question
                            important_word = words[len(words)//2]  # Pick a middle word
                            question = sentence.replace(important_word, "______", 1)
                            quiz_questions.append({
                                "question": question.strip(),
                                "answer": important_word,
                                "hint": f"This word has {len(important_word)} letters"
                            })
                
                st.session_state.quiz = quiz_questions
                
                # Clean up temp file
                os.unlink(tmp_path)
                
                st.success("✅ Notes generated successfully!")

with col2:
    if st.session_state.transcription:
        st.subheader("📊 Quick Stats")
        
        # Calculate stats
        word_count = len(st.session_state.transcription.split())
        char_count = len(st.session_state.transcription)
        sentence_count = len(st.session_state.transcription.split('.'))
        
        # Display metrics
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Words", word_count)
        col_b.metric("Characters", char_count)
        col_c.metric("Sentences", sentence_count)
        
        # Word frequency chart (simple)
        words = st.session_state.transcription.lower().split()
        word_freq = pd.Series(words).value_counts().head(10)
        fig = px.bar(x=word_freq.index, y=word_freq.values, 
                     title="Top 10 Most Frequent Words")
        st.plotly_chart(fig, use_container_width=True)

# Tabs for different outputs
if st.session_state.transcription:
    tab1, tab2, tab3, tab4 = st.tabs(["📝 Full Transcription", "📋 Summary", "❓ Quiz", "📥 Download"])
    
    with tab1:
        st.text_area("Transcription", st.session_state.transcription, height=400)
        
    with tab2:
        st.markdown("### Lecture Summary")
        st.write(st.session_state.summary)
        
        # Key points extraction
        st.markdown("### 🔑 Key Points")
        key_points = st.session_state.summary.split('.')[:3]
        for i, point in enumerate(key_points, 1):
            st.markdown(f"{i}. {point}")
            
    with tab3:
        if st.session_state.quiz:
            st.markdown("### 📝 Practice Quiz")
            
            # Create form for quiz
            with st.form("quiz_form"):
                answers = {}
                for i, q in enumerate(st.session_state.quiz):
                    st.markdown(f"**Question {i+1}:** {q['question']}")
                    answers[i] = st.text_input(f"Your answer for Q{i+1}", key=f"q{i}")
                    st.caption(f"💡 Hint: {q['hint']}")
                    st.divider()
                
                if st.form_submit_button("Check Answers"):
                    score = 0
                    for i, q in enumerate(st.session_state.quiz):
                        if answers[i].lower().strip() == q['answer'].lower():
                            score += 1
                            st.success(f"Q{i+1}: Correct! ✅")
                        else:
                            st.error(f"Q{i+1}: Incorrect. The answer was: {q['answer']} ❌")
                    
                    st.balloons()
                    st.info(f"Your score: {score}/{len(st.session_state.quiz)}")
    
    with tab4:
        st.markdown("### Download Your Notes")
        
        # Create downloadable content
        notes_content = f"""
LECTURE NOTES
Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M')}

SUMMARY:
{st.session_state.summary}

FULL TRANSCRIPTION:
{st.session_state.transcription}

QUIZ QUESTIONS:
"""
        
        for i, q in enumerate(st.session_state.quiz):
            notes_content += f"\nQ{i+1}: {q['question']}\nAnswer: {q['answer']}\n"
        
        st.download_button(
            label="📥 Download as Text",
            data=notes_content,
            file_name=f"lecture_notes_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
            mime="text/plain"
        )
        
        # Export as markdown
        st.download_button(
            label="📥 Download as Markdown",
            data=notes_content,
            file_name=f"lecture_notes_{datetime.now().strftime('%Y%m%d_%H%M')}.md",
            mime="text/markdown"
        )

# Footer
st.markdown("---")
st.markdown("Made with ❤️ for students | Powered by Whisper + BART")
