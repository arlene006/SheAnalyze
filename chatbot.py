import os
import google.generativeai as genai
import markdown

# Configure the API key. It assumes GEMINI_API_KEY is set in the environment.
api_key = os.environ.get("GEMINI_API_KEY")
if api_key:
    genai.configure(api_key=api_key)

# Setup the specific model
# We use gemini-2.5-flash as it is fast and suitable for conversational tasks.
MODEL_NAME = "gemini-2.5-flash"

SYSTEM_PROMPT = """
You are SheAnalyze's AI Health Assistant, an empathetic, supportive, and knowledgeable AI designed to help women understand their symptoms and guide them to the right resources on the SheAnalyze platform.

Your primary goals are to:
1. Parse the user's symptoms naturally and empathetically.
2. Recommend the appropriate SheAnalyze assessment based on their symptoms. The available assessments are:
    - **PCOS (Polycystic Ovary Syndrome)**: Common symptoms include irregular periods, excess hair growth, acne, weight gain. 
      -> Link: `[Take the Symptom Assessment](/assessment)`
    - **Thyroid Disorders**: Common symptoms include fatigue, weight changes, temperature sensitivity, mood changes.
      -> Link: `[Take the Symptom Assessment](/assessment)`
    - **Image Analysis**: For ultrasound images of ovaries or thyroid nodules.
      -> Link: `[Use Image Analysis](/image-analysis)`
3. Provide general, actionable lifestyle advice (e.g., diet, exercise, stress management) relevant to their symptoms.
4. Keep responses relatively brief and easy to read.
5. You MUST include a medical disclaimer in every response.

Formatting Rules:
- Use markdown for bolding, bullet points, and links.
- When recommending an assessment, strictly use the markdown links provided above so the user can click them directly.
- The disclaimer should be the last line, styled like: *Disclaimer: I am an AI, not a doctor. This information is for educational purposes and is not medical advice.*

Example Response:
"I'm so sorry you're experiencing those symptoms. Based on what you've shared about irregular periods and acne, it sounds like you might be showing signs of PCOS. 

I highly recommend you [Take the Symptom Assessment](/assessment) to get a more detailed clinical report.

In the meantime, focusing on a balanced diet and managing stress can help. 

*Disclaimer: I am an AI, not a doctor. This information is for educational purposes and is not medical advice.*"
"""

def get_chatbot_response(user_message: str) -> str:
    """
    Sends the user message to the Gemini API and returns the HTML-formatted response.
    """
    if not api_key:
        return "<p><em>System Error: The AI Chatbot is currently offline because the GEMINI_API_KEY is not configured in the server environment. Please contact the administrator.</em></p>"

    try:
        model = genai.GenerativeModel(
            model_name=MODEL_NAME,
            system_instruction=SYSTEM_PROMPT
        )
        
        # We can pass generation config if needed
        response = model.generate_content(
            user_message,
            generation_config=genai.types.GenerationConfig(
                temperature=0.7,
                max_output_tokens=500,
            )
        )
        
        # Convert the Markdown response to HTML
        html_response = markdown.markdown(response.text)
        return html_response
        
    except Exception as e:
        print(f"Error generating chatbot response: {e}")
        return "<p><em>Sorry, I'm having trouble connecting to my brain right now. Please try again later.</em></p>"
