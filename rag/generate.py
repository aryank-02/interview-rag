import google.generativeai as genai
from config import LLM_MODEL

def generate_answer(query, context):
    system_prompt = "You are a professional Interview Expert. Provide ONLY the answer sections requested. Do NOT restate the question, context, or instructions. Start directly with ### 🎯 Clear Answer."
    
    model = genai.GenerativeModel(
        model_name=LLM_MODEL,
        system_instruction=system_prompt
    )
    
    user_prompt = f"""
    Context:
    {context}

    Question: {query}

    Please provide your response in exactly this format:
    ### 🎯 Clear Answer
    [Concise explanation]

    ### 📌 Key Points
    [Bullet points]

    ### 💡 Real-world Example
    [A practical example]
    """

    try:
        response = model.generate_content(user_prompt)
        return response.text
    except Exception as e:
        if "429" in str(e):
            return "### ⚠️ AI QUOTA EXHAUSTED\nYou have reached the daily limit for the Gemini API free tier (20 requests/day). Please wait 24 hours or provide a new API key to continue research."
        return f"### ❌ NEURAL LINK FAILED\nAn internal error occurred: {str(e)}"
