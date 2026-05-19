import google.generativeai as genai
from config import LLM_MODEL

def evaluate_answer(query, context, user_answer):
    system_prompt = "You are an Expert Interviewer. Provide ONLY the evaluation results. Do NOT restate the question or reference context. Start directly with ### 📊 Performance Score."
    
    model = genai.GenerativeModel(
        model_name=LLM_MODEL,
        system_instruction=system_prompt
    )
    
    user_prompt = f"""
    Question: {query}
    Correct Context Reference: {context}
    Candidate's Answer: {user_answer}

    Please provide your evaluation in exactly this format:
    📊 Performance Score
    [Score out of 10]

    🔍 Missing Information
    [What was missed]

    🚀 Actionable Suggestions
    [How to improve]
    """

    response = model.generate_content(user_prompt)
    return response.text
