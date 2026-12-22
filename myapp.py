import os
from typing import List
import streamlit as st
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field


# 1. Define the structured output schemas
class BreakfastIdea(BaseModel):
    name: str = Field(description="Short name of the breakfast.")
    prep_minutes: int = Field(description="Estimated prep and cook time in minutes.")
    protein_focus: str = Field(description="Primary protein source.")
    fiber_and_fats: str = Field(description="Key fiber, greens, or healthy fat ingredients.")
    why_healthy: str = Field(description="One concise sentence on nutritional benefit.")


class BreakfastPlan(BaseModel):
    dietary_goal: str = Field(description="Echo the user's goal or preference.")
    ideas: List[BreakfastIdea] = Field(description="Exactly 5 healthy breakfast ideas.")


# 2. Build and cache the LangChain pipeline so it isn't rebuilt on every click
@st.cache_resource
def build_chain(model_name: str = "openai:gpt-4o-mini"):
    base_model = init_chat_model(model_name, temperature=0.4)
    structured_model = base_model.with_structured_output(BreakfastPlan)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a practical nutritionist. Suggest 5 balanced, minimally processed "
            "breakfast ideas emphasizing protein, fiber, and healthy fats. Keep prep realistic."
        ),
        ("human", "Give me 5 healthy breakfast ideas for this preference: {preference}"),
    ])

    return prompt | structured_model


# 3. Streamlit UI
st.set_page_config(page_title="5 Healthy Breakfast Ideas", page_icon="🍳")
st.title("🍳 5 Healthy Breakfast Ideas")
st.caption("Powered by LangChain structured output + Streamlit")

preference = st.text_input(
    "Dietary preference or constraint",
    placeholder="e.g., high-protein, vegetarian, under 10 mins, dairy-free",
)

if st.button("Generate 5 Ideas", type="primary"):
    if not os.getenv("OPENAI_API_KEY"):
        st.error(
            'OPENAI_API_KEY is not set. Run `$env:OPENAI_API_KEY="your-api-key-here"` '
            "in the same terminal before starting Streamlit."
        )
        st.stop()

    with st.spinner("Generating your 5 breakfast ideas..."):
        chain = build_chain()
        plan: BreakfastPlan = chain.invoke(
            {"preference": preference.strip() or "balanced everyday"}
        )

    st.subheader(f"Plan for: {plan.dietary_goal}")

    for i, idea in enumerate(plan.ideas[:5], start=1):
        with st.expander(f"{i}. {idea.name} (~{idea.prep_minutes} min)", expanded=True):
            st.markdown(f"**Protein:** {idea.protein_focus}")
            st.markdown(f"**Fiber & Healthy Fats:** {idea.fiber_and_fats}")
            st.markdown(f"**Why it's healthy:** {idea.why_healthy}")