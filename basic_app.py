from dotenv import load_dotenv
load_dotenv()
import os

from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

# 1. Initialize the chat model
model = init_chat_model("openai:gpt-4o-mini", temperature=0.3)

# 2. Define a reusable prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a patient tutor. Explain concepts in 3 short sentences for a complete beginner."),
    ("human", "Explain '{topic}' simply.")
])

# 3. Chain prompt -> model -> string parser
parser = StrOutputParser()
chain = prompt | model | parser

# 4. Run the chain (result is already a plain string)
topic = input("Enter a topic to explain simply: ")
answer: str = chain.invoke({"topic": topic})

print(answer)
print(f"[Type check: {type(answer).__name__}]")