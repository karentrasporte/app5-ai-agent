import os
from datetime import datetime
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

def get_date():
    """Get the current date"""
    return datetime.now().strftime("%Y-%m-%d")

llm = ChatGoogleGenerativeAI(model="gemini-3-flash-preview")
system_prompt = """
You are a helpful assistant.
Use the get_date function is user asks for the date.
"""
agent = create_agent(model=llm, tools=[get_date], system_prompt=system_prompt)
user_query = input("What do you want to do? ")

response = agent.invoke({"messages":[{"role":"user", "content":user_query}]})
print(response["messages"][-1].content[0]["text"])