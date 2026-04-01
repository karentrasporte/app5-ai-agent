import os
import uuid
from datetime import datetime
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_ollama import ChatOllama
import gradio as gr
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
from langchain_community.tools.tavily_search import TavilySearchResults

load_dotenv()


def get_date():
    """Get the current date"""
    return datetime.now().strftime("%Y-%m-%d")


search_tool = TavilySearchResults()
conn = sqlite3.connect("chatbot_memory.db", check_same_thread=False)
checkpointer = SqliteSaver(conn)

llm = ChatOllama(model="qwen2.5:3b")
system_prompt = """
You are a helpful assistant.
Answer all user's queries.
Use the get_date function ONLY if the user asks explicitly for the date today.
Use the search_tool for answering questions that require up to date information.
"""
agent = create_agent(model=llm,
                     tools=[get_date, search_tool],
                     system_prompt=system_prompt,
                     checkpointer=checkpointer)


def chat(message, history, thread_id):
    config = {"configurable":{"thread_id":thread_id}}
    response = agent.invoke({"messages": [{"role": "user", "content": message}]},config)
    # print(response["messages"][-1].content)
    last_response = response["messages"][-1].content
    return last_response

with gr.Blocks() as demo:
    gr.Markdown("# AI Chatbot")
    thread_id = gr.State(value=lambda: str(uuid.uuid4()))
    gr.ChatInterface(fn=chat,additional_inputs=[thread_id])

demo.launch()