import os

import uuid
from dotenv import load_dotenv
from datetime import datetime

from langchain_ollama import ChatOllama
from langchain.agents import create_agent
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

llm = ChatOllama(model="qwen3.5:397b-cloud")

system_prompt = """
You are a helpful assistant.
Answer the user's questions to the best of your ability.
Use the get_date tool ONLY when the user is explicitly 
asking about today's date. Use the search tool when the user 
is asking about current events or information that may have changed recently.
"""

agent = create_agent(
    model=llm, 
    tools=[get_date, search_tool], 
    system_prompt=system_prompt, 
    checkpointer=checkpointer)


# print(response['messages'][-1].content)

def chat(message, history, thread_id):
    config = {"configurable": {"thread_id": 1}}
    response = agent.invoke(
        input={"messages":[{"role": "user", "content": message}]},
        config=config
        )
    last_response = response['messages'][-1].content
    return last_response

with gr.Blocks() as demo:
    gr.Markdown("# AI Chatbot")
    thread_id = gr.State(value=lambda: str(uuid.uuid4())) 
    gr.ChatInterface(fn=chat, additional_inputs=[thread_id])

demo.launch()