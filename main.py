import os
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

prompt = ChatPromptTemplate.from_template("Tell me a fun fact about {topic}")
model_openai = ChatOpenAI(model="gpt-4o-mini")
model_ollama = ChatOllama(
    model="deepseek-v4-flash",
    base_url="https://ollama.com",
    client_kwargs={
        "headers": {
            "Authorization": f"Bearer {os.environ['OLLAMA_API_KEY']}"
        }
    },
)
output_parser = StrOutputParser()


chain_openai = prompt | model_openai | output_parser
chain_ollama = prompt | model_ollama | output_parser

answer_openai = chain_openai.invoke({"topic": "Tamil Language"})
answer_ollama = chain_ollama.invoke({"topic": "Tamil Language"})

print(f"OpenAI: {answer_openai}")
print(f"Ollama: {answer_ollama}")
