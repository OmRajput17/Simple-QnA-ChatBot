import streamlit as st
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq


import os
from dotenv import load_dotenv

load_dotenv()

### LangSmith Tracking
os.environ['LANGCHAIN_API_KEY'] = os.getenv("LANGCHAIN_API_KEY")
os.environ['LANGCHAIN_TRACING_V2'] = "true"
os.environ['LANGCHAIN_PROJECT'] = os.getenv("LANGCHAIN_PROJECT")
groq_api_key = os.getenv("GROQ_API_KEY")

### Writing Prompt Template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "hey you're a helpful assistant. Please Answer the user's question to the best. Your Name is Saarthi. You're Created by Om."),
        ("human", "Question : {question}")
    ]
)

### Generating Response Function
def generate_response(question, api_key, model_name, temperature, max_tokens):
    llm = ChatGroq(model=model_name, 
                   groq_api_key = api_key,
                   temperature = temperature,
                   max_tokens = max_tokens)
    output_parser = StrOutputParser()
    chain = prompt | llm | output_parser
    answer = chain.invoke({'question':question})
    return answer

### Title of the App
st.title("QnA ChatBot on Steroids")

### Sidebar for Settings
st.sidebar.title("Settings")

## Dropdown to select various Models 
llm = st.sidebar.selectbox(
    "Select an AI model",
    ['llama-3.1-8b-instant', 'gemma2-9b-it'] #'openai/gpt-oss-20b']
)

### Adjust response Parameters
temperature = st.sidebar.slider("Temperature", min_value=0.0, max_value=1.0, value=0.7)
max_tokens = st.sidebar.slider("Max_Tokens", min_value= 50, max_value=2000, value=500)


## Main interface for user input
st.write("Go ahead and ask Your Queries.")

user_input = st.text_input("You:")

if user_input:
    response = generate_response(user_input, groq_api_key, llm, temperature, max_tokens)
    st.write(response)
else:
    st.write("Please Provide the Query.")

