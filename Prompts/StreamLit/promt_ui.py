from langchain_google_genai import ChatGoogleGenerativeAI
import streamlit as st
from dotenv import load_dotenv
import time
from langchain_core.prompts import PromptTemplate,load_prompt

load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite",)

st.header("কৃত্রিম বুদ্ধিমত্তা এজেন্ট")

# user_input = st.text_input("Enter your query...")

s1 = st.selectbox("--Select Papaer--",["Attention Is All You Need","BERT: Pre training of Deep Bidirectional Transformer","GPT-3:Language Models are Few-shot Learners","Diffusion Models Beat GANs on Image Systhesis"])

s2 = st.selectbox("--select explanation type--",["Beginner Friendly","Technical","Code Oriented","Mathematical"])

s3 = st.select_slider("--select explanation length",["Short(1-2 paragraphs)","Medium(3-5 paragraphs)","Long(detailed explanation)"])

# ------------- prompt ---------------
# --------- reusable -----------



template = load_prompt("promt.json") #spelling mistale in file name

prompt = template.invoke({
    "paper_input":s1,
    "style_input":s2,
    "length_input":s3
})


if st.button("Generate"):
    result = model.invoke(prompt)
    # st.write(result.content)
    st.write(result.content)
