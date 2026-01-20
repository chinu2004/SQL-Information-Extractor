import os
from langchain_mistralai.chat_models import ChatMistralAI
from langchain_community.utilities import SQLDatabase
from urllib.parse import quote_plus
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.example_selectors import SemanticSimilarityExampleSelector
from few_shot import few_shots
import streamlit as st

db_user = "***"
db_password = quote_plus("***")  # encode special chars
db_host = "***"
db_port = 3306
db_name = "atliq_tshirts"
api_key=os.getenv("MISTRAL_API_KEY")

#import llm 
llm = ChatMistralAI(
    model="mistral-large-latest",
    api_key=api_key,    
    temperature=0.3,
    max_tokens=500
)

# Create the database connection
db_uri = f"mysql+pymysql://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}"
db = SQLDatabase.from_uri(db_uri)

# Create the embedding model 
 
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
)

# Create the vectorstore
to_vectors=[" ".join(example.values()) for example in few_shots]
vectorstore = Chroma.from_texts(
    texts=[ex["Question"] for ex in few_shots],
    metadatas=few_shots,
    embedding=embeddings
)
 
# Create the example selector
example_selector = SemanticSimilarityExampleSelector(
    vectorstore=vectorstore,
    k=3
)


def few_shot(input_question: str) -> str:
    examples = example_selector.select_examples(
        {"input": input_question}
    )

    prompt = PromptTemplate.from_template("""
                                      
Look at the following database tables and their columns and answer dont use your knowledge 
Write ONLY a SQL query.
No explanation.
No markdown.

Examples:
{Examples}

Tables:
{table_info}

Question: {question}
SQL:
""")  
    sql_chain = prompt | llm | StrOutputParser()

    sql = sql_chain.invoke({
    "question": input_question,
    "table_info": db.get_table_info(),
    "Examples": examples
    })

    print("SQL:", sql)
    print("Result:", db.run(sql))
    return db.run(sql)


# ---------------- STREAMLIT UI ----------------
st.title("🦜 Sparrow")
st.write("Ask your queries about the available stocks in the store")

question = st.text_input("Question:")

if question:
    with st.spinner("Thinking..."):
        result = few_shot(question)

        #st.subheader("Generated SQL")
        #st.code(sql, language="sql")

        st.subheader("Answer")
        answer = llm.invoke(
            f"Question: {question}\nSQL Result: {result}\nGive the answer in one short sentence."
        ).content

        st.write(answer)