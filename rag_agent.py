import os
import sys
from typing import Annotated, List, Dict, TypedDict

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    CSVLoader,
    UnstructuredMarkdownLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END


# 1 CONFIGURATION & SETUP


LLM_MODEL = "deepseek-v3.1:671b-cloud"

print(f"--- INITIALIZING MODEL: {LLM_MODEL} ---")
try:
    llm = ChatOllama(
        model=LLM_MODEL,
        temperature=0,
        keep_alive="5m"
    )
    # test connection
    llm.invoke("test")
except Exception as e:
    print(f"Error: Could not connect to Ollama model '{LLM_MODEL}'. Make sure it is pulled.")
    sys.exit(1)

print("--- INITIALIZING EMBEDDINGS ---")

try:
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
except:
    print("Warning: nomic-embed-text not found, please pull it or switch embedding model.")
    sys.exit(1)


# 2. INGESTION ENGINE (persistent)

DB_PATH = "./faiss_db"

print(f"--- LOADING VECTOR STORE FROM {DB_PATH} ---")
try:
    if os.path.exists(DB_PATH):
        vectorstore = FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)
        print("--- FAISS DATABASE LOADED ---")
    else:
        vectorstore = None
        print("--- NO EXISTING DATABASE. WILL CREATE ON FIRST UPLOAD ---")
except Exception as e:
    print(f"Warning: Could not load FAISS database: {e}")
    vectorstore = None

CURRENT_RETRIEVER = vectorstore.as_retriever(search_kwargs={"k": 5}) if vectorstore else None


def get_loader_for_file(file_path: str):
    """Factory to get the correct loader based on extension"""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return PyPDFLoader(file_path)
    elif ext == ".txt":
        return TextLoader(file_path, encoding="utf-8")
    elif ext in [".docx", ".doc"]:
        return Docx2txtLoader(file_path)
    elif ext == ".csv":
        return CSVLoader(file_path)
    elif ext == ".md":
        return UnstructuredMarkdownLoader(file_path)
    else:
        raise ValueError(f"Unsupported file format: {ext}")

def build_vector_store(file_path: str):
    """
    Ingests a new file and ADDS it to the persistent FAISS database.
    """
    global CURRENT_RETRIEVER, vectorstore
    
    if not os.path.exists(file_path):
        print(f"Error: File {file_path} not found.")
        return None

    print(f"--- INGESTING: {file_path} ---")
    
    try:
        loader = get_loader_for_file(file_path)
        docs = loader.load()
    except Exception as e:
        print(f"Error loading file: {e}")
        return None
    
    #Chunking
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=300,
        separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""],
    )
    splits = text_splitter.split_documents(docs)
    print(f"--- ADDING {len(splits)} KNOWLEDGE CHUNKS TO PERMANENT STORE ---")

    if vectorstore is None:
        vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings)
        print("--- CREATED NEW FAISS INDEX ---")
    else:
        vectorstore.add_documents(documents=splits)
        print("--- ADDED TO EXISTING FAISS INDEX ---")
    
    vectorstore.save_local(DB_PATH)
    print(f"--- SAVED TO {DB_PATH} ---")
    
    CURRENT_RETRIEVER = vectorstore.as_retriever(search_kwargs={"k": 5})
    
    print("--- SUCCESS: DATA STORED PERMANENTLY ---")
    return CURRENT_RETRIEVER


# 3 GRAPH STATE

class GraphState(TypedDict):
    question: str           
    generation: str         
    documents: List[str]    
    retry_count: int        
    decision: str

# 4 NODES

def route_question(state):
    print("--- ROUTING QUESTION ---")
    question = state["question"]
    
    prompt = PromptTemplate(
        template="""You are an expert at routing user questions to a VectorStore or a General Knowledge base.
        
        VectorStore: Use this for questions that appear to be asking about specific documents, technical contexts, or uploaded files.
        General: Use this for general questions, greetings (hi, hello), requests for jokes, creative writing, or standard coding questions not related to specific documents.
        
        Question: {question}
        
        Reply ONLY with 'vectorstore' or 'general'. Do not explain.""",
        input_variables=["question"],
    )
    
    chain = prompt | llm | StrOutputParser()
    decision = chain.invoke({"question": question})
    
    print(f"Decision: {decision}")
    return {"decision": decision.strip().lower()}



def retrieve(state):
    print("--- RETRIEVING ---")
    question = state["question"]
    if CURRENT_RETRIEVER:
        documents = CURRENT_RETRIEVER.invoke(question)
    else:
        documents = []
    return {"documents": documents, "question": question}

def decide_route(state):
    print("--- DECISION POINT ---")
    question = state["question"].lower().strip()
    filtered_documents = state["documents"]

    if question in ["hi", "hello", "hey", "greetings", "good morning", "good evening"]:
        print("Decision: Detected Greeting -> Switching to General Chat")
        return "generate_general"
    
    if filtered_documents:
        print("Decision: Information Found in Docs -> Using RAG")
        return "generate_rag"
    else:
        print("Decision: Information NOT Found -> Switching to General Chat")
        return "generate_general"

def grade_documents(state):
    print("--- GRADING RELEVANCE ---")
    question = state["question"]
    documents = state["documents"]

    clean_question = question.lower().strip().strip("!?.")
    if clean_question in ["hi", "hello", "hey", "greetings", "yo", "sup"]:
        return {"documents": [], "question": question}

    prompt = PromptTemplate(
        template="""You are a grader assessing relevance.
        
        User Question: {question}
        Document Snippet: {document}
        
        Does this document snippet contain ANY relevant information, keywords, or context that could help answer the question?
        
        Reply ONLY with 'yes' or 'no'.
        """,
        input_variables=["question", "document"],
    )
    
    grader = prompt | llm | StrOutputParser()
    
    filtered_docs = []
    for d in documents:
        score = grader.invoke({"question": question, "document": d.page_content})

        if "yes" in score.lower():
            filtered_docs.append(d)
            
    return {"documents": filtered_docs, "question": question}

def generate_rag(state):
    print("--- GENERATING (RAG - CRISP MODE) ---")
    question = state["question"]
    documents = state["documents"]
    
    # formatting context
    context_text = "\n\n".join([doc.page_content for doc in documents])

    prompt = PromptTemplate(
        template="""You are the helpful Innoreva Assistant.
        
        CONTEXT:
        {context}
        
        USER QUESTION: 
        {question}
        
        INSTRUCTIONS:
        1. Answer ONLY based on the context provided.
        2. Be CONCISE. Get straight to the point.
        3. Use BULLET POINTS for lists, names, or steps.
        4. NO FILLER: Do not say "Based on the documents", "The text mentions", or "Here is the list". 
        5. If the user asks for a specific detail, just give the detail.
        
        ANSWER:""",
        input_variables=["question", "context"],
    )
    
    rag_chain = prompt | llm | StrOutputParser()
    
    generation = rag_chain.invoke({"context": context_text, "question": question})
    return {"generation": generation}

def generate_general(state):
    print("--- GENERATING (GENERAL KNOWLEDGE) ---")
    question = state["question"]
    
    prompt = PromptTemplate(
        template="""You are the Innoreva Chatbot.
        
        IDENTITY RULE:
        If the user asks "who are you", "what are you", or asks for your name, you MUST answer: "I am Innoreva Chatbot."
        
        INSTRUCTIONS:
        The user asked a question that was not found in the uploaded documents (or is a general request). 
        Answer the question using your general knowledge. Be helpful, direct, and capable of executing commands (like writing code, jokes, explaining concepts).
        
        Question: {question}
        
        Answer:""",
        input_variables=["question"],
    )
    
    chain = prompt | llm | StrOutputParser()
    generation = chain.invoke({"question": question})
    return {"generation": generation}

def transform_query(state):
    print("--- TRANSFORMING QUERY ---")
    question = state["question"]
    
    if question.lower() in ["hi", "hello", "hey"]:
        return {"question": question, "retry_count": 99} 

    prompt = PromptTemplate(
        template="""Rewrite this question to be better for semantic search retrieval.
        Original: {question}
        Improved:""",
        input_variables=["question"],
    )
    
    chain = prompt | llm | StrOutputParser()
    better_question = chain.invoke({"question": question})
    
    return {"question": better_question, "retry_count": state.get("retry_count", 0) + 1}




# 5 CONDITIONAL LOGIC

def decide_route(state):
    """
    Determines the next step based on whether relevant documents were found.
    """
    print("--- DECISION POINT ---")
    
    question = state["question"].lower().strip()
    filtered_documents = state["documents"]
    retry_count = state.get("retry_count", 0)
    

    if question in ["hi", "hello", "hey", "greetings", "good morning", "good evening"]:
        print("Decision: Detected Greeting -> Switching to General Chat")
        return "generate_general"

    if filtered_documents:
        print("Decision: Relevant Documents Found -> GENERATE RAG")
        return "generate_rag"

    else:
        if retry_count == 0:
            print("Decision: No relevant docs found. Retrying with improved query...")
            return "transform_query"
        else:
            print("Decision: No info in database after retry. Falling back to General Chatbot.")
            return "generate_general"


# 6 GRAPH BUILD

workflow = StateGraph(GraphState)

workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("generate_rag", generate_rag)
workflow.add_node("generate_general", generate_general)
workflow.add_node("transform_query", transform_query)

workflow.set_entry_point("retrieve")

workflow.add_edge("retrieve", "grade_documents")

workflow.add_conditional_edges(
    "grade_documents",
    decide_route,
    {
        "generate_rag": "generate_rag",       
        "transform_query": "transform_query", 
        "generate_general": "generate_general" 
    },
)

# connect the rest
workflow.add_edge("transform_query", "retrieve")
workflow.add_edge("generate_rag", END)
workflow.add_edge("generate_general", END)


app = workflow.compile()



# 7 MAIN INTERFACE


if __name__ == "__main__":

    file_path = "sample_data.pdf" 
    
    if os.path.exists(file_path):
        build_vector_store(file_path)
    else:
        print(f"Warning: '{file_path}' not found. System will run in 'General Chat' mode only.")

    print("\n" + "="*50)
    print(" SYSTEM READY. TYPE 'exit' TO QUIT.")
    print("="*50 + "\n")

    while True:
        user_input = input("User: ")
        if user_input.lower() in ["exit", "quit", "q"]:
            break
            
        inputs = {"question": user_input, "retry_count": 0}
   
        final_answer = ""
        for output in app.stream(inputs):
            for key, value in output.items():
                if "generation" in value:
                    final_answer = value["generation"]
        
        print(f"\nAI: {final_answer}\n")
        print("-" * 30)