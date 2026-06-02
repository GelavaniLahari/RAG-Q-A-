import os

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
#from langchain_core.messages import SystemMessage, HumanMessage
#from langchain_huggingface import HuggingFacePipeline
#from transformers import pipeline

'''from ragas import evaluate
from datasets import Dataset
from ragas.metrics import(faithfulness,answer_relevancy)'''

# load chromaDB
persistent_directory = "db/chroma_db"

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2")

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model
)



# retrieve relevant answers
retriever = db.as_retriever(search_kwargs={'k': 2})

 # load huggingface model

'''pipe = pipeline("text-generation",
                model="HuggingFaceTB/SmolLM2-360M-Instruct",
                max_new_tokens=200,
                temperature=0.2,
                repetition_penalty=1.1)

model = HuggingFacePipeline(pipeline=pipe) '''               

while True:

    # query
    query = input("enter your query: ").strip()

    if query.lower() in ["end","Exit","quit"]:
        print("\nHave a Happy Day!")
        break

    relevant_ans = retriever.invoke(query)

    if not relevant_ans:
        print("Information not available in FAQs.")
        continue
    for i,doc in enumerate(relevant_ans):
        print(f"\n---- Retrived chunk{i+1}----")
        print(doc.page_content)
        print("-"*50)

    best_match=relevant_ans[0]
    

    context = best_match.metadata.get("answer","information not avialable in FAQ")
    
                                    #"\n\n".join([doc.page_content for doc in relevant_ans])
#we are not using LLM so prompt is not required
    '''prompt = f"""
    You are a strict FAQ assistant.

    TASK:
    Answer the question using ONLY the context.

    RULES:
    - Give a COMPLETE and DETAILED answer.
    - Do NOT answer in one short sentence.
    - Expand the answer using all relevant information in context.
    - Do NOT say only "yes" or "no".
    - Keep response clear and helpful.

    Context:
    {context}

    Question:
    {query}

    """'''



    '''messages = [SystemMessage(content="you are an AI assistant"),
                HumanMessage(content=combined_input)]
    '''
    ''' result = model.invoke(prompt)

       generated_answer = result.split("Answer:")[-1].strip()'''

    print("\nQuery:\n")
    print(query)

    print("\nRelevant Answer:\n")
    print(context)

    '''ground_truth=relevant_ans[0].metadata["generated_answer"]

    data={
        "question":[query],
        "answer":[generated_answer],
        "contexts":[[context]],
        "ground_truth":[ground_truth]
    }

    dataset=Dataset.from_dict(data)

    #evaluate
    final_accuracy=evaluate(
        dataset,
        metrics=[faithfulness,
        answer_relevancy]
    )

    print("\nRAGAS Evalution Scores:\n")
    print(final_accuracy)
'''