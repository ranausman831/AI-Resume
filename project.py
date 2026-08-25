from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.runnables import RunnableSequence,RunnableParallel,RunnablePassthrough,RunnableLambda,RunnableBranch
from pydantic import BaseModel
from dotenv import load_dotenv
load_dotenv()
with open("resume.text", "r", encoding="utf-8") as file:
    resume_text = file.read()

print(resume_text)
class resume(BaseModel):
     summary: str
     skills: list[str]
     strengths: list[str]
     weaknesses: list[str]
     score: int
model=ChatGoogleGenerativeAI(
      model="gemini-3.6-flash"
    
)
parser=PydanticOutputParser(
      pydantic_object=resume
     
)
prompt = PromptTemplate(
    template="""
Analyze the following resume:

{resume}

Give the analysis according to these instructions:

{format_instructions}
""",
    input_variables=["resume"],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    }
)
    
chain=prompt|model|parser
class question(BaseModel):
     question:list[str]
     

parser_q = PydanticOutputParser(
    pydantic_object=question
)
 

prompt_question = PromptTemplate(
    template="""
Based on the following resume, generate 10 interview questions:

{resume}

Return the questions according to these instructions:

{format_instructions}
""",
    input_variables=["resume"],
    partial_variables={
    "format_instructions": parser_q.get_format_instructions()
}
    
)
question_chain= prompt_question | model | parser_q

parallel_chain= RunnableParallel(
     analysis=chain,
     question=question_chain
)
result = parallel_chain.invoke({
    "resume": resume_text
})
result = parallel_chain.invoke({
    "resume": resume_text
})

print("\n========== RESUME ANALYSIS ==========")

print("\nSUMMARY:")
print(result["analysis"].summary)

print("\nSKILLS:")
for skill in result["analysis"].skills:
    print(f"- {skill}")

print("\nSTRENGTHS:")
for strength in result["analysis"].strengths:
    print(f"- {strength}")

print("\nWEAKNESSES:")
for weakness in result["analysis"].weaknesses:
    print(f"- {weakness}")

print("\nSCORE:")
print(result["analysis"].score)

print("\n========== INTERVIEW QUESTIONS ==========")

for i, q in enumerate(result["question"].question, 1):
    print(f"{i}. {q}")






