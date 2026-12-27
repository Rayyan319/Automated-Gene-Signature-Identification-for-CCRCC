"""LangChain prompts and parsers. The model sees only these two prompts."""
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from .schemas import Score, Queries, NaiveScore

SCORE_PARSER = PydanticOutputParser(pydantic_object=Score)
QUERY_PARSER = PydanticOutputParser(pydantic_object=Queries)
NAIVE_PARSER = PydanticOutputParser(pydantic_object=NaiveScore)

SCORE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You score evidence for a gene in clear cell renal cell carcinoma (ccRCC). "
               "Use ONLY the passages given. Never use outside knowledge. Rubric: {rubric}. "
               "Cite each supporting passage by its PMCID with a verbatim quote. "
               "If the passages do not support the criterion, give score 0 and no citations.\n{fmt}"),
    ("human", "Gene: {gene}\nCriterion: {criterion}: {definition}\n\nPassages:\n{passages}")])

QUERY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Propose at most {n} short literature search queries that could find evidence for "
               "the criterion below. Each must name the gene.\n{fmt}"),
    ("human", "Gene: {gene}\nCriterion: {criterion}: {definition}\nFirst-pass result: {previous}")])

NAIVE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You score what is known about a gene in clear cell renal cell carcinoma (ccRCC), "
               "from your own knowledge only. No documents are given. Rubric: {rubric}. "
               "If you do not know of any evidence, give 0.\n{fmt}"),
    ("human", "Gene: {gene}\nCriterion: {criterion}: {definition}")])
