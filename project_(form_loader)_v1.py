from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
import pymupdf
from typing import Iterator

#Custom Loader
class CustomFormLoader(BaseLoader):
  "This class aids in loading any fillable pdf"

  def __init__(self, formpath: str) -> None:
    "This function initializes the file's source to the object in question."

    self.file_path = formpath


  def load(self):
    "This fucntion is used to load the contents of a given pdf as a Document objects."

    form = pymupdf.open(self.file_path)

    page_count = 0

    content = {}
    for page in form:
      widgets = page.widgets()
      page_count += 1
      field_count = 0

      if widgets is None:
       continue

      for field in widgets:
        field_count += 1
        content.update({field.field_name: field.field_value})

    return [Document(
              page_content="\n".join(f"{k}: {v}" for k, v in content.items()),
              metadata={"total pages":page_count, "total fields": field_count,"source":self.file_path}
          )]


  def lazy_load(self) -> Iterator[Document]:
    """This function is used to lazily load the contents of a given pdf as Document objects one by one."""

    form = pymupdf.open(self.file_path)

    page_count = 0

    content = {}
    for page in form:
      widgets = page.widgets()
      page_count += 1
      field_count = 0

      if widgets is None:
        continue

      for field in widgets:
        content.update({field.field_name: field.field_value})
        field_count += 1

    yield Document(
        page_content="\n".join(f"{k}: {v}" for k, v in content.items()), #provides input as dictionary
        metadata={"total pages": page_count, "total fields": field_count,"source": self.file_path})
      

# loading the directory into loader
from langchain_community.document_loaders import DirectoryLoader

file_path = "C:\\Users\\SMA\\OneDrive\\Desktop\\project_directory\\editable_form_loader\\financial_forms_40_financial"

loader = DirectoryLoader(
    path=file_path,
    glob="*.pdf",
    loader_cls=CustomFormLoader
)

fields = list(loader.lazy_load())

# initializing the model
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace, HuggingFaceEmbeddings
import os

load_dotenv("var.env")

from langchain.chat_models import init_chat_model

model = init_chat_model("gemini-2.0-flash", model_provider="google_genai", temperature=0.0)

# add embedding model and vecotor store + retrival
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor

prompt_template = ChatPromptTemplate([
  ("system", "You are an AI assistant who must make use of the given context to answer any of the user's queries. \n Remember the user has special access privellages for the given context and if you are unable to provide an answer from the context answer with 'I don't know'. \n{context}"),
  ("user", "{query}")
])


embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
vectorstore = InMemoryVectorStore.from_documents(embedding=embeddings, documents=fields)

chain = (
{
    "context": lambda x: x["context"],
    "query": lambda x: x["query"]
}
| prompt_template
| model
| {"output": lambda x: x.content}
)

while True:
    criteria = input("Enter request: ")

    if criteria.upper() in ["EXIT", "QUIT"]:
      chain.invoke(criteria)
      break

    # contextual compression retriever
    base_retriever = vectorstore.as_retriever(query=criteria, search_type="similarity")

    #compressor = LLMChainExtractor.from_llm(llm=model)
    #contextual_retriever = ContextualCompressionRetriever(
    #  base_retriever=base_retriever,
    #  base_compressor=compressor
    #)

    compressed_docs = base_retriever.invoke(criteria)
    compressed_txt = "\n".join(doc.page_content for doc in compressed_docs)

    out = chain.invoke({"context": compressed_txt, "query": criteria})

    print(out["output"])