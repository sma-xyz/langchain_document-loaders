# TODO: add proper implementation for dates
# TODO: implemnenting caching

import asyncio
import streamlit as st
import pymupdf
from datetime import datetime
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from typing import Iterator
from langchain_community.document_loaders import DirectoryLoader
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain.chains.query_constructor.schema import AttributeInfo
from langchain.retrievers.self_query.base import SelfQueryRetriever

# async loop
try:
  asyncio.get_event_loop()
except RuntimeError:
  loop = asyncio.new_event_loop()
  asyncio.set_event_loop(loop)



#Custom Loader
class CustomFormLoader(BaseLoader):
  "This class aids in loading any fillable pdf"

  def __init__(self, formpath: str) -> None:
    "This function initializes the file's source to the object in question."

    self.file_path = formpath


  def load(self):
    "This fucntion is used to load the contents of a given pdf as a Document objects."

    form = pymupdf.open(self.file_path)

    content = {}
    for page in form:
      widgets = page.widgets()

      if widgets is None:
       continue

      for field in widgets:
        content.update({field.field_name: field.field_value.strip('()')})

    return [Document(
              page_content="This is a financial form for the account holder",
              metadata=content
          )]


  def lazy_load(self) -> Iterator[Document]:
    """This function is used to lazily load the contents of a given pdf as Document objects one by one."""

    form = pymupdf.open(self.file_path)

    content = {}
    for page in form:
      widgets = page.widgets()

      if widgets is None:
        continue

      for field in widgets:

        if field.field_name in ["monthly_income", "credit_score", "total_savings", "investments"]:
          converted_field = int(field.field_value.strip('()'))
          content.update({field.field_name: converted_field})

        elif field.field_name == "date":
          converted_field = datetime.strptime(field.field_value.strip('()'), "%d/%m/%Y")
          content.update({field.field_name: converted_field.strftime("%Y-%m-%d")})

        else:
          content.update({field.field_name: field.field_value.strip('()')})

    yield Document(
        page_content="This is a financial form for the account holder",
        metadata=content
      )

# loading the directory into loader

file_path = "C:\\Users\\SMA\\OneDrive\\Desktop\\project_directory\\editable_form_loader\\financial_forms_40_financial"

loader = DirectoryLoader(
    path=file_path,
    glob="*.pdf",
    loader_cls=CustomFormLoader
)

fields = list(loader.lazy_load())

# metadata's fields' information
field_type_map = {
  "full_name": ("string", "Full legal Name of the account holder"),
  "cnic": ("string", "CNIC/ID card number of the account holder with the format (XXXXX-XXXXXXX-X)"),
  "address": ("string", "The residential address of the account holder"),
  "email": ("string", "The email id of the account holder"),
  "phone": ("string", "The account holders phone number with the country code"),
  "employer": ("string", "The name of the account holder employer"),
  "monthly_income": ("integer", "A numerical value that represents the account holder monthly income in PKR."),
  "bank_name": ("string", "The name of the account holder's bank institution."),
  "bank_account_number": ("string", "Account holder's account number (digits only)"),
  "taxpayer_status": ("string", "Tax Payer status: 'Yes' or 'No'"),
  "credit_score": ("integer", "A numerical value that represents the account holder's credit score (range: 300-850)"),
  "total_savings": ("integer", "A numerical value that represents the account holder's savings in PKR"),
  "loan_status": ("string", "Active loan status: 'Yes' or 'No'"),
  "investments": ("integer", "Numerical value representing the account holder's total investment in PKR"),
  "signature": ("string", "Account holder's signature"),
  "date": ("date", "Form submission date in format: YYYY-MM-DD (e.g '2025-03-08')")
}

metadata_field_info = [
    AttributeInfo(
        name=field,
        description=desc,
        type=type_
    )
    for field, (type_, desc) in field_type_map.items()
]

form_content_description = """The document is a financial form containing different types of information related to a specific person.
This information comprises of the person full name, CNIC, address, email, phone number, employer name, income, bank name, account number, tax status, credit score, savings, loan status, investment, signature and date of joining(YYYY-MM-DD)"""

# Accessing my api key
load_dotenv("var.env")

# Embedding model and vector stores

embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

vectorstore = Chroma.from_documents(documents=fields, embedding=embeddings)

#Initializing my model
model = init_chat_model("gemini-2.0-flash", model_provider="google_genai", temperature=0)

# Setting up prompt template
prompt_template = ChatPromptTemplate.from_messages([
  ("system", "You are a helpful AI assistant who must answer the user's queries based onle on the context provided to you below. Provide the answer in a markdown format with bullet points: \n {context}"),
  ("user", "{query}")
])

# self query retriever setup
retriever = SelfQueryRetriever.from_llm(
  model,
  vectorstore,
  form_content_description,
  metadata_field_info,
  search_kwargs={"k": 40},
  verbose=True
)

chain = (
{
    "context": lambda x: x["context"],
    "query": lambda x: x["query"]
}
| prompt_template
| model
| {"output": lambda x: x.content}
)


if "step" not in st.session_state:
  st.session_state.step = 1

if "criteria" not in st.session_state:
  st.session_state.criteria = {}

# callbacks
def go_to_step2(request):
  st.session_state.step = 2
  st.session_state.criteria['request'] = request

def go_to_step1():
  st.session_state.step = 1

if st.session_state.step == 1:
  st.subheader("Query Entry")

  query = st.text_input("Enter your query")

  st.button("Next", on_click=go_to_step2, args= (query, ))

elif st.session_state.step == 2:
  st.subheader("Review you request.\nIf unsatisfied press back.")
  st.write(f"**Query**: - {st.session_state.criteria['request']}")

  if st.button("Submit"):
    retrieved_doc_metadata = []
    retrieved_doc = retriever.invoke(st.session_state.criteria)
    for doc in retrieved_doc:
      retrieved_doc_metadata += [doc.metadata]

    out = chain.invoke({"query": st.session_state.criteria['request'], "context": retrieved_doc_metadata})

    with st.container(border=True):
      st.markdown(out["output"])

  st.button("Back", on_click=go_to_step1)
