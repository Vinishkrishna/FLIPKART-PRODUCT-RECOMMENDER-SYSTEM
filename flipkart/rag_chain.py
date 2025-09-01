from langchain_groq import ChatGroq # it will used to generate conversational responses by llm,interact with llm
from langchain.chains import create_history_aware_retriever,create_retrieval_chain #used to build retriever chain to fetch relevant data
from langchain.chains.combine_documents import create_stuff_documents_chain #import functions to combine multiple documents into a single answer
#stuff strategy:asking a question say 50 documents will be used as a context to tell your one answer
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory #using this we can include our conversational history(asked questions) in pipeline to answer and output is given
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory#above and this is responsible for forming the message history
from flipkart.config import Config

class RAGChainBuilder:
    def __init__(self,vector_store):#context is brought from vector store
        self.vector_store=vector_store
        self.model=ChatGroq(model=Config.RAG_MODEL,temperature=0.5) #initialise chat llm to interact with groq llm model
        self.history_store={} #store conversation history of different sessions,refreshing each time is a session

    def _get_history(self,session_id:str) -> BaseChatMessageHistory:
        if session_id not in self.history_store:
            self.history_store[session_id]= ChatMessageHistory()#it is a method so ()#it belongs to datatype create chat message history #creating new chat session
        return self.history_store[session_id] #if already exit then return it.
    
    def build_chain(self):
        #convert astradb vector store into retriever
        retriever = self.vector_store.as_retriever(search_kwargs={"k":3}) #this method as_retriever is inside any vector store,it is a instant retriever
        #the above line is used to retrieve relevant documents from the documents,in above 3 relevant documents is drawn
        context_prompt = ChatPromptTemplate.from_messages([
            ("system","Given the chat history and user question, rewrite it as a standalone question."),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human","{input}")
        ])#rewrites the user questions using the context of previous questions.
        #the above prompt actually here rewriting of the question happens based on the questions asked from previous time,to answer the current question

        qa_prompt = ChatPromptTemplate.from_messages([
            ("system","""You're an e-commerce bot answering product-related queries using reviews and titles.
                         Stick to context. Be concise and helpful.\n\nCONTEXT:\n{context}\n\nQUESTION: {input}"""),#input contest prompt has changed
            MessagesPlaceholder(variable_name="chat_history"),
            ("human","{input}") #input given by user,this is changed above and answered
        ]) 
        #This question answer prompt is for the alignment that how he has to answer the question like you

        #the below retriever is aware of the conversation
        history_aware_retriever =create_history_aware_retriever(
            self.model , retriever , context_prompt
        ) # to create better understanding of the context,deal with context prompt and chat history

        question_answer_chain = create_stuff_documents_chain(
            self.model , qa_prompt
        )#dealing with how to answer a particular question given by the user

        rag_chain = create_retrieval_chain( #rag pipeline
            history_aware_retriever,question_answer_chain
        ) #final chain that will be used to answer the question as well as handling your conversation

        return RunnableWithMessageHistory(
            rag_chain,
            self._get_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer" #by default,we can define also
        )
        #we are using it because we are answering questions also and keeping context also