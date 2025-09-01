from langchain_astradb import AstraDBVectorStore
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from flipkart.data_converter import DataConverter
from flipkart.config import Config

class DataIngestor:
    def __init__(self): #handle embeddings and creating vector store,storing embeddings in vector store
        #initialising embedding model
        self.embedding = HuggingFaceEndpointEmbeddings(model=Config.EMBEDDING_MODEL)
        #initialise vector store
        self.vstore= AstraDBVectorStore(
            embedding=self.embedding,
            collection_name="flipkart_database",#name given in astra db website
            api_endpoint=Config.ASTRA_DB_API_ENDPOINT,
            token=Config.ASTRA_DB_APPLICATION_TOKEN,
            namespace=Config.ASTRA_DB_KEYSPACE
        )

    def ingest(self,load_existing=True):#setting true will load existing vector store from astra db,set it to false only if you have made changes to the vector store
        #to ingest documents into vector store(convert to embeddings and store in vector store)

        #if data is already present,then simply return it.
        if load_existing==True:
            return self.vstore
        
        #the below line code is for the first time

        #convert csv to document objects
        docs=DataConverter("data/flipkart_product_review.csv").convert()
        #add all documents inside vector store inside embedding form
        self.vstore.add_documents(docs) #add documents is a bulit in method

        return self.vstore
    
if __name__=="__main__":
    ingestor=DataIngestor()
    ingestor.ingest(load_existing=False)