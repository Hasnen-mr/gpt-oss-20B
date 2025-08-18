import streamlit as st
import chromadb

# Connect to your local Chroma DB
CHROMA_DB_PATH = "./data/chroma"
chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

# Get collections
collections = chroma_client.list_collections()

st.title("📂 ChromaDB UI")
st.write("Explore your stored collections and documents.")

if not collections:
    st.warning("No collections found in ChromaDB.")
else:
    col_names = [c.name for c in collections]
    selected = st.selectbox("Select a collection", col_names)

    if selected:
        collection = chroma_client.get_collection(selected)
        st.subheader(f"Collection: {selected}")

        # Preview first few items
        docs = collection.peek(limit=10)  # adjust as needed
        st.json(docs)

        # Run a similarity search
        query = st.text_input("🔍 Enter search query:")
        if query:
            results = collection.query(query_texts=[query], n_results=5)
            st.write("### Search Results")
            st.json(results)
