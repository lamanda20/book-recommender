from tfidf_embeddings import TfidfEmbeddings


import pandas as pd
import numpy as np
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma

import gradio as gr
from scripts.regsetup import description


load_dotenv()

books = pd.read_csv('books_with_emotions.csv')


books["large_thumbnail"] = books["thumbnail"] + "&fife=w800"
books["large_thumbnail"] = np.where(
    books["large_thumbnail"].isna(),
    "cover_not_found.png",
    books["large_thumbnail"],
)


raw_document = TextLoader("tagged_description.txt", encoding="utf-8").load()
text_splitter = CharacterTextSplitter(separator="\n", chunk_size=1000, chunk_overlap=0)
documents = text_splitter.split_documents(raw_document)

embedding_model = TfidfEmbeddings()

embedding_model._ensure_fitted([doc.page_content for doc in documents])

db_books = Chroma.from_documents(documents, embedding_model)

def retrieve_semantic_recommendations(
        query: str,
        category: str = None,
        tone: str = None,
        initial_top_k: int = 50,
        final_top_k: int = 16,
) -> pd.DataFrame:

    # Chroma + TF-IDF → fonctionne
    recs = db_books.similarity_search(query, k=initial_top_k)

    # Extraire ISBN
    books_list = [
        int(rec.page_content.strip('"').split()[0])
        for rec in recs
    ]

    book_recs = books[books["isbn13"].isin(books_list)].head(final_top_k)

    # Filtre catégorie
    if category != "All" and category is not None:
        book_recs = book_recs[book_recs["simple_category"] == category].head(final_top_k)

    # Tri émotionnel
    if tone == "Happy":
        book_recs = book_recs.sort_values(by="joy", ascending=False)
    elif tone == "Surprising":
        book_recs = book_recs.sort_values(by="surprise", ascending=False)
    elif tone == "Angry":
        book_recs = book_recs.sort_values(by="anger", ascending=False)
    elif tone == "Suspenseful":
        book_recs = book_recs.sort_values(by="fear", ascending=False)
    elif tone == "Sad":
        book_recs = book_recs.sort_values(by="sadness", ascending=False)

    return book_recs.head(final_top_k)

def recommend_books(query: str, category: str, tone: str):

    recommendations = retrieve_semantic_recommendations(query, category, tone)
    results = []

    for _, row in recommendations.iterrows():
        description = row["description"]
        truncated_description = " ".join(description.split()[:30]) + "..."

        authors = row["authors"].split(";")
        if len(authors) == 2:
            author_str = f"{authors[0]} and {authors[1]}"
        elif len(authors) > 2:
            author_str = f"{', '.join(authors[:-1])} and {authors[-1]}"
        else:
            author_str = authors[0]

        caption = f"{row['title']} by {author_str}: {truncated_description}"
        results.append((row["large_thumbnail"], caption))

    return results

tones = ["All", "Happy", "Surprising", "Angry", "Suspenseful", "Sad"]
categories = ["All"] + sorted(books["simple_category"].unique())

with gr.Blocks(theme=gr.themes.Glass()) as dashboard:
    gr.Markdown("# Semantic book recommender")

    with gr.Row():
        user_query = gr.Textbox(
            label="Please enter a description of a book:",
            placeholder="e.g., A story about forgiveness",
        )
        category_dropdown = gr.Dropdown(choices=categories, label="Select a category", value="All")
        tone_dropdown = gr.Dropdown(choices=tones, label="Select an emotional tone", value="All")
        submit_button = gr.Button(value="Find recommendations")


    gr.Markdown("## Recommendations")
    output = gr.Gallery(label="Recommended books", columns=8, rows=2)

    submit_button.click(
        recommend_books,
        inputs=[user_query, category_dropdown, tone_dropdown],
        outputs=output,
    )

if __name__ == "__main__":
    dashboard.launch()
