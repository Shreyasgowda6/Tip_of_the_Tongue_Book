# Tip-of-the-Tongue Book Finder

Sometimes we remember a story but forget its title. This project lets us describe the story and suggests books that may match.

## How it works

The search looks for matching words and similar story meanings. It combines both approaches, then reorders the results. The page shows the results from each approach so they can be compared.

Try the [live book finder](https://918xwbrk-8000.eun1.devtunnels.ms/) to find a book from a story description.

## Try it on your computer

From the project folder, install the needed packages and start the app:

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

The search page opens in your browser. Type a story clue, or choose one of the examples on the page.

## The book data

The project uses the [CMU Book Summary Dataset](https://www.cs.cmu.edu/~dbamman/booksummaries.html), which contains book details and plot summaries. A cleaned copy of 16,356 books is included in this repository.

## Results

The methods were compared on 60 queries: 20 with exact words, 20 vague plot descriptions, and 20 about similar books. Recall@10 shows how often the correct book appeared in the first 10 results. MRR shows how high the correct book ranked; higher is better.

| Method | Exact words Recall@10 | Exact words MRR | Vague plot Recall@10 | Vague plot MRR | Similar books Recall@10 | Similar books MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 1.00 | 0.908 | 0.50 | 0.395 | 0.80 | 0.767 |
| Dense | 1.00 | 0.900 | 0.70 | 0.505 | 0.35 | 0.261 |
| Fused | 1.00 | 0.925 | 0.75 | 0.578 | 0.80 | 0.592 |
| Reranked | 1.00 | 0.927 | 0.85 | 0.566 | 0.85 | 0.765 |
